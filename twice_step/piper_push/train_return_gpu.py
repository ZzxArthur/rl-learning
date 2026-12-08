"""SAC 推块后自主撤离回位：GPU 物理、经验池与更新，迁移旧 Actor。"""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from actor import Actor_net
from critic import Critic_net
from evaluate_return import evaluate_return  # evaluate_return(model_path, num_episodes, num_visualize, render) -> result
from gpu_return_env import PiperPushReturnGPU
from gpu_replaybuffer import GPUReplayBuffer
from return_env import DEFAULT_RETURN_CONFIG


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=3_000_000)
parser.add_argument("--gradient-steps", type=int, default=None,
                    help="每个并行控制步的 SAC 更新次数；默认等于并行环境数，维持每条转移一次更新")
parser.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints/push_return_gpu_3m")
parser.add_argument("--checkpoint-interval", type=int, default=100_000)
parser.add_argument("--no-eval", action="store_true", help="跳过检查点的独立 CPU 评估")
parser.add_argument("--init-actor", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints/full_gpu_3m/best.pt",
                    help="只迁移 Actor，新任务 Critic、优化器与经验池从头初始化")
parser.add_argument("--from-scratch", action="store_true", help="不迁移旧 Actor")
parser.add_argument("--warmup-steps", type=int, default=5000)
parser.add_argument("--resume", type=Path, help="恢复网络和优化器；--steps 为累计目标，空经验池用恢复策略重新采集")
args = parser.parse_args()
if min(args.num_envs, args.steps, args.checkpoint_interval) <= 0:
    parser.error("并行数、训练步数和检查点间隔须为正整数")
if args.gradient_steps is not None and args.gradient_steps <= 0:
    parser.error("gradient-steps 须为正整数")
if args.warmup_steps < 0:
    parser.error("warmup-steps 须为非负整数")
if not torch.cuda.is_available():
    raise RuntimeError("完整 GPU 训练需要 CUDA 设备")

# 所有可调整的训练、网络及任务参数集中在这里。
seed = 42
device = torch.device("cuda:0")
num_envs = args.num_envs
requested_steps = args.steps
num_steps = math.ceil(requested_steps / num_envs) * num_envs
gradient_steps = args.gradient_steps if args.gradient_steps is not None else num_envs
batch_size = 256
capacity = 300_000
requested_warmup_steps = args.warmup_steps
warmup_steps = math.ceil(requested_warmup_steps / num_envs) * num_envs
actor_hidden_dims = (512, 256, 256)
critic_hidden_dims = (512, 256, 256)
activation = "relu"
actor_lr = 3e-4
critic_lr = 3e-4
alpha_lr = 3e-4
initial_alpha = 0.2
gamma = 0.99
tau = 0.005
state_dimension = 52
action_dimension = 6
target_entropy = -float(action_dimension)
checkpoint_interval = args.checkpoint_interval
evaluation_seed = 20261206
env_config = {
    "randomize_reset": True,
    "block_offset_min": 0.07,
    "block_offset_max": 0.09,
    "block_lateral_jitter": 0.01,
    "joint_noise_deg": 5.0,
}
# 所有回位默认参数取同一份定义；需要覆盖的任务参数直接在此字典添加。
return_config = {**DEFAULT_RETURN_CONFIG}
reward_config = {
    "reward_mode": "directional", "k_approach": 2.0, "k_lateral": 2.0,
    "k_wrong_side": 3.0, "k_height": 2.0, "k_progress": 20.0,
    "push_height_offset": 0.013, "kz": 0.0, "kt": 0.0, "kv": 0.0, "kw": 0.0,
    "fmax": 1.0, "kf": 0.0,
    "table_force_free_N": 1.0, "table_force_scale_N": 20.0, "k_table_force": 0.2,
    "block_down_force_free_N": 0.5, "block_down_force_scale_N": 5.0,
    "k_block_down_force": 0.2,
}
resume = None
start_env_steps = 0
if args.resume is not None:
    resume = torch.load(args.resume, map_location="cpu", weights_only=True)
    if resume["task"] != "push_return" or resume["state_dimension"] != 52:
        raise ValueError("续训需要52维推块回位检查点")
    saved = resume["training_config"]
    num_envs = saved["num_envs"]
    num_steps = math.ceil(requested_steps / num_envs) * num_envs
    start_env_steps = resume["total_env_steps"]
    if start_env_steps % num_envs or num_steps <= start_env_steps:
        raise ValueError("累计目标必须大于检查点步数，起点须与并行数对齐")
    seed = saved["seed"]
    batch_size, capacity = saved["batch_size"], saved["capacity"]
    gradient_steps = saved["gradient_steps"]
    actor_lr, critic_lr, alpha_lr = saved["actor_lr"], saved["critic_lr"], saved["alpha_lr"]
    gamma, tau, target_entropy = saved["gamma"], saved["tau"], saved["target_entropy"]
    evaluation_seed = saved["evaluation_seed"]
    actor_hidden_dims = tuple(resume["network_config"]["actor_hidden_dims"])
    critic_hidden_dims = tuple(resume["network_config"]["critic_hidden_dims"])
    activation = resume["network_config"]["activation"]
    env_config, reward_config = resume["env_config"], resume["reward_config"]
    return_config = resume["return_config"]
    warmup_steps = math.ceil(requested_warmup_steps / num_envs) * num_envs
if capacity < batch_size:
    raise ValueError("capacity 须至少为 batch_size")

output_dir = args.output_dir.resolve()
output_dir.mkdir(parents=True, exist_ok=True)
if (output_dir / "training_config.json").exists() and resume is None:
    raise FileExistsError(f"输出目录已有正式训练记录，请为 --output-dir 指定新目录：{output_dir}")
torch.set_num_threads(1)
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
# Normal 的参数已由网络和 log_std 裁剪确定，禁用逐次参数校验触发的 CUDA 同步。
torch.distributions.Distribution.set_default_validate_args(False)
env = PiperPushReturnGPU(num_envs=num_envs, device=str(device), seed=seed,
                         env_config=env_config, reward_config=reward_config,
                         return_config=return_config)
actor = Actor_net(state_dimension, action_dimension, actor_hidden_dims, activation).to(device)
if resume is None and not args.from_scratch:
    source = torch.load(args.init_actor, map_location=device, weights_only=True)
    if source["state_dimension"] not in (42, 52) or source["action_dimension"] != action_dimension:
        raise ValueError("Actor 迁移来源须为兼容结构的42维推块或52维推块回位权重")
    transferred = actor.state_dict()
    source_actor = source["model_state_dict"]
    # 新增10列观测初始权重置零，42维旧策略输出保持不变；这不是续训快照。
    for name, value in source_actor.items():
        if name == "net.0.weight":
            transferred[name].zero_()
            transferred[name][:, :value.shape[1]].copy_(value)
        else:
            transferred[name].copy_(value)
    actor.load_state_dict(transferred)
    print(f"迁移 Actor：{args.init_actor.resolve()}；Critic、优化器和经验池均重新初始化。", flush=True)
critic1 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
critic2 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
target_critic1 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
target_critic2 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
target_critic1.load_state_dict(critic1.state_dict())
target_critic2.load_state_dict(critic2.state_dict())
target_critic1.requires_grad_(False)
target_critic2.requires_grad_(False)
actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
critic_optimizer = torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()), lr=critic_lr)
log_alpha = torch.tensor(math.log(initial_alpha), device=device, requires_grad=True)
alpha_optimizer = torch.optim.Adam([log_alpha], lr=alpha_lr)
if resume is not None:
    for model, key in ((actor, "model_state_dict"), (critic1, "critic1_state_dict"),
                       (critic2, "critic2_state_dict"), (target_critic1, "target_critic1_state_dict"),
                       (target_critic2, "target_critic2_state_dict")):
        model.load_state_dict(resume[key])
    actor_optimizer.load_state_dict(resume["actor_optimizer_state_dict"])
    critic_optimizer.load_state_dict(resume["critic_optimizer_state_dict"])
    alpha_optimizer.load_state_dict(resume["alpha_optimizer_state_dict"])
    with torch.no_grad():
        log_alpha.copy_(resume["log_alpha"].to(device))
    print(f"恢复 {args.resume.resolve()}：{start_env_steps} 步，{resume['total_updates']} 次更新；"
          f"恢复5个网络、3个优化器和alpha。经验池/环境/RNG未保存，重新采集{warmup_steps}条后更新。", flush=True)
alpha = log_alpha.detach().exp()
replaybuffer = GPUReplayBuffer(capacity, state_dimension, action_dimension, device)
network_config = {
    "actor_hidden_dims": list(actor_hidden_dims),
    "critic_hidden_dims": list(critic_hidden_dims), "activation": activation,
}
training_config = {
    "seed": seed, "device": str(device), "gpu_name": torch.cuda.get_device_name(device),
    "backend": "mujoco_warp", "num_envs": num_envs,
    "requested_num_steps": requested_steps, "num_steps": num_steps,
    "requested_warmup_steps": requested_warmup_steps, "warmup_steps": warmup_steps,
    "batch_size": batch_size, "capacity": capacity, "gradient_steps": gradient_steps,
    "update_to_data_ratio_after_warmup": gradient_steps / num_envs,
    "replay_sampling": "uniform_with_replacement",
    "actor_lr": actor_lr, "critic_lr": critic_lr, "alpha_lr": alpha_lr,
    "initial_alpha": initial_alpha, "target_entropy": target_entropy,
    "gamma": gamma, "tau": tau, "checkpoint_interval": checkpoint_interval,
    "evaluation_seed": evaluation_seed, "evaluation_backend": "CPU MuJoCo",
    "evaluation_enabled": not args.no_eval, "network": network_config,
    "distribution_parameter_validation": False,
    "actor_initialization": "scratch" if args.from_scratch else str(args.init_actor.resolve()),
    "critic_initialization": "scratch", "task": "push_return",
    "resume_from": str(args.resume.resolve()) if resume is not None else None,
    "resume_start_env_steps": start_env_steps,
    "resume_replay_rebuilt": resume is not None,
}
if resume is not None:
    training_config["actor_initialization"] = str(args.resume.resolve())
    training_config["critic_initialization"] = str(args.resume.resolve())
config_path = output_dir / (f"resume_config_{start_env_steps:07d}.json" if resume is not None
                            else "training_config.json")
config_path.write_text(json.dumps({
    "training": training_config, "network": network_config,
    "environment": env_config, "reward": reward_config, "return_task": return_config,
    "task": "push_return", "frame_skip": 20, "joint_step": 0.02,
    "max_steps": env.max_steps,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"设备 {device} / {torch.cuda.get_device_name(device)}；{num_envs} 个 MuJoCo Warp 并行环境。", flush=True)
print(f"请求 {requested_steps} 条转移，实际 {num_steps}；预热 {warmup_steps}；经验池 {capacity}。", flush=True)
print(f"每并行步采集 {num_envs} 条转移、更新 {gradient_steps} 次；"
      f"预热后更新/转移={gradient_steps / num_envs:g}。经验池使用有放回均匀采样。", flush=True)
print(f"输出目录 {output_dir}；检查点评估使用独立 CPU MuJoCo（{'关闭' if args.no_eval else '10 局随机策略'}）。", flush=True)

states = env.reset(seed=seed)
if states.shape != (num_envs, state_dimension) or not bool(torch.isfinite(states).all()):
    raise ValueError("GPU 环境初始观测应为 [num_envs, 52] 有限张量")
episode_reward = torch.zeros(num_envs, device=device)
episode_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
peak_keys = (
    "push_force_peak_N", "table_force_peak_N", "block_down_force_peak_N",
    "joint_tracking_error_rad", "actuator_torque_norm_Nm",
)
mean_keys = ("mean_table_force_N", "mean_block_down_force_N", "joint_speed_norm_rad_s")
task_metric_keys = ("push_achieved", "home_error_rad", "home_steps", "phase", "return_start")
episode_peaks = {key: torch.zeros(num_envs, device=device) for key in peak_keys}
episode_sums = {key: torch.zeros(num_envs, device=device) for key in mean_keys}
episode_reward_terms = None
episode_rewards = list(resume["episode_rewards"]) if resume is not None else []
evaluation_history = []
best_score = (-1, -1, -float("inf"), -float("inf"))
if resume is not None:
    history_path = args.resume.resolve().parent / "evaluation_history.json"
    if history_path.exists():
        evaluation_history = [row for row in json.loads(history_path.read_text(encoding="utf-8"))
                              if row["training_env_steps"] <= start_env_steps]
        if evaluation_history:
            best_score = max((row["success_count"], row["push_success_count"],
                              -row["mean_home_error_rad"], -row["mean_final_distance_m"])
                             for row in evaluation_history)
start_updates = resume["total_updates"] if resume is not None else 0
updates = start_updates
next_checkpoint = (start_env_steps // checkpoint_interval + 1) * checkpoint_interval
critic_loss = torch.full((), float("nan"), device=device)
actor_loss = torch.full((), float("nan"), device=device)
side_names = ("right", "left", "up", "down")
started = time.monotonic()

for vector_step in range(start_env_steps // num_envs, num_steps // num_envs):
    environment_steps = (vector_step + 1) * num_envs
    with torch.no_grad():
        if resume is None and vector_step * num_envs < warmup_steps:
            actions = torch.rand((num_envs, action_dimension), device=device) * 2 - 1
        else:
            actions, _ = actor.sample(states)
        next_states, rewards, terminated, truncated, info = env.step(actions)
        # 溢出样本不能入池；reset_data 会清除错误标记，须在 reset 前检查。
        env.check_overflow()
        # GPU 环形池先复制终局 next_states，再为下一局重置环境。
        replaybuffer.push(states, actions, rewards, next_states, terminated)
        done = terminated | truncated
        episode_reward += rewards
        episode_steps += 1
        for key in peak_keys:
            episode_peaks[key] = torch.maximum(episode_peaks[key], info[key])
        for key in mean_keys:
            episode_sums[key] += info[key]
        if episode_reward_terms is None:
            episode_reward_terms = {
                key: torch.zeros(num_envs, device=device)
                for key in info if key.startswith("reward_")
            }
        for key in episode_reward_terms:
            episode_reward_terms[key] += info[key]

    if environment_steps - start_env_steps > warmup_steps and len(replaybuffer) >= batch_size:
        for _ in range(gradient_steps):
            batch_states, batch_actions, batch_rewards, batch_next_states, batch_done = (
                replaybuffer.get_transitions(batch_size)
            )
            # 与 updata.compute_td_target 相同，仅真实终止屏蔽 bootstrap。
            with torch.no_grad():
                next_actions, next_log_probs = actor.sample(batch_next_states)
                next_q = torch.minimum(target_critic1(batch_next_states, next_actions),
                                       target_critic2(batch_next_states, next_actions))
                td_target = batch_rewards + gamma * (1 - batch_done) * (next_q - alpha * next_log_probs)
            q1 = critic1(batch_states, batch_actions)
            q2 = critic2(batch_states, batch_actions)
            critic_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            critic1.requires_grad_(False)
            critic2.requires_grad_(False)
            sampled_actions, log_probs = actor.sample(batch_states)
            sampled_q = torch.minimum(critic1(batch_states, sampled_actions),
                                      critic2(batch_states, sampled_actions))
            actor_loss = (alpha * log_probs - sampled_q).mean()
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            critic1.requires_grad_(True)
            critic2.requires_grad_(True)

            with torch.no_grad():
                for online, target in zip(critic1.parameters(), target_critic1.parameters()):
                    target.mul_(1 - tau).add_(online, alpha=tau)
                for online, target in zip(critic2.parameters(), target_critic2.parameters()):
                    target.mul_(1 - tau).add_(online, alpha=tau)
                _, alpha_log_probs = actor.sample(batch_states)
            alpha_loss = -(log_alpha * (alpha_log_probs + target_entropy)).mean()
            alpha_optimizer.zero_grad()
            alpha_loss.backward()
            alpha_optimizer.step()
            alpha = log_alpha.detach().exp()
            updates += 1
        # 每并行步集中检查一次，避免每次梯度更新 .item() 同步。
        if not bool(torch.isfinite(torch.stack((critic_loss, actor_loss, alpha))).all()):
            raise FloatingPointError(f"环境步 {environment_steps} 的 SAC 损失或 alpha 出现 NaN/Inf")

    with torch.no_grad():
        # 每批已结束回合集中复制一次统计；物理/奖励/reset/经验池均保持 CUDA。
        completed = torch.stack((
            torch.arange(num_envs, device=device), episode_reward, episode_steps,
            (terminated & info["is_success"]).float(), terminated.float(), truncated.float(),
            info["distance"], info["block_side"].float(),
            alpha.expand(num_envs), critic_loss.detach().expand(num_envs), actor_loss.detach().expand(num_envs),
            *(info[key].float() for key in task_metric_keys),
            *episode_peaks.values(),
            *(episode_sums[key] / episode_steps for key in mean_keys),
            *episode_reward_terms.values(),
        ), dim=1)[done].cpu().tolist()
        for row in completed:
            (env_id, reward, steps, success, was_terminated, was_truncated,
             distance, side, alpha_value, critic_value, actor_value,
             push_achieved, home_error, home_steps, phase, return_start, *metrics) = row
            episode_rewards.append(reward)
            record = {
                "episode": len(episode_rewards), "environment_id": int(env_id),
                "environment_steps": environment_steps, "updates": updates,
                "reward": reward, "steps": int(steps), "success": bool(success),
                "terminated": bool(was_terminated), "truncated": bool(was_truncated),
                "final_distance_m": distance,
                "block_side": side_names[int(side)] if side >= 0 else "return",
                "push_achieved": bool(push_achieved), "home_error_rad": home_error,
                "home_steps": int(home_steps), "phase": int(phase),
                "return_start": bool(return_start),
                "alpha": alpha_value,
                "critic_loss": critic_value if updates > start_updates else None,
                "actor_loss": actor_value if updates > start_updates else None,
                **dict(zip((*peak_keys, *mean_keys, *episode_reward_terms), metrics)),
            }
            csv_path = output_dir / "training_episodes.csv"
            new_csv = not csv_path.exists()
            with csv_path.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(record))
                if new_csv:
                    writer.writeheader()
                writer.writerow(record)
            loss_info = (f"Critic loss {critic_value:.4f} | Actor loss {actor_value:.4f}"
                         if updates > start_updates else "经验池重建中" if resume is not None else "预热中")
            print(f"第 {len(episode_rewards)} 局 | 环境 {int(env_id)} | 奖励 {reward:.2f} | "
                  f"近10局 {np.mean(episode_rewards[-10:]):.2f} | "
                  f"环境步 {environment_steps}/{num_steps} | 更新 {updates} | "
                  f"误差 {distance * 1000:.2f} mm | 成功 {bool(success)} | "
                  f"已推到位 {bool(push_achieved)} | 回位误差 {np.rad2deg(home_error):.2f}° | "
                  f"课程起点 {bool(return_start)} | 方向 {side_names[int(side)] if side >= 0 else 'return'} | "
                  f"alpha {alpha_value:.4f} | {loss_info} | "
                  f"{(environment_steps - start_env_steps) / (time.monotonic() - started):.1f} 步/秒", flush=True)
        episode_reward.masked_fill_(done, 0)
        episode_steps.masked_fill_(done, 0)
        for value in (*episode_peaks.values(), *episode_sums.values(), *episode_reward_terms.values()):
            value.masked_fill_(done, 0)
        states = env.reset_done(done)

    if (vector_step + 1) % 100 == 0:
        print(f"训练进度 {environment_steps}/{num_steps} 条转移 | 更新 {updates} | "
              f"alpha {float(alpha):.4f} | "
              f"{(environment_steps - start_env_steps) / (time.monotonic() - started):.1f} 步/秒", flush=True)

    if environment_steps >= next_checkpoint or environment_steps == num_steps:
        env.check_overflow()
        if not all(bool(torch.isfinite(parameter).all()) for model in (actor, critic1, critic2)
                   for parameter in model.parameters()):
            raise FloatingPointError("检查点网络参数出现 NaN/Inf")
        checkpoint = {
            "model_state_dict": actor.state_dict(), "env_id": "PiperPushReturnEnv",
            "task": "push_return", "return_config": return_config,
            "state_dimension": state_dimension, "action_dimension": action_dimension,
            "network_config": network_config, "env_config": env_config,
            "reward_config": reward_config, "training_config": training_config,
            "total_env_steps": environment_steps, "total_updates": updates,
            "episode_rewards": episode_rewards, "final_alpha": float(alpha),
            "critic1_state_dict": critic1.state_dict(), "critic2_state_dict": critic2.state_dict(),
            "target_critic1_state_dict": target_critic1.state_dict(),
            "target_critic2_state_dict": target_critic2.state_dict(),
            "actor_optimizer_state_dict": actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": critic_optimizer.state_dict(),
            "alpha_optimizer_state_dict": alpha_optimizer.state_dict(),
            "log_alpha": log_alpha.detach(),
        }
        checkpoint_path = output_dir / f"step_{environment_steps:07d}.pt"
        torch.save(checkpoint, checkpoint_path)
        torch.save(checkpoint, output_dir / "latest.pt")
        print(f"已保存 {environment_steps} 步检查点 {checkpoint_path}", flush=True)
        if not args.no_eval:
            print("开始独立 CPU MuJoCo 评估；训练 GPU 物理暂候，采用 10 局随机策略。", flush=True)
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all()
            numpy_rng = np.random.get_state()
            python_rng = random.getstate()
            random.seed(evaluation_seed)
            evaluation = evaluate_return(checkpoint_path, num_episodes=10, num_visualize=0,
                                  render=False, deterministic=False,
                                  output_path=output_dir / f"evaluation_{environment_steps:07d}.json")
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state_all(cuda_rng)
            np.random.set_state(numpy_rng)
            random.setstate(python_rng)
            evaluation["training_env_steps"] = environment_steps
            evaluation_history.append(evaluation)
            (output_dir / "evaluation_history.json").write_text(
                json.dumps(evaluation_history, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            score = (evaluation["success_count"], evaluation["push_success_count"],
                     -evaluation["mean_home_error_rad"], -evaluation["mean_final_distance_m"])
            if score > best_score:
                best_score = score
                torch.save(checkpoint, output_dir / "best.pt")
        next_checkpoint = (environment_steps // checkpoint_interval + 1) * checkpoint_interval

torch.save(checkpoint, output_dir / "final.pt")
env.close()
print(f"训练完成：{num_steps} 条转移，{updates} 次更新，{len(episode_rewards)} 个完整回合。", flush=True)
print(f"最终权重 {output_dir / 'final.pt'}", flush=True)


# 本文件主要代码由 AI 助手完成。
