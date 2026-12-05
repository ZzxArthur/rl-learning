"""MuJoCo Warp 并行物理、CUDA 经验池及 CUDA SAC 更新。"""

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
from evaluate import evaluate  # evaluate(model_path, num_episodes, num_visualize, render) -> result
from gpu_env import PiperPushGPU
from gpu_replaybuffer import GPUReplayBuffer


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=3_000_000)
parser.add_argument("--gradient-steps", type=int, default=None,
                    help="每个并行控制步的 SAC 更新次数；默认等于并行环境数，维持每条转移一次更新")
parser.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints/full_gpu_3m")
parser.add_argument("--checkpoint-interval", type=int, default=100_000)
parser.add_argument("--no-eval", action="store_true", help="跳过检查点的独立 CPU 评估")
args = parser.parse_args()
if min(args.num_envs, args.steps, args.checkpoint_interval) <= 0:
    parser.error("并行数、训练步数和检查点间隔须为正整数")
if args.gradient_steps is not None and args.gradient_steps <= 0:
    parser.error("gradient-steps 须为正整数")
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
requested_warmup_steps = 5000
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
state_dimension = 42
action_dimension = 6
target_entropy = -float(action_dimension)
checkpoint_interval = args.checkpoint_interval
evaluation_seed = 20261203
env_config = {
    "randomize_reset": True,
    "block_offset_min": 0.07,
    "block_offset_max": 0.09,
    "block_lateral_jitter": 0.01,
    "joint_noise_deg": 5.0,
}
reward_config = {
    "reward_mode": "directional", "k_approach": 2.0, "k_lateral": 2.0,
    "k_wrong_side": 3.0, "k_height": 2.0, "k_progress": 20.0,
    "push_height_offset": 0.013, "kz": 0.0, "kt": 0.0, "kv": 0.0, "kw": 0.0,
    "fmax": 1.0, "kf": 0.0,
    "table_force_free_N": 1.0, "table_force_scale_N": 20.0, "k_table_force": 0.2,
    "block_down_force_free_N": 0.5, "block_down_force_scale_N": 5.0,
    "k_block_down_force": 0.2,
}
if capacity < batch_size:
    raise ValueError("capacity 须至少为 batch_size")

output_dir = args.output_dir.resolve()
output_dir.mkdir(parents=True, exist_ok=True)
if (output_dir / "training_config.json").exists():
    raise FileExistsError(f"输出目录已有正式训练记录，请为 --output-dir 指定新目录：{output_dir}")
torch.set_num_threads(1)
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
# Normal 的参数已由网络和 log_std 裁剪确定，禁用逐次参数校验触发的 CUDA 同步。
torch.distributions.Distribution.set_default_validate_args(False)
env = PiperPushGPU(num_envs=num_envs, device=str(device), seed=seed,
                   env_config=env_config, reward_config=reward_config)
actor = Actor_net(state_dimension, action_dimension, actor_hidden_dims, activation).to(device)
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
}
(output_dir / "training_config.json").write_text(json.dumps({
    "training": training_config, "network": network_config,
    "environment": env_config, "reward": reward_config,
    "frame_skip": 20, "joint_step": 0.02, "max_steps": 300,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"设备 {device} / {torch.cuda.get_device_name(device)}；{num_envs} 个 MuJoCo Warp 并行环境。", flush=True)
print(f"请求 {requested_steps} 条转移，实际 {num_steps}；预热 {warmup_steps}；经验池 {capacity}。", flush=True)
print(f"每并行步采集 {num_envs} 条转移、更新 {gradient_steps} 次；"
      f"预热后更新/转移={gradient_steps / num_envs:g}。经验池使用有放回均匀采样。", flush=True)
print(f"输出目录 {output_dir}；检查点评估使用独立 CPU MuJoCo（{'关闭' if args.no_eval else '10 局随机策略'}）。", flush=True)

states = env.reset(seed=seed)
if states.shape != (num_envs, state_dimension) or not bool(torch.isfinite(states).all()):
    raise ValueError("GPU 环境初始观测应为 [num_envs, 42] 有限张量")
episode_reward = torch.zeros(num_envs, device=device)
episode_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
peak_keys = (
    "push_force_peak_N", "table_force_peak_N", "block_down_force_peak_N",
    "joint_tracking_error_rad", "actuator_torque_norm_Nm",
)
mean_keys = ("mean_table_force_N", "mean_block_down_force_N", "joint_speed_norm_rad_s")
episode_peaks = {key: torch.zeros(num_envs, device=device) for key in peak_keys}
episode_sums = {key: torch.zeros(num_envs, device=device) for key in mean_keys}
episode_reward_terms = None
episode_rewards = []
evaluation_history = []
best_score = (-1, -float("inf"))
updates = 0
next_checkpoint = checkpoint_interval
critic_loss = torch.full((), float("nan"), device=device)
actor_loss = torch.full((), float("nan"), device=device)
side_names = ("right", "left", "up", "down")
started = time.monotonic()

for vector_step in range(num_steps // num_envs):
    environment_steps = (vector_step + 1) * num_envs
    with torch.no_grad():
        if vector_step * num_envs < warmup_steps:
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

    if environment_steps > warmup_steps and len(replaybuffer) >= batch_size:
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
            *episode_peaks.values(),
            *(episode_sums[key] / episode_steps for key in mean_keys),
            *episode_reward_terms.values(),
        ), dim=1)[done].cpu().tolist()
        for row in completed:
            (env_id, reward, steps, success, was_terminated, was_truncated,
             distance, side, alpha_value, critic_value, actor_value, *metrics) = row
            episode_rewards.append(reward)
            record = {
                "episode": len(episode_rewards), "environment_id": int(env_id),
                "environment_steps": environment_steps, "updates": updates,
                "reward": reward, "steps": int(steps), "success": bool(success),
                "terminated": bool(was_terminated), "truncated": bool(was_truncated),
                "final_distance_m": distance, "block_side": side_names[int(side)],
                "alpha": alpha_value,
                "critic_loss": critic_value if updates else None,
                "actor_loss": actor_value if updates else None,
                **dict(zip((*peak_keys, *mean_keys, *episode_reward_terms), metrics)),
            }
            csv_path = output_dir / "training_episodes.csv"
            with csv_path.open("w" if len(episode_rewards) == 1 else "a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(record))
                if len(episode_rewards) == 1:
                    writer.writeheader()
                writer.writerow(record)
            loss_info = (f"Critic loss {critic_value:.4f} | Actor loss {actor_value:.4f}"
                         if updates else "预热中")
            print(f"第 {len(episode_rewards)} 局 | 环境 {int(env_id)} | 奖励 {reward:.2f} | "
                  f"近10局 {np.mean(episode_rewards[-10:]):.2f} | "
                  f"环境步 {environment_steps}/{num_steps} | 更新 {updates} | "
                  f"误差 {distance * 1000:.2f} mm | 成功 {bool(success)} | "
                  f"方向 {side_names[int(side)]} | alpha {alpha_value:.4f} | {loss_info} | "
                  f"{environment_steps / (time.monotonic() - started):.1f} 步/秒", flush=True)
        episode_reward.masked_fill_(done, 0)
        episode_steps.masked_fill_(done, 0)
        for value in (*episode_peaks.values(), *episode_sums.values(), *episode_reward_terms.values()):
            value.masked_fill_(done, 0)
        states = env.reset_done(done)

    if environment_steps >= next_checkpoint or environment_steps == num_steps:
        env.check_overflow()
        if not all(bool(torch.isfinite(parameter).all()) for model in (actor, critic1, critic2)
                   for parameter in model.parameters()):
            raise FloatingPointError("检查点网络参数出现 NaN/Inf")
        checkpoint = {
            "model_state_dict": actor.state_dict(), "env_id": "PiperPushEnv",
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
            evaluation = evaluate(checkpoint_path, num_episodes=10, num_visualize=0,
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
            score = (evaluation["success_count"], -evaluation["mean_final_distance_m"])
            if score > best_score:
                best_score = score
                torch.save(checkpoint, output_dir / "best.pt")
        next_checkpoint = (environment_steps // checkpoint_interval + 1) * checkpoint_interval

torch.save(checkpoint, output_dir / "final.pt")
env.close()
print(f"训练完成：{num_steps} 条转移，{updates} 次更新，{len(episode_rewards)} 个完整回合。", flush=True)
print(f"最终权重 {output_dir / 'final.pt'}", flush=True)


# 本文件主要代码由 AI 助手完成。
