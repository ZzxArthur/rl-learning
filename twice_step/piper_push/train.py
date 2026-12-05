from replaybuffer import ReplayBuffer
from updata import actor_update, critic_update, alpha_update, soft_update, compute_td_target
from critic import Critic_net
from actor import Actor_net
from env import PiperPushEnv
from evaluate import evaluate  # evaluate(model_path, num_episodes, num_visualize, render) -> result

import numpy as np
import torch
import math
import json
import csv
import random
import time
from pathlib import Path


seed = 42
device = torch.device("cuda:0")
torch.set_num_threads(1)
torch.manual_seed(seed)
np.random.seed(seed)
print(f"SAC 网络设备 {device}: {torch.cuda.get_device_name(device)}；MuJoCo 物理使用 CPU。", flush=True)


actor_hidden_dims = (512, 256, 256)
critic_hidden_dims = (512, 256, 256)
activation = "relu"
env_config = {
    "randomize_reset": True,
    "block_offset_min": 0.07,
    "block_offset_max": 0.09,
    "block_lateral_jitter": 0.01,
    "joint_noise_deg": 5.0,
}
env = PiperPushEnv(**env_config)
env.k_table_force = 0.2
env.table_force_free_N = 1.0
env.table_force_scale_N = 20.0
env.k_block_down_force = 0.2
env.block_down_force_free_N = 0.5
env.block_down_force_scale_N = 5.0
env.action_space.seed(seed)

state_space = env.observation_space
action_space = env.action_space

state_dimension = state_space.shape[0] # 42
action_dimension = action_space.shape[0] # 6

actor_lr = 3e-4
critic_lr = 3e-4
alpha_lr = 3e-4
gamma = 0.99
num_steps = 3_000_000
checkpoint_interval = 100_000
batch_size = 256
warmup_steps = 5000
capacity = 300_000
alpha = 0.2
target_entropy = -float(action_dimension)
tau = 0.005
evaluation_seed = 20261203
log_alpha = torch.tensor(
        math.log(alpha),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )


network_config = {
    "actor_hidden_dims": list(actor_hidden_dims),
    "critic_hidden_dims": list(critic_hidden_dims), "activation": activation,
}
actor = Actor_net(state_dimension, action_dimension, actor_hidden_dims, activation).to(device)
critic1 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
critic2 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
target_critic1 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
target_critic2 = Critic_net(state_dimension, action_dimension, critic_hidden_dims, activation).to(device)
target_critic1.load_state_dict(critic1.state_dict())
target_critic2.load_state_dict(critic2.state_dict())
replaybuffer = ReplayBuffer(capacity)

actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
critic_optimizer = torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()), lr=critic_lr)
alpha_optimizer = torch.optim.Adam([log_alpha], lr=alpha_lr)

state, _ = env.reset(seed=seed)
episode_reward = 0.0
episode_rewards = []
update_count = 0
critic_loss = None
actor_loss = None
checkpoint_dir = Path(__file__).resolve().parent / "checkpoints/contact_randomized_gpu_3m"
checkpoint_dir.mkdir(parents=True, exist_ok=True)
latest_path = Path(__file__).with_name("sac_contact_randomized_checkpoint.pt")
best_path = Path(__file__).with_name("sac_contact_randomized_best.pt")
episode_csv_path = Path(__file__).with_name("contact_randomized_training_episodes.csv")
training_config = {
    "seed": seed, "actor_lr": actor_lr, "critic_lr": critic_lr,
    "alpha_lr": alpha_lr, "gamma": gamma, "num_steps": num_steps,
    "batch_size": batch_size, "warmup_steps": warmup_steps,
    "capacity": capacity, "target_entropy": target_entropy, "tau": tau,
    "initial_alpha": alpha, "device": str(device),
    "gpu_name": torch.cuda.get_device_name(device),
    "torch_threads": torch.get_num_threads(), "update_to_data_ratio": 1,
    "checkpoint_interval": checkpoint_interval, "evaluation_seed": evaluation_seed,
    "network": network_config,
}
reward_config = {key: getattr(env, key) for key in env.REWARD_CONFIG_KEYS}
Path(__file__).with_name("contact_randomized_training_config.json").write_text(
    json.dumps({"training": training_config, "reward": reward_config,
                "environment": env_config, "network": network_config,
                "frame_skip": env.frame_skip, "joint_step": env.joint_step,
                "max_steps": env.max_steps}, ensure_ascii=False, indent=2), encoding="utf-8"
)
episode_reward_terms = {}
episode_peaks = {key: 0.0 for key in (
    "push_force_peak_N", "table_force_peak_N", "block_down_force_peak_N",
    "joint_tracking_error_rad", "actuator_torque_norm_Nm",
)}
episode_means = {key: 0.0 for key in (
    "mean_table_force_N", "mean_block_down_force_N", "joint_speed_norm_rad_s",
)}
started = time.monotonic()
best_score = (-1, -float("inf"))
evaluation_history = []
# 以上训练统计初始化由 AI 助手完成。
for step in range(1, 1 + num_steps):
    if step <= warmup_steps:
        action = env.action_space.sample()
    else:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action, log_prob = actor.sample(state_tensor)
            action = action.squeeze(0).cpu().numpy()
    next_state, reward, terminated, truncated, info = env.step(action)
    replaybuffer.push(state, action, reward, next_state, terminated)
    episode_reward += float(reward)
    for key in episode_peaks:
        episode_peaks[key] = max(episode_peaks[key], info[key])
    for key in episode_means:
        episode_means[key] += info[key]
    for key, value in info.items():
        if key.startswith("reward_"):
            episode_reward_terms[key] = episode_reward_terms.get(key, 0.0) + value

    if step > (warmup_steps) and len(replaybuffer.buffer) > batch_size:
        states, actions, rewards, next_states, done = (
            tensor.to(device) for tensor in replaybuffer.get_transitions(batch_size)
        )
        td_target = compute_td_target(actor, target_critic1, target_critic2, rewards,
                                      next_states, done, gamma, alpha)

        critic_loss = critic_update(critic1, critic2, critic_optimizer, states, actions, td_target)
        actor_loss = actor_update(actor, critic1, critic2, actor_optimizer, states, alpha)
        with torch.no_grad():
            soft_update(critic1, critic2, target_critic1, target_critic2, tau)
        alpha = alpha_update(actor, alpha_optimizer, target_entropy, states, log_alpha)
        update_count += 1
        if not (math.isfinite(critic_loss) and math.isfinite(actor_loss)):
            raise FloatingPointError(f"第 {step} 步损失出现 NaN/Inf，停止训练。")
    if terminated or truncated:
        episode_rewards.append(episode_reward)
        recent_rewards = episode_rewards[-10:]
        recent_mean = sum(recent_rewards) / len(recent_rewards)
        loss_info = "预热中" if critic_loss is None else (
            f"Critic loss {critic_loss:.4f} | Actor loss {actor_loss:.4f}"
        )
        final_distance = float(np.linalg.norm(
            env.data.body("push_block").xpos[:2] - env.goal_position[:2]
        ))
        success = env.success_steps >= env.success_hold_steps
        print(f"第 {len(episode_rewards)} 局 | 奖励 {episode_reward:.2f} | "
              f"最近 {len(recent_rewards)} 局均值 {recent_mean:.2f} | "
              f"环境步 {step}/{num_steps} | 更新 {update_count} | "
              f"误差 {final_distance * 1000:.2f} mm | 成功 {success} | "
              f"方向 {env.block_side} | 桌力峰值 {episode_peaks['table_force_peak_N']:.1f} N | "
              f"压块峰值 {episode_peaks['block_down_force_peak_N']:.1f} N | "
              f"alpha {float(alpha):.4f} | {loss_info} | "
              f"{step / (time.monotonic() - started):.1f} 步/秒", flush=True)
        record = {
            "episode": len(episode_rewards), "environment_steps": step,
            "updates": update_count, "reward": episode_reward, "steps": env.steps,
            "success": success, "terminated": bool(terminated), "truncated": bool(truncated),
            "final_distance_m": final_distance, "alpha": float(alpha),
            "critic_loss": critic_loss, "actor_loss": actor_loss,
            "block_side": env.block_side, **episode_peaks,
            **{key: value / env.steps for key, value in episode_means.items()},
            **episode_reward_terms,
        }
        with episode_csv_path.open("w" if len(episode_rewards) == 1 else "a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            if len(episode_rewards) == 1:
                writer.writeheader()
            writer.writerow(record)
        episode_reward = 0.0
        episode_reward_terms = {}
        episode_peaks = dict.fromkeys(episode_peaks, 0.0)
        episode_means = dict.fromkeys(episode_means, 0.0)
        state, _ = env.reset()
    else:
        state = next_state
    if step % checkpoint_interval == 0 or step == num_steps:
        checkpoint = {
            "model_state_dict": actor.state_dict(), "env_id": "PiperPushEnv",
            "state_dimension": state_dimension, "action_dimension": action_dimension,
            "episode_rewards": episode_rewards,
            "total_env_steps": step, "total_updates": update_count,
            "training_config": training_config,
            "network_config": network_config, "env_config": env_config,
            "reward_config": reward_config,
            "final_alpha": float(alpha),
        }
        checkpoint_path = checkpoint_dir / f"step_{step:06d}.pt"
        torch.save(checkpoint, checkpoint_path)
        torch.save(checkpoint, latest_path)
        # 独立评估模型会消耗随机数，恢复状态后继续原训练序列。
        torch_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all()
        numpy_rng = np.random.get_state()
        python_rng = random.getstate()
        random.seed(evaluation_seed)
        evaluation = evaluate(checkpoint_path, num_episodes=10, num_visualize=0,
                              render=False, deterministic=False,
                              output_path=checkpoint_dir / f"evaluation_{step:06d}.json")
        torch.set_rng_state(torch_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)
        evaluation["training_env_steps"] = step
        evaluation_history.append(evaluation)
        (checkpoint_dir / "evaluation_history.json").write_text(
            json.dumps(evaluation_history, ensure_ascii=False, indent=2)
        )
        score = (evaluation["success_count"], -evaluation["mean_final_distance_m"])
        if score > best_score:
            best_score = score
            torch.save(checkpoint, best_path)
        print(f"阶段 {step} | 目标误差 {evaluation['mean_final_distance_m'] * 1000:.2f} mm | "
              f"成功 {evaluation['success_count']}/10 | 权重 {checkpoint_path}", flush=True)
        # 以上阶段权重保存与评估主要由 AI 助手完成。
env.close()
print(f"最终 Actor 权重保存到 {latest_path}")

if episode_rewards:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    group_ends = []
    mean_rewards = []
    for start in range(0, len(episode_rewards), 10):
        group = episode_rewards[start:start + 10]
        group_ends.append(start + len(group))
        mean_rewards.append(sum(group) / len(group))
    figure, axes = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axes.plot(group_ends, mean_rewards, marker="o", markersize=3)
    axes.set(xlabel="Episode (group end)", ylabel="Mean reward",
             title="Piper Push SAC: contact costs and random resets, mean per 10 episodes")
    axes.grid(alpha=0.25)
    curve_path = Path(__file__).with_name("training_contact_randomized_rewards.png")
    figure.savefig(curve_path, dpi=150)
    plt.close(figure)
    print(f"奖励曲线保存到 {curve_path}")
# 以上训练记录、权重保存和绘图代码主要由 AI 助手完成。
# 本文件主要代码由 AI 助手完成。
