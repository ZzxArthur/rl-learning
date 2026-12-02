"""用随机种子评估 PiPER Push SAC，并回放部分评估回合。"""

import argparse
import json
from pathlib import Path
import random
import threading
import time

import numpy as np
import torch

from actor import Actor_net  # Actor_net(state_dimension, action_dimension) -> actor
from env import PiperPushEnv  # PiperPushEnv() -> env
from scene import TABLETOP_Z_M


@torch.inference_mode()
def evaluate(model_path=None, num_episodes=10, num_visualize=5, render=True,
             deterministic=False, output_path=None):
    if not 1 <= num_episodes <= 1_000_000:
        raise ValueError("评估局数须在 1 到 1000000 之间")
    if not 0 <= num_visualize <= num_episodes:
        raise ValueError("可视化局数须在 0 到评估局数之间")

    torch.set_num_threads(1)
    model_path = (Path(__file__).with_name("sac_original_long_checkpoint.pt")
                  if model_path is None else Path(model_path))
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    env = PiperPushEnv()
    dimensions = (env.observation_space.shape[0], env.action_space.shape[0])
    if dimensions != (checkpoint["state_dimension"], checkpoint["action_dimension"]):
        raise ValueError(f"权重维度与当前环境不一致，环境维度为 {dimensions}")
    if not all(torch.isfinite(value).all() for value in checkpoint["model_state_dict"].values()):
        raise ValueError("权重中存在 NaN 或 Inf")
    actor = Actor_net(*dimensions)
    actor.load_state_dict(checkpoint["model_state_dict"])
    actor.eval()

    seeds = random.sample(range(1_000_000), num_episodes)
    replay_indices = set(random.sample(range(num_episodes), num_visualize)) if render else set()
    records = []
    replays = []
    initial_observations = []
    print(f"评估权重 {model_path.resolve()}", flush=True)
    action_mode = "tanh(mean)" if deterministic else "stochastic"
    print(f"环境 PiPER Push，动作方式 {action_mode}。", flush=True)
    print("当前采用固定起点、方块及目标，统计用于固定场景重复评估。", flush=True)

    for episode, seed in enumerate(seeds):
        observation, _ = env.reset(seed=seed)
        if not deterministic:
            torch.manual_seed(seed)
        initial_observations.append(observation.copy())
        total_reward = 0.0
        actions = []
        while True:
            state_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            if deterministic:
                action_mean, _ = actor(state_tensor)
                action = torch.tanh(action_mean).squeeze(0).numpy()
            else:
                action = actor.sample(state_tensor)[0].squeeze(0).numpy()
            if episode in replay_indices:
                actions.append(action.copy())
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break

        block_position = env.data.body("push_block").xpos
        distance = float(np.linalg.norm(block_position[:2] - env.goal_position[:2]))
        success = bool(env.success_steps >= env.success_hold_steps)
        fallen = bool(block_position[2] < TABLETOP_Z_M - 0.05)
        outcome = "成功" if success else "掉落" if fallen else "超时"
        record = {
            "episode": episode + 1, "seed": seed, "reward": total_reward,
            "steps": env.steps, "success": success, "fallen": fallen,
            "terminated": bool(terminated), "truncated": bool(truncated),
            "final_distance_m": distance,
            "final_block_position_m": block_position.tolist(),
        }
        records.append(record)
        if episode in replay_indices:
            replays.append((record, actions))
        print(f"第 {episode + 1:3d} 局 | 种子 {seed:6d} | 奖励 {total_reward:.3f} | "
              f"步数 {env.steps} | 最终平面误差 {distance * 1000:.2f} mm | {outcome}", flush=True)

    rewards = np.array([record["reward"] for record in records])
    distances = np.array([record["final_distance_m"] for record in records])
    success_count = sum(record["success"] for record in records)
    initial_state_count = len(np.unique(np.stack(initial_observations), axis=0))
    result = {
        "checkpoint": str(model_path.resolve()),
        "environment": "PiperPushEnv", "action_mode": action_mode,
        "num_episodes": num_episodes, "unique_initial_observations": initial_state_count,
        "success_count": success_count, "success_rate": success_count / num_episodes,
        "mean_reward": float(rewards.mean()), "std_reward": float(rewards.std()),
        "min_reward": float(rewards.min()), "max_reward": float(rewards.max()),
        "mean_final_distance_m": float(distances.mean()),
        "min_final_distance_m": float(distances.min()),
        "max_final_distance_m": float(distances.max()),
        "replay_episodes": [record["episode"] for record, _ in replays],
        "visualized_episodes": [], "episodes": records,
    }
    result_path = (Path(__file__).with_name("evaluation_results.json")
                   if output_path is None else Path(output_path))
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n成功 {success_count}/{num_episodes}，成功率 {100 * result['success_rate']:.1f}%", flush=True)
    print(f"平均奖励 {rewards.mean():.3f}，标准差 {rewards.std():.3f}，"
          f"最低 {rewards.min():.3f}，最高 {rewards.max():.3f}", flush=True)
    print(f"最终平面误差平均 {distances.mean() * 1000:.2f} mm，"
          f"最小 {distances.min() * 1000:.2f} mm，最大 {distances.max() * 1000:.2f} mm", flush=True)
    print(f"{num_episodes} 个随机种子对应 {initial_state_count} 种初始观测。", flush=True)
    print(f"评估记录 {result_path}", flush=True)

    if replays:
        import mujoco.viewer

        control_dt = env.frame_skip * env.model.opt.timestep
        viewer_threads_before = set(threading.enumerate())
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.0, 0.15, 0.06]
                viewer.cam.distance = 1.15
                viewer.cam.azimuth = 90
                viewer.cam.elevation = -45
            for record, actions in replays:
                if not viewer.is_running():
                    break
                print(f"\n回放第 {record['episode']} 局 | 种子 {record['seed']} | "
                      f"奖励 {record['reward']:.3f} | "
                      f"最终平面误差 {record['final_distance_m'] * 1000:.2f} mm", flush=True)
                env.reset(seed=record["seed"])
                viewer.sync()
                for action in actions:
                    if not viewer.is_running():
                        break
                    started = time.monotonic()
                    env.step(action)
                    viewer.sync()
                    time.sleep(max(0.0, control_dt - (time.monotonic() - started)))
                if env.steps == len(actions):
                    result["visualized_episodes"].append(record["episode"])
        # MuJoCo 3.16 的窗口关闭异步完成，等待后再让 GLFW 退出。
        for thread in set(threading.enumerate()) - viewer_threads_before:
            thread.join()
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已完成 {len(result['visualized_episodes'])}/{len(replays)} 局可视化回放。", flush=True)
    env.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="默认使用同目录 sac_original_long_checkpoint.pt")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--num-visualize", type=int, default=5)
    parser.add_argument("--no-render", action="store_true", help="只统计评估结果")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stochastic", dest="deterministic", action="store_false",
                      help="从策略分布采样动作（默认）")
    mode.add_argument("--deterministic", dest="deterministic", action="store_true",
                      help="使用 tanh(mean) 均值动作")
    parser.set_defaults(deterministic=False)
    parser.add_argument("--output", type=Path, help="将评测记录写入指定文件")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.num_episodes, args.num_visualize,
             render=not args.no_render, deterministic=args.deterministic,
             output_path=args.output)


# 本文件主要代码由 AI 助手完成。
