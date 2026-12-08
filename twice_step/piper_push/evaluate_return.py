"""直接运行：用最终模型随机评测10局，再在MuJoCo中依次回放这10局原动作。

默认加载 checkpoints/push_return_gpu_3m/final.pt，输出 evaluation_return.json。
方块初始主方向偏移4–12cm，侧向偏移±2cm；关节扰动保持权重中的训练配置。
可用 --checkpoint 更换模型，--num-episodes 调整局数，--no-render 关闭回放。
"""

import argparse
import json
from pathlib import Path
import random
import threading
import time

import numpy as np
import torch

from actor import Actor_net  # Actor_net(state_dimension, action_dimension, hidden_dims, activation) -> actor
from return_env import PiperPushReturnEnv  # PiperPushReturnEnv(return_config, continuous, **env_config) -> env
from scene import TABLETOP_Z_M


def load_return_policy(model_path, continuous=False, env_overrides=None):
    """评估和连续推理共用的入口：恢复新任务配置，拒绝旧的纯推块权重。"""
    model_path = Path(model_path).resolve()
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint.get("task") != "push_return":
        raise ValueError("这里需要 task=push_return 的新权重；旧42维纯推块模型没有学过回位")
    if not all(torch.isfinite(value).all() for value in checkpoint["model_state_dict"].values()):
        raise ValueError("Actor 权重含有 NaN 或 Inf")
    env_config = dict(checkpoint["env_config"])
    overrides = env_overrides or {}
    unknown = set(overrides) - {"block_offset_min", "block_offset_max", "block_lateral_jitter"}
    if unknown:
        raise ValueError(f"未知方块扰动参数：{sorted(unknown)}")
    env_config.update(overrides)
    reward_config = checkpoint.get("reward_config", {})
    env_config["reward_mode"] = reward_config.get("reward_mode", "directional")
    return_config = dict(checkpoint["return_config"])
    # reset 不指定 start_phase='return'，因此评估始终从完整推块任务开始。
    env = PiperPushReturnEnv(return_config=return_config, continuous=continuous, **env_config)
    for key in env.REWARD_CONFIG_KEYS:
        if key in reward_config:
            setattr(env, key, reward_config[key])
    dimensions = (env.observation_space.shape[0], env.action_space.shape[0])
    if dimensions != (checkpoint["state_dimension"], checkpoint["action_dimension"]):
        raise ValueError(f"新任务环境维度 {dimensions} 与权重不一致")
    network_config = checkpoint["network_config"]
    actor = Actor_net(*dimensions, hidden_dims=network_config["actor_hidden_dims"],
                      activation=network_config["activation"])
    actor.load_state_dict(checkpoint["model_state_dict"])
    actor.eval()
    return checkpoint, env, actor
    # 本函数主要代码由 AI 助手完成。


@torch.inference_mode()
def evaluate_return(model_path, num_episodes=10, num_visualize=None, render=True,
                    deterministic=False, output_path=None, record_forces=False,
                    env_overrides=None, evaluation_seed=None):
    num_visualize = num_episodes if num_visualize is None else num_visualize
    if not 1 <= num_episodes <= 1_000_000 or not 0 <= num_visualize <= num_episodes:
        raise ValueError("评估局数须在1到1000000之间，且可视化局数不能超过评估局数")
    torch.set_num_threads(1)
    checkpoint, env, actor = load_return_policy(model_path, env_overrides=env_overrides)
    env.record_contact_forces = record_forces
    rng = random if evaluation_seed is None else random.Random(evaluation_seed)
    seeds = rng.sample(range(1_000_000), num_episodes)
    replay_indices = set(rng.sample(range(num_episodes), num_visualize)) if render else set()
    sides = ("right", "left", "up", "down")
    records, replays = [], []
    print(f"完整任务评估权重 {Path(model_path).resolve()}", flush=True)
    print("动作方式：" + ("tanh(mean)" if deterministic else "随机策略采样")
          + "；所有回合从推块阶段开始，回位动作也由 Actor 输出。", flush=True)
    print(f"方块主方向偏移 {env.block_offset_min * 100:g}–{env.block_offset_max * 100:g} cm；"
          f"侧向±{env.block_lateral_jitter * 100:g} cm；关节初始扰动±{env.joint_noise_deg:g}°。", flush=True)

    for episode, seed in enumerate(seeds):
        options = {"block_side": sides[episode % 4]} if env.randomize_reset else None
        observation, reset_info = env.reset(seed=seed, options=options)
        torch.manual_seed(seed)
        initial_joints = env.data.qpos[:6].copy().tolist()
        initial_block = env.data.body("push_block").xpos.copy().tolist()
        total_reward, push_reached = 0.0, False
        first_push_step = None
        actions, trace, force_trace = [], [], []
        table_peak = down_peak = 0.0
        while True:
            state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            action = (torch.tanh(actor(state)[0]) if deterministic else actor.sample(state)[0])
            action = action.squeeze(0).numpy()
            if episode in replay_indices:
                actions.append(action.copy())
            observation, reward, terminated, truncated, info = env.step(action)
            if record_forces:
                force_trace.extend(env.contact_force_trace)
            total_reward += float(reward)
            if bool(info["push_achieved"]):
                push_reached = True
                if first_push_step is None:
                    first_push_step = env.steps
            table_peak = max(table_peak, float(info["table_force_peak_N"]))
            down_peak = max(down_peak, float(info["block_down_force_peak_N"]))
            distance = float(np.linalg.norm(env.data.body("push_block").xpos[:2]
                                            - env.goal_position[:2]))
            trace.append({
                "step": env.steps, "time_s": float(env.data.time), "phase": int(info["phase"]),
                "distance_m": distance, "home_error_rad": float(info["home_error_rad"]),
                "home_steps": int(info["home_steps"]), "gap_m": float(info["gap_m"]),
                "mean_table_force_N": float(info["mean_table_force_N"]),
                "mean_block_down_force_N": float(info["mean_block_down_force_N"]),
            })
            if terminated or truncated:
                break
        success = bool(info["is_success"])
        fallen = bool(env.data.body("push_block").xpos[2] < TABLETOP_Z_M - 0.05)
        record = {
            "episode": episode + 1, "seed": seed, "reset_options": options,
            "block_side": reset_info.get("block_side", "fixed"), "reward": total_reward,
            "steps": env.steps, "push_success": push_reached, "first_push_step": first_push_step,
            "success": success, "fallen": fallen, "terminated": bool(terminated),
            "truncated": bool(truncated), "final_distance_m": distance,
            "final_home_error_rad": float(info["home_error_rad"]),
            "final_home_error_deg": float(np.rad2deg(info["home_error_rad"])),
            "final_home_steps": int(info["home_steps"]),
            "initial_joint_qpos_rad": initial_joints, "initial_block_position_m": initial_block,
            "final_joint_qpos_rad": env.data.qpos[:6].copy().tolist(),
            "final_block_position_m": env.data.body("push_block").xpos.copy().tolist(),
            "table_force_peak_N": table_peak, "block_down_force_peak_N": down_peak,
            "control_trace": trace,
        }
        if record_forces:
            record["force_trace"] = force_trace
        records.append(record)
        if episode in replay_indices:
            replays.append((record, actions))
        outcome = "推块并回位成功" if success else "掉落" if fallen else "超时"
        print(f"第 {episode + 1:2d} 局 | 种子 {seed:6d} | 奖励 {total_reward:.3f} | "
              f"步数 {env.steps} | 曾推到位 {push_reached} | XY误差 {distance * 1000:.2f} mm | "
              f"回位最大关节误差 {record['final_home_error_deg']:.2f}° | {outcome}", flush=True)

    rewards = np.array([record["reward"] for record in records])
    distances = np.array([record["final_distance_m"] for record in records])
    home_errors = np.array([record["final_home_error_rad"] for record in records])
    success_count = sum(record["success"] for record in records)
    push_count = sum(record["push_success"] for record in records)
    result = {
        "checkpoint": str(Path(model_path).resolve()), "task": "push_return",
        "environment": "PiperPushReturnEnv", "backend": "CPU MuJoCo",
        "evaluation_start_phase": "push",
        "action_mode": "tanh(mean)" if deterministic else "stochastic",
        "env_config": {key: getattr(env, key) for key in env.ENV_CONFIG_KEYS},
        "training_env_config": checkpoint["env_config"], "evaluation_seed": evaluation_seed,
        "return_config": dict(env.return_config),
        "training_return_config": checkpoint["return_config"],
        "reward_config": {key: getattr(env, key) for key in env.REWARD_CONFIG_KEYS},
        "network_config": checkpoint["network_config"], "num_episodes": num_episodes,
        "push_success_count": push_count, "push_success_rate": push_count / num_episodes,
        "success_count": success_count, "success_rate": success_count / num_episodes,
        "mean_reward": float(rewards.mean()), "std_reward": float(rewards.std()),
        "mean_final_distance_m": float(distances.mean()),
        "mean_home_error_rad": float(home_errors.mean()),
        "replay_episodes": [record["episode"] for record, _ in replays],
        "visualized_episodes": [], "episodes": records,
    }
    if record_forces:
        result["force_recording"] = {
            "sample_period_s": float(env.model.opt.timestep),
            "control_period_s": float(env.model.opt.timestep * env.frame_skip),
            "force_units": "N", "backend": "CPU MuJoCo",
            "sample_phase": "after each mj_step; before final mj_forward, as used by reward",
            "threshold_semantics": "reward free allowance; not an official or physical safety limit",
        }
    path = Path(output_path) if output_path else Path(model_path).resolve().with_name("evaluation_return.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n曾推到位 {push_count}/{num_episodes}；推块+卸力+回位完成 {success_count}/{num_episodes}。", flush=True)
    print(f"平均XY误差 {distances.mean() * 1000:.2f} mm；平均回位最大关节误差 "
          f"{np.rad2deg(home_errors.mean()):.2f}°。\n评估记录 {path}", flush=True)

    if replays:
        import mujoco.viewer

        control_dt = env.frame_skip * env.model.opt.timestep
        previous_threads = set(threading.enumerate())
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.0, 0.15, 0.06]
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.15, 90, -45
            for record, actions in replays:
                if not viewer.is_running():
                    break
                print(f"回放第 {record['episode']} 局：推块 {record['push_success']}，"
                      f"完整回位 {record['success']}。", flush=True)
                with viewer.lock():
                    env.reset(seed=record["seed"], options=record["reset_options"])
                viewer.sync()
                for action in actions:
                    if not viewer.is_running():
                        break
                    started = time.monotonic()
                    with viewer.lock():
                        env.step(action)
                    viewer.sync()
                    time.sleep(max(0.0, control_dt - (time.monotonic() - started)))
                if env.steps == len(actions):
                    result["visualized_episodes"].append(record["episode"])
        for thread in set(threading.enumerate()) - previous_threads:
            thread.join()
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已完成 {len(result['visualized_episodes'])}/{len(replays)} 局原动作回放。", flush=True)
    env.close()
    return result
    # 本函数主要代码由 AI 助手完成。


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints/push_return_gpu_3m/final.pt")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--num-visualize", type=int, default=None,
                        help="回放局数，默认回放全部评测回合；可设为0")
    parser.add_argument("--no-render", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--deterministic", dest="deterministic", action="store_true", help="使用均值动作")
    mode.add_argument("--stochastic", dest="deterministic", action="store_false", help="随机策略采样（默认）")
    parser.set_defaults(deterministic=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--record-forces", action="store_true", help="记录500Hz逐物理步接触力，可沿用力曲线绘图脚本")
    parser.add_argument("--block-offset-min-cm", type=float, default=4.0)
    parser.add_argument("--block-offset-max-cm", type=float, default=12.0)
    parser.add_argument("--block-lateral-cm", type=float, default=2.0, help="侧向偏移的正负幅度，单位cm")
    parser.add_argument("--evaluation-seed", type=int, help="固定整组评测的随机种子，用于成对对照")
    args = parser.parse_args()
    evaluate_return(args.checkpoint, args.num_episodes, args.num_visualize,
                    render=not args.no_render, deterministic=args.deterministic,
                    output_path=args.output, record_forces=args.record_forces,
                    env_overrides={"block_offset_min": args.block_offset_min_cm / 100,
                                   "block_offset_max": args.block_offset_max_cm / 100,
                                   "block_lateral_jitter": args.block_lateral_cm / 100},
                    evaluation_seed=args.evaluation_seed)


# 本文件主要代码由 AI 助手完成。
