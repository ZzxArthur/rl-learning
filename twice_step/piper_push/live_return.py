"""连续闭环：Actor 推块并回位，移动方块后再次响应；不重置机械臂。"""

import argparse
from pathlib import Path
import queue
import re
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from evaluate_return import load_return_policy  # load_return_policy(model_path, continuous) -> checkpoint, env, actor


@torch.inference_mode()
def live_return(model_path, seed=42, deterministic=True):
    torch.set_num_threads(1)
    _, env, actor = load_return_policy(model_path, continuous=True)
    env.reset(seed=seed)
    torch.manual_seed(seed)
    commands = queue.SimpleQueue()

    def read_commands():
        for line in sys.stdin:
            commands.put(line.strip())

    threading.Thread(target=read_commands, daemon=True, name="piper-return-terminal").start()
    control_dt = env.frame_skip * env.model.opt.timestep
    joint = env.model.joint("push_block_free")
    block_qpos = int(env.model.jnt_qposadr[joint.id])
    block_dof = int(env.model.jnt_dofadr[joint.id])
    block_z = float(env.initial_qpos[block_qpos + 2])
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    block_command = re.compile(rf"block\s+({number})\s+({number})", re.IGNORECASE)
    print(f"连续模型推理：{Path(model_path).resolve()}", flush=True)
    print("动作方式：" + ("均值动作" if deterministic else "随机策略采样")
          + "；推块、撤离、回位和待命均由 Actor 输出动作。", flush=True)
    print("终端输入 block x_cm y_cm 可重新平放方块，例如 block 4 20。"
          "坐标采用仿真基座坐标系、单位cm；不重置手臂。status 查看状态，quit 退出。", flush=True)
    print("也可使用 MuJoCo 窗口的物体选择/鼠标扰动功能。"
          "程序持续 sync 接收鼠标输入，不会在完成一轮后自动 reset。", flush=True)
    print("此入口只连接 MuJoCo，不操作 can0 或真机。", flush=True)
    previous_threads = set(threading.enumerate())
    previous_phase = None
    last_status = -float("inf")
    running = True
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.0, 0.15, 0.06]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.15, 90, -45
        while viewer.is_running() and running:
            started = time.monotonic()
            # 清掉上一次鼠标作用的残留，再由 sync 同步本帧仍在施加的扰动。
            with viewer.lock():
                env.data.xfrc_applied[:] = 0.0
            viewer.sync()
            request_status = False
            with viewer.lock():
                while not commands.empty():
                    command = commands.get()
                    match = block_command.fullmatch(command)
                    if command.lower() in ("quit", "exit", "q"):
                        running = False
                    elif command.lower() == "status":
                        request_status = True
                    elif match:
                        xy = np.array([float(match[1]), float(match[2])]) / 100.0
                        if not np.isfinite(xy).all():
                            print("方块坐标必须是有限数值。", flush=True)
                            continue
                        # 人为改变物体状态，保留所有机器人关节和当前控制目标。
                        env.data.qpos[block_qpos:block_qpos + 3] = [xy[0], xy[1], block_z]
                        env.data.qpos[block_qpos + 3:block_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
                        env.data.qvel[block_dof:block_dof + 6] = 0.0
                        mujoco.mj_forward(env.model, env.data)
                        print(f"方块已平放到 ({xy[0] * 100:.2f}, {xy[1] * 100:.2f}) cm；"
                              "继续按新状态推理。", flush=True)
                    elif command:
                        print("命令：block x_cm y_cm | status | quit", flush=True)
                if not running:
                    break
                observation = env._get_obs()
                state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                action = (torch.tanh(actor(state)[0]) if deterministic else actor.sample(state)[0])
                _, _, terminated, _, info = env.step(action.squeeze(0).numpy())
                phase = int(info["phase"])
                if bool(info["cycle_completed"]):
                    print(f"第 {int(info['completed_cycles'])} 轮：推块、卸力、回位完成。"
                          "Actor 继续待命，可再次移动方块。", flush=True)
                if request_status or phase != previous_phase or time.monotonic() - last_status >= 2.0:
                    block = env.data.body("push_block").xpos
                    stage = "推块" if phase == 0 else "回位/待命"
                    distance = np.linalg.norm(block[:2] - env.goal_position[:2]) * 1000
                    print(f"{stage} | 已完成 {int(info['completed_cycles'])} 轮 | 方块误差 {distance:.2f} mm | "
                          f"回位最大关节误差 {np.rad2deg(info['home_error_rad']):.2f}° | "
                          f"下压力 {info['mean_block_down_force_N']:.2f} N | "
                          f"碰桌载荷 {info['mean_table_force_N']:.2f} N", flush=True)
                    last_status = time.monotonic()
                previous_phase = phase
                if terminated:
                    print("环境因方块掉落而结束；没有自动重置手臂。请关闭后检查场景。", flush=True)
                    running = False
            viewer.sync()
            time.sleep(max(0.0, control_dt - (time.monotonic() - started)))
    for thread in set(threading.enumerate()) - previous_threads:
        thread.join()
    env.close()
    # 本函数主要代码由 AI 助手完成。


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints/push_return_gpu_3m/best.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stochastic", action="store_true", help="持续随机采样动作；默认使用均值动作")
    args = parser.parse_args()
    live_return(args.checkpoint, seed=args.seed, deterministic=not args.stochastic)


# 本文件主要代码由 AI 助手完成。
