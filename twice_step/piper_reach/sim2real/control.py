"""Interactive physical Piper Reach terminal and two live camera views."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import select
import socket
import struct
import sys
import threading
import time

import numpy as np
import torch

if __package__:
    from .cameras import CameraViews, DEFAULT_GLOBAL_SOURCE, DEFAULT_WRIST_SOURCE
    from .feedback import Feedback, FRAME_HEADER, PROFILES, live_frames
    from .shadow import DEFAULT_WEIGHTS, Shadow
else:
    from cameras import CameraViews, DEFAULT_GLOBAL_SOURCE, DEFAULT_WRIST_SOURCE
    from feedback import Feedback, FRAME_HEADER, PROFILES, live_frames
    from shadow import DEFAULT_WEIGHTS, Shadow


ROOT = Path(__file__).resolve().parent
HOME_TARGET_CM = np.array([-0.8, 14.1, 18.4])
HOME_JOINTS_MDEG = np.array([88542, -1908, -1135, 11555, 16464, 1583])
SUPPORTED_LIMITS_MDEG = np.array([[-150000, 150000], [-5000, 180000], [-170000, 5000],
                                 [-100000, 100000], [-70000, 70000], [-120000, 120000]])


class FeedbackStream:
    def __init__(self, interface, stop):
        self.interface, self.stop = interface, stop
        self.decoder = Feedback()
        self.lock = threading.Lock()
        self.offset_ns = None
        self.failure = None

    def receive(self):
        try:
            for frame in live_frames(self.interface, float("inf"), self.stop):
                with self.lock:
                    self.offset_ns = time.monotonic_ns() - frame.ns
                    self.decoder.add(frame)
        except OSError as exc:
            self.failure = str(exc)

    def read(self, adapter):
        with self.lock:
            if self.offset_ns is None:
                return None, None, None, None
            at = time.monotonic_ns() - self.offset_ns
            standard = self.decoder.snapshot("sdk_v2", at)
            alternate = self.decoder.snapshot("observed_3a", at)
            enabled = self.decoder.motors_enabled(at)
            profile = "sdk_v2" if standard is not None else "observed_3a" if alternate is not None else None
            if profile is None:
                return None, None, None, enabled
            if adapter.profile is not None and adapter.profile != profile:
                adapter.profile = adapter.offset = adapter.previous = None
            prediction = adapter.sample(self.decoder, at, profile)
        return profile, standard or alternate, prediction, enabled


def motor_frames(joints):
    return [(0x155 + axis // 2, struct.pack(">ii", int(joints[axis]), int(joints[axis + 1])))
            for axis in (0, 2, 4)]


def can_send(bus, arb, payload):
    bus.send(FRAME_HEADER.pack(arb, 8, payload))


def read_input(commands, stop, camera_request):
    fd = sys.stdin.fileno()
    buffered = b""
    print("piper> ", end="", flush=True)
    while not stop.is_set():
        readable, _, _ = select.select([fd], [], [], 0.1)
        if not readable:
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            commands.put("quit")
            return
        buffered += chunk
        while b"\n" in buffered:
            line, buffered = buffered.split(b"\n", 1)
            command = line.decode(errors="replace").strip()
            if command == "views":
                camera_request.set()
            elif command:
                commands.put(command)
            if command in ("quit", "exit"):
                return
            print("piper> ", end="", flush=True)


def blocked(profile, snapshot):
    if profile is None:
        return "等六轴和法兰反馈"
    status = snapshot["status_raw_hex"]
    if status is None:
        return "等最新控制模式反馈"
    state = bytes.fromhex(status)
    if state[0] not in (0x00, 0x01) or state[1] != 0 or state[6:8] != b"\x00\x00":
        return f"控制器状态 {status}，请检查手臂模式或故障"
    measured = np.rint(1000 * np.rad2deg(snapshot["q_hw_rad"]))
    outside = np.flatnonzero((measured < SUPPORTED_LIMITS_MDEG[:, 0]) | (measured > SUPPORTED_LIMITS_MDEG[:, 1]))
    if outside.size:
        violations = []
        for i in outside:
            lo, hi = SUPPORTED_LIMITS_MDEG[i] / 1000
            violations.append(f"J{i + 1} {measured[i] / 1000:.3f}°（限位 {lo:g}° 到 {hi:g}°）")
        return "实测关节角超限。" + "，".join(violations)
    return None


def switch_to_can_mode(bus, stream, adapter, stop, record):
    deadline = time.monotonic() + 2.0
    requested = None
    reason = "等控制器反馈"
    while not stop.is_set() and time.monotonic() < deadline:
        profile, snapshot, _, enabled = stream.read(adapter)
        status = None if snapshot is None else snapshot["status_raw_hex"]
        if status is not None:
            state = bytes.fromhex(status)
            if state[1] != 0 or state[6:8] != b"\x00\x00":
                reason = f"控制器报告故障 {status}"
                break
            if state[0:3:2] == b"\x01\x01":
                print(f"已确认 CAN / MOVE J（0x{PROFILES[profile][0]:03X}）。", flush=True)
                record("mode_confirmed", profile=profile, status_raw_hex=status)
                return
            if state[0] not in (0, 1, 2) or (state[0] == 2 and state[3] not in (0, 2)):
                reason = f"当前模式或示教状态不允许切换 {status}"
                break
            speeds = snapshot["driver_speed_rad_s"]
            if enabled is None or speeds is None:
                reason = "等六轴驱动器反馈"
            elif any(enabled) and not all(enabled):
                reason = f"六轴使能状态不一致 {enabled}"
                break
            elif max(map(abs, speeds)) > 0.01:
                reason = "等机械臂停稳"
            elif requested is None or (requested == 0 and state[0] == 0):
                requested = 0 if state[0] == 2 else 1
                mode = "待机" if requested == 0 else "CAN / MOVE J"
                can_send(bus, 0x151, bytes((requested, 1, 0, 0, 0, 0, 0, 0)))
                print(f"已请求{mode}，等待控制器确认。", flush=True)
                record("mode_requested", profile=profile, mode=mode, status_raw_hex=status)
                reason = f"等{mode}确认"
        stop.wait(0.04)
    print(f"CAN 模式切换未完成。{reason}", flush=True)
    record("mode_switch_incomplete", reason=reason)


def move_loop(args, stream, adapter, commands, stop, path):
    pending = False
    returning_home = False
    last_report = None
    last_snapshot = None
    hold_ticks = 0
    ready_at = 0.0
    deadline = 0.0
    armed = False
    phase = "idle"
    cadence_s = 0.04
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus, path.open("x") as log:
        bus.bind((args.interface,))
        bus.settimeout(0.15)

        def record(event, **data):
            log.write(json.dumps({"time": datetime.now().isoformat(), "event": event, **data}, ensure_ascii=False) + "\n")
            log.flush()

        def send_hold(snapshot):
            if snapshot is not None:
                q = np.rint(1000 * np.rad2deg(snapshot["q_hw_rad"])).astype(int)
                for arb, payload in motor_frames(q):
                    can_send(bus, arb, payload)

        try:
            switch_to_can_mode(bus, stream, adapter, stop, record)
            while not stop.is_set():
                tick = time.monotonic()
                profile, snapshot, prediction, enabled = stream.read(adapter)
                status = None if snapshot is None else snapshot["status_raw_hex"]
                state = b"" if status is None else bytes.fromhex(status)
                can_move_j = state[0:3:2] == b"\x01\x01"
                hardware_reason = blocked(profile, snapshot)
                policy_reason = "六轴状态与策略观测还未对齐" if prediction is None else None
                reason = hardware_reason or (None if pending and returning_home else policy_reason)
                last_snapshot = snapshot if can_move_j and hardware_reason is None else None
                if can_move_j:
                    mode = "CAN / MOVE J"
                elif state[:1] == b"\x00":
                    mode = "待机"
                else:
                    mode = f"模式 {status}" if status else "模式待确认"
                address = f"0x{PROFILES[profile][0]:03X}" if profile else None
                report = f"{mode}（{address}）" if address else mode
                report += f" | {reason or '可输入目标'}"
                if report != last_report:
                    print(f"\n{report}", flush=True)
                    record("state", profile=profile, status=report, motors_enabled=enabled)
                    last_report = report
                new_target = False
                while True:
                    try:
                        command = commands.get_nowait()
                    except Empty:
                        break
                    if command in ("stop", "quit", "exit"):
                        if armed and last_snapshot is not None:
                            send_hold(last_snapshot)
                        pending = armed = False
                        phase = "idle"
                        record(command)
                        if command != "stop":
                            stop.set()
                            break
                        print("已停止当前目标。", flush=True)
                        continue
                    if command == "status":
                        angles = None if snapshot is None else np.rad2deg(snapshot["q_hw_rad"]).round(3).tolist()
                        print(f"{report} | 六轴角度 ° {angles} | 六轴使能 {enabled}", flush=True)
                        continue
                    if command == "can-mode":
                        if pending:
                            print("请先停止当前目标，再切换 CAN 模式。", flush=True)
                        else:
                            switch_to_can_mode(bus, stream, adapter, stop, record)
                        break
                    home_requested = command in ("h", "home")
                    if home_requested:
                        target_cm = HOME_TARGET_CM
                    else:
                        try:
                            parts = command.strip("()[]（）").replace(",", " ").replace("，", " ").split()
                            target_cm = np.array([float(piece) for piece in parts])
                        except ValueError:
                            target_cm = np.empty(0)
                    if target_cm.shape != (3,) or not np.isfinite(target_cm).all():
                        print("请输入三个坐标（cm），或输入 h / home / status / can-mode / stop / quit。", flush=True)
                        continue
                    target = target_cm / 100.0
                    target_reason = hardware_reason or (None if home_requested else policy_reason)
                    if target_reason is not None or enabled is None:
                        print(f"这个目标未执行。{target_reason or '等驱动器状态'}", flush=True)
                        record("blocked_target", target_m=target.tolist(), reason=target_reason or "missing_motor_status")
                        continue

                    adapter.target = target
                    adapter.env.target_position = target
                    hold_ticks = 0
                    pending = True
                    new_target = True
                    returning_home = home_requested
                    deadline = tick + args.timeout
                    phase = "enable"
                    ready_at = tick + 2.0
                    for axis, motor_on in enumerate(enabled, start=1):
                        if not motor_on:
                            can_send(bus, 0x471, bytes((axis, 2, 0, 0, 0, 0, 0, 0)))
                    if returning_home:
                        record("home_target", target_m=target.tolist(), target_joint_deg=(HOME_JOINTS_MDEG / 1000).tolist())
                        print(f"返回起始姿态，末端约 {target_cm.tolist()} cm。", flush=True)
                    else:
                        record("target", target_m=target.tolist())
                        print(f"目标 {target_cm.tolist()} cm", flush=True)

                reason = hardware_reason or (None if returning_home else policy_reason)
                if pending and (stop.is_set() or tick >= deadline or reason is not None or enabled is None):
                    if armed and last_snapshot is not None:
                        send_hold(last_snapshot)
                    why = reason or ("退出" if stop.is_set() else "反馈中断" if enabled is None else "到点超时")
                    print(f"停止当前目标。{why}", flush=True)
                    record("motion_stopped", reason=why)
                    pending = armed = False

                if pending and not new_target:
                    if phase == "enable" and all(enabled):
                        can_send(bus, 0x151, bytes((1, 1, args.speed, 0, 0, 0, 0, 0)))
                        phase = "mode"
                        ready_at = tick + 2.0
                    if phase == "mode" and can_move_j:
                        phase = "move"
                    if phase in ("enable", "mode") and tick >= ready_at:
                        pending = False
                        print(f"控制器未确认 {phase}，本次目标已结束。", flush=True)
                        record("mode_timeout", phase=phase)
                    if phase == "move" and pending:
                        if not (can_move_j and all(enabled)):
                            print("CAN / MOVE J 或驱动器使能状态已变化，已停止当前目标。", flush=True)
                            record("motion_state_changed", can_move_j=can_move_j, motors_enabled=enabled)
                            pending = armed = False
                            continue
                        measured_mdeg = np.rint(1000 * np.rad2deg(snapshot["q_hw_rad"])).astype(int)
                        if returning_home:
                            joint_delta = HOME_JOINTS_MDEG - measured_mdeg
                            max_joint_error_deg = float(np.max(np.abs(joint_delta)) / 1000)
                            at_target = max_joint_error_deg <= 0.5
                            max_step_mdeg = args.step_deg * 1000
                            q = measured_mdeg + np.rint(np.clip(joint_delta, -max_step_mdeg, max_step_mdeg)).astype(int)
                        else:
                            error_m = float(np.linalg.norm(prediction["goal_relative_m"]))
                            at_target = error_m < 0.01
                            q = measured_mdeg if at_target else prediction["preview_sdk_target_mdeg"]
                        q = np.clip(q, SUPPORTED_LIMITS_MDEG[:, 0], SUPPORTED_LIMITS_MDEG[:, 1])
                        for arb, payload in motor_frames(q):
                            can_send(bus, arb, payload)
                        armed = True
                        hold_ticks = hold_ticks + 1 if at_target else 0
                        if returning_home:
                            record("home_step", max_joint_error_deg=max_joint_error_deg,
                                   q_hw_deg=(measured_mdeg / 1000).tolist(), command_mdeg=q.tolist())
                        else:
                            record("step", error_m=error_m, q_hw_deg=prediction["q_hw_deg"],
                                   reach_xyz_m=prediction["reach_model_xyz_m"], command_mdeg=q.tolist())
                        if hold_ticks >= 10:
                            if returning_home:
                                print(f"已回到起始姿态，最大关节误差 {max_joint_error_deg:.2f}°。", flush=True)
                                record("home_reached", max_joint_error_deg=max_joint_error_deg)
                            else:
                                print(f"到位，末端误差 {error_m * 100:.2f} cm。", flush=True)
                                record("reached", error_m=error_m)
                            pending = armed = False
                stop.wait(max(0.0, cadence_s - (time.monotonic() - tick)))
        finally:
            if armed and last_snapshot is not None:
                send_hold(last_snapshot)
            record("closed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="can0")
    parser.add_argument("--global-camera", default=DEFAULT_GLOBAL_SOURCE)
    parser.add_argument("--wrist-camera", default=DEFAULT_WRIST_SOURCE)
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--speed", type=int, default=15, help="SDK MOVE J 速度百分比")
    parser.add_argument("--step-deg", type=float, default=1.0, help="每 40 ms 的最大指令角增量")
    parser.add_argument("--timeout", type=float, default=35.0)
    args = parser.parse_args()
    if not 1 <= args.speed <= 100 or not np.isfinite([args.step_deg, args.timeout]).all() or min(args.step_deg, args.timeout) <= 0:
        parser.error("速度须为 1–100，角度增量与超时须为有限正数")

    torch.set_num_threads(1)
    adapter = Shadow(args.weights, np.zeros(3), args.step_deg,
                     j2_j3_limits_rad=np.deg2rad(SUPPORTED_LIMITS_MDEG[1:3] / 1000))
    cameras = None
    stop = threading.Event()
    camera_request = threading.Event()
    if not args.no_cameras:
        camera_request.set()
    commands = Queue()
    stream = FeedbackStream(args.interface, stop)
    logfile = ROOT / "runs" / (datetime.now().strftime("control_%Y%m%d_%H%M%S_%f") + ".jsonl")
    logfile.parent.mkdir(parents=True, exist_ok=True)

    def control():
        try:
            move_loop(args, stream, adapter, commands, stop, logfile)
        except OSError as exc:
            print(f"CAN 控制退出。{exc}", flush=True)
        finally:
            stop.set()

    receiver = threading.Thread(target=stream.receive, name="piper-can-receive")
    worker = threading.Thread(target=control, name="piper-control")
    print("输入 x y z（cm）到点，h / home 返回起始姿态，status 查看状态，can-mode 切换 CAN 模式，"
          "stop 停止，views 打开相机，quit 退出。", flush=True)
    print(f"日志 {logfile}", flush=True)
    receiver.start()
    worker.start()
    console = threading.Thread(target=read_input, args=(commands, stop, camera_request), name="piper-terminal")
    console.start()
    camera_state = (False, False)
    try:
        while not stop.is_set():
            if stream.failure:
                print(f"CAN 接收中断。{stream.failure}", flush=True)
                break
            try:
                if camera_request.is_set():
                    camera_request.clear()
                    if cameras is None:
                        cameras = CameraViews(args.global_camera, args.wrist_camera)
                        camera_state = (False, False)
                if cameras is not None and not cameras.show():
                    cameras = None
                    print("相机已关闭，可输入 views 重开。", flush=True)
                if cameras is not None and (current := cameras.ready()) != camera_state:
                    print(f"相机 | 全局 {'出图' if current[0] else '等帧'} | 腕部 {'出图' if current[1] else '等帧'}", flush=True)
                    camera_state = current
            except RuntimeError as exc:
                if cameras is not None:
                    cameras.close()
                    cameras = None
                print(f"{exc}。可输入 views 重试。", flush=True)
            if cameras is None:
                stop.wait(0.1)
            else:
                stop.wait(0.025)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        worker.join()
        receiver.join()
        console.join()
        if cameras is not None:
            cameras.close()
        adapter.env.close()


if __name__ == "__main__":
    main()


# 本文件主要代码由 AI 助手完成。
