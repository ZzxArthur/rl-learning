"""Read-only Piper Reach inference on live or recorded CAN feedback."""

import argparse
from collections import Counter
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import torch
from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics

if __package__:
    from .feedback import Feedback, PROFILES, live_frames, network_counters, replay_frames
else:
    from feedback import Feedback, PROFILES, live_frames, network_counters, replay_frames

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from twice_step.piper_reach.ai.rl.her.policy import LearnedPolicy
from twice_step.piper_reach.ppo.env import PiperReachEnv


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT.parent / "ai/rl/her/actor.pt"


def rotation_from_rpy(degrees):
    roll, pitch, yaw = np.deg2rad(degrees)
    s1, s2, s3 = np.sin([roll, pitch, yaw])
    c1, c2, c3 = np.cos([roll, pitch, yaw])
    return np.array([[c3 * c2, c3 * s2 * s1 - s3 * c1, c3 * s2 * c1 + s3 * s1],
                     [s3 * c2, s3 * s2 * s1 + c3 * c1, s3 * s2 * c1 - c3 * s1],
                     [-s2, c2 * s1, c2 * c1]])


def check_fk(snapshot, official_fk):
    sdk = np.asarray(official_fk.CalFK(snapshot["q_hw_rad"].tolist())[-1])
    distance = np.linalg.norm(sdk[:3] - snapshot["flange_xyz_mm"])
    measured_rotation = rotation_from_rpy(snapshot["flange_rpy_deg"])
    sdk_rotation = rotation_from_rpy(sdk[3:])
    cosine = np.clip((np.trace(sdk_rotation.T @ measured_rotation) - 1) / 2, -1, 1)
    return float(distance), float(np.rad2deg(np.arccos(cosine)))


class Shadow:
    def __init__(self, weights, target, preview_deg, *, j2_j3_limits_rad=None):
        self.env = PiperReachEnv(fixed_start=True)
        self.target = target
        self.policy = LearnedPolicy(weights)
        self.env.reset(seed=44)
        self.env.target_position = target
        self.home = self.env.model.key("home").qpos[:6].copy()
        self.limits = self.env.model.actuator_ctrlrange[:6].copy()
        self.j2_j3_limits_rad = j2_j3_limits_rad
        self.preview_rad = np.deg2rad(preview_deg)
        self.sdk_fk = {offset: C_PiperForwardKinematics(offset) for offset in (0, 1)}
        self.profile = None
        self.offset = None
        self.previous = None
        self.skipped = Counter()
        self.policy.action(self.env)

    def _identify(self, feedback, now, requested_profile):
        profiles = PROFILES if requested_profile == "auto" else (requested_profile,)
        candidates = []
        for profile in profiles:
            snapshot = feedback.snapshot(profile, now)
            if snapshot is None:
                continue
            for offset, fk in self.sdk_fk.items():
                mm, deg = check_fk(snapshot, fk)
                if mm < 4.0 and deg < 2.0:
                    candidates.append((mm, profile, offset, snapshot))
        candidates.sort(key=lambda item: item[0])
        if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 1.0):
            return None
        _, self.profile, self.offset, snapshot = candidates[0]
        return snapshot

    def sample(self, feedback, now, requested_profile):
        if self.profile is None:
            snapshot = self._identify(feedback, now, requested_profile)
        else:
            snapshot = feedback.snapshot(self.profile, now)
        if snapshot is None:
            self.skipped["missing_or_unverified_feedback"] += 1
            self.previous = None
            return None

        sdk_error_mm, sdk_orientation_error_deg = check_fk(snapshot, self.sdk_fk[self.offset])
        if sdk_error_mm >= 4.0 or sdk_orientation_error_deg >= 2.0:
            self.skipped["joint_flange_disagreement"] += 1
            self.previous = None
            return None

        angles = snapshot["q_hw_rad"]
        stamp = snapshot["joint_ns"]
        previous = self.previous
        self.previous = (stamp, angles)
        if previous is None or not 20_000_000 <= stamp - previous[0] <= 85_000_000:
            self.skipped["waiting_for_velocity_history"] += 1
            return None
        velocity = (angles - previous[1]) / ((stamp - previous[0]) * 1e-9)

        offset = np.deg2rad([0, 2 * self.offset, -2 * self.offset, 0, 0, 0])
        q = angles + offset
        limits = self.limits
        if self.j2_j3_limits_rad is not None:
            limits = self.limits.copy()
            limits[1:3] = self.j2_j3_limits_rad + offset[1:3, None]
        if np.any(q < limits[:, 0] - 1e-5) or np.any(q > limits[:, 1] + 1e-5):
            self.skipped["state_outside_training_joint_limits"] += 1
            return None
        env = self.env
        env.data.qpos[:6] = q
        env.data.qvel[:6] = velocity
        mujoco.mj_forward(env.model, env.data)
        reach = env.data.site("reach_point").xpos.copy()
        reach_vel, _ = env._reach_velocity()
        flange_position = snapshot["flange_xyz_mm"] * 0.001
        firmware_rotation = rotation_from_rpy(snapshot["flange_rpy_deg"])
        firmware_reach = flange_position + firmware_rotation @ env.model.site_pos[env.reach_site_id]

        action = self.policy.action(env).astype(np.float64)
        if not np.isfinite(action).all():
            self.skipped["nonfinite_action"] += 1
            return None
        clipped = np.clip(q + self.policy.joint_step * action, limits[:, 0], limits[:, 1])
        preview = angles + np.clip(clipped - q, -self.preview_rad, self.preview_rad)
        home_delta = np.rad2deg(q - self.home)
        return {
            "t_s": now / 1e9,
            "feedback_age_ms": snapshot["feedback_age_ms"],
            "q_hw_deg": np.rad2deg(angles).tolist(),
            "q_sim_rad": q.tolist(),
            "dq_rad_s": velocity.tolist(),
            "driver_speed_rad_s": snapshot["driver_speed_rad_s"],
            "status_raw_hex": snapshot["status_raw_hex"],
            "flange_feedback_xyz_m": flange_position.tolist(),
            "flange_feedback_rpy_deg": snapshot["flange_rpy_deg"].tolist(),
            "sdk_fk_vs_flange_mm": sdk_error_mm,
            "sdk_fk_vs_flange_deg": sdk_orientation_error_deg,
            "reach_model_xyz_m": reach.tolist(),
            "reach_model_velocity_m_s": reach_vel.tolist(),
            "reach_from_feedback_flange_xyz_m": firmware_reach.tolist(),
            "reach_model_vs_feedback_mm": float(1000 * np.linalg.norm(firmware_reach - reach)),
            "goal_relative_m": (self.target - reach).tolist(),
            "sim_home_error_deg": home_delta.tolist(),
            "action": action.tolist(),
            "nominal_sdk_target_deg": np.rad2deg(clipped - offset).tolist(),
            "preview_sdk_target_mdeg": np.rint(np.rad2deg(preview) * 1000).astype(int).tolist(),
        }


def run(args, output):
    torch.set_num_threads(1)
    controller = Shadow(args.weights, np.array(args.target), args.preview_step_deg)
    feedback = Feedback()
    frames = Counter()
    samples = []
    dt_ns = round(1e9 * controller.env.sim_timestep * controller.env.frame_skip)
    next_sample = 0
    if args.replay is None:
        source = live_frames(args.interface, args.seconds)
        counters_before = network_counters(args.interface)
        raw = gzip.open(output / "can_frames.jsonl.gz", "xt")
    else:
        source = replay_frames(args.replay)
        counters_before = None
        raw = None
    try:
        with (output / "predictions.jsonl").open("x") as predictions:
            for frame in source:
                frames[f"0x{frame.arbitration_id:03X}"] += 1
                if raw is not None:
                    raw.write(json.dumps(frame.record(), separators=(",", ":")) + "\n")
                feedback.add(frame)
                if frame.ns < next_sample:
                    continue
                next_sample = (frame.ns // dt_ns + 1) * dt_ns
                result = controller.sample(feedback, frame.ns, args.profile)
                if result is not None:
                    samples.append(result)
                    predictions.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    finally:
        source.close()
        if raw is not None:
            raw.close()
        controller.env.close()
    counters_after = network_counters(args.interface) if counters_before is not None else None
    offsets = None if controller.offset is None else [0, 2 * controller.offset, -2 * controller.offset, 0, 0, 0]
    summary = {
        "mode": "live_read_only" if args.replay is None else "offline_replay",
        "interface": args.interface if args.replay is None else None,
        "replay_input": str(args.replay) if args.replay is not None else None,
        "weights_path": str(args.weights),
        "weights_sha256": sha256(args.weights.read_bytes()).hexdigest(),
        "target_base_xyz_m": args.target,
        "profile": controller.profile,
        "sdk_dh_offset": controller.offset,
        "hw_to_nominal_sim_offset_deg": offsets,
        "received_frames": sum(frames.values()),
        "frame_id_counts": dict(sorted(frames.items())),
        "interface_counter_delta": (None if counters_before is None else
                                    {key: counters_after[key] - counters_before[key] for key in counters_before}),
        "actor_samples": len(samples),
        "skipped": dict(controller.skipped),
        "control_period_s": dt_ns * 1e-9,
        "training_joint_step_rad": controller.policy.joint_step,
        "preview_step_cap_deg": args.preview_step_deg,
        "sim_home_deg": np.rad2deg(controller.home).tolist(),
        "nominal_hw_home_deg": None if offsets is None else (np.rad2deg(controller.home) - offsets).tolist(),
    }
    if samples:
        summary.update({
            "samples_per_second": ((len(samples) - 1) / (samples[-1]["t_s"] - samples[0]["t_s"])
                                   if len(samples) > 1 else None),
            "worst_feedback_age_ms": max(row["feedback_age_ms"] for row in samples),
            "worst_sdk_fk_vs_flange_mm": max(row["sdk_fk_vs_flange_mm"] for row in samples),
            "worst_sdk_fk_vs_flange_deg": max(row["sdk_fk_vs_flange_deg"] for row in samples),
            "worst_reach_model_vs_feedback_mm": max(row["reach_model_vs_feedback_mm"] for row in samples),
            "last_sample": samples[-1],
        })
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{output} | CAN {summary['received_frames']} 帧 | {summary['profile']} | Actor {len(samples)} 次")
    return 0 if samples else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="can0")
    parser.add_argument("--target", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--profile", choices=("auto", *PROFILES), default="auto")
    parser.add_argument("--preview-step-deg", type=float, default=0.5)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay", type=Path, help="复跑已保存的 can_frames.jsonl.gz")
    args = parser.parse_args()
    if not np.isfinite([*args.target, args.seconds, args.preview_step_deg]).all():
        parser.error("坐标、采样时长和预览步幅须为有限数值")
    if args.seconds <= 0 or args.preview_step_deg <= 0:
        parser.error("采样时长和预览步幅须大于 0")
    output = args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    return run(args, output)


if __name__ == "__main__":
    raise SystemExit(main())


# 本文件主要代码由 AI 助手完成。
