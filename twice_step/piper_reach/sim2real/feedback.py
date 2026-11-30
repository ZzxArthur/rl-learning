"""Passive CAN capture and coherent Piper feedback groups."""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import socket
import struct
import time

import numpy as np


@dataclass(frozen=True)
class Frame:
    ns: int
    arbitration_id: int
    payload: bytes

    def record(self):
        return [self.ns, self.arbitration_id, self.payload.hex()]


PROFILES = {
    "sdk_v2": (0x2A1, (0x2A2, 0x2A3, 0x2A4), (0x2A5, 0x2A6, 0x2A7)),
    "observed_3a": (0x3A0, (0x3A1, 0x3A2, 0x3A3), (0x3A4, 0x3A5, 0x3A6)),
}
DRIVER_IDS = tuple(range(0x251, 0x257))
DRIVER_STATUS_IDS = tuple(range(0x261, 0x267))
FRAME_HEADER = struct.Struct("=IB3x8s")
PAIR = struct.Struct(">ii")
MAX_FRAME_AGE_NS = 40_000_000
MAX_GROUP_SPAN_NS = 14_000_000


def live_frames(interface, seconds, stop=None):
    """Read classical SocketCAN frames using the kernel's receive timestamps."""
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        # Linux SO_TIMESTAMPNS supplies a realtime timespec with each queued frame.
        stamp_option = getattr(socket, "SO_TIMESTAMPNS", 35)
        time_fields = struct.Struct("@ll")
        bus.setsockopt(socket.SOL_SOCKET, stamp_option, 1)
        bus.bind((interface,))
        bus.settimeout(0.1)
        start = time.time_ns()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and (stop is None or not stop.is_set()):
            try:
                raw, control, _, _ = bus.recvmsg(FRAME_HEADER.size, socket.CMSG_SPACE(time_fields.size))
            except TimeoutError:
                continue
            if len(raw) != FRAME_HEADER.size:
                continue
            stamp_ns = time.time_ns()
            for level, kind, fields in control:
                if level == socket.SOL_SOCKET and kind == stamp_option:
                    sec, ns = time_fields.unpack_from(fields)
                    stamp_ns = sec * 1_000_000_000 + ns
            arb, size, payload = FRAME_HEADER.unpack(raw)
            yield Frame(max(0, stamp_ns - start), arb, payload[:size])


def replay_frames(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            ns, arb, data = json.loads(line)
            yield Frame(ns, arb, bytes.fromhex(data))


def network_counters(interface):
    stats = Path("/sys/class/net") / interface / "statistics"
    return {name: int((stats / name).read_text()) for name in ("rx_packets", "tx_packets", "rx_errors", "rx_dropped")}


class Feedback:
    def __init__(self):
        self.frames = {}
        ids = [item for status, pose, joints in PROFILES.values() for item in (status, *pose, *joints)]
        self.relevant_ids = set(ids + list(DRIVER_IDS) + list(DRIVER_STATUS_IDS))

    def add(self, frame):
        if frame.arbitration_id in self.relevant_ids and len(frame.payload) == 8:
            self.frames[frame.arbitration_id] = frame

    def _fresh(self, ids, now):
        frames = [self.frames.get(arb) for arb in ids]
        if any(item is None or not 0 <= now - item.ns <= MAX_FRAME_AGE_NS for item in frames):
            return None
        stamps = [item.ns for item in frames]
        if max(stamps) - min(stamps) > MAX_GROUP_SPAN_NS:
            return None
        return frames

    def snapshot(self, profile, now):
        status_id, pose_ids, joint_ids = PROFILES[profile]
        frames = self._fresh((*pose_ids, *joint_ids), now)
        if frames is None:
            return None
        pose = np.array([value for f in frames[:3] for value in PAIR.unpack(f.payload)])
        angles = np.array([value for f in frames[3:] for value in PAIR.unpack(f.payload)])
        if np.max(np.abs(angles)) > 360_000 or np.max(np.abs(pose[:3])) > 2_000_000 or np.max(np.abs(pose[3:])) > 360_000:
            return None
        status = self.frames.get(status_id)
        status_raw = None if status is None or now - status.ns > MAX_FRAME_AGE_NS else status.payload.hex()
        drivers = self._fresh(DRIVER_IDS, now)
        motor_speed = None if drivers is None else [struct.unpack_from(">h", f.payload)[0] * 0.001 for f in drivers]
        position_age = (now - min(f.ns for f in frames)) / 1e6
        return {
            "q_hw_rad": np.deg2rad(angles * 0.001),
            "flange_xyz_mm": pose[:3] * 0.001,
            "flange_rpy_deg": pose[3:] * 0.001,
            "joint_ns": max(f.ns for f in frames[3:]),
            "feedback_age_ms": position_age,
            "driver_speed_rad_s": motor_speed,
            "status_raw_hex": status_raw,
        }

    def motors_enabled(self, now):
        frames = [self.frames.get(arb) for arb in DRIVER_STATUS_IDS]
        if any(frame is None or not 0 <= now - frame.ns <= 100_000_000 for frame in frames):
            return None
        return [bool(frame.payload[5] & 0x40) for frame in frames]


# 本文件主要代码由 AI 助手完成。
