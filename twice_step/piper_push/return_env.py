"""SAC 推块—卸力—回位任务；仅任务条件切换，所有动作仍由 Actor 输出。"""

import mujoco
import numpy as np
from gymnasium import spaces

from env import PiperPushEnv  # PiperPushEnv(**env_config) -> env
from scene import BLOCK_SIZE_M, GOAL_HALF_SIZE_M, TABLETOP_Z_M


DEFAULT_RETURN_CONFIG = {
    "home_tolerance_deg": 2.0,
    "home_velocity_limit": 0.10,
    "home_hold_steps": 25,
    "release_clearance_m": 0.01,
    "return_start_probability": 0.25,
    "return_start_joint_noise_deg": 20.0,
    "max_steps": 600,
    "k_home": 0.5,
    "k_release": 0.2,
    "k_return_speed": 0.01,
    "k_extra_table_force": 0.05,
    "k_extra_down_force": 0.10,
    "cycle_bonus": 100.0,
}


class PiperPushReturnEnv(PiperPushEnv):
    def __init__(self, return_config=None, continuous=False, **env_config):
        super().__init__(**env_config)
        supplied = return_config or {}
        unknown = set(supplied) - set(DEFAULT_RETURN_CONFIG)
        if unknown:
            raise ValueError(f"未知回位任务参数：{sorted(unknown)}")
        self.return_config = {**DEFAULT_RETURN_CONFIG, **supplied}
        c = self.return_config
        if (not all(np.isfinite(value) and value >= 0 for value in c.values())
                or c["home_tolerance_deg"] <= 0 or c["home_velocity_limit"] <= 0
                or not isinstance(c["home_hold_steps"], int) or c["home_hold_steps"] < 1
                or not isinstance(c["max_steps"], int) or c["max_steps"] < 1
                or c["return_start_probability"] > 1):
            raise ValueError("回位参数须为非负有限数，容差/速度须为正，计数须为正整数，课程概率须在[0,1]")
        self.continuous = continuous
        self.home_qpos = self.initial_qpos[:6].copy()
        self.max_steps = c["max_steps"]
        self.home_hold_steps = c["home_hold_steps"]
        self.phase = 0  # 0：推块；1：撤离、回位及待命。
        self.home_steps = 0
        self.completed_cycles = 0
        self.push_achieved = False
        self.return_start = False
        self._cycle_credited = False
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(52,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.phase = 0
        self.home_steps = 0
        self.completed_cycles = 0
        self.push_achieved = False
        self.return_start = False
        self._cycle_credited = False
        _, info = super().reset(seed=seed, options=options)
        # 正式评估默认始终完整推块起点；训练课程需要显式请求 return。
        start_phase = (options or {}).get("start_phase", "push")
        if start_phase not in ("push", "return"):
            raise ValueError("start_phase 须为 push 或 return")
        if start_phase == "return":
            noise = np.deg2rad(self.return_config["return_start_joint_noise_deg"])
            lower = np.maximum(self.home_qpos - noise, self.model.jnt_range[:6, 0])
            upper = np.minimum(self.home_qpos + noise, self.model.jnt_range[:6, 1])
            adr = self._block_qpos_adr
            self.data.qpos[adr:adr + 3] = self.goal_position
            for _ in range(64):
                self.data.qpos[:6] = self.np_random.uniform(lower, upper)
                self.data.ctrl[:6] = self.data.qpos[:6]
                mujoco.mj_forward(self.model, self.data)
                overlap = any(
                    contact.dist < -0.0005 and (
                        self.model.geom_bodyid[contact.geom1] in self._robot_body_ids
                        or self.model.geom_bodyid[contact.geom2] in self._robot_body_ids
                    ) for contact in self.data.contact
                )
                if not overlap:
                    break
            else:
                raise RuntimeError("回位课程64次初态采样均穿入，请缩小课程关节扰动")
            self.phase = 1
            self.push_achieved = True
            self.return_start = True
            self.block_side = "return"
            info.update(block_side="return", initial_block_position=self.goal_position.tolist(),
                        initial_joint_qpos=self.data.qpos[:6].tolist())
        info.update(phase=self.phase, return_start=self.return_start,
                    home_qpos_rad=self.home_qpos.tolist())
        return self._get_obs(), info

    def _get_obs(self):
        original = super()._get_obs()
        extra = np.concatenate((
            (self.home_qpos - self.data.qpos[:6]) / np.pi,
            np.eye(2)[self.phase],
            [min(self.success_steps / self.success_hold_steps, 1.0),
             min(self.home_steps / self.home_hold_steps, 1.0)],
        ))
        return np.concatenate((original, extra)).astype(np.float32)

    def step(self, action):
        _, _, _, _, info = super().step(action)
        c = self.return_config
        block = self.data.body("push_block").xpos
        rotation = self.data.body("push_block").xmat.reshape(3, 3)
        half_xy = np.abs(rotation[:2]) @ (BLOCK_SIZE_M / 2)
        inside = bool(np.all(np.abs(block[:2] - self.goal_position[:2]) + half_xy
                             <= GOAL_HALF_SIZE_M)
                      and abs(block[2] - self.goal_position[2]) < 0.005)
        push_success = self.success_steps >= self.success_hold_steps
        self.push_achieved |= push_success
        if self.phase == 1 and not inside:
            self.phase = 0
            self.home_steps = 0
            self._cycle_credited = False
        elif self.phase == 0 and push_success:
            self.phase = 1

        error = self.home_qpos - self.data.qpos[:6]
        home_error = float(np.max(np.abs(error)))
        gap = max(0.0, min(
            mujoco.mj_geomDistance(self.model, self.data, geom_id,
                                   self._block_geom_id, 1.0, None)
            for geom_id in self._finger_geom_ids
        ))
        home_ready = (
            self.phase == 1 and push_success
            and home_error < np.deg2rad(c["home_tolerance_deg"])
            and np.linalg.norm(self.data.qvel[:6]) < c["home_velocity_limit"]
            and info["table_force_peak_N"] <= self.table_force_free_N
            and info["block_down_force_peak_N"] <= self.block_down_force_free_N
            and gap >= c["release_clearance_m"]
        )
        self.home_steps = min(self.home_steps + 1, self.home_hold_steps) if home_ready else 0
        success = self.home_steps >= self.home_hold_steps
        cycle_completed = bool(success and not self._cycle_credited)
        if cycle_completed:
            self.completed_cycles += 1
            self._cycle_credited = True

        terms = dict(self.reward_terms)
        # 不再用反复的“压住停稳”奖励替代整套任务完成。
        terms["reward_success"] = 0.0
        if self.phase == 1:
            for key in ("reward_approach", "reward_direction", "reward_height", "reward_progress"):
                terms[key] = 0.0
        returning = float(self.phase == 1)
        terms.update(
            # 非正成本随回位、撤离趋近零，避免靠正存活奖励故意拖延终局。
            reward_home=float(returning * c["k_home"] * (np.exp(-2 * np.sqrt(np.mean(error ** 2))) - 1)),
            reward_release=float(returning * c["k_release"] * (np.tanh(50 * gap) - 1)),
            reward_return_speed=float(-returning * c["k_return_speed"] * np.mean(self.data.qvel[:6] ** 2)),
            reward_extra_table_force=float(-c["k_extra_table_force"]
                                          * max(info["mean_table_force_N"] - self.table_force_free_N, 0)),
            reward_extra_down_force=float(-c["k_extra_down_force"]
                                         * max(info["mean_block_down_force_N"] - self.block_down_force_free_N, 0)),
            reward_cycle=float(c["cycle_bonus"] * cycle_completed),
        )
        self.reward_terms = terms
        fallen = bool(block[2] < TABLETOP_Z_M - 0.05)
        terminated = fallen or (cycle_completed and not self.continuous)
        truncated = bool(self.steps >= self.max_steps and not self.continuous)
        info.update(terms)
        info.update(
            is_success=bool(success), push_success=bool(push_success),
            push_achieved=bool(self.push_achieved), home_error_rad=home_error,
            home_steps=self.home_steps, phase=self.phase,
            cycle_completed=cycle_completed, completed_cycles=self.completed_cycles,
            gap_m=float(gap), return_start=self.return_start,
        )
        return self._get_obs(), float(sum(terms.values())), bool(terminated), truncated, info


# 本文件主要代码由 AI 助手完成。
