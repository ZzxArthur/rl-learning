"""GPU 推块—卸力—回位任务，所有运动均由同一个 SAC Actor 决定。"""

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp
from gymnasium import spaces

from gpu_env import PiperPushGPU, _find_overlap
from return_env import PiperPushReturnEnv  # PiperPushReturnEnv(return_config, **env_config) -> env
from scene import GOAL_HALF_SIZE_M, TABLETOP_Z_M


class PiperPushReturnGPU(PiperPushGPU):
    def __init__(self, num_envs=64, device="cuda:0", seed=42,
                 env_config=None, reward_config=None, return_config=None):
        super().__init__(num_envs=num_envs, device=device, seed=seed,
                         env_config=env_config, reward_config=reward_config)
        # 在入口复用 CPU 任务的配置验证，物理和 SAC 更新继续驻留 CUDA。
        reference = PiperPushReturnEnv(return_config=return_config, **(env_config or {}))
        self.return_config = reference.return_config.copy()
        self.max_steps = reference.max_steps
        reference.close()
        for key, value in self.return_config.items():
            setattr(self, key, value)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(52,), dtype=np.float32
        )
        self.home_qpos = self.initial_qpos[:6].clone()
        self.phase = torch.zeros_like(self.steps)
        self.home_steps = torch.zeros_like(self.steps)
        self.push_achieved = torch.zeros_like(self.steps, dtype=torch.bool)
        self.return_start = torch.zeros_like(self.push_achieved)
        self.credited = torch.zeros_like(self.push_achieved)
        self.completed_cycles = torch.zeros_like(self.steps)

    def _get_obs(self):
        return torch.cat((
            super()._get_obs(), (self.home_qpos - self.qpos[:, :6]) / np.pi,
            F.one_hot(self.phase, num_classes=2).float(),
            (self.success_steps.float() / self.success_hold_steps).clamp(0, 1)[:, None],
            (self.home_steps.float() / self.home_hold_steps).clamp(0, 1)[:, None],
        ), dim=1)

    def reset_done(self, done):
        if not done.any().item():
            return self._get_obs()
        self.phase.masked_fill_(done, 0)
        self.home_steps.masked_fill_(done, 0)
        self.push_achieved.masked_fill_(done, False)
        self.return_start.masked_fill_(done, False)
        self.credited.masked_fill_(done, False)
        self.completed_cycles.masked_fill_(done, 0)
        super().reset_done(done)
        # 一部分训练起点已有到位方块，专门练习卸力和回位；正式评估关闭该课程。
        chosen = done & (torch.rand(self.num_envs, device=self.device,
                                   generator=self.generator) < self.return_start_probability)
        self.return_start.copy_(chosen | self.return_start)
        if not chosen.any().item():
            return self._get_obs()
        noise = np.deg2rad(self.return_start_joint_noise_deg)
        low = torch.maximum(self.home_qpos - noise, self.limits[:, 0])
        high = torch.minimum(self.home_qpos + noise, self.limits[:, 1])
        pending = chosen.clone()
        with wp.ScopedDevice(self.warp_device), wp.ScopedStream(self.stream):
            for _ in range(64):
                joints = low + torch.rand((self.num_envs, 6), device=self.device,
                                          generator=self.generator) * (high - low)
                self.qpos[:, :6] = torch.where(pending[:, None], joints, self.qpos[:, :6])
                self.ctrl[:, :6] = torch.where(pending[:, None], joints, self.ctrl[:, :6])
                adr = self.block_qpos_adr
                self.qpos[:, adr:adr + 3] = torch.where(
                    pending[:, None], self.goals, self.qpos[:, adr:adr + 3]
                )
                wp.capture_launch(self.forward_graph)
                self._invalid.zero_()
                wp.launch(_find_overlap, self.data.naconmax, inputs=[
                    self.data.nacon, self.data.contact.geom, self.data.contact.worldid,
                    self.data.contact.dist, self._flags, self._invalid_wp,
                ])
                pending = chosen & self._invalid.bool()
                if not pending.any().item():
                    break
            else:
                raise RuntimeError("GPU 回位课程初态连续64次发生机器人穿入")
        self.phase.masked_fill_(chosen, 1)
        self.push_achieved.masked_fill_(chosen, True)
        self.block_side.masked_fill_(chosen, -1)
        return self._get_obs()

    def step(self, actions):
        _, _, _, _, info = super().step(actions)
        block = self.xpos[:, self.block_id]
        half_xy = self.xmat[:, self.block_id, :2].abs() @ self.half_size
        inside = ((block[:, :2] - self.goals[:, :2]).abs() + half_xy <= GOAL_HALF_SIZE_M).all(1)
        inside &= (block[:, 2] - self.goals[:, 2]).abs() < .005
        pushed = self.success_steps >= self.success_hold_steps
        self.push_achieved |= pushed
        interrupted = (self.phase == 1) & ~inside
        self.phase.masked_fill_(interrupted, 0)
        self.home_steps.masked_fill_(interrupted, 0)
        self.credited.masked_fill_(interrupted, False)
        self.phase.masked_fill_((self.phase == 0) & pushed, 1)
        returning = self.phase == 1
        home_delta = self.home_qpos - self.qpos[:, :6]
        home_error = home_delta.abs().max(1).values
        gap = self.sensordata[:, -2:].min(1).values.clamp_min(0)
        home_ready = (
            returning & pushed & (home_error < np.deg2rad(self.home_tolerance_deg))
            & (torch.linalg.vector_norm(self.qvel[:, :6], dim=1) < self.home_velocity_limit)
            & (info["table_force_peak_N"] <= self.table_force_free_N)
            & (info["block_down_force_peak_N"] <= self.block_down_force_free_N)
            & (gap >= self.release_clearance_m)
        )
        self.home_steps.copy_(torch.where(
            home_ready, (self.home_steps + 1).clamp_max(self.home_hold_steps), 0
        ))
        success = self.home_steps >= self.home_hold_steps
        cycle_completed = success & ~self.credited
        self.completed_cycles += cycle_completed.long()
        self.credited |= cycle_completed
        terms = {key: value for key, value in info.items() if key.startswith("reward_")}
        terms["reward_success"] = torch.zeros_like(info["distance"])
        for key in ("reward_approach", "reward_direction", "reward_height", "reward_progress"):
            terms[key] = torch.where(returning, 0.0, terms[key])
        terms.update({
            "reward_home": returning * self.k_home * (torch.exp(-2 * home_delta.square().mean(1).sqrt()) - 1),
            "reward_release": returning * self.k_release * (torch.tanh(50 * gap) - 1),
            "reward_return_speed": -returning.float() * self.k_return_speed * self.qvel[:, :6].square().mean(1),
            "reward_extra_table_force": -self.k_extra_table_force * (
                info["mean_table_force_N"] - self.table_force_free_N).clamp_min(0),
            "reward_extra_down_force": -self.k_extra_down_force * (
                info["mean_block_down_force_N"] - self.block_down_force_free_N).clamp_min(0),
            "reward_cycle": self.cycle_bonus * cycle_completed.float(),
        })
        reward = torch.stack(list(terms.values()), dim=1).sum(1)
        info.update(
            is_success=success, push_success=pushed, push_achieved=self.push_achieved.clone(),
            home_error_rad=home_error, home_steps=self.home_steps.clone(), phase=self.phase.clone(),
            cycle_completed=cycle_completed, completed_cycles=self.completed_cycles.clone(),
            gap_m=gap, return_start=self.return_start.clone(), **terms,
        )
        terminated = cycle_completed | (block[:, 2] < TABLETOP_Z_M - .05)
        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, info


# 本文件主要代码由 AI 助手完成。
