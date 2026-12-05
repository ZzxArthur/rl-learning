"""MuJoCo Warp 批量 Push：物理、随机重置、42 维观测和奖励均在 CUDA 上计算。"""
import numpy as np
import torch
import mujoco_warp as mjw
import warp as wp

from env import PiperPushEnv
from scene import build_scene, BLOCK_SIZE_M, GOAL_HALF_SIZE_M, TABLETOP_Z_M


@wp.kernel
def _sum_contacts(nacon: wp.array[int], geom: wp.array[wp.vec2i],
                  world: wp.array[int], forces: wp.array[wp.spatial_vector],
                  flags: wp.array[int], loads: wp.array2d[float]):
    i = wp.tid()
    if i < nacon[0]:
        g = geom[i]
        if g[0] >= 0 and g[1] >= 0:
            a, b = flags[g[0]], flags[g[1]]
            f = wp.spatial_top(forces[i])
            w = world[i]
            if (a == 1 and b == 4) or (a == 4 and b == 1):
                wp.atomic_add(loads, w, 0, wp.length(f))
                sign = float(1.0)
                if a == 4:
                    sign = -1.0
                wp.atomic_add(loads, w, 2, wp.max(0.0, -sign * f[2]))
            elif (a == 1 and b == 2) or (a == 2 and b == 1):
                wp.atomic_add(loads, w, 1, wp.length(f))


@wp.kernel
def _accumulate_loads(loads: wp.array2d[float], stats: wp.array2d[float],
                      fmax: float, table_free: float, table_scale: float,
                      down_free: float, down_scale: float):
    w = wp.tid()
    push, table, down = loads[w, 0], loads[w, 1], loads[w, 2]
    stats[w, 0] = wp.max(stats[w, 0], push)
    stats[w, 1] += wp.max(0.0, push - fmax)
    stats[w, 2] = wp.max(stats[w, 2], table)
    stats[w, 3] = wp.max(stats[w, 3], down)
    stats[w, 4] += table
    stats[w, 5] += down
    stats[w, 6] += wp.clamp((table - table_free) / table_scale, 0.0, 1.0)
    stats[w, 7] += wp.clamp((down - down_free) / down_scale, 0.0, 1.0)


@wp.kernel
def _find_overlap(nacon: wp.array[int], geom: wp.array[wp.vec2i],
                  world: wp.array[int], distance: wp.array[float],
                  flags: wp.array[int], invalid: wp.array[int]):
    i = wp.tid()
    if i < nacon[0]:
        g = geom[i]
        if g[0] >= 0 and g[1] >= 0:
            if distance[i] < -0.0005 and (flags[g[0]] == 1 or flags[g[1]] == 1):
                wp.atomic_max(invalid, world[i], 1)


class PiperPushGPU:
    def __init__(self, num_envs=64, device="cuda:0", seed=42,
                 env_config=None, reward_config=None):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        if self.num_envs < 1 or self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("需要正数个环境及可用 CUDA GPU")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        reference = PiperPushEnv(**(env_config or {}))
        reward_config = reward_config or {}
        unknown = set(reward_config) - set(reference.REWARD_CONFIG_KEYS)
        if unknown:
            raise ValueError(f"未知奖励配置 {unknown}")
        for key, value in reward_config.items():
            setattr(reference, key, value)
        for key in reference.REWARD_CONFIG_KEYS + reference.ENV_CONFIG_KEYS:
            setattr(self, key, getattr(reference, key))
        for key in ("frame_skip", "joint_step", "max_steps", "success_hold_steps",
                    "action_space", "observation_space"):
            setattr(self, key, getattr(reference, key))
        self.cpu_model, initial_data = build_scene(distance_sensors=True)
        self.initial_qpos = torch.tensor(initial_data.qpos.copy(), device=self.device, dtype=torch.float32)
        self.initial_ctrl = torch.tensor(initial_data.ctrl.copy(), device=self.device, dtype=torch.float32)
        self.goals = torch.tensor(reference.goal_position, device=self.device, dtype=torch.float32).expand(self.num_envs, -1)
        self.block_id = self.cpu_model.body("push_block").id
        self.push_site_id = self.cpu_model.site("push_point").id
        self.block_qpos_adr = int(self.cpu_model.jnt_qposadr[self.cpu_model.joint("push_block_free").id])
        self.limits = torch.tensor(self.cpu_model.jnt_range[:6].copy(), device=self.device, dtype=torch.float32)
        self.half_size = torch.tensor(BLOCK_SIZE_M / 2, device=self.device, dtype=torch.float32)
        flags = np.zeros(self.cpu_model.ngeom, dtype=np.int32)
        robot_ids = [self.cpu_model.body(f"link{i}").id for i in range(1, 9)]
        desk_ids = [self.cpu_model.body(name).id for name in ("desk_1", "desk_2")]
        flags[np.isin(self.cpu_model.geom_bodyid, robot_ids)] = 1
        flags[np.isin(self.cpu_model.geom_bodyid, desk_ids)] = 2
        flags[self.cpu_model.geom_bodyid == self.block_id] = 4
        self.generator = torch.Generator(self.device).manual_seed(seed)
        self.steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.success_steps = torch.zeros_like(self.steps)
        self.block_side = torch.full_like(self.steps, -1)
        self._reset_mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self._invalid = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self._stats = torch.zeros((self.num_envs, 8), device=self.device)

        wp.init()
        self.warp_device = wp.device_from_torch(self.device)
        # CUDA graph 不在 legacy 默认流录制；录制完仍回到训练使用的 Torch 流。
        capture_stream = torch.cuda.Stream(device=self.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.device))
        self.stream = wp.stream_from_torch(capture_stream)
        with torch.cuda.stream(capture_stream), wp.ScopedDevice(self.warp_device), wp.ScopedStream(self.stream):
            self.model = mjw.put_model(self.cpu_model)
            self.data = mjw.make_data(self.cpu_model, nworld=self.num_envs, nconmax=128, njmax=512)
            self._flags = wp.array(flags, dtype=int, device=self.warp_device)
            self._contact_ids = wp.from_torch(torch.arange(self.data.naconmax, device=self.device, dtype=torch.int32))
            self._forces = wp.zeros(self.data.naconmax, dtype=wp.spatial_vector)
            self._loads = wp.zeros((self.num_envs, 3), dtype=float)
            self._stats_wp = wp.from_torch(self._stats)
            self._invalid_wp = wp.from_torch(self._invalid)
            self._reset_mask_wp = wp.from_torch(self._reset_mask)
            self.qpos = wp.to_torch(self.data.qpos)
            self.qvel = wp.to_torch(self.data.qvel)
            self.ctrl = wp.to_torch(self.data.ctrl)
            self.xpos = wp.to_torch(self.data.xpos)
            self.xmat = wp.to_torch(self.data.xmat)
            self.site_xpos = wp.to_torch(self.data.site_xpos)
            self.sensordata = wp.to_torch(self.data.sensordata)
            self.qfrc_actuator = wp.to_torch(self.data.qfrc_actuator)
            self.qpos[:] = self.initial_qpos
            self.ctrl[:] = self.initial_ctrl
            # 先编译再录制，20 个物理子步及载荷累计只需一次 CUDA graph launch。
            self._physics()
            mjw.reset_data(self.model, self.data, self._reset_mask_wp)
            self.qpos[:] = self.initial_qpos
            self.ctrl[:] = self.initial_ctrl
            mjw.forward(self.model, self.data)
            with wp.ScopedCapture() as capture:
                self._physics()
            self.physics_graph = capture.graph
            with wp.ScopedCapture() as capture:
                mjw.forward(self.model, self.data)
            self.forward_graph = capture.graph
            with wp.ScopedCapture() as capture:
                mjw.reset_data(self.model, self.data, self._reset_mask_wp)
            self.reset_graph = capture.graph
        torch.cuda.current_stream(self.device).wait_stream(capture_stream)
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))

    def _contact_loads(self):
        self._loads.zero_()
        mjw.contact_force(self.model, self.data, self._contact_ids, True, self._forces)
        wp.launch(_sum_contacts, self.data.naconmax, inputs=[
            self.data.nacon, self.data.contact.geom, self.data.contact.worldid,
            self._forces, self._flags, self._loads,
        ])

    def _physics(self):
        self._stats_wp.zero_()
        for _ in range(self.frame_skip):
            mjw.step(self.model, self.data)
            self._contact_loads()
            wp.launch(_accumulate_loads, self.num_envs, inputs=[
                self._loads, self._stats_wp, self.fmax, self.table_force_free_N,
                self.table_force_scale_N, self.block_down_force_free_N,
                self.block_down_force_scale_N,
            ])
        mjw.forward(self.model, self.data)

    def _get_obs(self):
        return torch.cat((self.qpos[:, :6], self.qvel[:, :6],
                          self.site_xpos[:, self.push_site_id], self.xpos[:, self.block_id],
                          self.goals, self.ctrl[:, :6], self.xmat[:, self.block_id].flatten(1),
                          self.qvel[:, 8:11], self.qvel[:, 11:14]), dim=1)

    def reset(self, seed=None):
        if seed is not None:
            self.generator.manual_seed(seed)
        return self.reset_done(torch.ones_like(self._reset_mask))

    def reset_done(self, done):
        if done.shape != (self.num_envs,) or done.dtype != torch.bool or done.device != self.device:
            raise ValueError("reset 掩码必须是 CUDA 上的 [num_envs] bool")
        if not done.any().item():
            return self._get_obs()
        with wp.ScopedDevice(self.warp_device), wp.ScopedStream(self.stream):
            self._reset_mask.copy_(done)
            wp.capture_launch(self.reset_graph)
            self.qpos[:] = torch.where(done[:, None], self.initial_qpos, self.qpos)
            self.ctrl[:] = torch.where(done[:, None], self.initial_ctrl, self.ctrl)
            self.steps.masked_fill_(done, 0)
            self.success_steps.masked_fill_(done, 0)
            pending = done.clone()
            noise = np.deg2rad(self.joint_noise_deg)
            low = torch.maximum(self.initial_qpos[:6] - noise, self.limits[:, 0])
            high = torch.minimum(self.initial_qpos[:6] + noise, self.limits[:, 1])
            directions = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], device=self.device)
            for _ in range(64):
                if self.randomize_reset:
                    side = torch.randint(4, (self.num_envs,), device=self.device, generator=self.generator)
                    u = directions[side]
                    tangent = torch.stack((-u[:, 1], u[:, 0]), dim=1)
                    draw = torch.rand((self.num_envs, 3), device=self.device, generator=self.generator)
                    radius = self.block_offset_min + draw[:, :1] * (self.block_offset_max - self.block_offset_min)
                    lateral = (2 * draw[:, 1:2] - 1) * self.block_lateral_jitter
                    xy = self.goals[:, :2] + radius * u + lateral * tangent
                    joints = low + torch.rand((self.num_envs, 6), device=self.device, generator=self.generator) * (high - low)
                    self.qpos[:, :6] = torch.where(pending[:, None], joints, self.qpos[:, :6])
                    self.ctrl[:, :6] = torch.where(pending[:, None], joints, self.ctrl[:, :6])
                    adr = self.block_qpos_adr
                    self.qpos[:, adr:adr + 2] = torch.where(pending[:, None], xy, self.qpos[:, adr:adr + 2])
                    self.block_side[:] = torch.where(pending, side, self.block_side)
                else:
                    self.block_side.masked_fill_(done, -1)
                wp.capture_launch(self.forward_graph)
                self._invalid.zero_()
                wp.launch(_find_overlap, self.data.naconmax, inputs=[
                    self.data.nacon, self.data.contact.geom, self.data.contact.worldid,
                    self.data.contact.dist, self._flags, self._invalid_wp,
                ])
                pending = done & self._invalid.bool()
                if not pending.any().item():
                    return self._get_obs()
                if not self.randomize_reset:
                    break
        raise RuntimeError("GPU 初态穿入检查失败：最多 64 次采样均穿入超过 0.5 mm")

    def step(self, actions):
        if actions.shape != (self.num_envs, 6) or actions.device != self.device:
            raise ValueError("actions 必须是 CUDA 上的 [num_envs, 6]")
        actions = actions.detach().float().clamp(-1, 1)
        previous_distance = torch.linalg.vector_norm(self.xpos[:, self.block_id, :2] - self.goals[:, :2], dim=1)
        self.ctrl[:, :6] = (self.ctrl[:, :6] + self.joint_step * actions).clamp(self.limits[:, 0], self.limits[:, 1])
        with wp.ScopedDevice(self.warp_device), wp.ScopedStream(self.stream):
            wp.capture_launch(self.physics_graph)
        self.steps += 1
        block, push = self.xpos[:, self.block_id], self.site_xpos[:, self.push_site_id]
        rotation = self.xmat[:, self.block_id]
        distance = torch.linalg.vector_norm(block[:, :2] - self.goals[:, :2], dim=1)
        half_xy = (rotation[:, :2].abs() @ self.half_size)
        inside = ((block[:, :2] - self.goals[:, :2]).abs() + half_xy <= GOAL_HALF_SIZE_M).all(1)
        inside &= (block[:, 2] - self.goals[:, 2]).abs() < .005
        is_success = (inside & (torch.linalg.vector_norm(self.qvel[:, 8:11], dim=1) < .01)
                      & (torch.linalg.vector_norm(self.qvel[:, 11:14], dim=1) < .1))
        self.success_steps[:] = torch.where(is_success, self.success_steps + 1, 0)
        terminated = (self.success_steps >= self.success_hold_steps) | (block[:, 2] < TABLETOP_Z_M - .05)
        truncated = self.steps >= self.max_steps
        zero = torch.zeros_like(distance)
        approach = -torch.linalg.vector_norm(block - push, dim=1)
        direction_reward, height, progress = zero, zero, zero
        if self.reward_mode == "directional":
            gap = self.sensordata[:, -2:].min(1).values.clamp_min(0)
            approach = torch.where(inside, zero, -self.k_approach * gap)
            height = torch.where(inside, zero, -self.k_height * (push[:, 2] - block[:, 2] - self.push_height_offset).abs())
            direction = (self.goals[:, :2] - block[:, :2]) / distance[:, None].clamp_min(1e-8)
            offset = push[:, :2] - block[:, :2]
            behind = (offset * -direction).sum(1)
            lateral = torch.linalg.vector_norm(offset + direction * behind[:, None], dim=1)
            direction_reward = torch.where(inside | (distance <= 1e-8), zero,
                -self.k_lateral * lateral - self.k_wrong_side * (-behind).clamp_min(0))
            progress = self.k_progress * (previous_distance - distance)
        stats = self._stats
        terms = {
            "reward_goal": -5 * distance, "reward_approach": approach,
            "reward_direction": direction_reward, "reward_height": height,
            "reward_progress": progress, "reward_action": -.01 * actions.square().mean(1),
            "reward_success": is_success.float(),
            "reward_flat": -self.kz * (block[:, 2] - self.goals[:, 2]).abs() - self.kt * (1 - rotation[:, 2, 2]),
            "reward_brake": -(1 - distance / .04).clamp(0, 1) * (
                self.kv * self.qvel[:, 8:11].square().sum(1) + self.kw * self.qvel[:, 11:14].square().sum(1)),
            "reward_force": -self.kf * stats[:, 1] / self.frame_skip,
            "reward_table_force": -self.k_table_force * stats[:, 6] / self.frame_skip,
            "reward_block_down_force": -self.k_block_down_force * stats[:, 7] / self.frame_skip,
        }
        reward = torch.stack(list(terms.values()), dim=1).sum(1)
        info = {
            "distance": distance, "is_success": self.success_steps >= self.success_hold_steps,
            "block_side": self.block_side.clone(),
            "push_force_peak_N": stats[:, 0], "mean_excess_force_N": stats[:, 1] / self.frame_skip,
            "table_force_peak_N": stats[:, 2], "block_down_force_peak_N": stats[:, 3],
            "mean_table_force_N": stats[:, 4] / self.frame_skip,
            "mean_block_down_force_N": stats[:, 5] / self.frame_skip,
            "joint_tracking_error_rad": (self.ctrl[:, :6] - self.qpos[:, :6]).abs().max(1).values,
            "actuator_torque_norm_Nm": torch.linalg.vector_norm(self.qfrc_actuator[:, :6], dim=1),
            "joint_speed_norm_rad_s": torch.linalg.vector_norm(self.qvel[:, :6], dim=1), **terms,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def check_overflow(self):
        flags = wp.to_torch(self.data.overflow)
        if flags.any().item():
            raise RuntimeError(f"MuJoCo Warp 物理诊断 flags={flags.cpu().tolist()}；"
                               "可能为接触/约束容量或求解迭代上限，此批不入池")

    def close(self):
        pass


# 本文件主要代码由 AI 助手完成。
