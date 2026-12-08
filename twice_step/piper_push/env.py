import numpy as np
import gymnasium as gym
import mujoco
from gymnasium import spaces
from scene import build_scene, GOAL_POSITION_M  # build_scene() -> model, data
from scene import BLOCK_SIZE_M, GOAL_HALF_SIZE_M, TABLETOP_Z_M


class PiperPushEnv(gym.Env):
    ENV_CONFIG_KEYS = (
        "randomize_reset", "block_offset_min", "block_offset_max",
        "block_lateral_jitter", "joint_noise_deg",
    )
    REWARD_CONFIG_KEYS = (
        "reward_mode", "k_approach", "k_lateral", "k_wrong_side", "k_height",
        "k_progress", "push_height_offset", "kz", "kt", "kv", "kw", "fmax", "kf",
        "table_force_free_N", "table_force_scale_N", "k_table_force",
        "block_down_force_free_N", "block_down_force_scale_N", "k_block_down_force",
    )

    def __init__(self, reward_mode="directional", randomize_reset=False,
                 block_offset_min=0.07, block_offset_max=0.09,
                 block_lateral_jitter=0.01, joint_noise_deg=5.0):
        if not (0 < block_offset_min <= block_offset_max
                and 0 <= block_lateral_jitter and 0 <= joint_noise_deg):
            raise ValueError("随机初态要求 0 < min <= max，且切向扰动和关节扰动非负")
        self.randomize_reset = randomize_reset
        self.block_offset_min = block_offset_min
        self.block_offset_max = block_offset_max
        self.block_lateral_jitter = block_lateral_jitter
        self.joint_noise_deg = joint_noise_deg
        self.model, self.data = build_scene()
        self.initial_qpos = self.data.qpos.copy()
        self.initial_ctrl = self.data.ctrl.copy()
        self.goal_position = GOAL_POSITION_M.copy()
        self._block_body_id = self.model.body("push_block").id
        self._robot_body_ids = {
            self.model.body(f"link{i}").id for i in range(1, 9)
        }
        self._contact_wrench = np.zeros(6)
        self._finger_geom_ids = [
            self.model.geom(f"link{i}_contact_mesh").id for i in (7, 8)
        ]
        self._block_geom_id = self.model.geom("push_block_collision").id
        self._block_qpos_adr = self.model.jnt_qposadr[self.model.joint("push_block_free").id]
        desk_body_ids = {self.model.body(name).id for name in ("desk_1", "desk_2")}
        self._table_geom_ids = {
            geom_id for geom_id in range(self.model.ngeom)
            if self.model.geom_bodyid[geom_id] in desk_body_ids
        }

        if reward_mode not in ("original", "directional"):
            raise ValueError("reward_mode 必须为 original 或 directional")
        self.reward_mode = reward_mode
        self.k_approach = 2.0
        self.k_lateral = 2.0
        self.k_wrong_side = 3.0
        self.k_height = 2.0
        self.k_progress = 20.0
        # 当前夹爪直立推块时，TCP 比方块中心高约 13 mm，手指才能贴近桌面。
        self.push_height_offset = 0.013
        self.reward_terms = {}
        self.record_contact_forces = False
        self.contact_force_trace = []

        self.kz = 0
        self.kt = 0
        self.kv = 0
        self.kw = 0
        self.fmax = 1  # 接触载荷的奖励阈值，单位 N。
        self.kf = 0
        # 新力项默认关闭，历史权重按原来的奖励评估；新训练显式开启。
        self.table_force_free_N = 1.0
        self.table_force_scale_N = 20.0
        self.k_table_force = 0.0
        self.block_down_force_free_N = 0.5
        self.block_down_force_scale_N = 5.0
        self.k_block_down_force = 0.0
        self.frame_skip = 20
        self.joint_step = 0.02
        self.max_steps = 300
        self.steps = 0
        self.success_steps = 0
        self.success_hold_steps = 10
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(42,), dtype=np.float32)
        pass

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # 重置 MuJoCo 运行状态。
        mujoco.mj_resetData(self.model, self.data)
        # 填回你保存的起始姿态和控制目标。
        self.data.qpos[:] = self.initial_qpos
        self.data.ctrl[:] = self.initial_ctrl
        self.steps = 0
        self.success_steps = 0
        self.reward_terms = {}
        self.contact_force_trace = []
        block_side = "fixed"
        if self.randomize_reset:
            side_names = ("right", "left", "up", "down")
            directions = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
            requested_side = (options or {}).get("block_side")
            if requested_side is not None and requested_side not in side_names:
                raise ValueError(f"block_side 必须为 {side_names} 之一")
            noise = np.deg2rad(self.joint_noise_deg)
            lower = np.maximum(self.initial_qpos[:6] - noise, self.model.jnt_range[:6, 0])
            upper = np.minimum(self.initial_qpos[:6] + noise, self.model.jnt_range[:6, 1])
            for _ in range(64):
                side_id = (side_names.index(requested_side) if requested_side is not None
                           else int(self.np_random.integers(4)))
                direction = directions[side_id]
                tangent = np.array([-direction[1], direction[0]])
                block_xy = (self.goal_position[:2]
                            + self.np_random.uniform(self.block_offset_min, self.block_offset_max) * direction
                            + self.np_random.uniform(-self.block_lateral_jitter, self.block_lateral_jitter) * tangent)
                joint_qpos = self.np_random.uniform(lower, upper)
                self.data.qpos[:6] = joint_qpos
                self.data.ctrl[:6] = joint_qpos
                self.data.qpos[self._block_qpos_adr:self._block_qpos_adr + 2] = block_xy
                mujoco.mj_forward(self.model, self.data)
                # 新采样初态不能从机器人与桌面/方块相互穿入的状态开始。
                overlap = any(
                    contact.dist < -0.0005 and (
                        self.model.geom_bodyid[contact.geom1] in self._robot_body_ids
                        or self.model.geom_bodyid[contact.geom2] in self._robot_body_ids
                    ) for contact in self.data.contact
                )
                if not overlap:
                    block_side = side_names[side_id]
                    break
            else:
                raise RuntimeError("64 次随机初态均发生机器人穿入，请缩小扰动范围")
        mujoco.mj_forward(self.model, self.data)
        self.block_side = block_side
        return self._get_obs(), {
            "block_side": block_side,
            "initial_block_position": self.data.body("push_block").xpos.tolist(),
            "initial_joint_qpos": self.data.qpos[:6].tolist(),
        }
        # 本函数主要代码由 AI 助手完成。

    def _get_obs(self):
        joint_angle = self.data.qpos[:6]
        joint_w = self.data.qvel[:6]
        push_position = self.data.site("push_point").xpos
        block_position = self.data.body("push_block").xpos
        goal_position = self.goal_position
        goal_target = self.data.ctrl[:6]
        block_direction = self.data.body("push_block").xmat
        block_liner_velocity = self.data.qvel[8:11]
        block_angle_velocity = self.data.qvel[11:14]
        observation = np.concatenate((
            joint_angle, joint_w, push_position, block_position, goal_position,
            goal_target, block_direction, block_liner_velocity, block_angle_velocity
            )).astype(np.float32)
        return observation

    def _get_contact_loads(self):
        """返回推块总载荷、机械臂碰桌载荷、机械臂对块的向下压力，单位 N。"""
        push_load = table_load = block_down_load = 0.0
        for contact_id in range(self.data.ncon):
            contact = self.data.contact[contact_id]
            body1 = self.model.geom_bodyid[contact.geom1]
            body2 = self.model.geom_bodyid[contact.geom2]
            if ((body1 == self._block_body_id and body2 in self._robot_body_ids)
                    or (body2 == self._block_body_id and body1 in self._robot_body_ids)):
                mujoco.mj_contactForce(
                    self.model, self.data, contact_id, self._contact_wrench
                )
                push_load += float(np.linalg.norm(self._contact_wrench[:3]))
                # 接触坐标系的三个轴是 frame 的行；力默认作用在 geom2 上。
                force_on_block = contact.frame.reshape(3, 3).T @ self._contact_wrench[:3]
                if body1 == self._block_body_id:
                    force_on_block = -force_on_block
                block_down_load += max(0.0, -float(force_on_block[2]))
            elif ((body1 in self._robot_body_ids and contact.geom2 in self._table_geom_ids)
                  or (body2 in self._robot_body_ids and contact.geom1 in self._table_geom_ids)):
                mujoco.mj_contactForce(
                    self.model, self.data, contact_id, self._contact_wrench
                )
                table_load += float(np.linalg.norm(self._contact_wrench[:3]))
        return push_load, table_load, block_down_load
        # 本函数主要代码由 AI 助手完成。

    def compute_reward(self, push_position, block_position, goal_position, action,
                       is_success, mean_excess_force=0.0, previous_goal_distance=None,
                       mean_table_force_cost=0.0, mean_block_down_force_cost=0.0):
        d_hand = np.linalg.norm(block_position - push_position)
        d_goal = np.linalg.norm(goal_position[:2] - block_position[:2])
        rotation = self.data.body("push_block").xmat.reshape(3, 3)
        r_approach = -d_hand
        r_direction = r_height = r_progress = 0.0
        if self.reward_mode == "directional":
            # 凸包距离适应方块旋转，避免把固定半径的虚拟点放进方块。
            finger_gap = max(0.0, min(
                mujoco.mj_geomDistance(self.model, self.data, geom_id,
                                       self._block_geom_id, 1.0, None)
                for geom_id in self._finger_geom_ids
            ))
            half_size_xy = np.abs(rotation[:2]) @ (BLOCK_SIZE_M / 2)
            inside = np.all(
                np.abs(block_position[:2] - goal_position[:2])
                + half_size_xy <= GOAL_HALF_SIZE_M
            ) and abs(block_position[2] - goal_position[2]) < 0.005
            r_approach = 0.0
            if not inside:
                r_approach = -self.k_approach * finger_gap
                r_height = -self.k_height * abs(
                    push_position[2] - (block_position[2] + self.push_height_offset)
                )
                if d_goal > 1e-8:
                    direction = (goal_position[:2] - block_position[:2]) / d_goal
                    offset = push_position[:2] - block_position[:2]
                    behind_distance = float(np.dot(offset, -direction))
                    lateral_distance = np.linalg.norm(offset + direction * behind_distance)
                    r_direction = (-self.k_lateral * lateral_distance
                                   - self.k_wrong_side * max(-behind_distance, 0.0))
            # 到位后关闭接触位置引导，让机械臂可以停止推挤并等待停稳。
            if previous_goal_distance is not None:
                r_progress = self.k_progress * (previous_goal_distance - d_goal)
        r_flat = -self.kz * abs(block_position[2] - goal_position[2]) - self.kt * (1 - rotation[2, 2])
        v_b = self.data.qvel[8:11]       # shape (3,)，单位 m/s
        omega_b = self.data.qvel[11:14]  # shape (3,)，单位 rad/s
        speed_squared = np.linalg.norm(v_b) ** 2
        angular_speed_squared = np.linalg.norm(omega_b) ** 2
        r_brake = - np.clip(1 - d_goal/0.04, 0, 1) * \
            (self.kv * speed_squared + self.kw * angular_speed_squared)
        r_force = -self.kf * mean_excess_force

        self.reward_terms = {
            "reward_goal": float(-5 * d_goal),
            "reward_approach": float(r_approach),
            "reward_direction": float(r_direction),
            "reward_height": float(r_height),
            "reward_progress": float(r_progress),
            "reward_action": float(-0.01 * np.mean(action ** 2)),
            "reward_success": float(is_success),
            "reward_flat": float(r_flat), "reward_brake": float(r_brake),
            "reward_force": float(r_force),
            "reward_table_force": float(-self.k_table_force * mean_table_force_cost),
            "reward_block_down_force": float(-self.k_block_down_force * mean_block_down_force_cost),
        }
        return float(sum(self.reward_terms.values()))
        # 本函数主要代码由 AI 助手完成。

    def step(self, action):
        previous_goal_distance = float(np.linalg.norm(
            self.data.body("push_block").xpos[:2] - self.goal_position[:2]
        ))
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        joint_target = self.data.ctrl[:6] + action * self.joint_step
        lower = self.model.jnt_range[:6, 0]
        upper = self.model.jnt_range[:6, 1]
        joint_target = np.clip(joint_target, lower, upper)
        self.data.ctrl[:6] = joint_target

        force_excess_sum = 0.0
        push_force_peak = 0.0
        table_force_sum = block_down_force_sum = 0.0
        table_force_peak = block_down_force_peak = 0.0
        table_force_cost_sum = block_down_force_cost_sum = 0.0
        if self.record_contact_forces:
            self.contact_force_trace = []
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            contact_load, table_force, block_down_force = self._get_contact_loads()
            if self.record_contact_forces:
                self.contact_force_trace.append({
                    "time_s": float(self.data.time), "push_force_N": contact_load,
                    "table_force_N": table_force, "block_down_force_N": block_down_force,
                })
                # 本段可选子步力记录由 AI 助手完成，不改变控制或奖励。
            force_excess_sum += max(0.0, contact_load - self.fmax)
            push_force_peak = max(push_force_peak, contact_load)
            table_force_sum += table_force
            block_down_force_sum += block_down_force
            table_force_peak = max(table_force_peak, table_force)
            block_down_force_peak = max(block_down_force_peak, block_down_force)
            # 对每个物理子步计算成本再取平均，既保留短接触，也限制单步奖励尺度。
            table_force_cost_sum += np.clip(
                (table_force - self.table_force_free_N) / self.table_force_scale_N, 0.0, 1.0
            )
            block_down_force_cost_sum += np.clip(
                (block_down_force - self.block_down_force_free_N) / self.block_down_force_scale_N, 0.0, 1.0
            )
        mean_excess_force = force_excess_sum / self.frame_skip
        # 以上控制周期内的接触力统计由 AI 助手完成。
        mujoco.mj_forward(self.model, self.data)
        push_position = self.data.site("push_point").xpos
        block_position = self.data.body("push_block").xpos
        self.steps += 1
        rotation = self.data.body("push_block").xmat.reshape(3, 3)
        half_size_xy = np.abs(rotation[:2]) @ (BLOCK_SIZE_M / 2)
        inside = np.all(
            np.abs(block_position[:2] - self.goal_position[:2])
            + half_size_xy <= GOAL_HALF_SIZE_M
        )
        z_difference = np.abs(block_position[2] - self.goal_position[2])
        if inside and np.linalg.norm(self.data.qvel[8:11]) < 0.01 \
                and np.linalg.norm(self.data.qvel[11:14]) < 0.1 and z_difference < 0.005:
            self.success_steps += 1
            is_success = True
        else:
            self.success_steps = 0
            is_success = False
        reward = self.compute_reward(
            push_position, block_position, self.goal_position, action,
            is_success, mean_excess_force, previous_goal_distance,
            table_force_cost_sum / self.frame_skip,
            block_down_force_cost_sum / self.frame_skip,
        )
        terminated, truncated = False, False
        fallen = block_position[2] < TABLETOP_Z_M - 0.05
        if self.success_steps >= self.success_hold_steps or fallen:
            terminated = True
        if self.steps >= self.max_steps:
            truncated = True
        observation = self._get_obs()
        info = {
            "push_force_peak_N": push_force_peak,
            "mean_excess_force_N": mean_excess_force,
            "table_force_peak_N": table_force_peak,
            "block_down_force_peak_N": block_down_force_peak,
            "mean_table_force_N": table_force_sum / self.frame_skip,
            "mean_block_down_force_N": block_down_force_sum / self.frame_skip,
            "joint_tracking_error_rad": float(np.max(np.abs(self.data.ctrl[:6] - self.data.qpos[:6]))),
            "actuator_torque_norm_Nm": float(np.linalg.norm(self.data.qfrc_actuator[:6])),
            "joint_speed_norm_rad_s": float(np.linalg.norm(self.data.qvel[:6])),
            **self.reward_terms,
        }
        return observation, reward, terminated, truncated, info


if __name__ == "__main__":

    push_position = np.array([0.35, -0.03, 0.015])
    block_position = np.array([0.35, 0.00, 0.015])
    goal_position = np.array([0.35, 0.08, 0.015])
    action = np.zeros(6)
    is_success = False
    env = PiperPushEnv()
    print(env.compute_reward(push_position, block_position, goal_position, action, is_success))
    reward_without_force = env.compute_reward(
        push_position, block_position, goal_position, action, is_success,
    )
    reward_with_force = env.compute_reward(
        push_position, block_position, goal_position, action, is_success, 0.5,
    )
    assert np.isclose(reward_with_force - reward_without_force, -env.kf * 0.5)
    # 以上力奖励接入检查由 AI 助手完成。

    # 以下检查公式的方向、高度及推进符号，不替代 MuJoCo 接触验证。
    block = env.data.body("push_block").xpos.copy()
    goal = env.goal_position.copy()
    rear = block + np.array([0.04, 0.0, env.push_height_offset])
    env.compute_reward(rear, block, goal, action, False, previous_goal_distance=0.081)
    assert np.isclose(env.reward_terms["reward_direction"], 0.0)
    assert np.isclose(env.reward_terms["reward_height"], 0.0)
    assert np.isclose(env.reward_terms["reward_progress"], 0.02)
    front = block + np.array([-0.04, 0.0, env.push_height_offset])
    env.compute_reward(front, block, goal, action, False)
    assert np.isclose(env.reward_terms["reward_direction"], -0.12)
    env.compute_reward(rear + [0, 0, 0.1], block, goal, action, False)
    assert np.isclose(env.reward_terms["reward_height"], -0.2)
    env.compute_reward(rear, block, block, action, True)
    assert all(env.reward_terms[key] == 0 for key in
               ("reward_approach", "reward_direction", "reward_height"))
    env.k_table_force = env.k_block_down_force = 0.2
    baseline = env.compute_reward(rear, block, goal, action, False)
    penalized = env.compute_reward(
        rear, block, goal, action, False,
        mean_table_force_cost=0.5, mean_block_down_force_cost=0.25,
    )
    assert np.isclose(penalized - baseline, -0.15)
    env.k_table_force = env.k_block_down_force = 0.0
    # 以上奖励自检主要由 AI 助手完成。

    obs = env._get_obs()
    print(obs.shape, obs.dtype)  # (42,) float32
    print(obs[15:21])           # [0.04, 0.20, 0.003, -0.04, 0.20, 0.003]

    env.data.qpos[0] += 0.2   # 改变第一个关节
    env.data.qpos[8] += 0.1   # 改变方块的 X
    env.data.qvel[:] = 1.0
    env.data.ctrl[:] = 0.0
    env.steps = 50
    env.success_steps = 3

    obs, info = env.reset(seed=42)

    print(obs.shape, obs.dtype)                          # (42,) float32
    print(np.allclose(env.data.qpos, env.initial_qpos))  # True
    print(np.allclose(env.data.ctrl, env.initial_ctrl))  # True
    print(np.allclose(env.data.qvel, 0))                 # True
    print(env.data.time, env.steps, env.success_steps)   # 0.0 0 0
    print(obs[15:21])  # [0.04, 0.20, 0.003, -0.04, 0.20, 0.003]


    env = PiperPushEnv()
    obs, info = env.reset(seed=42)

    print(obs.shape, obs.dtype)
    # (42,) float32

    print(np.allclose(obs[21:27], env.data.ctrl[:6]))
    # True

    print(obs[27:36])
    # [1. 0. 0. 0. 1. 0. 0. 0. 1.]

    print(obs[36:42])
    # [0. 0. 0. 0. 0. 0.]

    print(obs[15:21])
    # [0.04 0.20 0.003 -0.04 0.20 0.003]

    print(env.observation_space.contains(obs))
    # True

    randomized_env = PiperPushEnv(randomize_reset=True)
    first, _ = randomized_env.reset(seed=42, options={"block_side": "left"})
    repeated, reset_info = randomized_env.reset(seed=42, options={"block_side": "left"})
    assert np.array_equal(first, repeated)
    assert reset_info["block_side"] == "left"
    assert randomized_env.data.body("push_block").xpos[0] < randomized_env.goal_position[0]
    assert np.allclose(randomized_env.data.qpos[:6], randomized_env.data.ctrl[:6])
    randomized_env.close()
    # 以上随机初态自检主要由 AI 助手完成。
