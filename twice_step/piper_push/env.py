import numpy as np
import gymnasium as gym
import mujoco
from gymnasium import spaces
from scene import build_scene, GOAL_POSITION_M  # build_scene() -> model, data
from scene import BLOCK_SIZE_M, GOAL_HALF_SIZE_M, TABLETOP_Z_M

class PiperPushEnv(gym.Env):
    def __init__(self):
        self.model, self.data = build_scene()
        self.initial_qpos = self.data.qpos.copy()
        self.initial_ctrl = self.data.ctrl.copy()
        self.goal_position = GOAL_POSITION_M.copy()

        self.frame_skip = 20
        self.joint_step = 0.02
        self.max_steps = 300
        self.steps = 0
        self.success_steps = 0
        self.success_hold_steps = 10
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(21,), dtype=np.float32)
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
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def _get_obs(self):
        joint_angle = self.data.qpos[:6]
        joint_w = self.data.qvel[:6]
        push_position = self.data.site("push_point").xpos
        block_position = self.data.body("push_block").xpos
        goal_position = self.goal_position
        observation = np.concatenate((joint_angle, joint_w, push_position, block_position, goal_position)).astype(np.float32)
        return observation

    def compute_reward(self, push_position, block_position, goal_position, action, is_success):
        d_hand = np.linalg.norm(block_position - push_position)
        d_goal = np.linalg.norm(goal_position[:2] - block_position[:2])
        reward = -d_hand - 5 * d_goal - 0.01 * np.mean(action ** 2) + 1 * is_success
        return reward

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        joint_target = self.data.ctrl[:6] + action * self.joint_step
        lower = self.model.jnt_range[:6, 0]
        upper = self.model.jnt_range[:6, 1]
        joint_target = np.clip(joint_target, lower, upper)
        self.data.ctrl[:6] = joint_target

        for i in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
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
        reward = self.compute_reward(push_position, block_position, self.goal_position, action, is_success)
        terminated, truncated = False, False
        fallen = block_position[2] < TABLETOP_Z_M - 0.05
        if self.success_steps >= self.success_hold_steps or fallen:
            terminated = True
        if self.steps >= self.max_steps:
            truncated = True
        observation = self._get_obs()
        info = {}
        return observation, reward, terminated, truncated, info


if __name__ == "__main__":

    push_position = np.array([0.35, -0.03, 0.015])
    block_position = np.array([0.35, 0.00, 0.015])
    goal_position = np.array([0.35, 0.08, 0.015])
    action = np.zeros(6)
    is_success = False
    env = PiperPushEnv()
    print(env.compute_reward(push_position, block_position, goal_position, action, is_success))

    obs = env._get_obs()
    print(obs.shape, obs.dtype)  # (21,) float32
    print(obs[-6:])              # [0.04, 0.20, 0.003, -0.04, 0.20, 0.003]

    env.data.qpos[0] += 0.2   # 改变第一个关节
    env.data.qpos[8] += 0.1   # 改变方块的 X
    env.data.qvel[:] = 1.0
    env.data.ctrl[:] = 0.0
    env.steps = 50
    env.success_steps = 3

    obs, info = env.reset(seed=42)

    print(obs.shape, obs.dtype)                          # (21,) float32
    print(np.allclose(env.data.qpos, env.initial_qpos))  # True
    print(np.allclose(env.data.ctrl, env.initial_ctrl))  # True
    print(np.allclose(env.data.qvel, 0))                 # True
    print(env.data.time, env.steps, env.success_steps)   # 0.0 0 0
    print(obs[-6:])  # [0.04, 0.20, 0.003, -0.04, 0.20, 0.003]

    env.close()
