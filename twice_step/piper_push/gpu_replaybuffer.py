"""驻留 GPU 的固定容量环形经验池。"""

import torch


class GPUReplayBuffer:
    def __init__(self, capacity, state_dimension, action_dimension, device):
        if min(capacity, state_dimension, action_dimension) <= 0:
            raise ValueError("经验池容量、状态维度和动作维度须为正整数")
        self.capacity = capacity
        self.device = torch.device(device)
        self.states = torch.empty((capacity, state_dimension), dtype=torch.float32, device=self.device)
        self.actions = torch.empty((capacity, action_dimension), dtype=torch.float32, device=self.device)
        self.rewards = torch.empty((capacity, 1), dtype=torch.float32, device=self.device)
        self.next_states = torch.empty_like(self.states)
        self.terminated = torch.empty((capacity, 1), dtype=torch.float32, device=self.device)
        self.position = 0
        self.size = 0

    def __len__(self):
        return self.size

    @torch.no_grad()
    def push(self, states, actions, rewards, next_states, terminated):
        # 写入复制在 reset_done 之前排入同一 CUDA 流，保存终局而非下一局观测。
        count = states.shape[0]
        if count >= self.capacity:
            states, actions = states[-self.capacity:], actions[-self.capacity:]
            rewards, next_states = rewards[-self.capacity:], next_states[-self.capacity:]
            terminated = terminated[-self.capacity:]
            count = self.capacity
        indices = (torch.arange(count, device=self.device) + self.position) % self.capacity
        self.states[indices] = states
        self.actions[indices] = actions
        self.rewards[indices] = rewards.reshape(-1, 1)
        self.next_states[indices] = next_states
        self.terminated[indices] = terminated.reshape(-1, 1).to(dtype=torch.float32)
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def get_transitions(self, batch_size):
        # 有放回均匀采样；与原 CPU 经验池的无放回采样不同。
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return (
            self.states[indices], self.actions[indices], self.rewards[indices],
            self.next_states[indices], self.terminated[indices],
        )


# 本文件主要代码由 AI 助手完成。
