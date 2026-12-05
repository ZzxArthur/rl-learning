import torch
import torch.nn as nn


class Critic_net(nn.Module):
    def __init__(self, state_space, action_space, hidden_dims=(256,), activation="tanh"):
        super().__init__()
        if not hidden_dims or any(not isinstance(width, int) or width <= 0 for width in hidden_dims):
            raise ValueError("hidden_dims 须为非空的正整数序列")
        activations = {"tanh": nn.Tanh, "relu": nn.ReLU}
        if activation not in activations:
            raise ValueError("activation 须为 tanh 或 relu")
        layers = []
        input_dimension = state_space + action_space
        for width in hidden_dims:
            layers.extend((nn.Linear(input_dimension, width), activations[activation]()))
            input_dimension = width
        layers.append(nn.Linear(input_dimension, 1))
        self.net = nn.Sequential(*layers)
        # 本函数主要代码由 AI 助手完成。

    def forward(self, state, action):
        input = torch.cat((state, action), dim=1)
        values = self.net(input)
        return values
