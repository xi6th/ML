"""Deep Q-Network agent: a small MLP Q-function trained with experience replay
and a periodically-synced target network.
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        buffer_size: int = 10_000,
        batch_size: int = 64,
        target_sync: int = 200,
        seed: int = 0,
    ):
        torch.manual_seed(seed)
        self.q_net = QNet(obs_dim, n_actions)
        self.target_net = QNet(obs_dim, n_actions)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = deque(maxlen=buffer_size)
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.train_steps = 0
        self.rng = random.Random(seed)

    def act(self, obs: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        with torch.no_grad():
            q = self.q_net(torch.from_numpy(obs).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def remember(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs, action, reward, next_obs, done))

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return None
        batch = self.rng.sample(self.buffer, self.batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        obs = torch.from_numpy(np.stack(obs))
        next_obs = torch.from_numpy(np.stack(next_obs))
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)

        q = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1).values
            target = rewards + self.gamma * next_q * (1 - dones)
        loss = F.smooth_l1_loss(q, target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_sync == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
