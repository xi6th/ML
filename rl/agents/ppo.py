"""PPO agent (clipped surrogate objective) with a small shared-trunk
actor-critic. Collects one full episode's rollout, then performs several
epochs of minibatch updates before discarding it (on-policy).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class PPOAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 3e-4,
        gamma: float = 0.95,
        clip_eps: float = 0.2,
        update_epochs: int = 4,
        batch_size: int = 64,
        seed: int = 0,
    ):
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, n_actions)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.rollout = []  # list of (obs, action, logprob, reward, done)

    def act(self, obs: np.ndarray, greedy: bool = False):
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(obs).unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            action = logits.argmax(dim=-1) if greedy else dist.sample()
            logprob = dist.log_prob(action)
        return int(action.item()), float(logprob.item())

    def remember(self, obs, action, logprob, reward, done):
        self.rollout.append((obs, action, logprob, reward, done))

    def _compute_returns(self):
        returns = []
        g = 0.0
        for _, _, _, reward, done in reversed(self.rollout):
            g = reward + self.gamma * g * (1 - done)
            returns.insert(0, g)
        return returns

    def update(self):
        if not self.rollout:
            return None
        returns = self._compute_returns()
        obs = torch.from_numpy(np.stack([t[0] for t in self.rollout]))
        actions = torch.tensor([t[1] for t in self.rollout], dtype=torch.long)
        old_logprobs = torch.tensor([t[2] for t in self.rollout], dtype=torch.float32)
        returns = torch.tensor(returns, dtype=torch.float32)

        with torch.no_grad():
            _, values = self.net(obs)
            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        n = len(self.rollout)
        losses = []
        for _ in range(self.update_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                logits, values = self.net(obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logprobs = dist.log_prob(actions[idx])
                ratio = torch.exp(logprobs - old_logprobs[idx])

                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values, returns[idx])
                loss = actor_loss + 0.5 * critic_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                losses.append(loss.item())

        self.rollout = []
        return sum(losses) / len(losses) if losses else None
