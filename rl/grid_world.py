"""A multi-agent grid-world: each agent independently learns to reach its own
goal cell while sharing the grid with the other agents (bumping into another
agent costs a small penalty). Used to compare how differently tabular
Q-learning, DQN, and PPO agents adapt under identical conditions.
"""
import numpy as np

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


class GridWorld:
    def __init__(self, size: int = 8, n_agents: int = 3, max_steps: int = 100, seed: int = 0):
        self.size = size
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.positions = None
        self.goals = None
        self.done = None
        self.steps = 0

    def reset(self):
        self.steps = 0
        self.done = [False] * self.n_agents
        cells = self.rng.choice(self.size * self.size, size=2 * self.n_agents, replace=False)
        self.positions = [self._to_xy(c) for c in cells[: self.n_agents]]
        self.goals = [self._to_xy(c) for c in cells[self.n_agents:]]
        return self._observations()

    def _to_xy(self, idx: int) -> np.ndarray:
        return np.array([idx // self.size, idx % self.size], dtype=np.int32)

    def _observations(self):
        obs = []
        for i in range(self.n_agents):
            vec = [
                self.positions[i][0] / (self.size - 1),
                self.positions[i][1] / (self.size - 1),
                self.goals[i][0] / (self.size - 1),
                self.goals[i][1] / (self.size - 1),
            ]
            for j in range(self.n_agents):
                if j == i:
                    continue
                other = self.positions[j]
                vec.extend([
                    (other[0] - self.positions[i][0]) / self.size,
                    (other[1] - self.positions[i][1]) / self.size,
                ])
            obs.append(np.array(vec, dtype=np.float32))
        return obs

    def discrete_state(self, agent_idx: int) -> int:
        """Reduced (position, goal) index for tabular agents — ignores other agents."""
        p = self.positions[agent_idx]
        g = self.goals[agent_idx]
        return int((p[0] * self.size + p[1]) * (self.size * self.size) + (g[0] * self.size + g[1]))

    def step(self, actions):
        self.steps += 1
        rewards = [0.0] * self.n_agents
        new_positions = list(self.positions)

        for i, a in enumerate(actions):
            if self.done[i]:
                continue
            dx, dy = ACTIONS[a]
            nx = int(np.clip(self.positions[i][0] + dx, 0, self.size - 1))
            ny = int(np.clip(self.positions[i][1] + dy, 0, self.size - 1))
            new_positions[i] = np.array([nx, ny], dtype=np.int32)
            rewards[i] = -0.01

        for i in range(self.n_agents):
            if self.done[i]:
                continue
            for j in range(self.n_agents):
                if i != j and np.array_equal(new_positions[i], new_positions[j]):
                    rewards[i] -= 0.5

        self.positions = new_positions

        for i in range(self.n_agents):
            if not self.done[i] and np.array_equal(self.positions[i], self.goals[i]):
                rewards[i] += 10.0
                self.done[i] = True

        timeout = self.steps >= self.max_steps
        done_out = [d or timeout for d in self.done]
        return self._observations(), rewards, done_out, {}

    @property
    def obs_dim(self) -> int:
        return 4 + 2 * (self.n_agents - 1)

    @property
    def n_actions(self) -> int:
        return 4

    @property
    def n_states(self) -> int:
        """Size of the discrete (position, goal) state space used by tabular agents."""
        return self.size ** 4
