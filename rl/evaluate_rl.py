"""Evaluates trained RL agents (checkpoints saved by train_rl.py) in the
grid-world with exploration turned off, to see how well each one actually
learned to navigate to its own goal.

Usage:
    python evaluate_rl.py --episodes 50
    python evaluate_rl.py --episodes 1 --render-first
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from agents.q_learning import QLearningAgent
from grid_world import GridWorld


def load_agents(checkpoints_dir: Path, env: GridWorld, seed: int):
    q_agent = QLearningAgent(env.n_states, env.n_actions, epsilon=0.0, seed=seed)
    q_agent.q = np.load(checkpoints_dir / "q_learning.npy")

    dqn_agent = DQNAgent(env.obs_dim, env.n_actions, epsilon=0.0, seed=seed)
    dqn_agent.q_net.load_state_dict(torch.load(checkpoints_dir / "dqn.pt"))

    ppo_agent = PPOAgent(env.obs_dim, env.n_actions, seed=seed)
    ppo_agent.net.load_state_dict(torch.load(checkpoints_dir / "ppo.pt"))

    return q_agent, dqn_agent, ppo_agent


def run_episode(env, q_agent, dqn_agent, ppo_agent, render=False):
    obs = env.reset()
    done_flags = [False, False, False]
    steps_to_goal = [None, None, None]
    step = 0

    if render:
        print(f"start: positions={[p.tolist() for p in env.positions]} goals={[g.tolist() for g in env.goals]}")

    while not all(done_flags) and step < env.max_steps:
        step += 1
        active = [not d for d in env.done]
        a0 = q_agent.act(env.discrete_state(0)) if active[0] else 0
        a1 = dqn_agent.act(obs[1]) if active[1] else 0
        a2 = ppo_agent.act(obs[2], greedy=True)[0] if active[2] else 0

        obs, rewards, dones, _ = env.step([a0, a1, a2])
        for i in range(3):
            if steps_to_goal[i] is None and env.done[i]:
                steps_to_goal[i] = step
        done_flags = dones
        if render:
            print(f"step {step:3d}: positions={[p.tolist() for p in env.positions]}")

    return steps_to_goal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", default="../checkpoints/rl")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--render-first", action="store_true")
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)

    checkpoints_dir = Path(args.checkpoints)
    env = GridWorld(size=args.grid_size, n_agents=3, max_steps=args.max_steps, seed=args.seed)
    q_agent, dqn_agent, ppo_agent = load_agents(checkpoints_dir, env, args.seed)

    names = ["q_learning", "dqn", "ppo"]
    successes = [0, 0, 0]
    steps_sum = [0, 0, 0]

    for ep in range(args.episodes):
        steps_to_goal = run_episode(env, q_agent, dqn_agent, ppo_agent, render=(ep == 0 and args.render_first))
        for i in range(3):
            if steps_to_goal[i] is not None:
                successes[i] += 1
                steps_sum[i] += steps_to_goal[i]

    print(f"\nevaluated over {args.episodes} episodes (greedy, no exploration):")
    for i, name in enumerate(names):
        rate = successes[i] / args.episodes
        avg_steps = steps_sum[i] / successes[i] if successes[i] else float("nan")
        print(f"  {name:12s} | goal-reach rate {rate:5.1%} | avg steps-to-goal {avg_steps:5.1f}")


if __name__ == "__main__":
    main()
