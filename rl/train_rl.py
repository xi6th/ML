"""Trains a tabular Q-learning agent, a DQN agent, and a PPO agent as three
independent learners sharing one grid_world.GridWorld environment, and logs
each one's episode reward so you can compare how differently they adapt.

Usage:
    python train_rl.py --episodes 2000
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from agents.q_learning import QLearningAgent
from grid_world import GridWorld


def save_checkpoints(out_dir: Path, q_agent, dqn_agent, ppo_agent):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "q_learning.npy", q_agent.q)
    torch.save(dqn_agent.q_net.state_dict(), out_dir / "dqn.pt")
    torch.save(ppo_agent.net.state_dict(), out_dir / "ppo.pt")


def rolling_mean(values, window):
    if len(values) < window:
        return list(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid").tolist()


def plot_curves(rows, window, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = [r[0] for r in rows]
    q_rewards = [r[1] for r in rows]
    dqn_rewards = [r[2] for r in rows]
    ppo_rewards = [r[3] for r in rows]

    plt.figure(figsize=(9, 5))
    for name, rewards in [("q_learning", q_rewards), ("dqn", dqn_rewards), ("ppo", ppo_rewards)]:
        smoothed = rolling_mean(rewards, window)
        x = episodes[-len(smoothed):]
        plt.plot(x, smoothed, label=name)
    plt.xlabel("episode")
    plt.ylabel(f"reward (rolling mean, window={window})")
    plt.title("Multi-agent grid-world: reward per episode by agent type")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--out", default="rl_results.csv")
    parser.add_argument("--plot", default="reward_curves.png")
    parser.add_argument("--plot-window", type=int, default=50)
    parser.add_argument("--checkpoints", default="../checkpoints/rl")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)

    env = GridWorld(size=args.grid_size, n_agents=3, max_steps=args.max_steps, seed=args.seed)

    q_agent = QLearningAgent(env.n_states, env.n_actions, seed=args.seed)
    dqn_agent = DQNAgent(env.obs_dim, env.n_actions, seed=args.seed)
    ppo_agent = PPOAgent(env.obs_dim, env.n_actions, seed=args.seed)

    rows = []
    for ep in range(args.episodes):
        obs = env.reset()
        episode_reward = [0.0, 0.0, 0.0]
        done_flags = [False, False, False]

        while not all(done_flags):
            active = [not d for d in env.done]

            if active[0]:
                q_state = env.discrete_state(0)
                a0 = q_agent.act(q_state)
            else:
                q_state, a0 = None, 0

            a1 = dqn_agent.act(obs[1]) if active[1] else 0

            if active[2]:
                a2, logprob2 = ppo_agent.act(obs[2])
            else:
                a2, logprob2 = 0, 0.0

            next_obs, rewards, dones, _ = env.step([a0, a1, a2])

            if active[0]:
                next_q_state = env.discrete_state(0)
                q_agent.update(q_state, a0, rewards[0], next_q_state, dones[0])
            if active[1]:
                dqn_agent.remember(obs[1], a1, rewards[1], next_obs[1], dones[1])
                dqn_agent.train_step()
            if active[2]:
                ppo_agent.remember(obs[2], a2, logprob2, rewards[2], dones[2])

            for i in range(3):
                episode_reward[i] += rewards[i]
            done_flags = dones
            obs = next_obs

        q_agent.decay_epsilon()
        dqn_agent.decay_epsilon()
        ppo_agent.update()

        rows.append([ep] + episode_reward)
        if ep % args.log_interval == 0 or ep == args.episodes - 1:
            print(
                f"episode {ep:5d} | q_learning {episode_reward[0]:6.2f} "
                f"| dqn {episode_reward[1]:6.2f} | ppo {episode_reward[2]:6.2f}"
            )

    out_path = Path(args.out)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "q_learning_reward", "dqn_reward", "ppo_reward"])
        writer.writerows(rows)
    print(f"results saved to {out_path}")

    plot_curves(rows, args.plot_window, args.plot)
    print(f"reward curves saved to {args.plot}")

    checkpoints_dir = Path(args.checkpoints)
    save_checkpoints(checkpoints_dir, q_agent, dqn_agent, ppo_agent)
    print(f"agent checkpoints saved to {checkpoints_dir}")


if __name__ == "__main__":
    main()
