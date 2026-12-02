import numpy as np
import torch

from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from agents.q_learning import QLearningAgent


def test_q_learning_action_in_range():
    agent = QLearningAgent(n_states=10, n_actions=4, seed=0)
    for _ in range(20):
        a = agent.act(state=3)
        assert 0 <= a < 4


def test_q_learning_update_moves_toward_target():
    agent = QLearningAgent(n_states=10, n_actions=4, lr=0.5, gamma=0.9, seed=0)
    before = agent.q[2, 1]
    agent.update(state=2, action=1, reward=1.0, next_state=3, done=False)
    after = agent.q[2, 1]
    assert after > before  # positive reward should push the value up


def test_q_learning_epsilon_decays_and_floors():
    agent = QLearningAgent(n_states=10, n_actions=4, epsilon=1.0, epsilon_min=0.1, epsilon_decay=0.5, seed=0)
    agent.decay_epsilon()
    assert agent.epsilon == 0.5
    for _ in range(10):
        agent.decay_epsilon()
    assert agent.epsilon == 0.1


def test_dqn_action_in_range():
    agent = DQNAgent(obs_dim=6, n_actions=4, seed=0)
    obs = np.zeros(6, dtype=np.float32)
    for _ in range(20):
        a = agent.act(obs)
        assert 0 <= a < 4


def test_dqn_train_step_waits_for_full_batch_then_trains():
    agent = DQNAgent(obs_dim=4, n_actions=2, batch_size=8, seed=0)
    obs = np.zeros(4, dtype=np.float32)
    for _ in range(5):
        agent.remember(obs, 0, 1.0, obs, False)
    assert agent.train_step() is None  # buffer smaller than batch_size

    for _ in range(10):
        agent.remember(obs, 0, 1.0, obs, False)
    loss = agent.train_step()
    assert loss is not None
    assert loss >= 0.0


def test_ppo_action_in_range_and_logprob_finite():
    agent = PPOAgent(obs_dim=6, n_actions=4, seed=0)
    obs = np.zeros(6, dtype=np.float32)
    action, logprob = agent.act(obs)
    assert 0 <= action < 4
    assert np.isfinite(logprob)


def test_ppo_greedy_action_is_deterministic():
    agent = PPOAgent(obs_dim=6, n_actions=4, seed=0)
    obs = np.zeros(6, dtype=np.float32)
    actions = {agent.act(obs, greedy=True)[0] for _ in range(10)}
    assert len(actions) == 1  # same obs, same network -> same greedy action every time


def test_ppo_update_handles_single_transition_rollout_without_nan():
    """Regression test: a 1-transition rollout used to produce NaN via std()
    with the default (unbiased) estimator, which then corrupted the network."""
    agent = PPOAgent(obs_dim=4, n_actions=2, seed=0)
    obs = np.zeros(4, dtype=np.float32)
    action, logprob = agent.act(obs)
    agent.remember(obs, action, logprob, reward=1.0, done=True)

    agent.update()

    for p in agent.net.parameters():
        assert torch.isfinite(p).all()
    assert agent.rollout == []


def test_ppo_update_clears_rollout_on_normal_batch():
    agent = PPOAgent(obs_dim=4, n_actions=2, batch_size=4, seed=0)
    obs = np.zeros(4, dtype=np.float32)
    for _ in range(10):
        action, logprob = agent.act(obs)
        agent.remember(obs, action, logprob, reward=1.0, done=False)
    agent.update()
    assert agent.rollout == []
