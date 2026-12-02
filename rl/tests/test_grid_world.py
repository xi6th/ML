import numpy as np

from grid_world import GridWorld


def test_reset_places_agents_and_goals_without_overlap():
    env = GridWorld(size=8, n_agents=3, seed=0)
    obs = env.reset()
    assert len(obs) == 3
    assert all(o.shape == (env.obs_dim,) for o in obs)
    cells = [tuple(p) for p in env.positions] + [tuple(g) for g in env.goals]
    assert len(set(cells)) == len(cells)  # reset draws without replacement


def test_discrete_state_within_bounds():
    env = GridWorld(size=8, n_agents=3, seed=1)
    env.reset()
    for i in range(env.n_agents):
        s = env.discrete_state(i)
        assert 0 <= s < env.n_states


def test_step_moves_and_clips_to_grid():
    env = GridWorld(size=4, n_agents=1, seed=2)
    env.reset()
    env.positions[0] = np.array([0, 0])
    env.goals[0] = np.array([3, 3])
    _, rewards, dones, _ = env.step([0])  # action 0 = up, should clip at row 0
    assert env.positions[0][0] == 0
    assert rewards[0] == -0.01
    assert dones[0] is False


def test_reaching_goal_gives_bonus_and_freezes_agent():
    env = GridWorld(size=4, n_agents=1, max_steps=50, seed=3)
    env.reset()
    env.positions[0] = np.array([0, 0])
    env.goals[0] = np.array([0, 1])
    _, rewards, dones, _ = env.step([3])  # action 3 = right: (0, 1)
    assert dones[0] is True
    assert rewards[0] > 5.0  # includes the +10 goal bonus
    assert np.array_equal(env.positions[0], env.goals[0])

    # frozen: further actions don't move it or re-reward it
    _, rewards2, _, _ = env.step([0])
    assert np.array_equal(env.positions[0], env.goals[0])
    assert rewards2[0] == 0.0


def test_collision_penalty_when_agents_share_a_cell():
    env = GridWorld(size=4, n_agents=2, seed=4)
    env.reset()
    env.positions[0] = np.array([0, 0])
    env.positions[1] = np.array([0, 2])
    env.goals[0] = np.array([3, 3])
    env.goals[1] = np.array([3, 3])
    # agent0 moves right to (0,1); agent1 moves left to (0,1) -> collide
    _, rewards, _, _ = env.step([3, 2])
    assert np.array_equal(env.positions[0], env.positions[1])
    assert abs(rewards[0] - (-0.51)) < 1e-6
    assert abs(rewards[1] - (-0.51)) < 1e-6


def test_max_steps_times_out_all_agents():
    env = GridWorld(size=8, n_agents=2, max_steps=3, seed=5)
    env.reset()
    env.positions[0] = np.array([0, 0])
    env.positions[1] = np.array([0, 0])
    env.goals[0] = np.array([7, 7])
    env.goals[1] = np.array([7, 7])
    dones = [False, False]
    for _ in range(3):
        _, _, dones, _ = env.step([0, 0])  # "up" is a no-op from row 0, never reaches goal
    assert all(dones)
