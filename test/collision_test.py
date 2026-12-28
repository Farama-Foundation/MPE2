from __future__ import annotations

import numpy as np
import pettingzoo

import mpe2  # noqa: F401 - register environments


def test_coincident_agents_can_move_apart() -> None:
    env = pettingzoo.make("parallel", "mpe/simple_spread-v4", N=2)
    try:
        env.reset(seed=0)
        left, right = env.unwrapped.world.agents
        right.state.p_pos = left.state.p_pos.copy()

        # The first step applies the actions, the next integrates the velocities.
        for actions in ({left.name: 1, right.name: 2}, {left.name: 0, right.name: 0}):
            observations, rewards, _, _, _ = env.step(actions)
            assert all(np.isfinite(obs).all() for obs in observations.values())
            assert all(np.isfinite(reward) for reward in rewards.values())

        assert left.state.p_pos[0] < right.state.p_pos[0]
    finally:
        env.close()
