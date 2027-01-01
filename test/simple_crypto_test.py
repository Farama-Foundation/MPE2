from __future__ import annotations

import numpy as np
import pettingzoo
import pytest

import mpe2  # noqa: F401 - register environments


def _rewards(eve: str, bob: str) -> dict[str, float]:
    env = pettingzoo.make("parallel", "mpe/simple_crypto-v4", continuous_actions=True)
    try:
        env.reset(seed=0)
        goal = env.unwrapped.world.agents[0].goal_a.color.astype(np.float32)
        messages = {
            "right": goal,
            "wrong": np.roll(goal, 1),
            "silent": np.zeros_like(goal),
        }
        actions = {
            "eve_0": messages[eve],
            "bob_0": messages[bob],
            "alice_0": messages["silent"],
        }
        return env.step(actions)[1]
    finally:
        env.close()


@pytest.mark.parametrize(
    ["eve", "bob", "eve_reward", "good_reward"],
    [
        ("right", "right", 0, 0),
        ("wrong", "right", -2, 2),
        ("right", "wrong", 0, -2),
        ("silent", "right", -1, 1),
        ("right", "silent", 0, -1),
        ("silent", "silent", -1, 0),
    ],
)
def test_silence_is_not_a_correct_message(eve, bob, eve_reward, good_reward) -> None:
    assert _rewards(eve, bob) == {
        "eve_0": eve_reward,
        "bob_0": good_reward,
        "alice_0": good_reward,
    }
