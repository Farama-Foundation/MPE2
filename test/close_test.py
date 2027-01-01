from __future__ import annotations

import numpy as np
import pettingzoo
import pygame
import pytest

import mpe2  # noqa: F401 - register environments


def _make(render_mode: str | None) -> pettingzoo.ParallelEnv:
    # simple_reference also draws text, which needs the font module of pygame.
    env = pettingzoo.make(
        "parallel", "mpe/simple_reference-v3", render_mode=render_mode
    )
    env.reset(seed=0)
    return env


@pytest.mark.parametrize("render_mode", [None, "rgb_array", "human"])
def test_close_does_not_affect_other_envs(render_mode: str | None) -> None:
    env = _make("rgb_array")
    other = _make(render_mode)
    frame = env.render()
    if render_mode is not None:
        other.render()

    other.close()

    np.testing.assert_array_equal(env.render(), frame)
    env.close()


def test_close_closes_the_window() -> None:
    env = _make("human")
    env.render()
    assert pygame.display.get_init()

    env.close()
    assert not pygame.display.get_init()
    env.close()  # closing twice is fine


def test_window_reopens_after_close() -> None:
    env, other = _make("human"), _make("human")
    env.render()
    other.render()

    # Both environments draw on the only window that pygame has.
    other.close()
    env.render()
    assert pygame.display.get_init()

    env.close()
    env.reset(seed=0)
    env.render()
    assert pygame.display.get_init()
    env.close()
