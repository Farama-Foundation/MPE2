from __future__ import annotations

import pettingzoo
import pytest

import mpe2  # noqa: F401 - register environments


@pytest.mark.parametrize(
    ["env_id", "last_stage"], [("mpe/simple_spread-v4", 1), ("mpe/simple_tag-v4", 2)]
)
def test_curriculum_stage_changes(env_id: str, last_stage: int) -> None:
    env = pettingzoo.make("parallel", env_id, curriculum=True)
    try:
        raw_env = env.unwrapped
        assert raw_env.curriculum_stage == 0

        # Advancing stops at the last stage.
        for stage in [*range(1, last_stage + 1), last_stage]:
            raw_env.advance_curriculum()
            assert raw_env.curriculum_stage == stage

        # Stages out of range are clamped.
        for stage, expected in ((-1, 0), (1, 1), (99, last_stage)):
            raw_env.set_curriculum_stage(stage)
            assert raw_env.curriculum_stage == expected

        # A reset keeps the stage.
        env.reset(seed=0)
        assert raw_env.curriculum_stage == last_stage
    finally:
        env.close()


@pytest.mark.parametrize(["stage", "penalty"], [(0, 0.0), (1, -1.0)])
def test_spread_collision_penalty_follows_stage(stage: int, penalty: float) -> None:
    env = pettingzoo.make(
        "parallel", "mpe/simple_spread-v4", N=2, local_ratio=1.0, curriculum=True
    )
    try:
        env.unwrapped.set_curriculum_stage(stage)
        env.reset(seed=0)
        first, second = env.unwrapped.world.agents
        second.state.p_pos = first.state.p_pos + 0.05

        _, rewards, _, _, _ = env.step({agent: 0 for agent in env.agents})

        assert rewards == {"agent_0": penalty, "agent_1": penalty}
    finally:
        env.close()


@pytest.mark.parametrize(["stage", "factor"], [(0, 0.5), (1, 0.75), (2, 1.0)])
def test_tag_prey_speed_follows_stage(stage: int, factor: float) -> None:
    env = pettingzoo.make("parallel", "mpe/simple_tag-v4", curriculum=True)
    try:
        env.unwrapped.set_curriculum_stage(stage)
        env.reset(seed=0)
        *adversaries, prey = env.unwrapped.world.agents

        assert prey.max_speed == pytest.approx(1.3 * factor)
        assert prey.accel == pytest.approx(4.0 * factor)
        assert all(agent.max_speed == 1.0 for agent in adversaries)
    finally:
        env.close()
