from __future__ import annotations

import numpy as np
import pettingzoo
import pytest

import mpe2  # noqa: F401 - register environments
from mpe2.collect_treasure.collect_treasure import Scenario


def _set_position(entity, x: float, y: float) -> None:
    entity.state.p_pos = np.array([x, y], dtype=float)
    entity.state.p_vel = np.zeros(2, dtype=float)


@pytest.fixture
def scenario_world():
    scenario = Scenario()
    world = scenario.make_world(num_collectors=1, num_deposits=1, num_treasures=1)
    scenario.reset_world(world, np.random.default_rng(123))
    return scenario, world


@pytest.fixture
def collect_treasure_env():
    env = pettingzoo.make(
        "parallel",
        "mpe/collect_treasure-v2",
        num_collectors=1,
        num_deposits=1,
        num_treasures=1,
        max_cycles=5,
    )
    env.reset(seed=123)
    yield env
    env.close()


def test_masked_neighbor_cap_counts_only_live_treasures() -> None:
    scenario = Scenario(num_landmark_neighbors=1, radius=0.5, knn_mode="masked")
    world = scenario.make_world(num_collectors=1, num_deposits=1, num_treasures=3)
    scenario.reset_world(world, np.random.default_rng(123))
    observer = world.agents[0]
    _set_position(observer, 0.0, 0.0)
    for treasure, distance in zip(world.landmarks, (0.5, 0.1, 0.25)):
        _set_position(treasure, distance, 0.0)
    world.landmarks[1].alive = False

    # Each original treasure slot contains its relative position and one type bit.
    slots = scenario.observation(observer, world)[-9:].reshape(3, 3)
    np.testing.assert_array_equal(slots, [[0, 0, 0], [0, 0, 0], [0.25, 0, 1]])


def test_pickup_reward_is_preserved_after_post_step(scenario_world) -> None:
    scenario, world = scenario_world
    collector, deposit = world.agents
    treasure = world.landmarks[0]

    _set_position(collector, 0.0, 0.0)
    _set_position(treasure, 0.0, 0.0)
    _set_position(deposit, 0.9, 0.9)
    collector.holding = None
    treasure.alive = True
    treasure.type = 0

    scenario.post_step(world)

    assert collector.holding == 0
    assert treasure.alive is False
    assert scenario._global_collecting_reward(world) == 5.0
    assert scenario._global_deposit_reward(world) == 0.0
    assert scenario._global_reward(world) == 5.0


def test_delivery_reward_is_preserved_after_post_step(scenario_world) -> None:
    scenario, world = scenario_world
    collector, deposit = world.agents
    treasure = world.landmarks[0]

    _set_position(collector, 0.0, 0.0)
    _set_position(deposit, 0.0, 0.0)
    _set_position(treasure, 0.9, 0.9)
    collector.holding = 0
    deposit.d_i = 0

    scenario.post_step(world)

    assert collector.holding is None
    assert scenario._global_collecting_reward(world) == 0.0
    assert scenario._global_deposit_reward(world) == 5.0
    assert scenario._global_reward(world) == 5.0


def _respawn_after_reset(seed: int):
    env = pettingzoo.make(
        "parallel",
        "mpe/collect_treasure-v2",
        num_collectors=2,
        num_deposits=1,
        num_treasures=1,
        max_cycles=5,
    )
    env.reset(seed=seed)
    world = env.unwrapped.world
    start = [agent.state.p_pos.copy() for agent in world.agents[:2]]
    treasure = world.landmarks[0]
    _set_position(world.agents[0], *treasure.state.p_pos)

    env.step({agent: 0 for agent in env.agents})  # pickup
    assert treasure.alive is False
    env.step({agent: 0 for agent in env.agents})  # respawn
    assert treasure.alive is True
    respawn = (treasure.state.p_pos.copy(), treasure.type)
    env.close()
    return start, respawn


@pytest.mark.parametrize("seed", range(5))
def test_respawn_does_not_replay_reset_draws(seed: int) -> None:
    start, (respawn_pos, _) = _respawn_after_reset(seed)

    # A respawn that reused the reset's random numbers would land here.
    replayed = 0.95 * np.array([start[0][1], start[1][0]])
    assert not np.allclose(respawn_pos, replayed)


def test_respawn_is_reproducible_with_seed() -> None:
    _, (first_pos, first_type) = _respawn_after_reset(7)
    _, (second_pos, second_type) = _respawn_after_reset(7)

    np.testing.assert_array_equal(first_pos, second_pos)
    assert first_type == second_type


def test_event_rewards_are_returned_by_parallel_step(collect_treasure_env) -> None:
    env = collect_treasure_env
    raw_env = env.unwrapped
    collector, deposit = raw_env.world.agents
    treasure = raw_env.world.landmarks[0]

    _set_position(collector, 0.0, 0.0)
    _set_position(treasure, 0.0, 0.0)
    _set_position(deposit, 1.0, 0.0)
    treasure.type = 0
    treasure.respawn_prob = 0.0

    _, pickup_rewards, _, _, _ = env.step({agent: 0 for agent in env.agents})

    assert pickup_rewards == pytest.approx({"collector_0": 4.9, "deposit_0": 4.9})

    _set_position(collector, 1.0, 0.0)
    _, delivery_rewards, _, _, _ = env.step({agent: 0 for agent in env.agents})

    assert delivery_rewards == pytest.approx({"collector_0": 5.0, "deposit_0": 5.0})

    _, next_rewards, _, _, _ = env.step({agent: 0 for agent in env.agents})

    assert next_rewards == pytest.approx({"collector_0": 0.0, "deposit_0": 0.0})
