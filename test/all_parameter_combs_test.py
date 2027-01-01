from __future__ import annotations

import pickle
from functools import partial
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pettingzoo
import pytest
from pettingzoo.test import max_cycles_test, parallel_api_test
from pettingzoo.test.api_test import api_test
from pettingzoo.test.render_test import render_test
from pettingzoo.test.seed_test import parallel_seed_test, seed_test
from pettingzoo.test.state_test import state_test

import mpe2  # noqa: F401 - register environments

all_envs = [
    "mpe/collect_treasure-v1",
    "mpe/simple_adversary-v3",
    "mpe/simple_crypto-v3",
    "mpe/simple_formation-v2",
    "mpe/simple_line-v2",
    "mpe/simple_push-v3",
    "mpe/simple_reference-v3",
    "mpe/simple_speaker_listener-v4",
    "mpe/simple_spread-v4",
    "mpe/simple_tag-v4",
    "mpe/simple-v3",
    "mpe/simple_world_comm-v3",
]

partial_obs_envs = [
    # simple_tag: N nearest agents + landmarks (fewer than actual → zero-padding)
    [
        "mpe/simple_tag-v4",
        dict(
            num_good=1,
            num_adversaries=3,
            num_obstacles=2,
            num_agent_neighbors=2,
            num_landmark_neighbors=1,
            max_cycles=50,
        ),
    ],
    # simple_tag: more neighbors than agents/landmarks → no padding needed
    [
        "mpe/simple_tag-v4",
        dict(
            num_good=1,
            num_adversaries=3,
            num_obstacles=2,
            num_agent_neighbors=100,
            num_landmark_neighbors=100,
            max_cycles=50,
        ),
    ],
    # simple_tag: only agent neighbors limited, landmarks fully visible
    [
        "mpe/simple_tag-v4",
        dict(
            num_good=2,
            num_adversaries=4,
            num_obstacles=3,
            num_agent_neighbors=2,
            max_cycles=50,
        ),
    ],
    # simple_tag: continuous actions with PO
    [
        "mpe/simple_tag-v4",
        dict(
            num_good=1,
            num_adversaries=3,
            num_obstacles=2,
            num_agent_neighbors=2,
            num_landmark_neighbors=1,
            continuous_actions=True,
            max_cycles=50,
        ),
    ],
    # simple_spread: N nearest agents + landmarks with communication filtering
    [
        "mpe/simple_spread-v4",
        dict(N=5, num_agent_neighbors=2, num_landmark_neighbors=2, max_cycles=50),
    ],
    # simple_spread: only landmark neighbors limited
    [
        "mpe/simple_spread-v4",
        dict(N=4, num_landmark_neighbors=2, max_cycles=50),
    ],
    # simple_spread: continuous actions with PO
    [
        "mpe/simple_spread-v4",
        dict(
            N=5,
            num_agent_neighbors=2,
            num_landmark_neighbors=2,
            continuous_actions=True,
            max_cycles=50,
        ),
    ],
    # simple_spread: more neighbors than exist → no padding needed (graceful)
    [
        "mpe/simple_spread-v4",
        dict(N=3, num_agent_neighbors=100, num_landmark_neighbors=100, max_cycles=50),
    ],
    # simple_adversary: PO with disclaimer (solvability not guaranteed)
    [
        "mpe/simple_adversary-v3",
        dict(N=2, num_agent_neighbors=2, num_landmark_neighbors=1, max_cycles=50),
    ],
    # simple_adversary: only agent neighbors limited
    [
        "mpe/simple_adversary-v3",
        dict(N=3, num_agent_neighbors=2, max_cycles=50),
    ],
    # Masked k-NN keeps full-sized, stable entity slots.
    [
        "mpe/simple_spread-v4",
        dict(
            N=4,
            num_agent_neighbors=2,
            num_landmark_neighbors=2,
            knn_mode="masked",
            max_cycles=50,
        ),
    ],
    # Radius-only PO uses full-capacity compact slots.
    [
        "mpe/simple_tag-v4",
        dict(
            num_good=2,
            num_adversaries=3,
            num_obstacles=2,
            radius=0.75,
            max_cycles=50,
        ),
    ],
    # Radius filtering composes with k-NN caps and masked slots.
    [
        "mpe/simple_adversary-v3",
        dict(
            N=3,
            num_agent_neighbors=2,
            num_landmark_neighbors=2,
            radius=1.0,
            knn_mode="masked",
            max_cycles=50,
        ),
    ],
    # Collect Treasure: typed agents/treasures remain aligned in compact PO.
    [
        "mpe/collect_treasure-v1",
        dict(
            num_collectors=4,
            num_deposits=2,
            num_treasures=4,
            num_agent_neighbors=2,
            num_landmark_neighbors=2,
            radius=1.0,
            max_cycles=50,
        ),
    ],
    # Simple Push: positions and landmark colors are filtered together.
    [
        "mpe/simple_push-v3",
        dict(
            num_agent_neighbors=1,
            num_landmark_neighbors=1,
            radius=1.0,
            knn_mode="masked",
            max_cycles=50,
        ),
    ],
    # World Comm composes distance filtering with forest occlusion.
    [
        "mpe/simple_world_comm-v3",
        dict(
            num_agent_neighbors=3,
            num_landmark_neighbors=3,
            radius=1.0,
            max_cycles=50,
        ),
    ],
    [
        "mpe/simple_world_comm-v3",
        dict(
            num_agent_neighbors=3,
            num_landmark_neighbors=3,
            radius=1.0,
            knn_mode="masked",
            max_cycles=50,
        ),
    ],
]

parameterized_envs = [
    ["mpe/collect_treasure-v1", dict(max_cycles=50)],
    [
        "mpe/collect_treasure-v1",
        dict(num_collectors=4, num_deposits=2, num_treasures=4, max_cycles=50),
    ],
    [
        "mpe/collect_treasure-v1",
        dict(continuous_actions=True, max_cycles=50),
    ],
    [
        "mpe/collect_treasure-v1",
        dict(
            num_collectors=3,
            num_deposits=1,
            num_treasures=3,
            continuous_actions=True,
            max_cycles=50,
        ),
    ],
    ["mpe/simple-v3", dict(max_cycles=50)],
    ["mpe/simple-v3", dict(continuous_actions=True, max_cycles=50)],
    ["mpe/simple_push-v3", dict(max_cycles=50)],
    [
        "mpe/simple_push-v3",
        dict(continuous_actions=True, max_cycles=50),
    ],
    ["mpe/simple_crypto-v3", dict(max_cycles=50)],
    [
        "mpe/simple_crypto-v3",
        dict(continuous_actions=True, max_cycles=50),
    ],
    ["mpe/simple_speaker_listener-v4", dict(max_cycles=50)],
    [
        "mpe/simple_speaker_listener-v4",
        dict(continuous_actions=True, max_cycles=50),
    ],
    ["mpe/simple_adversary-v3", dict(N=4, max_cycles=50)],
    [
        "mpe/simple_reference-v3",
        dict(local_ratio=0.2, max_cycles=50),
    ],
    ["mpe/simple_formation-v2", dict(max_cycles=50)],
    ["mpe/simple_formation-v2", dict(N=3, max_cycles=50)],
    ["mpe/simple_formation-v2", dict(N=6, max_cycles=50)],
    ["mpe/simple_formation-v2", dict(N=4, continuous_actions=True, max_cycles=50)],
    ["mpe/simple_formation-v2", dict(N=4, terminate_on_success=True, max_cycles=50)],
    ["mpe/simple_line-v2", dict(max_cycles=50)],
    ["mpe/simple_line-v2", dict(N=3, max_cycles=50)],
    ["mpe/simple_line-v2", dict(N=6, max_cycles=50)],
    ["mpe/simple_line-v2", dict(N=4, continuous_actions=True, max_cycles=50)],
    ["mpe/simple_line-v2", dict(N=4, terminate_on_success=True, max_cycles=50)],
    ["mpe/simple_spread-v4", dict(N=5, max_cycles=50)],
    [
        "mpe/simple_tag-v4",
        dict(num_good=5, num_adversaries=10, num_obstacles=4, max_cycles=50),
    ],
    [
        "mpe/simple_tag-v4",
        dict(num_good=1, num_adversaries=1, num_obstacles=1, max_cycles=50),
    ],
    [
        "mpe/simple_tag-v4",
        dict(
            num_good=5,
            num_adversaries=10,
            num_obstacles=4,
            continuous_actions=True,
            max_cycles=50,
        ),
    ],
    [
        "mpe/simple_tag-v4",
        dict(
            num_good=1,
            num_adversaries=1,
            num_obstacles=1,
            continuous_actions=True,
            max_cycles=50,
        ),
    ],
    [
        "mpe/simple_world_comm-v3",
        dict(
            num_good=5, num_adversaries=10, num_obstacles=4, num_food=3, max_cycles=50
        ),
    ],
    [
        "mpe/simple_world_comm-v3",
        dict(num_good=1, num_adversaries=1, num_obstacles=1, num_food=1, max_cycles=50),
    ],
    [
        "mpe/simple_world_comm-v3",
        dict(
            num_good=5,
            num_adversaries=10,
            num_obstacles=4,
            num_food=3,
            continuous_actions=True,
            max_cycles=50,
        ),
    ],
    [
        "mpe/simple_world_comm-v3",
        dict(
            num_good=1,
            num_adversaries=1,
            num_obstacles=1,
            num_food=1,
            continuous_actions=True,
            max_cycles=50,
        ),
    ],
    [
        "mpe/simple_adversary-v3",
        dict(N=4, continuous_actions=True, max_cycles=50),
    ],
    [
        "mpe/simple_reference-v3",
        dict(local_ratio=0.2, continuous_actions=True, max_cycles=50),
    ],
    [
        "mpe/simple_spread-v4",
        dict(N=5, continuous_actions=True, max_cycles=50),
    ],
]


@pytest.mark.parametrize("env_id", all_envs)
@pytest.mark.parametrize("api", ["aec", "parallel"])
def test_pettingzoo_make(env_id, api):
    env = pettingzoo.make(api, env_id, max_cycles=2)
    try:
        expected_api = pettingzoo.AECEnv if api == "aec" else pettingzoo.ParallelEnv
        assert isinstance(env, expected_api)
        assert env.unwrapped.metadata["name"] == env_id.split("/")[1].replace(
            "-v", "_v"
        )
        assert env.unwrapped.max_cycles == 2
        env.reset(seed=42)
    finally:
        env.close()


@pytest.mark.parametrize("env_id", all_envs)
def test_registry_only(env_id):
    name, version = env_id.split("/")[1].split("-v")
    assert find_spec(f"mpe2.{name}_v{version}") is None
    module = import_module(f"mpe2.{name}.{name}")
    for attr in ("env", "raw_env", "parallel_env"):
        assert not hasattr(module, attr)


@pytest.mark.parametrize("env_id", all_envs)
def test_dynamic_rescaling_defaults_to_true(env_id):
    default_env = pettingzoo.make("aec", env_id, max_cycles=1)
    disabled_env = pettingzoo.make("aec", env_id, max_cycles=1, dynamic_rescaling=False)
    restored_env = pickle.loads(pickle.dumps(disabled_env.unwrapped))

    try:
        assert default_env.unwrapped.dynamic_rescaling is True
        assert disabled_env.unwrapped.dynamic_rescaling is False
        assert restored_env.dynamic_rescaling is False
    finally:
        default_env.close()
        disabled_env.close()
        restored_env.close()


def test_seeded_render_is_deterministic():
    env_a = pettingzoo.make("aec", "mpe/simple_spread-v4", render_mode="rgb_array")
    env_b = pettingzoo.make("aec", "mpe/simple_spread-v4", render_mode="rgb_array")

    try:
        # Simulate different constructor-time random camera ranges. A seeded reset
        # must replace both values with the episode's deterministic initial range.
        env_a.unwrapped.original_cam_range = 0.25
        env_b.unwrapped.original_cam_range = 0.75
        env_a.reset(seed=123)
        env_b.reset(seed=123)

        assert env_a.unwrapped.original_cam_range == pytest.approx(
            env_b.unwrapped.original_cam_range
        )
        assert np.array_equal(env_a.render(), env_b.render())
    finally:
        env_a.close()
        env_b.close()


@pytest.mark.parametrize("api", ["aec", "parallel"])
def test_human_mode_renders_once_per_cycle(api, monkeypatch):
    env = pettingzoo.make(api, "mpe/simple_spread-v4", render_mode="human")
    env.reset(seed=0)
    rendered_steps = []
    monkeypatch.setattr(
        env.unwrapped, "render", lambda: rendered_steps.append(env.unwrapped.steps)
    )

    for _ in range(3):
        if api == "parallel":
            env.step({agent: 0 for agent in env.agents})
        else:
            for _ in env.agents:
                env.step(0)

    assert rendered_steps == [1, 2, 3]
    env.close()


@pytest.mark.parametrize(
    "env_id",
    ["mpe/collect_treasure-v1", "mpe/simple_reference-v3", "mpe/simple_spread-v4"],
)
def test_step_does_not_modify_actions(env_id):
    env = pettingzoo.make("parallel", env_id)
    env.reset(seed=0)
    actions = {agent: np.array(3) for agent in env.agents}

    env.step(actions)

    assert all(action == 3 for action in actions.values())
    env.close()


def test_reused_action_buffer():
    def velocities(reuse):
        env = pettingzoo.make("aec", "mpe/simple_spread-v4", continuous_actions=True)
        env.reset(seed=0)
        buffer = np.zeros(5, dtype=np.float32)
        for direction in (2, 4, 1):
            buffer[:] = 0
            buffer[direction] = 1
            env.step(buffer if reuse else buffer.copy())
        result = [agent.state.p_vel for agent in env.unwrapped.world.agents]
        env.close()
        return np.array(result)

    np.testing.assert_array_equal(velocities(reuse=True), velocities(reuse=False))


@pytest.mark.parametrize(["env_id", "kwargs"], parameterized_envs)
def test_module(env_id, kwargs):
    _env = pettingzoo.make("aec", env_id, **kwargs)
    api_test(_env)
    parallel_api_test(pettingzoo.make("parallel", env_id))
    max_cycles_test(
        SimpleNamespace(
            env=partial(pettingzoo.make, "aec", env_id),
            parallel_env=partial(pettingzoo.make, "parallel", env_id),
        )
    )
    parallel_seed_test(lambda: pettingzoo.make("parallel", env_id, **kwargs), 500)
    seed_test(lambda: pettingzoo.make("aec", env_id, **kwargs), 500)

    render_test(
        lambda render_mode: pettingzoo.make(
            "aec", env_id, render_mode=render_mode, **kwargs
        )
    )
    state_test(pettingzoo.make("aec", env_id), pettingzoo.make("parallel", env_id))


@pytest.mark.parametrize(["env_id", "kwargs"], partial_obs_envs)
def test_partial_observability(env_id, kwargs):
    """Verify that partial-observability configurations satisfy PettingZoo API."""
    _env = pettingzoo.make("aec", env_id, **kwargs)
    api_test(_env)
    parallel_api_test(pettingzoo.make("parallel", env_id, **kwargs))
    seed_test(lambda: pettingzoo.make("aec", env_id, **kwargs), 500)
    parallel_seed_test(lambda: pettingzoo.make("parallel", env_id, **kwargs), 500)
    state_test(
        pettingzoo.make("aec", env_id, **kwargs),
        pettingzoo.make("parallel", env_id, **kwargs),
    )

    _env = pettingzoo.make("aec", env_id, **kwargs)
    _env.reset(seed=0)
    for agent in _env.agents:
        declared_shape = _env.observation_space(agent).shape
        obs = _env.observe(agent)
        assert obs.shape == declared_shape, (
            f"Agent {agent}: declared obs shape {declared_shape} != "
            f"actual shape {obs.shape}"
        )
