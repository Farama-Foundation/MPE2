# noqa: D212, D415
"""
# Simple Adversary

This environment is part of the <a href='https://mpe2.farama.org/mpe2/'>MPE2 environments</a>. Please read that page first for general information.

| Environment ID     | `mpe/simple_adversary-v3` |
|--------------------|--------------------------------------------------|
| Actions            | Discrete/Continuous                              |
| Parallel API       | Yes                                              |
| Manual Control     | No                                               |
| Agents             | `agents= [adversary_0, agent_0,agent_1]`         |
| Agent  Count       | 3                                                |
| Action Shape       | (5)                                              |
| Action Values      | Discrete(5)/Box(0.0, 1.0, (5))                   |
| Observation Shape  | (8),(10)                                         |
| Observation Values | (-inf,inf)                                       |
| State Shape        | (28,)                                            |
| State Values       | (-inf,inf)                                       |


In this environment, there is 1 adversary (red), N good agents (green), N landmarks (default N=2). By default, all agents observe the positions of landmarks and other agents. One landmark is the 'target landmark' (colored green). Good agents are rewarded based on how close the closest one of them is to the
target landmark, but negatively rewarded based on how close the adversary is to the target landmark. The adversary is rewarded based on distance to the target, but it doesn't know which landmark is the target landmark. All rewards are unscaled Euclidean distance (see main MPE documentation for
average distance). This means good agents have to learn to 'split up' and cover all landmarks to deceive the adversary.

Agent observation space: `[goal_rel_position, landmark_rel_position, other_agent_rel_positions]`

Adversary observation space: `[landmark_rel_position, other_agents_rel_positions]`

Agent action space: `[no_action, move_left, move_right, move_down, move_up]`

Adversary action space: `[no_action, move_left, move_right, move_down, move_up]`

### Arguments

``` python
import mpe2
import pettingzoo

env = pettingzoo.make(
    "aec",
    "mpe/simple_adversary-v3",
    N=2,
    max_cycles=25,
    continuous_actions=False,
    dynamic_rescaling=True,
    num_agent_neighbors=None,
    num_landmark_neighbors=None,
    radius=None,
    knn_mode="compact",
)
```

`N`:  number of good agents and landmarks

`max_cycles`:  number of frames (a step for each agent) until game terminates

`continuous_actions`: Whether agent action spaces are discrete(default) or continuous

`dynamic_rescaling`: Whether to rescale the size of agents and landmarks based on the screen size

`num_agent_neighbors`: **Partial observability.** Maximum number of *other agents* each agent
observes, selected by Euclidean distance (nearest first).  Observation slots beyond the
available count are zero-padded so the observation shape remains fixed.
``None`` (default) disables the k cap; when `radius` is also ``None``, all agents are
observable.

```{warning}
**Solvability under PO is not guaranteed for simple_adversary.**
The core task requires good agents to *split up* and cover all N
landmarks simultaneously to confuse the adversary.  Under tight PO
constraints good agents may not observe every landmark or every
other good agent, making coordinated coverage much harder or
impossible.  Investigation and task-specific tuning are recommended
before applying PO to this environment.
```

`num_landmark_neighbors`: **Partial observability.** Maximum number of *landmarks* each agent
observes, selected by Euclidean distance (nearest first).  Zero-padded to a fixed size.
Note: the goal landmark relative position is *always* included in good agents' observations
regardless of this setting (it is private, 2-D information, not a positional slot).
``None`` (default) disables the k cap; when `radius` is also ``None``, all landmarks are
observable.

`radius`: Optional shared observation radius for agents and landmarks. Entities outside the
radius are hidden before applying the optional nearest-neighbour caps. ``None`` (default)
disables radius filtering. The private goal position remains visible to good agents.

`knn_mode`: Representation used after visibility filtering. ``"compact"`` (default) places
visible entities in nearest-first slots and pads unused slots. ``"masked"`` retains the full
observation's stable entity slots and size, replacing unobserved entities with zeros.

"""

from __future__ import annotations

import numpy as np
from gymnasium.utils import EzPickle
from pettingzoo.utils.conversions import parallel_wrapper_fn

from mpe2._mpe_utils.core import Agent, Landmark, World, _require_initialized
from mpe2._mpe_utils.partial_observability import (
    KNNMode,
    padded_relative_positions,
    validate_partial_observability,
)
from mpe2._mpe_utils.scenario import BaseScenario
from mpe2._mpe_utils.simple_env import SimpleEnv, make_env


class _RawEnv(SimpleEnv, EzPickle):
    def __init__(
        self,
        N: int = 2,
        max_cycles: int = 25,
        continuous_actions: bool = False,
        render_mode: str | None = None,
        dynamic_rescaling: bool = True,
        benchmark_data: bool = False,
        num_agent_neighbors: int | None = None,
        num_landmark_neighbors: int | None = None,
        radius: float | None = None,
        knn_mode: KNNMode = "compact",
    ) -> None:
        validate_partial_observability(
            num_agent_neighbors,
            num_landmark_neighbors,
            radius,
            knn_mode,
        )
        EzPickle.__init__(
            self,
            N=N,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions,
            render_mode=render_mode,
            dynamic_rescaling=dynamic_rescaling,
            benchmark_data=benchmark_data,
            num_agent_neighbors=num_agent_neighbors,
            num_landmark_neighbors=num_landmark_neighbors,
            radius=radius,
            knn_mode=knn_mode,
        )
        scenario = Scenario(
            num_agent_neighbors=num_agent_neighbors,
            num_landmark_neighbors=num_landmark_neighbors,
            radius=radius,
            knn_mode=knn_mode,
        )
        world = scenario.make_world(N)
        SimpleEnv.__init__(
            self,
            scenario=scenario,
            world=world,
            render_mode=render_mode,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions,
            dynamic_rescaling=dynamic_rescaling,
            benchmark_data=benchmark_data,
        )
        self.metadata["name"] = "simple_adversary_v3"


_make_aec = make_env(_RawEnv)
_make_parallel = parallel_wrapper_fn(_make_aec)


class ExtendedAgent(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.adversary: bool = False
        self._goal_a: Landmark | None = None

    @property
    def goal_a(self) -> Landmark:
        return _require_initialized(self._goal_a, "ExtendedAgent.goal_a")

    @goal_a.setter
    def goal_a(self, value: Landmark | None) -> None:
        self._goal_a = value


class ExtendedWorld(World):
    def __init__(self) -> None:
        super().__init__()
        self.agents: list[ExtendedAgent] = []
        self.num_agents: int = 0


class Scenario(BaseScenario):
    def __init__(
        self,
        num_agent_neighbors: int | None = None,
        num_landmark_neighbors: int | None = None,
        radius: float | None = None,
        knn_mode: KNNMode = "compact",
    ) -> None:
        self.num_agent_neighbors = num_agent_neighbors
        self.num_landmark_neighbors = num_landmark_neighbors
        self.radius = radius
        self.knn_mode: KNNMode = knn_mode

    def make_world(self, N: int = 2) -> ExtendedWorld:
        world = ExtendedWorld()
        # set any world properties first
        world.dim_c = 2
        num_agents = N + 1
        world.num_agents = num_agents
        num_adversaries = 1
        num_landmarks = num_agents - 1
        # add agents
        world.agents = [ExtendedAgent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.adversary = True if i < num_adversaries else False
            base_name = "adversary" if agent.adversary else "agent"
            base_index = i if i < num_adversaries else i - num_adversaries
            agent.name = f"{base_name}_{base_index}"
            agent.collide = False
            agent.silent = True
            agent.size = 0.15
        # add landmarks
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = "landmark %d" % i
            landmark.collide = False
            landmark.movable = False
            landmark.size = 0.08
        return world

    def reset_world(self, world: ExtendedWorld, np_random: np.random.Generator) -> None:
        # random properties for agents
        world.agents[0].color = np.array([0.85, 0.35, 0.35])
        for i in range(1, world.num_agents):
            world.agents[i].color = np.array([0.35, 0.35, 0.85])
        # random properties for landmarks
        for i, landmark in enumerate(world.landmarks):
            landmark.color = np.array([0.15, 0.15, 0.15])
        # set goal landmark
        goal = world.landmarks[int(np_random.integers(len(world.landmarks)))]
        goal.color = np.array([0.15, 0.65, 0.15])
        for agent in world.agents:
            agent.goal_a = goal
        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = np_random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, landmark in enumerate(world.landmarks):
            landmark.state.p_pos = np_random.uniform(-1, +1, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)

    def benchmark_data(
        self, agent: ExtendedAgent, world: ExtendedWorld
    ) -> float | tuple[float, ...]:
        # returns data for benchmarking purposes
        if agent.adversary:
            return np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos))
        else:
            dists = []
            for lm in world.landmarks:
                dists.append(np.sum(np.square(agent.state.p_pos - lm.state.p_pos)))
            dists.append(
                np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos))
            )
            return tuple(dists)

    # return all agents that are not adversaries
    def good_agents(self, world: ExtendedWorld) -> list[ExtendedAgent]:
        return [agent for agent in world.agents if not agent.adversary]

    # return all adversarial agents
    def adversaries(self, world: ExtendedWorld) -> list[ExtendedAgent]:
        return [agent for agent in world.agents if agent.adversary]

    def reward(self, agent: ExtendedAgent, world: ExtendedWorld) -> float:
        # Agents are rewarded based on minimum agent distance to each landmark
        return (
            self.adversary_reward(agent, world)
            if agent.adversary
            else self.agent_reward(agent, world)
        )

    def agent_reward(self, agent: ExtendedAgent, world: ExtendedWorld) -> float:
        # Rewarded based on how close any good agent is to the goal landmark, and how far the adversary is from it
        shaped_reward = True
        shaped_adv_reward = True

        # Calculate negative reward for adversary
        adversary_agents = self.adversaries(world)
        if shaped_adv_reward:  # distance-based adversary reward
            adv_rew = sum(
                np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                for a in adversary_agents
            )
        else:  # proximity-based adversary reward (binary)
            adv_rew = 0
            for a in adversary_agents:
                if (
                    np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                    < 2 * a.goal_a.size
                ):
                    adv_rew -= 5

        # Calculate positive reward for agents
        good_agents = self.good_agents(world)
        if shaped_reward:  # distance-based agent reward
            pos_rew = -min(
                np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                for a in good_agents
            )
        else:  # proximity-based agent reward (binary)
            pos_rew = 0
            if (
                min(
                    np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                    for a in good_agents
                )
                < 2 * agent.goal_a.size
            ):
                pos_rew += 5
            pos_rew -= min(
                np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                for a in good_agents
            )
        return pos_rew + adv_rew

    def adversary_reward(self, agent: ExtendedAgent, world: ExtendedWorld) -> float:
        # Rewarded based on proximity to the goal landmark
        shaped_reward = True
        if shaped_reward:  # distance-based reward
            return -np.sqrt(
                np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos))
            )
        else:  # proximity-based reward (binary)
            adv_rew = 0
            if (
                np.sqrt(np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos)))
                < 2 * agent.goal_a.size
            ):
                adv_rew += 5
            return adv_rew

    def observation(self, agent: ExtendedAgent, world: ExtendedWorld) -> np.ndarray:
        """Return the observation vector for *agent*.

        Good-agent structure:
            ``[goal_rel_pos, landmark_positions, other_agent_positions]``

            * ``goal_rel_pos``       – relative position of the goal landmark
              (always included; this is private information regardless of PO).
            * ``landmark_positions`` – relative positions of observed landmarks.
            * ``other_agent_pos``    – relative positions of observed other agents.

        Adversary structure:
            ``[landmark_positions, other_agent_positions]``

            The adversary does not know which landmark is the goal.

        Full observability (``num_*_neighbors=None`` and ``radius=None``, default):
            Both teams observe the positions of all landmarks and other agents.

        Partial observability:
            Visibility is filtered by radius and/or the N nearest entities.
            Compact slots are nearest-first; masked slots retain the full
            entity layout. Unobserved slots are zeroed in either mode. The
            goal relative position (good agents only) is *always* included.

        .. warning::
            simple_adversary may **not be solvable** under strict PO
            constraints.  Good agents must collectively cover all N landmarks
            to confuse the adversary; with limited landmark/agent visibility
            this coordination becomes much harder.  See docstring for
            details.
        """
        others = [other for other in world.agents if other is not agent]

        # Landmarks
        entity_pos = padded_relative_positions(
            agent,
            world.landmarks,
            self.num_landmark_neighbors,
            radius=self.radius,
            knn_mode=self.knn_mode,
        )

        # Other agents
        other_pos = padded_relative_positions(
            agent,
            others,
            self.num_agent_neighbors,
            radius=self.radius,
            knn_mode=self.knn_mode,
        )

        if not agent.adversary:
            # Goal position is always observable by good agents (private info).
            return np.concatenate(
                [agent.goal_a.state.p_pos - agent.state.p_pos] + entity_pos + other_pos
            )
        else:
            return np.concatenate(entity_pos + other_pos)
