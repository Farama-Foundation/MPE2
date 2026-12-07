# Simple World Comm

![image](_static/videos/mpe2_simple_world_comm.gif)

This environment is part of the <a href='https://mpe2.farama.org/mpe2/'>MPE2 environments</a>. Please read that page first for general information.

| Import             | `from mpe2 import simple_world_comm_v3`                                             |
|--------------------|-------------------------------------------------------------------------------------|
| Actions            | Discrete/Continuous                                                                 |
| Parallel API       | Yes                                                                                 |
| Manual Control     | No                                                                                  |
| Agents             | `agents=[leadadversary_0, adversary_0, adversary_1, adversary_2, agent_0, agent_1]` |
| Agent Count        | 6                                                                                   |
| Action Shape       | (5),(20)                                                                            |
| Action Values      | Discrete(5),(20)/Box(0.0, 1.0, (5)), Box(0.0, 1.0, (9))                             |
| Observation Shape  | (28),(34)                                                                           |
| Observation Values | (-inf,inf)                                                                          |
| State Shape        | (192,)                                                                              |
| State Values       | (-inf,inf)                                                                          |

This environment is similar to simple_tag, except there is food (small blue balls) that the good agents are rewarded for being near, there are ‘forests’ that hide agents inside from being seen, and there is a ‘leader adversary’ that can see through forests and communicate with the
other adversaries to help coordinate the chase. By default, there are 2 good agents, 4 adversaries, 1 obstacle, 2 foods, and 2 forests.

In particular, the good agents reward, is -5 for every collision with an adversary, -2 x bound by the `bound` function described in simple_tag, +2 for every collision with a food, and -0.05 x minimum distance to any food. The adversarial agents are rewarded +5 for collisions and -0.1 x minimum
distance to a good agent. s

Good agent observations: `[self_vel, self_pos, landmark_rel_positions, other_agent_rel_positions, self_in_forest, other_agent_velocities]`

Normal adversary observations:`[self_vel, self_pos, landmark_rel_positions, other_agent_rel_positions, other_agent_velocities, self_in_forest, leader_comm]`

Adversary leader observations: `[self_vel, self_pos, landmark_rel_positions, other_agent_rel_positions, other_agent_velocities, self_in_forest, leader_comm]`

In compact mode, filtering landmarks with `num_landmark_neighbors` or `radius` adds a
block of RGB colors immediately after the landmark positions. Filtering agents with
`num_agent_neighbors` or `radius` adds a role block immediately after the agent positions.
Each visible neighbor has a one-hot role vector `[good_agent, adversary, leader]`.
Positions, roles, and velocities share the same nearest-first slot order. Unused slots
contain zeros, and only good agents supply a velocity.

In masked mode, a hidden agent’s position and any associated velocity are zeroed in
the layouts above. Forests can hide agents from ordinary observers. The leader sees
through forests and still uses the configured distance and neighbor limits.

Good agent action space: `[no_action, move_left, move_right, move_down, move_up]`

Normal adversary action space: `[no_action, move_left, move_right, move_down, move_up]`

Adversary leader discrete action space: `[say_0, say_1, say_2, say_3] X [no_action, move_left, move_right, move_down, move_up]`

Where X is the Cartesian product (giving a total action space of 20).

Adversary leader continuous action space: `[no_action, move_left, move_right, move_down, move_up, say_0, say_1, say_2, say_3]`

## Arguments

```python
simple_world_comm_v3.env(num_good=2, num_adversaries=4, num_obstacles=1,
                num_food=2, max_cycles=25, num_forests=2, continuous_actions=False,
                dynamic_rescaling=True, num_agent_neighbors=None,
                num_landmark_neighbors=None, radius=None, knn_mode="compact")
```

`num_good`:  number of good agents

`num_adversaries`:  number of adversaries

`num_obstacles`:  number of obstacles

`num_food`:  number of food locations that good agents are rewarded at

`max_cycles`:  number of frames (a step for each agent) until game terminates

`num_forests`: number of forests that can hide agents inside from being seen

`continuous_actions`: Whether agent action spaces are discrete(default) or continuous

`dynamic_rescaling`: Whether to rescale the size of agents and landmarks based on the screen size

`num_agent_neighbors`: Optional nearest-agent cap, composed with the environment’s existing
forest occlusion. Forest-hidden agents do not consume the cap.

`num_landmark_neighbors`: Optional nearest-landmark cap across obstacles, food, and forests.

`radius`: Optional shared sensing radius for agents and landmarks, applied before the caps.

`knn_mode`: `"compact"` (default) stores visible entities nearest-first and adds landmark
color/type features and agent role features; `"masked"` preserves stable full slots and
zeros entities hidden by range, k, or forest occlusion. Adversaries receive the leader’s communication at any distance.

## API

### *class* mpe2.simple_world_comm.simple_world_comm.env(\*\*kwargs: Any)

### *class* mpe2.simple_world_comm.simple_world_comm.raw_env(num_good: int = 2, num_adversaries: int = 4, num_obstacles: int = 1, num_food: int = 2, max_cycles: int = 25, num_forests: int = 2, continuous_actions: bool = False, render_mode: str | None = None, dynamic_rescaling: bool = True, benchmark_data: bool = False, num_agent_neighbors: int | None = None, num_landmark_neighbors: int | None = None, radius: float | None = None, knn_mode: Literal['compact', 'masked'] = 'compact')
