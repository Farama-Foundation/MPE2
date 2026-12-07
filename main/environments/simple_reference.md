# Simple Reference

![image](_static/videos/mpe2_simple_reference.gif)

This environment is part of the <a href='https://mpe2.farama.org/mpe2/'>MPE2 environments</a>. Please read that page first for general information.

| Import             | `from mpe2 import simple_reference_v3`   |
|--------------------|------------------------------------------|
| Actions            | Discrete/Continuous                      |
| Parallel API       | Yes                                      |
| Manual Control     | No                                       |
| Agents             | `agents= [agent_0, agent_1]`             |
| Agent Count        | 2                                        |
| Action Shape       | (50)                                     |
| Action Values      | Discrete(50)/Box(0.0, 1.0, (15))         |
| Observation Shape  | (21),(21)                                |
| Observation Values | (-inf,inf)                               |
| State Shape        | (42,)                                    |
| State Values       | (-inf,inf)                               |

This environment has 2 agents and 3 landmarks of different colors. Each agent wants to get closer to their target landmark, which is known only by the other agents. Both agents are simultaneous speakers and listeners.

Locally, the agents are rewarded by their distance to their target landmark. Globally, all agents are rewarded by the average distance of all the agents to their respective landmarks. The relative weight of these rewards is controlled by the `local_ratio` parameter.

Agent observation space: `[self_vel, all_landmark_rel_positions, goal_landmark_color, communication]`

Agent discrete action space: `[say_0, say_1, say_2, say_3, say_4, say_5, say_6, say_7, say_8, say_9] X [no_action, move_left, move_right, move_down, move_up]`

Where X is the Cartesian product (giving a total action space of 50).

Agent continuous action space: `[no_action, move_left, move_right, move_down, move_up, say_0, say_1, say_2, say_3, say_4, say_5, say_6, say_7, say_8, say_9]`

## Arguments

```python
simple_reference_v3.env(local_ratio=0.5, max_cycles=25, continuous_actions=False, dynamic_rescaling=True)
```

`local_ratio`:  Weight applied to local reward and global reward. Global reward weight will always be 1 - local reward weight.

`max_cycles`:  number of frames (a step for each agent) until game terminates

`continuous_actions`: Whether agent action spaces are discrete(default) or continuous

`dynamic_rescaling`: Whether to rescale the size of agents and landmarks based on the screen size

## API

### *class* mpe2.simple_reference.simple_reference.env(\*\*kwargs: Any)

### *class* mpe2.simple_reference.simple_reference.raw_env(local_ratio: float = 0.5, max_cycles: int = 25, continuous_actions: bool = False, render_mode: str | None = None, dynamic_rescaling: bool = True, benchmark_data: bool = False)
