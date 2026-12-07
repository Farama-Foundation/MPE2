# Simple Formation

![image](_static/videos/mpe2_simple_formation.gif)

This environment is part of the <a href='https://mpe2.farama.org/mpe2/'>MPE2 environments</a>. Please read that page first for general information.

| Import             | `from mpe2 import simple_formation_v2`   |
|--------------------|------------------------------------------|
| Actions            | Discrete/Continuous                      |
| Parallel API       | Yes                                      |
| Manual Control     | No                                       |
| Agents             | `agents= [agent_0, ..., agent_N-1]`      |
| Agent  Count       | N                                        |
| Action Shape       | (5)                                      |
| Action Values      | Discrete(5)/Box(0.0, 1.0, (5))           |
| Observation Shape  | (6)                                      |
| Observation Values | (-inf, inf)                              |

N agents must arrange themselves in a circle of radius 0.5 around a central landmark.
At each step the ideal circular positions are anchored to the agent with the smallest
angle from horizontal, and agents are assigned to positions via bipartite matching
(Hungarian algorithm). The shared reward is the negative mean distance from assigned
target positions, clipped to [0, 2].

Agent observations: `[self_vel, self_pos, landmark_rel_pos]`

Agent action space: `[no_action, move_left, move_right, move_down, move_up]`

## Arguments

```python
simple_formation_v2.env(N=4, max_cycles=25, continuous_actions=False, dynamic_rescaling=True, terminate_on_success=False)
```

`N`: number of agents

`max_cycles`: number of frames until the episode terminates

`continuous_actions`: whether action spaces are discrete (default) or continuous

`dynamic_rescaling`: whether to rescale the size of agents and landmarks based on the screen size

`terminate_on_success`: when True, the episode ends as soon as every agent is within
0.05 units of its assigned target position.

## Episode-end version change

`simple_formation_v2` reports success on the final allowed cycle as termination,
not truncation. `simple_formation_v1` gave the time limit precedence.
With `terminate_on_success=False`, the time-limit behavior is unchanged.

## API

### *class* mpe2.simple_formation.simple_formation.env(\*\*kwargs: Any)

### *class* mpe2.simple_formation.simple_formation.raw_env(N: int = 4, max_cycles: int = 25, continuous_actions: bool = False, render_mode: str | None = None, dynamic_rescaling: bool = True, benchmark_data: bool = False, terminate_on_success: bool = False)
