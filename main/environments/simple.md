# Simple

![image](_static/videos/mpe2_simple.gif)

This environment is part of the <a href='https://mpe2.farama.org/mpe2/'>MPE2 environments</a>. Please read that page first for general information.

| Import             | `from mpe2 import simple_v3`    |
|--------------------|---------------------------------|
| Actions            | Discrete/Continuous             |
| Parallel API       | Yes                             |
| Manual Control     | No                              |
| Agents             | `agents= [agent_0]`             |
| Agent  Count       | 1                               |
| Action Shape       | (5)                             |
| Action Values      | Discrete(5)/Box(0.0, 1.0, (5,)) |
| Observation Shape  | (4)                             |
| Observation Values | (-inf,inf)                      |
| State Shape        | (4,)                            |
| State Values       | (-inf,inf)                      |

In this environment a single agent sees a landmark position and is rewarded based on how close it gets to the landmark (Euclidean distance). This is not a multiagent environment, and is primarily intended for debugging purposes.

Observation space: `[self_vel, landmark_rel_position]`

## Arguments

```python
simple_v3.env(max_cycles=25, continuous_actions=False, dynamic_rescaling=True)
```

`max_cycles`:  number of frames (a step for each agent) until game terminates

`continuous_actions`: Whether agent action spaces are discrete(default) or continuous

`dynamic_rescaling`: Whether to rescale the size of agents and landmarks based on the screen size

## API

### *class* mpe2.simple.simple.env(\*\*kwargs: Any)

### *class* mpe2.simple.simple.raw_env(max_cycles: int = 25, continuous_actions: bool = False, render_mode: str | None = None, dynamic_rescaling: bool = True, benchmark_data: bool = False)
