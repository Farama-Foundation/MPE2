# Simple Speaker Listener

![image](_static/videos/mpe2_simple_speaker_listener.gif)

This environment is part of the <a href='https://mpe2.farama.org/mpe2/'>MPE2 environments</a>. Please read that page first for general information.

| Environment ID     | `mpe/simple_speaker_listener-v4`                       |
|--------------------|--------------------------------------------------------|
| Actions            | Discrete/Continuous                                    |
| Parallel API       | Yes                                                    |
| Manual Control     | No                                                     |
| Agents             | `agents=[speaker_0, listener_0]`                       |
| Agent Count        | 2                                                      |
| Action Shape       | (3),(5)                                                |
| Action Values      | Discrete(3),(5)/Box(0.0, 1.0, (3)), Box(0.0, 1.0, (5)) |
| Observation Shape  | (3),(11)                                               |
| Observation Values | (-inf,inf)                                             |
| State Shape        | (14,)                                                  |
| State Values       | (-inf,inf)                                             |

This environment is similar to simple_reference, except that one agent is the ‘speaker’ (gray) and can speak but cannot move, while the other agent is the listener (cannot speak, but must navigate to correct landmark).

Speaker observation space: `[goal_landmark_color]`

Listener observation space: `[self_vel, all_landmark_rel_positions, communication]`

Speaker action space: `[say_0, say_1, say_2]`

Listener action space: `[no_action, move_left, move_right, move_down, move_up]`

## Arguments

```python
import mpe2
import pettingzoo

env = pettingzoo.make(
    "aec",
    "mpe/simple_speaker_listener-v4",
    max_cycles=25,
    continuous_actions=False,
    dynamic_rescaling=True,
)
```

`max_cycles`:  number of frames (a step for each agent) until game terminates

`continuous_actions`: Whether agent action spaces are discrete(default) or continuous

`dynamic_rescaling`: Whether to rescale the size of agents and landmarks based on the screen size

## API

Use `"aec"` for one agent at a time or `"parallel"` for simultaneous actions.
Both APIs accept the options above. See the [AEC](https://pettingzoo.farama.org/api/aec/)
and [Parallel](https://pettingzoo.farama.org/api/parallel/) references for the
interaction methods.
