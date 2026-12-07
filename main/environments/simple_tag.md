# Simple Tag

![image](_static/videos/mpe2_simple_tag.gif)

This environment is part of the <a href='https://mpe2.farama.org/mpe2/'>MPE2 environments</a>. Please read that page first for general information.

| Import             | `from mpe2 import simple_tag_v4`                           |
|--------------------|------------------------------------------------------------|
| Actions            | Discrete/Continuous                                        |
| Parallel API       | Yes                                                        |
| Manual Control     | No                                                         |
| Agents             | `agents= [adversary_0, adversary_1, adversary_2, agent_0]` |
| Agent Count        | 4                                                          |
| Action Shape       | (5)                                                        |
| Action Values      | Discrete(5)/Box(0.0, 1.0, (5))                             |
| Observation Shape  | (14),(16)                                                  |
| Observation Values | (-inf,inf)                                                 |
| State Shape        | (62,)                                                      |
| State Values       | (-inf,inf)                                                 |

This is a predator-prey environment. Good agents (green) are faster and receive a negative reward for being hit by adversaries (red) (-10 for each collision). Adversaries are slower and are rewarded for hitting good agents (+10 for each collision). Obstacles (large black circles) block the way. By
default, there is 1 good agent, 3 adversaries and 2 obstacles.

So that good agents don’t run to infinity, they are also penalized for exiting the area by the following function:

```python
def bound(x):
      if x < 0.9:
          return 0
      if x < 1.0:
          return (x - 0.9) * 10
      return min(np.exp(2 * x - 2), 10)
```

Agent and adversary observations: `[self_vel, self_pos, landmark_rel_positions, other_agent_rel_positions, other_agent_velocities]`

Agent and adversary action space: `[no_action, move_left, move_right, move_down, move_up]`

## Arguments

```python
simple_tag_v4.env(num_good=1, num_adversaries=3, num_obstacles=2, max_cycles=25, continuous_actions=False, dynamic_rescaling=True, curriculum=False, num_agent_neighbors=None, num_landmark_neighbors=None, radius=None, knn_mode="compact")
```

`num_good`:  number of good agents

`num_adversaries`:  number of adversaries

`num_obstacles`:  number of obstacles

`max_cycles`:  number of frames (a step for each agent) until game terminates

`continuous_actions`: Whether agent action spaces are discrete(default) or continuous

`dynamic_rescaling`: Whether to rescale the size of agents and landmarks based on the screen size

`curriculum`: Whether to enable curriculum learning mode. When enabled, prey (good agents) start
slow and become faster as stages advance, making them progressively harder to catch. Use
`env.unwrapped.advance_curriculum()` to move to the next stage, or
`env.unwrapped.set_curriculum_stage(n)` to jump to a specific stage. Stage changes take effect
on the next `env.reset()`.

`num_agent_neighbors`: **Partial observability.** Maximum number of *other agents* each agent
observes, selected by Euclidean distance (nearest first).  Observation slots beyond the
available count are zero-padded so the observation shape remains fixed. `None` (default)
disables the k cap; when `radius` is also `None`, all agents are observable.
With compact agent filtering, every neighbor slot has a velocity pair. Only visible good
agents supply a velocity. Adversary and unused slots contain zeros. In masked mode, the
velocity block has one pair per other good agent, with zeros for hidden good agents.

`num_landmark_neighbors`: **Partial observability.** Maximum number of *landmarks* (obstacles)
each agent observes, selected by Euclidean distance (nearest first).  Zero-padded to a fixed
size when fewer landmarks are available. `None` (default) disables the k cap; when `radius`
is also `None`, all landmarks are observable.

`radius`: Optional shared observation radius for agents and landmarks. Entities outside the
radius are hidden before applying the optional nearest-neighbour caps. `None` (default)
disables radius filtering.

`knn_mode`: Representation used after visibility filtering. `"compact"` (default) places
visible entities in nearest-first slots and pads unused slots. `"masked"` retains the full
observation’s stable entity slots and size, replacing unobserved entities with zeros.

Curriculum stages (prey max_speed / accel as fraction of full speed 1.3 / 4.0):

- Stage 0: 50% speed — prey is slow and easy to catch.
- Stage 1: 75% speed — prey moves at moderate pace.
- Stage 2: 100% speed — prey moves at full speed (normal game difficulty).

To scale the number of agents across stages, recreate the environment with updated `num_good` /
`num_adversaries` values and reset the curriculum stage accordingly.

`terminate_on_success`: When `True`, the episode terminates as soon as every good agent is
simultaneously caught (colliding with at least one adversary).

## Episode-end version change

`simple_tag_v4` reports success on the final allowed cycle as termination,
not truncation. `simple_tag_v3` gave the time limit precedence.
With `terminate_on_success=False`, the time-limit behavior is unchanged.

## API

### *class* mpe2.simple_tag.simple_tag.env(\*\*kwargs: Any)

### *class* mpe2.simple_tag.simple_tag.raw_env(num_good: int = 1, num_adversaries: int = 3, num_obstacles: int = 2, max_cycles: int = 25, continuous_actions: bool = False, render_mode: str | None = None, dynamic_rescaling: bool = True, benchmark_data: bool = False, curriculum: bool = False, terminate_on_success: bool = False, num_agent_neighbors: int | None = None, num_landmark_neighbors: int | None = None, radius: float | None = None, knn_mode: Literal['compact', 'masked'] = 'compact')

#### advance_curriculum() → None

Advance to the next curriculum stage. Takes effect on the next env.reset().

#### *property* curriculum_stage *: int*

Current curriculum stage (0-indexed). Only meaningful when curriculum=True.

#### set_curriculum_stage(stage: int) → None

Jump to a specific curriculum stage (0-indexed, clamped to valid range). Takes effect on the next env.reset().
