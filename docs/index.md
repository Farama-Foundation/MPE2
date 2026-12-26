---
hide-toc: true
firstpage:
lastpage:
---

```{project-logo} _static/img/mpe2-text-transparent.png
:alt: MPE2 Logo
:class: farama-black-logo-invert
```

```{project-heading}
Multi-agent environments for studying communication, cooperation, and competition.
```

```{figure} _static/img/mpe-simple-tag.gif
   :alt: GIF for MPE2 simple_tag environment
   :width: 300
```

Multi Particle Environments 2 (MPE2) is a collection of environments where particle agents can (sometimes) move, communicate, see each other, push each other around, and interact with fixed landmarks.

These environments are originally from [OpenAI’s MPE codebase](https://github.com/openai/multiagent-particle-envs), with several minor fixes, mostly related to making the action space discrete by default, making the rewards consistent and cleaning up the observation space of certain environments. MPE2 additionally includes 3 new environments.

## Installation

The unique dependencies for this set of environments can be installed via:

```bash
pip install mpe2
```


## Example

To launch a {doc}`Simple Push <environments/simple_push>` environment with random agents:

```{code-block} python

import mpe2
import pettingzoo

env = pettingzoo.make("aec", "mpe/simple_push-v3", render_mode="human")
env.reset(seed=42)

for agent in env.agent_iter():
    observation, reward, termination, truncation, info = env.last()

    if termination or truncation:
        action = None
    else:
        # this is where you would insert your policy
        action = env.action_space(agent).sample()

    env.step(action)

env.close()
```

MPE2 requires PettingZoo 1.27 or later. Import `mpe2` to register all 12
environments. Replace versioned module imports and direct constructors with
`pettingzoo.make`. Choose `"aec"` for one agent at a time or `"parallel"`
for simultaneous actions. Pass the same environment options by keyword.

```python
import mpe2
import pettingzoo

env = pettingzoo.make("aec", "mpe/simple_push-v3", max_cycles=50)
parallel_env = pettingzoo.make("parallel", "mpe/simple_push-v3", max_cycles=50)
```


## Citation

The MPE environments were originally described in the following work:

```
@article{mordatch2017emergence,
  title={Emergence of Grounded Compositional Language in Multi-Agent Populations},
  author={Mordatch, Igor and Abbeel, Pieter},
  journal={arXiv preprint arXiv:1703.04908},
  year={2017}
}
```

But were first released as a part of this work:

```
@article{lowe2017multi,
  title={Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments},
  author={Lowe, Ryan and Wu, Yi and Tamar, Aviv and Harb, Jean and Abbeel, Pieter and Mordatch, Igor},
  journal={Neural Information Processing Systems (NIPS)},
  year={2017}
}
```

Please cite one or both of these if you use these environments in your research.


```{toctree}
:hidden:
:caption: Introduction

mpe2
```

```{toctree}
:hidden:
:caption: Environments

environments/simple
environments/simple_adversary
environments/simple_crypto
environments/simple_formation
environments/simple_line
environments/simple_push
environments/simple_reference
environments/simple_speaker_listener
environments/simple_spread
environments/simple_tag
environments/simple_world_comm
environments/collect_treasure
```


```{toctree}
:hidden:
:caption: Development

release_notes/index
GitHub <https://github.com/Farama-Foundation/MPE2>
Contribute to the Docs <https://github.com/Farama-Foundation/MPE2/blob/main/docs/README.md>
Farama Discord <https://discord.gg/PfR7a79FpQ>
```
