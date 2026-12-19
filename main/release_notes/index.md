# Release Notes

## MPE2 v1.2.0

*Released on 2026-11-24 - [GitHub](https://github.com/Farama-Foundation/MPE2/releases/tag/v1.2.0) - [PyPI](https://pypi.org/project/mpe2/1.2.0/)*

### Multi Particle Environments 2 (MPE2) v1.2.0 Release Notes

This release adds support for new PettingZoo make and more options for partial-observability variants of existing environments.

#### Core changes

* Add configurable radius and k-NN partial observability by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/71](https://github.com/Farama-Foundation/MPE2/pull/71)
* Support PettingZoo make for all MPE2 environments by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/83](https://github.com/Farama-Foundation/MPE2/pull/83)

#### Bug fixes

* Terminate episodes that succeed on their last cycle by @salma2vec in [https://github.com/Farama-Foundation/MPE2/pull/78](https://github.com/Farama-Foundation/MPE2/pull/78)

#### CI/CD

* Drop official Python 3.10 support by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/MPE2/pull/76](https://github.com/Farama-Foundation/MPE2/pull/76)
* Add native Windows x86_64 and ARM64 CI tests by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/81](https://github.com/Farama-Foundation/MPE2/pull/81)

#### Documentation updates

* Use page-relative env_icon paths by @BolunDai0216 in [https://github.com/Farama-Foundation/MPE2/pull/75](https://github.com/Farama-Foundation/MPE2/pull/75)
* Use SVG favicon so it stays sharp on high-DPI screens by @BolunDai0216 in [https://github.com/Farama-Foundation/MPE2/pull/79](https://github.com/Farama-Foundation/MPE2/pull/79)
* Fix homepage logo visibility in dark mode by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/MPE2/pull/80](https://github.com/Farama-Foundation/MPE2/pull/80)

#### New Contributors

* @jyotirmaypaliwal made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/76](https://github.com/Farama-Foundation/MPE2/pull/76)
* @salma2vec made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/78](https://github.com/Farama-Foundation/MPE2/pull/78)

**Full Changelog**: [https://github.com/Farama-Foundation/MPE2/compare/v1.1.1…v1.2.0](https://github.com/Farama-Foundation/MPE2/compare/v1.1.1...v1.2.0)

## MPE2 v1.1.1

*Released on 2026-09-11 - [GitHub](https://github.com/Farama-Foundation/MPE2/releases/tag/v1.1.1) - [PyPI](https://pypi.org/project/mpe2/1.1.1/)*

### Multi Particle Environments 2 (MPE2) v1.1.1 Release Notes

This release includes several bug fixes and documentation improvements.

#### What’s Changed

* Limited full pygame.init() calls when constructing environments by @RewardGuard in [https://github.com/Farama-Foundation/MPE2/pull/60](https://github.com/Farama-Foundation/MPE2/pull/60)
* Removed Python 3.9 support by @RewardGuard in [https://github.com/Farama-Foundation/MPE2/pull/62](https://github.com/Farama-Foundation/MPE2/pull/62)
* Fixed collect treasure event rewards by @adeebmkh in [https://github.com/Farama-Foundation/MPE2/pull/68](https://github.com/Farama-Foundation/MPE2/pull/68)
* Changed dynamic_rescaling default to true by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/70](https://github.com/Farama-Foundation/MPE2/pull/70)
* Improved alignment of environment docs with implementation by @YiyangZYY in [https://github.com/Farama-Foundation/MPE2/pull/73](https://github.com/Farama-Foundation/MPE2/pull/73)
* Updated and README.md by @Trenza1ore in [https://github.com/Farama-Foundation/MPE2/pull/58](https://github.com/Farama-Foundation/MPE2/pull/58) and [https://github.com/Farama-Foundation/MPE2/pull/63](https://github.com/Farama-Foundation/MPE2/pull/63)

#### New Contributors

* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/58](https://github.com/Farama-Foundation/MPE2/pull/58)
* @RewardGuard made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/60](https://github.com/Farama-Foundation/MPE2/pull/60)
* @dependabot[bot] made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/64](https://github.com/Farama-Foundation/MPE2/pull/64)
* @adeebmkh made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/68](https://github.com/Farama-Foundation/MPE2/pull/68)
* @YiyangZYY made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/73](https://github.com/Farama-Foundation/MPE2/pull/73)

**Full Changelog**: [https://github.com/Farama-Foundation/MPE2/compare/v1.1.0…v1.1.1](https://github.com/Farama-Foundation/MPE2/compare/v1.1.0...v1.1.1)

## MPE2 v1.1.0: Mature Farama Release

*Released on 2026-05-02 - [GitHub](https://github.com/Farama-Foundation/MPE2/releases/tag/v1.1.0) - [PyPI](https://pypi.org/project/mpe2/1.1.0/)*

### Multi Particle Environments 2 (MPE2) v1.1.0 Release Notes

This release marks MPE2 reaching Mature Farama Environment status.

#### Highlights of this release

* Farama General Standards compliance - MPE2 now meets [Farama General Standards for projects](https://farama.org/project_standards)
* Python 3.13 & 3.14 support
* Type hints added

#### What’s Changed

* Add farama-notifications support by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/44](https://github.com/Farama-Foundation/MPE2/pull/44)
* Add pre-commit by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/45](https://github.com/Farama-Foundation/MPE2/pull/45)
* Fix Windows rendering by @RushivArora in [https://github.com/Farama-Foundation/MPE2/pull/46](https://github.com/Farama-Foundation/MPE2/pull/46)
* Add type hints by @RushivArora in [https://github.com/Farama-Foundation/MPE2/pull/47](https://github.com/Farama-Foundation/MPE2/pull/47)
* Add documentation versioning by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/48](https://github.com/Farama-Foundation/MPE2/pull/48)
* Update workflows to support Python 3.13 and 3.14 by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/50](https://github.com/Farama-Foundation/MPE2/pull/50)
* Add pyright config to precommit and fix typing errors by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/51](https://github.com/Farama-Foundation/MPE2/pull/51)
* Misc updates to comply with Farama Standards by @mwydmuch in [https://github.com/Farama-Foundation/MPE2/pull/52](https://github.com/Farama-Foundation/MPE2/pull/52)

**Full Changelog**: [https://github.com/Farama-Foundation/MPE2/compare/v1.0.0…v1.1.0](https://github.com/Farama-Foundation/MPE2/compare/v1.0.0...v1.1.0)

## MPE2 v1.0.0

*Released on 2026-04-03 - [GitHub](https://github.com/Farama-Foundation/MPE2/releases/tag/v1.0.0) - [PyPI](https://pypi.org/project/mpe2/1.0.0/)*

### Multi Particle Environments 2 (MPE2) v1.0.0 Release Notes

Multiple landmark changes have been made to MPE2, warranting a major release since the original release of the multi-particle environments. These changes are documented below.

#### New Environments

Two new environments were added. These environments are described below, with additional documentation in their files and the MPE2 documentation website.

##### Collect Treasure Environment

This was inspired by the collect treasure environment from [https://github.com/shariqiqbal2810/MAAC/blob/master/envs/mpe_scenarios/fullobs_collect_treasure.py](https://github.com/shariqiqbal2810/MAAC/blob/master/envs/mpe_scenarios/fullobs_collect_treasure.py).

It is a cooperative multi-agent task in which collector agents must pick up treasures and deliver them to the matching deposit agent. It consists of two types of agents: collectors and depositors. Treasures are landmarks that appear at random positions. When a collector touches a treasure (is within collision distance), the collector picks it up and the treasure disappears. The treasure then respawns at a new random location on the next step. When a collector carrying a treasure touches the matching deposit agent, the treasure is delivered, the collector’s inventory is cleared, and it turns grey again.

##### Formation Control Environments

This is inspired by the formation control environments from [https://github.com/sumitsk/marl_transfer/tree/master/mape/multiagent/scenarios](https://github.com/sumitsk/marl_transfer/tree/master/mape/multiagent/scenarios).

These environments are integral MARL environments, and were a natural addition to MPE. In these environments, the different agents are required to arrange themselves in a formation.

Two environments were added: simple_line and simple_formation. In simple_formation N agents must arrange themselves in a circle of radius 0.5 around a central landmark. In simple_line N agents must arrange themselves in a line between two landmarks.

#### Partial Observability

Two types of partial observability support was added to select MPE environments: N-nearest landmarks and N-closest agents. They were added in [https://github.com/Farama-Foundation/MPE2/pull/29](https://github.com/Farama-Foundation/MPE2/pull/29) using a helper script, allowing for easier extension to other MPE environments as needed.

#### Curriculum Training Support

Support for curriculum training was added to select environments in [https://github.com/Farama-Foundation/MPE2/pull/27](https://github.com/Farama-Foundation/MPE2/pull/27). This is an environment dependent feature, with different environments requiring different types of curriculum.
Simple_spread: Agents learn to capture the landmark first, and then learn to avoid collisions. Gradually, increase number of agents, landmarks to solve this task.
simple_tag: Preys are slower at the start and start to increase velocity, similarly, number of agents can be increased as environments progresses.

#### Termination Calls

With the addition of the above curriculum training, agents must have termination calls. Additionally, for environments that have the goal of capturing a landmark, having termination calls on a successful capture aids learning

These termination calls were added in [https://github.com/Farama-Foundation/MPE2/pull/28](https://github.com/Farama-Foundation/MPE2/pull/28)

#### Benchmark Data

Benchmark data is now part of the infos. A new argument: benchmark_data=False is available on every environment’s constructor. It is off by default so it doesn’t consume resources during training. This was added since, rewards in general for MPEs do not state how effective the policy is, we need additional information (such as number of landmark captures/preys etc.).

#### Other changes:

##### CI Changes

Multiple CI changes, including OIDC support for publishing to PyPI made in [https://github.com/Farama-Foundation/MPE2/pull/24](https://github.com/Farama-Foundation/MPE2/pull/24)

##### Heuristic Testing of Environments

Additional testing of environments was conducted to test scaling and training

##### Codebase Complexity

Codebase complexity was evaluated, and accounted for in future changes added.

##### Action spaces

The original MPE environments were continuous actions spaces. MPE2 included discrete action spaces. This is an older MPE2 change, not performed in this major release but accounted for in all related changes.

#### New Contributors

* @BolunDai0216 made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/4](https://github.com/Farama-Foundation/MPE2/pull/4)
* @mgoulao made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/10](https://github.com/Farama-Foundation/MPE2/pull/10)
* @David-GERARD made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/15](https://github.com/Farama-Foundation/MPE2/pull/15)
* @daimm2000 made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/20](https://github.com/Farama-Foundation/MPE2/pull/20)
* @RushivArora made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/24](https://github.com/Farama-Foundation/MPE2/pull/24)
* @mwydmuch made their first contribution in [https://github.com/Farama-Foundation/MPE2/pull/31](https://github.com/Farama-Foundation/MPE2/pull/31)

**Full Changelog**: [https://github.com/Farama-Foundation/MPE2/commits/v1.0.0](https://github.com/Farama-Foundation/MPE2/commits/v1.0.0)

## MPE2 v1.0.0rc1

*Released on 2026-03-29 - [GitHub](https://github.com/Farama-Foundation/MPE2/releases/tag/v1.0.0rc1) - [PyPI](https://pypi.org/project/mpe2/1.0.0rc1/)*

### Multi Particle Environments 2 (MPE2) v1.0.0rc1 Release Notes

Same as v1.0.0 release

**Full Changelog**: [https://github.com/Farama-Foundation/MPE2/commits/v1.0.0rc1](https://github.com/Farama-Foundation/MPE2/commits/v1.0.0rc1)
