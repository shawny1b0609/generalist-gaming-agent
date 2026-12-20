# Shelter · Generalist Gaming Agent

**Kaggle public score 0.391** · [Watch the agent play](https://shawny1b0609.github.io/generalist-gaming-agent/) · [Scores and ranks](RESULTS.md) · [Method](METHOD.md) · [Source](agent/)

Shelter reads a game's objective and controls, then acts on the live screen. A click takes time to arrive. To defend a planet, for example, the agent estimates where a moving target will be when the shot reaches it. It can use the same idea to decide when to change lanes.

| [Intercept a moving target](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shelter_blast_13kb) | [Change lanes](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shelter_rainbow_dash) | [Collect and deliver](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shelter_refuel_factory) |
|---|---|---|
| [![Defending a planet](docs/play/shelter_blast_13kb.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shelter_blast_13kb) | [![Collecting items in three lanes](docs/play/shelter_rainbow_dash.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shelter_rainbow_dash) | [![Flying back to the factory](docs/play/shelter_refuel_factory.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shelter_refuel_factory) |
| 381 hits | 32,900 points | 19 deliveries |

These are ten-minute bests from local practice with a 27B model. The [gallery](https://shawny1b0609.github.io/generalist-gaming-agent/) includes timed inputs, footage of the first two minutes and observations from the entire run. It also shows where play stalled. In [Protect the Base](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shelter_protect_the_base), the agent moved but earned no gold.

[![Six local sessions, scored separately by minute](docs/figures/games.png)](docs/figures/games.pdf)

## Competition result

Submission `60171480` used a 125B vision-language model with fast visual controls and separate solvers for the four public examples. It scored **0.391** on the [public leaderboard](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard). We observed rank **476 of 3,198** on 20 December 2026 at 20:59 UTC. The previous personal best was 0.386.

Only an improved official public score changes the featured agent. Each submission returns one aggregate score. We cannot attribute the difference to a particular game or component. Sixteen different games determine the private ranking.

## Inspect the agent

- [Decision code](agent/assist/entry.py) and [notebook](agent/agent.ipynb)
- [Build and verify the source](METHOD.md#build-the-source) · [Dependency inventory](agent/assets.json)
- [All submissions and rank history](RESULTS.md) · [Credits and licenses](NOTICE.md)

The repository includes the source and evaluation records. Model weights are separate. The build verifies the notebook and its Python inputs offline.
