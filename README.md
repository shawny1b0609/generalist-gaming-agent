# Glimmer · Generalist Gaming Agent

**Kaggle public score 0.394** · [Watch the agent play](https://shawny1b0609.github.io/generalist-gaming-agent/) · [Scores and ranks](RESULTS.md) · [Method](METHOD.md) · [Source](agent/)

Glimmer reads a game’s objective and controls, then plays from pixels. In Ghost Catch, the cursor carries a flashlight. Glimmer spots a faint moving shape, points the beam at it and clicks where it expects the shape to be 50 milliseconds later.

| [Aim in low light](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_motion_ghost_catch) | [Collect and return](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_arcade_treasure_dive) | [Time the arrow keys](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_arcade_dance_arrows) |
|---|---|---|
| [![Ghost Catch](docs/play/glimmer_motion_ghost_catch.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_motion_ghost_catch) | [![Treasure Dive](docs/play/glimmer_arcade_treasure_dive.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_arcade_treasure_dive) | [![Dance Arrows](docs/play/glimmer_arcade_dance_arrows.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_arcade_dance_arrows) |
| 1,581 points | 730 banked points | 189 consecutive hits |

The [gallery](https://shawny1b0609.github.io/generalist-gaming-agent/) shows nine local Glimmer sessions with a 27B model. Open **Inspect commands** to slow down the first two minutes and step through each input. Switch to **Original observations** to see the full ten-minute run at 30-second intervals. In [Neon Siege](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_drill_siege), Glimmer kept moving the pointer but never entered the arena.

[![Best value by minute in nine external games](docs/figures/games.png)](docs/figures/games.pdf)

## Does moving before clicking help?

In Ghost Catch, moving the light before the click and adjusting for target motion raised the score in three matched openings. The score more than doubled in two of them. The 100 ms delay scored highest in all three. Glimmer uses the 50 ms setting. [See the comparison and its limits](METHOD.md#when-should-the-button-go-down).

[![Direct clicks and two click delays across three openings](docs/figures/timing.png)](docs/figures/timing.pdf)

## Competition result

Submission `60203946` scored **0.394** on the [public leaderboard](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard), up from Shelter’s 0.391. The first recorded rank was **426 of 3,250** on 21 December 2026 at 12:31 UTC.

The submitted agent uses a 125B vision-language model, fast visual controllers and separate solvers for the four public examples. Kaggle reports a single score. We cannot tell how much each change contributed. Sixteen different games determine the private ranking.

## Inspect the agent

- [Decision code](agent/assist/entry.py) and [notebook](agent/agent.ipynb)
- [Build and verify the source](METHOD.md#build-the-source) · [Dependency inventory](agent/assets.json)
- [All submissions and rank history](RESULTS.md) · [Credits and licenses](NOTICE.md)

Only a higher official public score changes the featured release. Model weights are excluded from this repository.
