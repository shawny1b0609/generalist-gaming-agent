# Kite · Generalist Gaming Agent

**Best public score 0.386** · [Watch 12 games](https://shawny1b0609.github.io/generalist-gaming-agent/) · [Scores and rank history](RESULTS.md) · [Reproduce the agent](METHOD.md#build-the-notebooks)

Kite plays browser games from a short brief and screen images. A vision-language model interprets unfamiliar tasks. Fast control programs handle repeated inputs while the game keeps moving.

| [Zero Volt X](https://shawny1b0609.github.io/generalist-gaming-agent/#play-agent_zero_volt_x) | [Klondike](https://shawny1b0609.github.io/generalist-gaming-agent/#play-agent_klondike) | [ShapeBlocks](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shapeblocks) |
|:---:|:---:|:---:|
| [![Arcade gameplay](docs/play/agent_zero_volt_x/4208.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-agent_zero_volt_x) | [![Solitaire table](docs/play/agent_klondike/10204.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-agent_klondike) | [![Dragging shapes](docs/play/shapeblocks.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-shapeblocks) |
| Full agent · 2,300 points | Full agent · 13 foundation cards | Controller only · 1,710 points |

These are external practice games. The gallery separates ten-minute agent sessions from two-minute tests of individual controls.

## How Kite plays

1. Read the goal, available controls and current screen.
2. Try a fast routine when the description and visible layout fit. Kite adds drag geometry, card moves and shape matching.
3. Otherwise let the 125B model act directly or write a controller that runs between planning calls.

The four public examples use separate solvers from the upstream notebook. [Architecture, sources and limitations](METHOD.md)

## What the evidence shows

Kite scored **0.386** on the [public leaderboard](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard) in submission `59871243`. The private board uses 16 different games. A single public run cannot establish which change caused the gain.

In **5 of 9** external sessions, the best value was already reached by minute six. Progress Knight kept improving through minute ten.

[![Native game scores by minute](docs/figures/games.png)](docs/figures/games.pdf)

[Current notebook](agent/agent.ipynb) · [All trials](RESULTS.md) · [Credits and licenses](NOTICE.md)
