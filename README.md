# Lattice · Generalist Gaming Agent

**Kaggle public score 0.400** · [Watch the agent play](https://shawny1b0609.github.io/generalist-gaming-agent/) · [Scores and ranks](RESULTS.md) · [Method](METHOD.md) · [Code](agent/)

Lattice plays from a short description, the controls and the screen. When a puzzle has a grid, the agent looks for repeated shapes to find the cells. It predicts what a move will change, makes the move and checks the next image.

| [Plan a push](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_black_hole_square) | [Connect pipes](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_study_pipes) | [Aim and fire](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_drill_siege) |
|---|---|---|
| [![Black Hole Square](docs/play/lattice_black_hole_square.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_black_hole_square) | [![Pipe Connect](docs/play/lattice_study_pipes.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_study_pipes) | [![Neon Siege](docs/play/lattice_drill_siege.jpg)](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_drill_siege) |
| 17 puzzles solved | 100% of tiles powered | 3,060 points |

The [gallery](https://shawny1b0609.github.io/generalist-gaming-agent/) includes 12 local Lattice sessions. Open **Inspect commands** to step through the first two minutes. **Original observations** shows frames from the full ten minutes. In [Fishing](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_arcade_fishing), the agent finished without a catch.

## Can the agent play when the brief leaves out the board size?

In one 2048 task, an earlier prototype scored 2,780 points. Lattice inferred the grid from the screen and scored 20,368. In a second task that gave the dimensions, the two scores were 24 points apart.

[![Eight paired board tasks with each score in its original units](docs/figures/boards.png)](docs/figures/boards.pdf)

Each pair used the same starting image and a local 27B model. The eight tasks cover seven game implementations. We ran each controller once per task. [Protocol, limitations and data](METHOD.md#paired-board-trials)

## Competition result

[Submission `60242106`](https://www.kaggle.com/code/shawnyib/gga-lattice?scriptVersionId=386152465) scored **0.400**, up from Glimmer’s 0.394. The first recorded [public rank](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard) was **325 of 3,314** on 22 December 2026 at 06:42 UTC.

The submitted agent uses a 125B vision-language model, fast visual controllers and separate solvers for the four public examples. Kaggle reports a single score across the public games. The contribution of individual changes is unknown. Sixteen different games determine the private ranking.

## Explore the project

- [How the agent plays](METHOD.md) · [Twelve score histories](docs/figures/games.pdf)
- [Decision code](agent/assist/entry.py) · [Notebook](agent/agent.ipynb) · [Build and verify](METHOD.md#build-the-source)
- [All submissions and rank history](RESULTS.md) · [Dependencies](agent/assets.json) · [Credits](NOTICE.md)

Only a higher official public score changes the featured release. This repository includes the source and excludes model weights and competition data.
