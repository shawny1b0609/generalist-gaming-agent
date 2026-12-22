# How Lattice plays

[Watch gameplay](https://shawny1b0609.github.io/generalist-gaming-agent/) · [Scores and ranks](RESULTS.md) · [Code](agent/)

## From a brief to a command

The general agent receives the objective, control descriptions, visible pixels, time and its own input state. It can read a score drawn on the screen. The evaluator keeps the official score separately.

```mermaid
flowchart TD
    A[Brief and current screen] --> B{Public example ID?}
    B -->|Yes| C[Sample solver]
    B -->|No| D[Identify controls and visible objects]
    D --> E{Usable visual routine?}
    E -->|Yes| F[Estimate movement and time an action]
    E -->|No| G[Vision-language model]
    G -->|Direct action| K[Keyboard and mouse]
    G -->|Write or revise| H[Short control program]
    H --> K
    F --> K
    C --> K
    K -->|Next observation| A
```

The game advances at 20 frames per second. Instructions take effect at the next four-frame boundary after arrival. A late reply can take effect further into the future. A sequence can contain shorter key and pointer actions. Sending `skip` lets the previous program continue. See the [competition overview](https://www.kaggle.com/competitions/generalist-gaming-agent/overview).

### What changes a decision?

| Question | Evidence and action | Source |
|---|---|---|
| What controls are available? | Read the brief and visible control hints. Compare actions against the controls described. | [Bindings](agent/assist/screen_bindings.py) · [Opening](agent/assist/opening_lesson.py) |
| Is this shape worth clicking? | Look for motion relative to nearby pixels. Use text and alignment to exclude counters. | [Contrast](agent/assist/search_contrast.py) · [Counters](agent/assist/status_rows.py) · [Target selection](agent/assist/hit_field.py) |
| Where can I move? | Score allowed directions using relative positions, motion and nearby obstacles. | [Steering](agent/assist/rank_live.py) |
| Can I reach a moving object? | Measure lane positions and compare arrival times. For a moving shot, include travel time. | [Catching](agent/assist/ordered_catch.py) · [Interception](agent/assist/intercept_motion.py) |
| Is the round over? | Look for an ending and a compatible replay instruction before a retry. | [End screen](agent/assist/read_ending.py) |
| What if the layout is unfamiliar? | The general model can act directly or revise a controller during play. | [Main notebook](agent/agent.ipynb) · [Routing](agent/assist/shared_response.py) |

The general model in submission `60242106` is Qwen3.8-Flash-Next (125B). This submission uses the W4A16 package with FP8 per-layer embeddings. The four distributed examples use separate upstream solvers selected by the supplied identifier. These examples contribute to the public score. Each official run yields an aggregate result, so a component's effect on a hidden game is unknown.

### Paired board trials

Consider a puzzle in which clicking an arrow pushes the neighboring tile. One wrong assumption about that neighbor can invalidate the rest of a plan. The agent reads the arrows and occupied cells, tries legal moves on a copy of the board, then sends a single click. It reads the board again before continuing. [Watch the first 14 puzzles](https://shawny1b0609.github.io/generalist-gaming-agent/#play-lattice_black_hole_square). Lattice solved 17 puzzles in 147 seconds and got no further in the remaining 453 seconds.

| Question | What the agent does | Code |
|---|---|---|
| Which objects form the board? | Find regularly spaced rows and columns even when the brief omits the grid size. | [Cell layout](agent/assist/cell_lattice.py) · [Board size](agent/assist/board_spacing.py) |
| What else will move? | Simulate the push and check the next arrangement against the screen. | [Tile transitions](agent/assist/directed_tiles.py) |
| Which cards match? | Save a small image of each revealed face with its position. Check which cards turn back over. | [Card memory](agent/assist/matched_cards.py) |
| Where does this path lead? | Read openings in walls or pipe ends. Check the position or orientation after each input. | [Connections](agent/assist/connection_grid.py) · [Moves](agent/assist/network_moves.py) |

[![Results for the eight paired board tasks](docs/figures/boards.png)](docs/figures/boards.pdf)

The [paired data](docs/data/lattice-boards.json) gives both controller hashes, the opening image hash, the seed and one log hash for each run. We compared Lattice with a development prototype from before the board changes. The [previous public release](https://github.com/shawny1b0609/generalist-gaming-agent/tree/glimmer-0.394) is a different controller. Both arms used the same local 27B backend and a ten-minute game clock.

Lattice improved seven of eight task results. The two 2048 points tasks share a game implementation and have different briefs and test wrappers. Their contrast cannot isolate the effect of a single sentence. The third 2048 task measures the largest tile in another implementation. Memory Match and Lights Out report moves only after completion. An unfinished game has no move count. Each pair represents one opening, and we used these games during development. The experiment measures behavior on these tasks. Performance on hidden games remains unknown.

### What was trained?

Two small text models learn action requirements from labeled descriptions and generated variations. Their training data includes briefs from the four public games. A separate motion model estimates short-term collision risk. A direction model ranks alternative movements in randomized numerical exercises. Its training log records 35,860 updates and 2,350,120,960 sampled decisions. These are simulated movement choices. The [asset inventory](agent/assets.json) lists the training sources, run identifiers and file hashes.

## What the replays show

The [gallery data](docs/data/games.json) includes game sources, seeds, score units and hashes of the original logs. Titles have different scoring rules. Scores are tracked across restarts. The two move counters favor fewer moves after a successful finish.

- **Lattice** shows 12 sessions with the [released controller](agent/release.json) and a 27B local model. Seven are the Lattice runs in the board comparison, excluding the 2048 task with dimensions supplied. Five use reworded instructions for aiming, steering, catching, rhythm and fishing. The gallery labels those sessions individually.
- **Glimmer** archives nine local sessions and a [comparison of click timing](docs/data/glimmer-timing.json). The [manifest](docs/data/glimmer.json) identifies the controller.
- **Shelter** archives six ten-minute runs with a 27B local backend and the [previous controller](docs/data/shelter.json).
- **Kite** archives nine ten-minute sessions from that release. Two clips were reconstructed by replaying timed inputs. Their minute scores match at 60 and 120 seconds. The other seven show the original stills. The data file records image comparisons for the reconstructions.
- **Kite controls** archives four two-minute tests with model fallback disabled. The [previous release](https://github.com/shawny1b0609/generalist-gaming-agent/tree/kite-0.386) documents that setup.

Videos show up to five observations per game second. Missing frames hold the previous observation. The first available image fills the initial gap. The input readout summarizes the last accepted command other than `skip`. Open **Inspect commands** in a Lattice or Glimmer video to step through the inputs. Each offset is relative to an accepted command. A later command may interrupt the planned sequence. The adjacent JSON contains the individual key and pointer inputs. The stills report the best value at the last completed minute.

## Build the source

Use Python 3.10 or newer. Building and testing require only the standard library. These commands do not upload anything.

```bash
python -m unittest discover -s tests
python scripts/build.py --owner YOUR_KAGGLE_HANDLE
```

The builder writes private notebook configurations for the GPU operators and agent, plus the source dataset under `build/source`. It assembles the 263 editable [Python files](agent/assist/) and updates the notebook's source checksum. The public export routes sample games by ID and omits the upstream copies of the competition briefs.

For a byte-for-byte comparison with the archived submission notebook, supply the unmodified [ozertuu v22 notebook](https://www.kaggle.com/code/ozertuu/gga-agent-0-429) matching the SHA-256 in the manifest. This restores one upstream dispatch cell.

```bash
python scripts/build.py --owner YOUR_KAGGLE_HANDLE --base path/to/v22.ipynb
```

**Scope of reproduction.** The source check covers notebook bytes and the auxiliary Python package. Running the complete policy also requires the competition SDK, the listed models, the operator cache and the ten files in [assets.json](agent/assets.json). The four project checkpoints, upstream weights and compiled runtimes are excluded from this repository. A fresh checkout alone cannot rerun the submitted policy. The generated metadata uses your own account for the source and asset datasets. Kaggle records notebook metadata separately from its source.

## Reproduce the figures

```bash
python -m pip install -r figures/requirements.txt
python scripts/record.py
python figures/gen_fig_progress.py
python figures/gen_fig_games.py
python figures/gen_fig_boards.py
python figures/gen_fig_timing.py
python -m http.server 8000 --directory docs
```

Open the [local gallery](http://localhost:8000). Each plot has a PNG preview and a vector PDF. The [ledger](docs/data/results.json) contains team observations and public aggregate statistics. See [credits and licenses](NOTICE.md) for attribution.
