# How Glimmer plays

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

The general model in submission `60203946` is Qwen3.8-Flash-Next (125B). The four distributed examples use separate upstream solvers selected by the supplied identifier. These examples contribute to the public score. Each official run yields an aggregate result, so a component's effect on a hidden game is unknown.

### When should the button go down?

In [Ghost Catch](https://shawny1b0609.github.io/generalist-gaming-agent/#play-glimmer_motion_ghost_catch), moving the pointer shines a light. A ghost can move between the moment the light arrives and the moment the button goes down. Glimmer compares two observations, matches faint shapes by size and contrast, and estimates where each shape will be after 200 ms. It skips areas where it has detected a score or timer.

Here is command 3 in the [recorded inputs](docs/play/glimmer_motion_ghost_catch.json), starting at 1.60 seconds. A single reply schedules all three steps.

| Offset | Pointer position in pixels | Left button | Duration |
|---:|---:|---|---:|
| 0 ms | (882, 428) | Up | 50 ms |
| 50 ms | (880, 426) | Down | 50 ms |
| 100 ms | (880, 426) | Up | 100 ms |

The agent predicts the second position before sending the reply. It gets no new observation between these steps.

[![Three matched openings in Ghost Catch under direct clicks and two pointer delays](docs/figures/timing.png)](docs/figures/timing.pdf)

We tested three input schedules on three openings. All three schedules for an opening used the same starting image and time limit. Moving before clicking raised the score in all three comparisons. The delayed schedules also adjusted the click position for motion, so these trials do not isolate the effect of waiting alone.

**Glimmer uses 50 ms.** The 100 ms alternative scored higher in these three short trials. Each schedule ran once per opening. A separate ten-minute run of the released controller recorded 2,698 move-then-click sequences and one direct fallback on faint shapes. See the [timing data](docs/data/glimmer-timing.json).

### What was trained?

Two small text models learn action requirements from labeled descriptions and generated variations. Their training data includes briefs from the four public games. A separate motion model estimates short-term collision risk. A direction model ranks alternative movements in randomized numerical exercises. Its training log records 35,860 updates and 2,350,120,960 sampled decisions. These are simulated movement choices. The [asset inventory](agent/assets.json) lists the training sources, run identifiers and file hashes.

## What the replays show

The [gallery data](docs/data/games.json) includes game sources, seeds, score units and hashes of the original logs. Titles have different scoring rules. Every session reports its own maximum, which can survive a restart.

- **Glimmer** shows nine ten-minute sessions on external practice games. Each uses the 27B local backend and the controller in the [release manifest](agent/release.json). The video covers the first two minutes. The stills span the session. Each curve represents one run per title. These runs include games used during development.
- **Shelter** archives six ten-minute runs with a 27B local backend and the [previous controller](docs/data/shelter.json).
- **Kite** archives nine ten-minute sessions from the previous best. Two clips were reconstructed by replaying timed inputs. Their minute scores match at 60 and 120 seconds. The other seven show the original stills. The data file records image comparisons for the reconstructions.
- **Kite controls** archives four two-minute tests with model fallback disabled. The [previous release](https://github.com/shawny1b0609/generalist-gaming-agent/tree/kite-0.386) documents that setup.

Videos show up to five observations per game second. Missing frames hold the previous observation. The first available image fills the initial gap. The input readout summarizes the last accepted command other than `skip`. Open **Inspect commands** in a Glimmer video to step through the inputs. Each offset is relative to an accepted command. A later command may interrupt the planned sequence. The adjacent JSON contains the individual key and pointer inputs. The stills report the best value at the last completed minute.

## Build the source

Use Python 3.10 or newer. Building and testing require only the standard library. These commands do not upload anything.

```bash
python -m unittest discover -s tests
python scripts/build.py --owner YOUR_KAGGLE_HANDLE
```

The builder writes private notebook configurations for the GPU operators and agent, plus the source dataset under `build/source`. It assembles the 238 editable [Python files](agent/assist/) and updates the notebook's source checksum. The public export routes sample games by ID and omits the upstream copies of the competition briefs.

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
python figures/gen_fig_timing.py
python -m http.server 8000 --directory docs
```

Open the [local gallery](http://localhost:8000). Each plot has a PNG preview and a vector PDF. The [ledger](docs/data/results.json) contains team observations and public aggregate statistics. See [credits and licenses](NOTICE.md) for attribution.
