# How Shelter plays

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
| Where can I move? | Score allowed directions using relative positions, motion and nearby obstacles. | [Steering](agent/assist/rank_live.py) |
| Can I reach a moving object? | Measure lane positions and compare arrival times. For a moving shot, include travel time. | [Catching](agent/assist/ordered_catch.py) · [Interception](agent/assist/intercept_motion.py) |
| Is the round over? | Look for an ending and a compatible replay instruction before a retry. | [End screen](agent/assist/read_ending.py) |
| What if the layout is unfamiliar? | The general model can act directly or revise a controller during play. | [Main notebook](agent/agent.ipynb) · [Routing](agent/assist/shared_response.py) |

The general model in submission `60171480` is Qwen3.8-Flash-Next (125B). The four distributed examples use separate upstream solvers selected by the supplied identifier. These examples contribute to the public score. Each official run yields an aggregate result, so a component's effect on a hidden game is unknown.

### What was trained?

Two small text models learn action requirements from labeled descriptions and generated variations. Their training data includes briefs from the four public games. A separate motion model estimates short-term collision risk. A direction model ranks alternative movements in randomized numerical exercises. Its training log records 35,860 updates and 2,350,120,960 sampled decisions. These are simulated movement choices. The [asset inventory](agent/assets.json) lists the training sources, run identifiers and file hashes.

## What the replays show

The [gallery data](docs/data/games.json) includes game sources, seeds, score units and hashes of the original logs. Titles have different scoring rules. Every session reports its own maximum, which can survive a restart.

- **Shelter** shows six separate ten-minute runs on external practice games. They use the local 27B backend and the controller identified in the [release manifest](agent/release.json). Each video uses the first 120 seconds of recorded observations. The stills cover all ten minutes. The plots use one run per title. This is development evidence. It does not measure performance on hidden games.
- **Kite** archives nine ten-minute sessions from the previous best. Two clips were reconstructed by replaying timed inputs. Their minute scores match at 60 and 120 seconds. The other seven show the original stills. The data file records image comparisons for the reconstructions.
- **Kite controls** archives four two-minute tests with model fallback disabled. The [previous release](https://github.com/shawny1b0609/generalist-gaming-agent/tree/kite-0.386) documents that setup.

Videos show up to five observations per game second. Missing frames hold the previous observation. The first available image fills the initial gap. The input readout summarizes the last accepted command other than `skip`. The adjacent JSON contains the individual key and pointer inputs. The stills report the best value at the last completed minute.

## Build the source

Use Python 3.10 or newer. Building and testing require only the standard library. These commands do not upload anything.

```bash
python -m unittest discover -s tests
python scripts/build.py --owner YOUR_KAGGLE_HANDLE
```

The builder writes private notebook configurations for the GPU operators and agent, plus the source dataset under `build/source`. It assembles the 160 editable [Python files](agent/assist/) and updates the notebook's source checksum. The public export routes sample games by ID and omits the upstream copies of the competition briefs.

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
python -m http.server 8000 --directory docs
```

Open the [local gallery](http://localhost:8000). Each plot has a PNG preview and a vector PDF. The [ledger](docs/data/results.json) contains team observations and public aggregate statistics. See [credits and licenses](NOTICE.md) for attribution.
