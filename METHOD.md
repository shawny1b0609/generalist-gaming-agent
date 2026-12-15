# How Kite works

[Watch gameplay](https://shawny1b0609.github.io/generalist-gaming-agent/) · [Results](RESULTS.md) · [Code](agent/)

## Decision path

```mermaid
flowchart TD
    A[Game brief and live screen] --> B{Public sample ID?}
    B -->|Yes| C[Sample solver]
    B -->|No| D{Recognized interaction?}
    D -->|Yes| E[Fast visual controller]
    D -->|No| F[Vision-language model]
    E -->|Cannot act| F
    F -->|Direct command| G[Keyboard and mouse]
    F -->|Write or revise| H[In-game control program]
    H --> G
    E --> G
    C --> G
    G -->|New observation| A
```

**What the agent sees.** The unfamiliar-game path uses the objective, control descriptions, visible pixels, elapsed time and the agent’s own input state. The external evaluator records native scores separately. A game may draw a score on screen.

**When it acts.** The game advances at 20 frames per second. Decisions land on a four-frame grid. A delayed reply reaches a later grid point. Sending `skip` leaves an unfinished input running. The policy can queue shorter steps in a sequence. See the [competition description](https://www.kaggle.com/competitions/generalist-gaming-agent/overview).

**What changed.** Kite extends a public Qwen3.8-Flash-Next policy with fast visual routines. The router checks for interaction patterns before delegating to the general model. The model can issue direct actions or create and revise a program during play.

| Code | Role |
|---|---|
| [Router](agent/router.py) | Chooses sample solvers and orders the general controllers. |
| [Precision controls](agent/precision_control.py) | Estimates a drag, matches shapes and selects card moves. |
| [Slides and pointing](agent/relay_control.py) | Evaluates tile moves and coordinates aim with movement. |
| [Repeated inputs](agent/sail_control.py) | Dispatches repeated taps, altitude, lanes and connected regions. |
| [Notebook](agent/agent.ipynb) | Loads the model, manages planning, handles actions and starts evaluation. |

## What the replays show

[Session data](docs/data/games.json) includes the game source, seed, metric, per-minute best, original observation times and a digest of the source log.

- **Full agent.** Nine external titles were played for 600 seconds each with the Kite policy enabled. Each title shows one selected session. The browser saved observations roughly every 30 seconds. The panel reports the latest non-skip command and the best value at the last completed minute.
- **Input replay.** When available, the first 120 seconds were re-run using the recorded seed and effective input frames. The original minute scores match at 60 and 120 seconds. Small rendering differences remain. Checkpoints in the data file give the frame, byte match, mean absolute RGB channel difference and fraction of channels differing by more than 24. If inputs, scores or frames diverged materially, the gallery keeps the original stills.
- **Control only.** Four other runs lasted 120 seconds each. They used the same fast modules with model fallback disabled. Here the video comes from the recorded observations. Actions that needed the model returned `skip`. PuttLab appears under both settings with different seeds. These two scores cannot isolate the effect of the model.

Video runs at five samples per game second. Missing observations hold the most recent image. The first available frame fills the initial gap. The displayed command summarizes the input sequence. The adjacent JSON contains its component inputs. Scores can keep their previous maximum after a restart.

These are development games. A high score here does not establish transfer to hidden games. A flat line can mean stalled play, a completed game, or progress below the previous best.

## Build the notebooks

Python 3.10+ and the standard library are sufficient to build and test the package.

```bash
python -m unittest discover -s tests
python scripts/build.py --owner YOUR_KAGGLE_HANDLE
```

This writes two private notebook configurations under the ignored `build/` directory. Building performs no uploads. Use an unused slug prefix with `--prefix` if necessary.

1. Accept the [competition rules](https://www.kaggle.com/competitions/generalist-gaming-agent/rules) and obtain access to the sources in [release.json](agent/release.json). The notebooks expect the Kaggle SDK and the listed GPU, model, drafter and runtime packages.
2. Run `build/operators` on Kaggle to precompile GPU operators. Keep its output attached to `build/agent`.
3. Run `build/agent` offline on equivalent competition hardware. The startup report checks that the inference service is ready. The competition runs the agent to obtain scores.

The export omits four sample-description prefixes and uses the public sample IDs. To restore the exact submitted file, supply the original [ozertuu v22 notebook](https://www.kaggle.com/code/ozertuu/gga-agent-0-429) with the SHA-256 in the manifest.

```bash
python scripts/build.py --owner YOUR_KAGGLE_HANDLE --base path/to/v22.ipynb
```

The builder replaces that one dispatch cell and reports whether the resulting notebook matches submission `59871243` byte for byte. The Kaggle owner and cache names are separate metadata. Matching the notebook does not guarantee a repeated score.

## Reproduce the figures

```bash
python -m pip install -r figures/requirements.txt
python scripts/record.py
python figures/gen_fig_progress.py
python figures/gen_fig_games.py
python -m http.server 8000 --directory docs
```

Open [the local gallery](http://localhost:8000). Each plot has a PNG preview and a vector PDF. The [ledger data](docs/data/results.json) contains only this team’s results and public aggregate statistics.

## Attribution

The model, general policy, sample solvers and external games have separate authors and licenses. See [credits](NOTICE.md).
