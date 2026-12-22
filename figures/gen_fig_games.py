"""Small multiples of native game scores, using separate vertical scales."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#132D3F", "#546A79", "#DDE6EA"
BLUE, ORANGE = "#0072B2", "#BE5000"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                     "text.color": INK, "axes.unicode_minus": False,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def number(v):
    return f"{int(v):,}" if v == int(v) else f"{v:.3f}"


def render():
    games = [g for g in json.loads((ROOT / "docs/data/games.json").read_bytes()) if g["kind"] == "local"]
    current = json.loads((ROOT / "agent/release.json").read_bytes())["name"]
    games = [g for g in games if g["release"] == current]
    n = math.ceil(len(games)/3)
    fig, axs = plt.subplots(n, 3, figsize=(10.8, 2.18*n + 1.82), squeeze=False)
    fig.subplots_adjust(left=.07, right=.957, top=.80 if n>2 else .772, bottom=.133 if n>2 else .158,
                        wspace=.34, hspace=.92)
    fig.text(.062, .924, f"{current} in {len(games)} practice sessions", fontsize=19, weight="bold")
    fig.text(.062, .878, "Local 27B model   /   A separate scale for each task   /   Fewer moves are better on the two move counters",
             fontsize=10.4, color=MUTED)
    x = np.arange(1, 11)
    for ax, game in zip(axs.flat, games):
        y = np.array(game["minutes"])
        best = y.min() if game.get("lower") else y.max()
        first = np.flatnonzero(y == best)[0]
        ax.set_title(game["name"], loc="left", pad=12, weight="bold", fontsize=10.8)
        ax.text(0, 1.015, game["unit"].capitalize(), transform=ax.transAxes, color=MUTED, fontsize=8.5)
        ax.text(1, 1.152, number(best), transform=ax.transAxes, ha="right", weight="bold",
                fontsize=11.5, color=BLUE)
        ax.spines[:].set_visible(False)
        ax.set_xticks([1, 5, 10])
        ax.set_yticks([0, y.max()] if y.max() else [0])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: number(v)))
        ax.set_xlim(.68, 10.3)
        ax.set_ylim(-.06*max(1.,y.max()), max(1., y.max()*1.18))
        ax.tick_params(length=0, pad=4, labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.85)
        ax.fill_between(x, y, 0, step="post", color=BLUE, alpha=.07)
        ax.step(x, y, where="post", color=BLUE, lw=1.65)
        ax.scatter(x, y, s=18, c=BLUE, edgecolors="white", lw=.65, zorder=3)
        if y.max() > 0:
            ax.scatter([x[first]], [y[first]], s=48, c=ORANGE, marker="D", edgecolors="white", lw=.8, zorder=4)
    for ax in list(axs.flat)[len(games):]:
        ax.set_visible(False)
    fig.text(.062, .044, "Each point shows the best result up to that minute. An orange diamond marks the first minute with the final result.",
             fontsize=9.4, color=MUTED)
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"docs/figures/games.{ext}", dpi=300,
                    facecolor="white", metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    render()
