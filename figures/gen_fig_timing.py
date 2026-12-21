"""Compare local pointer timings on identical starting screens."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/data/glimmer-timing.json"
INK, MUTED, GRID = "#132D3F", "#506779", "#DDE6EA"
STYLES = [(0, "Direct click", "#8797A4"), (50, "Move + 50 ms", "#0072B2"),
          (100, "Move + 100 ms", "#C05611")]


def render():
    raw = json.loads(DATA.read_bytes())
    records = raw["short_trials"]
    seeds = list(dict.fromkeys(s["seed"] for s in records))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "text.color": INK, "axes.unicode_minus": False,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(10.2, 4.5), facecolor="white")
    fig.text(.055, .892, "When should the agent click?", fontsize=18, weight="bold")
    fig.text(.055, .824, "Ghost Catch   /   Local scores in points   /   Three openings, each played three ways",
             fontsize=10.2, color=MUTED)
    ax = fig.add_axes([.249, .226, .68, .47])
    ax.set_xlim(0, 1810)
    ax.set_xticks([0, 400, 800, 1200, 1600])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(2.54, -.54)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=8.8, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.85)
    for i, seed in enumerate(seeds):
        run = {s["delay_ms"]: s for s in records if s["seed"] == seed}
        assert len({r["first_screen_sha256"] for r in run.values()}) == 1
        assert len({r["seconds"] for r in run.values()}) == 1
        ax.text(-.286, i-.05, f"Opening {i+1}", transform=ax.get_yaxis_transform(),
                fontsize=11, weight="bold", va="center")
        ax.text(-.286, i+.215, f"Seed {seed}  /  {run[0]['seconds']} s",
                transform=ax.get_yaxis_transform(), fontsize=8.3, color=MUTED, va="center")
        for j, (ms, label, color) in enumerate(STYLES):
            value = run[ms]["score"]
            y = i + (j-1)*.242
            ax.barh(y, value, height=.165, color=color, lw=0, label=label if i == 0 else None)
            ax.text(value+14, y, f"{value:,}", va="center", color=INK,
                    fontsize=8.9, weight="bold" if ms == 50 else "normal")
    ax.legend(frameon=False, fontsize=9.3, loc="lower left", ncol=3, columnspacing=2.1,
              borderaxespad=0, bbox_to_anchor=(-.006, 1.005), handlelength=1.5)
    fig.text(.055, .063, "Glimmer used 50 ms. The 100 ms experiment scored highest in all three openings.",
             fontsize=10, color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "docs/figures" / ("timing."+ext), dpi=300, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    render()
