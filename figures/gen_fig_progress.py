"""Plot the observed public leaderboard at real sampling times (UTC+8)."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZONE = timezone(timedelta(hours=8))
INK, MUTED, LINE = "#132D3F", "#546A79", "#DDE6EA"
BLUE, ORANGE = "#0072B2", "#BE5000"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                     "text.color": INK, "axes.unicode_minus": False,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def render():
    data = json.loads((ROOT / "docs/data/results.json").read_text(encoding="utf8"))
    s = data["snapshots"]
    dates = [datetime.fromisoformat(v["at"].replace("Z", "+00:00")).astimezone(ZONE) for v in s]
    score = np.array([v["score"] for v in s])
    ranks = np.array([v["place"] for v in s])
    end = s[-1]
    days = max((dates[-1]-dates[0]).total_seconds(), 1)
    x = np.array([(t-dates[0]).total_seconds()/days for t in dates])
    fig = plt.figure(figsize=(10.2, 5.6), facecolor="white")
    fig.text(.074, .928, "Public leaderboard", fontsize=18, weight="bold")
    fig.text(.964, .934, f"{len(s)} snapshots   /   {dates[-1]:%d %b %Y, %H:%M} UTC+8",
             color=MUTED, fontsize=9.5, ha="right")
    fig.add_artist(plt.Line2D([.074, .964], [.886, .886], transform=fig.transFigure, c=LINE, lw=1))
    improvements = np.flatnonzero(np.diff(score) > 0)
    if len(improvements):
        i = improvements[-1]
        label = f"{score[i]:.3f}  →  {score[i+1]:.3f}"
        fig.text(.798, .582, label, color=BLUE, fontsize=10, weight="bold")
        fig.text(.798, .544, "Last public improvement", color=MUTED, fontsize=8.5)
    for top, y, title, color, marker, value, note in [
        (.765, score, "A    Best score", BLUE, "o", f"{score[-1]:.3f}", "public score"),
        (.402, ranks, "B    Team rank", ORANGE, "D", f"#{ranks[-1]:,}", f"of {end['teams']:,} teams")]:
        ax = fig.add_axes([.091, top-.21, .667, .21])
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=INK, pad=10, x=-.025)
        is_score = marker == "o"
        fig.text(.798, top-.083, value, color=color, fontsize=23, weight="bold")
        fig.text(.8, top-.125, note, color=MUTED, fontsize=10)
        if is_score:
            ax.set_ylim(0, max(.49, y.max()*1.24))
            ax.set_yticks(np.arange(0, ax.get_ylim()[1], .2))
            ax.step(x, y, color=color, where="post", lw=1.8)
            ax.fill_between(x, y, 0, color=color, step="post", alpha=.065)
        else:
            ax.set_ylim(max(300, y.max()*1.10), 0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10], integer=True))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.plot(x, y, color=color, ls=(0, (3, 2)), lw=1.6)
        ax.set_xlim(-.014, 1.018)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LINE, lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9)
        ax.plot(x, y, ls="none", marker=marker, markersize=5.1,
                markerfacecolor=color, markeredgecolor="white", markeredgewidth=.75)
        ax.plot(x[-1], y[-1], marker=marker, color=color, ms=8, mec="white", mew=1)
        ax.annotate(f"{y[0]:.3f}" if is_score else f"#{y[0]:,}", (0, y[0]),
                    xytext=(4, 8), textcoords="offset points", weight="bold", color=color, fontsize=9)
        if not is_score:
            ticks = np.linspace(0, 1, 5)
            fmt = "%d %b\n%H:%M" if days < 604800 else "%d %b"
            ax.set_xticks(ticks, [(dates[0] + timedelta(seconds=days*float(t))).strftime(fmt)
                                   for t in ticks])
        else:
            ax.set_xticks([])
    fig.text(.074, .037, "Each point is an archived team snapshot. A smaller rank number is better.",
             fontsize=9.4, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "docs/figures" / ("progress."+ext), dpi=300,
                    facecolor="white", metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    render()
