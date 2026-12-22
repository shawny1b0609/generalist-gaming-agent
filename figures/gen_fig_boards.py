"""Paired outcomes in their own game units. No cross-task score is computed."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
INK, FAINT, RULE = "#132D3F", "#536C7B", "#D7E5EB"
BLUE, AMBER = "#006DA7", "#A64500"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def value(x, unit):
    if x is None:
        return "Unsolved"
    if unit == "maze size":
        return f"{x} × {x}" if x else "Unsolved"
    if unit == "powered %":
        return f"{x:.2f}".rstrip("0").rstrip(".") + "%"
    return f"{x:,}"


def render():
    data = json.loads((ROOT / "docs/data/lattice-boards.json").read_bytes())
    fig = plt.figure(figsize=(10.8, 6.18), facecolor="white")

    def label(x, y, text, size=10, color=INK, bold=False, right=False):
        fig.text(x, y, text, fontsize=size, color=color, ha="right" if right else "left",
                 va="center", weight="bold" if bold else "normal")

    def line(y):
        fig.add_artist(plt.Line2D([.045, .955], [y, y], transform=fig.transFigure, color=RULE, lw=.8))

    label(.054, .920, "What changed on the board?", 18.5, bold=True)
    label(.054, .851, "One ten-minute run per controller and task   /   Same starting image within each pair   /   Local 27B model", 10, FAINT)
    line(.804)
    for x, title in zip([.054, .38, .666, .812, .942], ["Task", "Measure", "Earlier prototype", "Lattice", "Time to best"]):
        label(x, .755, title, 9.6, FAINT, True, x > .5)
    line(.713)
    for i, row in enumerate(data["tasks"]):
        y = .678 - .068 * i
        if i % 2 == 0:
            fig.add_artist(Rectangle((.045, y-.033), .91, .066, transform=fig.transFigure,
                                     facecolor="#F1F7FA", edgecolor="none", zorder=-1))
        before = row["before"]["value"]
        after = row["lattice"]["value"]
        unit = row["unit"]
        improved = before is None or (after < before if unit == "moves" else after > before)
        label(.054, y, row["title"], 10.3, INK, True)
        label(.38, y, {"powered %": "Powered tiles", "maze size": "Maze solved"}.get(unit, unit.capitalize()), 10, FAINT)
        label(.666, y, value(before, unit), 10.3, right=True)
        label(.812, y, value(after, unit), 10.8, BLUE if improved else AMBER, True, True)
        label(.942, y, f"{row['lattice']['reached_s']:g} s", 10.3, FAINT, right=True)
    line(.164)
    label(.054, .112, "Time to best refers to Lattice. Fewer moves are better for Memory Match and Lights Out.", 9.3, FAINT)
    label(.054, .064, "Both 2048 points tasks use the same implementation. The last row is the only lower result.", 9.3, FAINT)
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"docs/figures/boards.{ext}", dpi=300, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    render()
