"""Regenerate the public ledger. Only strict improvements qualify for release."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/data/results.json"
ZONE = timezone(timedelta(hours=8))


def clock(row):
    dt = datetime.fromisoformat(row["at"].replace("Z", "+00:00"))
    return dt.astimezone(ZONE).strftime("%Y-%m-%d %H:%M")


def milestones(records):
    best = None
    for row in records:
        if row["status"] != "COMPLETE" or row["score"] is None:
            continue
        if best is None or row["score"] > best:
            yield row
            best = row["score"]


def label(row):
    if row["status"] == "ERROR":
        return "Error"
    if row["status"] != "COMPLETE":
        return "Pending"
    return "No score" if row["score"] is None else f"{row['score']:.3f}"


def render(data):
    trials, history = data["trials"], data["snapshots"]
    improvements = list(milestones(trials))
    ids = {x["id"] for x in improvements}
    latest, lead = history[-1], improvements[-1]
    lines = [
        "# Kaggle results",
        "",
        f"**{lead['name']} · {lead['score']:.3f}**  ·  {clock(latest)} UTC+8  ·  Public rank "
        f"**{latest['place']:,} / {latest['teams']:,}**",
        "",
        "[Agent and gameplay](README.md) · [Data](docs/data/results.json) · [Live leaderboard]"
        "(https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard)",
        "",
        "The public board tracks the team’s best score. A separate set of 16 games decides the final ranking.",
        "",
        "![Public team score and rank over time](docs/figures/progress.png)",
        "",
        "Points show archived leaderboard snapshots. Lines connect observations. Times are UTC+8.",
        "",
        "## Personal bests",
        "",
        "| Agent | Score | Change | First observed rank |",
        "|---|---:|---|---:|",
    ]
    for t in reversed(improvements):
        first = next((s for s in history if s["at"][:19] >= t["at"][:19] and s["score"] == t["score"]), None)
        rank = f"{first['place']:,} / {first['teams']:,}" if first else "—"
        lines.append(f"| {t['name']} | {label(t)} | {t['change']} | {rank} |")
    lines += [
        "",
        "## All submissions",
        "",
        "Bold entries set a new public best. Unscored runs are labeled. "
        "A single run cannot isolate the effect of a change.",
        "",
        "| Submitted | Run | Score | Change | ID |",
        "|---|---|---:|---|---:|",
    ]
    for row in reversed(trials):
        name = row["name"]
        if row["id"] in ids:
            name = "**" + name + "**"
        lines.append(f"| {clock(row)} | {name} | {label(row)} | {row['change']} | {row['id']} |")
    lines += [
        "", "## Rank history", "",
        "Ranks belong to the team at the time of each snapshot. A score can stay fixed while its rank changes.",
        "", "| Observed | Score | Rank | Teams |", "|---|---:|---:|---:|",
    ]
    for s in reversed(history):
        lines.append(f"| {clock(s)} | {s['score']:.3f} | {s['place']:,} | {s['teams']:,} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = json.loads(DATA.read_bytes())
    (ROOT / "RESULTS.md").write_bytes(render(data).encode("utf8"))
    current = list(milestones(data["trials"]))[-1]
    release = json.loads((ROOT / "agent/release.json").read_bytes())
    if current["id"] != release["submission"]:
        raise SystemExit(f"Update source and evidence for new best {current['name']}.")
