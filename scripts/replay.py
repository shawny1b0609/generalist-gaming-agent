"""Export an observed game session. Short runs use 20 Hz game clocks.

Requires FFmpeg. Only publish recordings of games you may redistribute.
No resimulation, game state reconstruction, interpolation or sound synthesis.
"""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

FPS = 20
STRIDE = 4


def compact(action):
    """Public input timeline, without model text or implementation metadata."""
    tool, p = action["tool"], action.get("params", {})
    if tool == "sequence":
        parts = []
        for s in p["steps"]:
            keys = list(s.get("keys", [])) + ["mouse." + b for b in s.get("buttons", [])]
            if s.get("x") is not None and s.get("y") is not None:
                keys.append(f"({s['x']}, {s['y']})")
            ms = s.get("duration_ms", s.get("duration_frames", 0) * 50)
            parts.append(["+".join(keys) if keys else "release", ms])
        return parts or [["release", 0]]
    ms = p.get("duration_ms", p.get("duration_frames", 0) * (1000 // FPS))
    if tool == "press_key":
        return [[str(p.get("key", "key")), ms]]
    if tool == "click":
        button = p.get("button", "left")
        return [[f"{button} click ({p.get('x')}, {p.get('y')})", ms]]
    if tool == "move":
        return [[f"move ({p.get('x')}, {p.get('y')})", ms]]
    if tool == "wait":
        return [["wait", ms]]
    raise ValueError(tool)


def export(src, target, seconds=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    log = src / "steps.jsonl"
    rows = [json.loads(s) for s in log.read_text("utf8").splitlines()]
    meta = json.loads((src / "result.json").read_text("utf8"))
    if "history" in meta:
        meta.update(best=meta["peak"], clock=[{"time": e["t"], "best": e["best"]} for e in meta["history"]])
    end = round(meta["episode"]["elapsed_s"] * FPS)
    assert meta["episode"]["status"] == "ok" and end > 0
    if seconds is not None:
        if not 0 < seconds * FPS <= end:
            raise ValueError("Clip length outside the recording")
        end = seconds * FPS
        meta["clock"] = [v for v in meta["clock"] if round(v["time"] * FPS) <= end]
        if not meta["clock"]:
            raise ValueError("No score observed during clip")
        meta["best"] = meta["clock"][-1]["best"]
    events = []
    for row in rows:
        verdict = row["verdict"]
        if verdict["ok"] and row["action"]["tool"] != "skip" and verdict["frame"] < end:
            events.append([verdict["frame"], compact(row["action"])])
    with zipfile.ZipFile(src / "frames.zip") as images:
        frames = {int(Path(n).stem): n for n in images.namelist() if n.endswith(".jpg")}
        indices = sorted(f for f in frames if f < end)
        assert indices and 0 <= indices[0] <= STRIDE
        target.with_suffix(".jpg").write_bytes(images.read(frames[indices[len(indices) // 8]]))
        args = ["ffmpeg", "-v", "error", "-y", "-threads", "2", "-f", "image2pipe",
                "-framerate", str(FPS // STRIDE), "-c:v", "mjpeg", "-i", "pipe:0",
                "-an", "-vf", "scale=800:-2:flags=lanczos,setsar=1",
                "-c:v", "libx264", "-threads", "3", "-crf", "20", "-preset", "fast",
                "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(target.with_suffix(".mp4"))]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for frame in range(0, end, STRIDE):
                observed = indices[max(0, bisect.bisect_right(indices, frame) - 1)]
                proc.stdin.write(images.read(frames[observed]))
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
    record = dict(game=meta["episode"]["game"], seed=meta["episode"]["seed"],
                  duration=end / FPS, peak=meta["best"], fps=FPS,
                  images=indices, actions=events, includes_idle_steps=True, origins=meta.get("origins", {}),
                  notebook=meta.get("notebook"),
                  score=[[round(v["time"] * FPS), v["best"]] for v in meta["clock"]],
                  log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
    assert record["score"][-1][1] == record["peak"]
    target.with_suffix(".json").write_text(json.dumps(record, separators=(",", ":")) + "\n", "utf8")
    print(record["game"], len(frames), len(events), record["duration"], record["peak"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("destination", type=Path, help="basename without extension")
    p.add_argument("--seconds", type=int, help="Keep the opening portion of a longer recording")
    a = p.parse_args()
    export(a.run, a.destination, a.seconds)
