"""Offline integrity checks. Never run the model or access Kaggle."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from scripts import build, record, replay

ROOT = build.ROOT
SITE = ROOT / "docs"
GAMES = json.loads((SITE / "data/games.json").read_bytes())
HISTORY = json.loads(record.DATA.read_bytes())


class ReleaseTest(unittest.TestCase):
    def test_packaged_source(self):
        self.assertEqual(build.digest(build.assemble()), build.RELEASE["export_sha256"])
        for name in build.RELEASE["cells"]:
            compile((build.AGENT/name).read_bytes(), name, "exec")
        for path in build.AGENT.glob("*.ipynb"):
            for cell in json.loads(path.read_bytes())["cells"]:
                self.assertFalse(cell.get("outputs"))
                self.assertIsNone(cell.get("execution_count"))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            value = build.build(folder, "example")
            self.assertEqual(value, build.RELEASE["export_sha256"])
            for part in ["agent","operators"]:
                meta = json.loads((folder/part/"kernel-metadata.json").read_bytes())
                self.assertTrue(meta["is_private"])
                self.assertFalse(meta["enable_internet"])
                self.assertTrue(meta["id"].startswith("example/"))
            with self.assertRaises(ValueError):
                build.assemble(folder/"agent/candidate.ipynb")

    def test_auxiliary_input(self):
        raw, info = build.source_bundle()
        self.assertEqual(info, build.RELEASE["source_bundle"])
        self.assertEqual(info["count"], len(json.loads(raw)["sources"]))
        self.assertEqual(build.digest(raw), info["sha"])
        self.assertEqual(build.digest((build.AGENT/"assets.json").read_bytes()),
                         build.RELEASE["assets_sha256"])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            build.build(folder, "example")
            self.assertEqual(raw, (folder / "source" / info["file"]).read_bytes())
            kernel = json.loads((folder / "agent/kernel-metadata.json").read_bytes())
            self.assertEqual(kernel["dataset_sources"][-2:],
                             ["example/gga-research-source", "example/gga-research-assets"])
            self.assertFalse(any("shawnyib/" in x for x in kernel["dataset_sources"]))

    def test_rank_is_an_observation(self):
        trials, ranks = HISTORY["trials"], HISTORY["snapshots"]
        self.assertEqual(len(trials),len({x["id"] for x in trials}))
        self.assertEqual(trials,sorted(trials,key=lambda t:t["at"]))
        self.assertEqual(ranks,sorted(ranks,key=lambda t:t["at"]))
        self.assertTrue(all(1 <= r["place"] <= r["teams"] for r in ranks))
        winners = list(record.milestones(trials))
        self.assertEqual(winners[-1]["id"],build.RELEASE["submission"])
        self.assertEqual((ROOT/"RESULTS.md").read_text(encoding="utf8"),record.render(HISTORY))

    def test_strict_improvement(self):
        rows=[{"score":v,"status":"COMPLETE"} for v in [None,.2,.2,.19,.3]]
        rows += [{"score":.5,"status":"PENDING"}]
        self.assertEqual(list(record.milestones(rows)),[rows[1],rows[4]])

    def test_gallery(self):
        self.assertEqual(len(GAMES),len({g["id"] for g in GAMES}))
        for g in GAMES:
            with self.subTest(game=g["id"]):
                self.assertTrue((ROOT/"licenses"/(g["game"]+".txt")).exists())
                self.assertRegex(g["record"],"^[a-f0-9]{64}$")
                if g["kind"] in ("agent","local"):
                    self.assertEqual(len(g["minutes"]),10)
                    self.assertEqual(g["minutes"],sorted(g["minutes"], reverse=g.get("lower", False)))
                    self.assertEqual(g["minutes"][-1],g["peak"])
                    self.assertEqual(len(g["screens"]),20)
                    for step in g["screens"]:
                        img=SITE/"play"/g["id"]/(str(step["frame"])+".jpg")
                        self.assertTrue(img.is_file())
                        if step["action"]:
                            self.assertLessEqual(step["action"][0],step["frame"])
                if "video" in g:
                    file=SITE/"play"/g["video"]
                    for ext in [".json",".jpg",".mp4"]:
                        self.assertTrue(file.with_suffix(ext).is_file())
                    tape=json.loads(file.with_suffix(".json").read_bytes())
                    self.assertEqual(tape["duration"],120)
                    self.assertEqual(tape["game"],g["game"])
                    self.assertEqual(tape["seed"],g["seed"])
                    self.assertEqual(tape["score"][-1][1],tape["peak"])
                    if g["kind"]=="control":
                        self.assertEqual(tape["notebook"],json.loads((SITE/"data/kite.json").read_bytes())["sha256"])
                        self.assertEqual(tape["peak"],g["peak"])
                    elif g["kind"]=="local":
                        manifest = build.RELEASE
                        if g["release"] in {"Glimmer", "Shelter"}:
                            archive = g["release"].lower() + ".json"
                            manifest = json.loads((SITE/"data"/archive).read_bytes())
                        if g["release"] != "Shelter":
                            self.assertTrue(tape["includes_idle_steps"])
                            self.assertTrue(all(isinstance(dt, (int,float)) and dt >= 0
                                                for _, seq in tape["actions"] for _,dt in seq))
                        self.assertEqual(g["controller"],manifest["policy"])
                        self.assertEqual(g["release"],manifest["name"])
                        self.assertEqual(tape["log_sha256"],g["record"])
                        self.assertEqual(tape["peak"],g["minutes"][1])
                        self.assertEqual(g["backend"],"27B local")
                        self.assertTrue(all(0 <= f < 2400 for f in tape["images"]))
                    else:
                        self.assertEqual(g["replay"]["minutes"],g["minutes"][:2])
                        self.assertEqual(tape["peak"],g["minutes"][1])

    def test_paired_boards(self):
        study = json.loads((SITE/"data/lattice-boards.json").read_bytes())
        self.assertEqual(study["seconds"], 600)
        self.assertEqual(study["controller_sha256"]["lattice"], build.RELEASE["policy"])
        logs = set()
        linked = 0
        for row in study["tasks"]:
            self.assertRegex(row["first_screen_sha256"], "^[a-f0-9]{64}$")
            for arm in ["before", "lattice"]:
                item = row[arm]
                self.assertNotIn(item["log_sha256"], logs)
                logs.add(item["log_sha256"])
                self.assertEqual(item["value"] is None, item["reached_s"] is None)
                if item["reached_s"] is not None:
                    self.assertTrue(0 <= item["reached_s"] <= study["seconds"])
            for g in GAMES:
                if g["record"] == row["lattice"]["log_sha256"]:
                    self.assertEqual(g["game"], row["game"])
                    self.assertEqual(g["seed"], row["seed"])
                    self.assertEqual(g["peak"], row["lattice"]["value"])
                    linked += 1
        self.assertEqual((len(logs), linked), (16, 7))

    def test_timing_evidence(self):
        trial = json.loads((SITE/"data/glimmer-timing.json").read_bytes())
        runs = trial["short_trials"]
        self.assertEqual(len(runs), 9)
        self.assertEqual(len({r["log_sha256"] for r in runs}), 9)
        for seed in {r["seed"] for r in runs}:
            group = [r for r in runs if r["seed"] == seed]
            self.assertEqual(sorted(r["delay_ms"] for r in group), [0, 50, 100])
            self.assertEqual(len({r["seconds"] for r in group}), 1)
            self.assertEqual(len({r["first_screen_sha256"] for r in group}), 1)
        run = trial["local_release_run"]
        recording, = [g for g in GAMES if g["record"] == run["log_sha256"]]
        self.assertEqual(recording["peak"], run["score"])
        self.assertEqual(recording["duration"], run["seconds"])
        self.assertEqual(run["delay_ms"], 50)

    def test_idle_steps_keep_their_duration(self):
        test = {"tool":"sequence","params":{"steps":[
            {"duration_frames":2}, {"keys":["ArrowUp"],"duration_frames":1},
            {"duration_ms":50}]}}
        self.assertEqual(replay.compact(test), [["release",100], ["ArrowUp",50], ["release",50]])

    def test_local_links(self):
        for doc in ROOT.glob("*.md"):
            for path in re.findall(r'\]\(([^)\s]+)\)',doc.read_text(encoding="utf8")):
                if not path.startswith(("https:","http:","#")):
                    self.assertTrue((ROOT/path.split("#")[0]).exists(),path)
