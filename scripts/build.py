"""Build two offline Kaggle notebooks. Nothing is uploaded by this command."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "agent"
RELEASE = json.loads((AGENT / "release.json").read_text(encoding="utf8"))


def encode(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False).encode("utf8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_bundle(folder=None):
    """Rebuild the auxiliary Python dataset from the editable source tree."""
    source = folder if folder is not None else AGENT / "assist"
    files = {}
    for path in sorted(source.glob("*.py")):
        if not re.fullmatch(r"[a-z0-9_]+\.py", path.name):
            raise ValueError("Unexpected source filename")
        text = path.read_text(encoding="utf8")
        compile(text, path.name, "exec")
        files[path.name] = text.splitlines(True)
    if not files or "entry.py" not in files:
        raise ValueError("Incomplete source directory")
    license_lines = (ROOT / "LICENSE").read_text(encoding="utf8").splitlines()
    obj = dict(license=license_lines, sources=files)
    data = json.dumps(obj, ensure_ascii=False, indent=1).encode("utf8")
    checksum = digest(data)
    return data, {"file": f"gga-python-{checksum[:16]}.json", "sha": checksum, "count": len(files)}


def assemble(upstream=None, bundle=None):
    """Replace editable code cells. Optionally restore the upstream example dispatch."""
    obj = json.loads((AGENT / "agent.ipynb").read_bytes())
    for filename, i in RELEASE["cells"].items():
        cell = obj["cells"][i]
        code = (AGENT / filename).read_text(encoding="utf8")
        if cell["source"][0].startswith("%%writefile "):
            code = cell["source"][0] + code
        cell["source"] = code.splitlines(keepends=True)
    # The loader checks the exact filename, SHA-256 and source file count.
    current = source_bundle()[1] if bundle is None else bundle
    expected = RELEASE["source_bundle"]
    cells = [c for c in obj["cells"] if "def _write_assist_sources(" in "".join(c["source"])]
    if len(cells) != 1:
        raise ValueError("Missing or ambiguous source loader")
    loader = "".join(cells[0]["source"])
    for field in ("file", "sha"):
        loader = loader.replace(expected[field], current[field])
    loader = loader.replace(f"len(files)!={expected['count']}", f"len(files)!={current['count']}")
    cells[0]["source"] = loader.splitlines(True)
    if upstream:
        raw = upstream.read_bytes()
        if digest(raw) != RELEASE["upstream_v22"]:
            raise ValueError("Expected the unmodified v22 notebook specified in agent/release.json")
        obj["cells"][RELEASE["dispatch_cell"]]["source"] = "".join(json.loads(raw)["cells"][22]["source"]).splitlines(True)
    return encode(obj)


def build(output, owner, upstream=None, prefix="gga-research"):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", owner) or not re.fullmatch(r"[a-z0-9-]+", prefix):
        raise ValueError("Invalid account name or slug prefix")
    raw_sources, bundle = source_bundle()
    body = assemble(upstream, bundle)
    source_folder = output / "source"
    source_folder.mkdir(parents=True, exist_ok=True)
    (source_folder / bundle["file"]).write_bytes(raw_sources)
    (source_folder / "dataset-metadata.json").write_bytes(encode({
        "id": owner + "/" + prefix + "-source",
        "title": prefix.replace("-", " ") + " source",
        "licenses": [{"name": "MIT"}]
    }))
    operators = (AGENT / "operators.ipynb").read_bytes()
    if digest(operators) != RELEASE["operators_sha256"]:
        raise ValueError("Unexpected operator notebook")
    for stage, raw in [("operators", operators), ("agent", body)]:
        dest = output / stage
        dest.mkdir(parents=True, exist_ok=True)
        slug = prefix + "-" + stage
        meta = dict(RELEASE["kernel"], is_private=True, id=owner + "/" + slug,
                    title=slug.replace("-", " "), code_file="candidate.ipynb",
                    kernel_sources=[] if stage == "operators" else [owner + "/" + prefix + "-operators"])
        if stage == "agent":
            meta["dataset_sources"] = [*meta["dataset_sources"],
                                       owner + "/" + prefix + "-source",
                                       owner + "/" + prefix + "-assets"]
        (dest / "candidate.ipynb").write_bytes(raw)
        (dest / "kernel-metadata.json").write_bytes(encode(meta))
    return digest(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", required=True, help="Your Kaggle handle")
    p.add_argument("--output", type=Path, default=ROOT / "build")
    p.add_argument("--prefix", default="gga-research", help="Two new, unused notebook slugs")
    p.add_argument("--base", type=Path, help="Optional original public ozertuu v22 .ipynb")
    a = p.parse_args()
    value = build(a.output, a.owner, a.base, a.prefix)
    print("Agent SHA-256", value)
    if value == RELEASE["sha256"]:
        print("Byte-identical to the archived submission notebook.")
    elif value == RELEASE["export_sha256"]:
        print("Public export. The four sample games are routed by ID.")
    else:
        print("Modified notebook. The archived score does not apply.")
    print("Source build only. Model files are separate. See agent/assets.json and METHOD.md.")
