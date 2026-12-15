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


def assemble(upstream=None):
    """Replace editable code cells. Optionally restore the upstream example dispatch."""
    obj = json.loads((AGENT / "agent.ipynb").read_bytes())
    for filename, i in RELEASE["cells"].items():
        cell = obj["cells"][i]
        code = (AGENT / filename).read_text(encoding="utf8")
        if cell["source"][0].startswith("%%writefile "):
            code = cell["source"][0] + code
        cell["source"] = code.splitlines(keepends=True)
    if upstream:
        raw = upstream.read_bytes()
        if digest(raw) != RELEASE["upstream_v22"]:
            raise ValueError("Expected the unmodified v22 notebook specified in agent/release.json")
        obj["cells"][24]["source"] = "".join(json.loads(raw)["cells"][22]["source"]).splitlines(True)
    return encode(obj)


def build(output, owner, upstream=None, prefix="gga-research"):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", owner) or not re.fullmatch(r"[a-z0-9-]+", prefix):
        raise ValueError("Invalid account name or slug prefix")
    body = assemble(upstream)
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
        print("Byte-identical to the recorded competition notebook.")
    elif value == RELEASE["export_sha256"]:
        print("Public export. The four sample games are routed by ID.")
    else:
        print("Modified notebook. The archived score does not apply.")
