from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import json
from model_common import runtime_workdir

if __name__ == "__main__":
    path = runtime_workdir() / "finalist_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("finalist_manifest.json is missing")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    view = {
        "candidates": manifest.get("candidates", [])[:3],
        "metrics": manifest.get("metrics", []),
    }
    print("FINALIST_VIEW=" + json.dumps(view, sort_keys=True, separators=(",", ":")))
