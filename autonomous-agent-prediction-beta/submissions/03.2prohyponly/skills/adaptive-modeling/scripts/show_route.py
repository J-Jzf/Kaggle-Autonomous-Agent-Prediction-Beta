from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import json
from model_common import load_task, read_route

if __name__ == "__main__":
    task = load_task()
    plan = read_route(task.root)
    view = {
        "primary_route": plan["primary_route"],
        "probe_candidates": plan["probe_candidates"],
        "preprocessors": plan["preprocessors"],
        "model_preprocessor": plan["model_preprocessor"],
    }
    print("ROUTE_VIEW=" + json.dumps(view, sort_keys=True, separators=(",", ":")))
