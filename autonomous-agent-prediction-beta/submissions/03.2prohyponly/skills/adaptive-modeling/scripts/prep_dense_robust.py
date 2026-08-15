from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import json
from model_common import load_task
from preprocess_core import prepare_dense_robust

if __name__ == "__main__":
    metadata = prepare_dense_robust(load_task())
    print("PREPROCESS_MANIFEST=" + json.dumps(metadata, sort_keys=True, separators=(",", ":")))
