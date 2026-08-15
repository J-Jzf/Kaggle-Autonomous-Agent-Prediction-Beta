"""Load data once and execute all independently callable EDA tools concurrently."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import asyncio
import json
import time

from eda_common import load_context, write_json
import eda_basic
import eda_types
import eda_quality
import eda_identifiers
import eda_numeric
import eda_categories
import eda_signals
import eda_drift
import eda_structure

TOOLS = {
    "basic": eda_basic.analyze,
    "types": eda_types.analyze,
    "quality": eda_quality.analyze,
    "identifiers": eda_identifiers.analyze,
    "numeric": eda_numeric.analyze,
    "categories": eda_categories.analyze,
    "signals": eda_signals.analyze,
    "drift": eda_drift.analyze,
    "structure": eda_structure.analyze,
}


async def execute(name, function, context):
    started = time.time()
    try:
        payload = await asyncio.to_thread(function, context)
        payload["_tool_seconds"] = round(time.time() - started, 3)
        return name, payload, None
    except Exception as exc:
        return name, {}, f"{type(exc).__name__}:{exc}"


async def main():
    started = time.time()
    context = load_context()
    results = await asyncio.gather(*[
        execute(name, function, context) for name, function in TOOLS.items()
    ])
    report = {"version": 1, "tools": {}, "errors": {}}
    for name, payload, error in results:
        if error:
            report["errors"][name] = error
        else:
            report["tools"][name] = payload
            write_json(context.root / "eda_parts" / f"{name}.json", payload)
    report["elapsed_seconds"] = round(time.time() - started, 3)
    report["completed_tools"] = sorted(report["tools"])
    path = write_json(context.root / "eda_profile.json", report)
    manifest = {
        "profile": path,
        "completed_tools": report["completed_tools"],
        "errors": report["errors"],
        "rows": report.get("tools", {}).get("basic", {}).get("rows_train"),
        "features": report.get("tools", {}).get("basic", {}).get("feature_count"),
        "seconds": report["elapsed_seconds"],
    }
    print("EDA_MANIFEST=" + json.dumps(manifest, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    asyncio.run(main())
