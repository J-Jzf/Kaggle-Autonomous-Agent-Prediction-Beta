from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eda_common import TaskContext, run_standalone


def analyze(ctx: TaskContext) -> dict:
    total = max(len(ctx.features), 1)
    counts = {name: len(columns) for name, columns in ctx.types.items()}
    low_card_numeric = [
        column for column in ctx.types["numeric"]
        if ctx.train[column].nunique(dropna=True) <= max(12, min(40, int(len(ctx.train) ** 0.5)))
    ]
    high_cardinality = [
        column for column in ctx.types["categorical"] + ctx.types["text"]
        if ctx.train[column].nunique(dropna=True) >= min(200, max(30, len(ctx.train) // 20))
    ]
    return {
        "columns": ctx.types,
        "counts": counts,
        "ratios": {name: count / total for name, count in counts.items()},
        "low_cardinality_numeric": low_card_numeric,
        "high_cardinality_categorical_or_text": high_cardinality,
    }


if __name__ == "__main__":
    run_standalone("types", analyze)
