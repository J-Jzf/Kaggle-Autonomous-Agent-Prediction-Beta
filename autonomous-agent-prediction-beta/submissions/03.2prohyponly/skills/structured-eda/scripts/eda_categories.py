from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pandas as pd
from eda_common import TaskContext, run_standalone


def analyze(ctx: TaskContext) -> dict:
    details = []
    columns = ctx.types["categorical"] + ctx.types["boolean"] + ctx.types["text"]
    for column in columns[:250]:
        train_values = ctx.train[column].fillna("__MISSING__").astype(str)
        test_values = ctx.test[column].fillna("__MISSING__").astype(str)
        known = set(pd.unique(train_values))
        unseen_mask = ~test_values.isin(known)
        counts = train_values.value_counts(normalize=True)
        details.append({
            "column": column,
            "train_cardinality": int(train_values.nunique()),
            "test_cardinality": int(test_values.nunique()),
            "unseen_test_value_ratio": float(test_values[unseen_mask].nunique() / max(test_values.nunique(), 1)),
            "unseen_test_row_ratio": float(unseen_mask.mean()),
            "rare_train_row_ratio": float(train_values.isin(counts[counts < 0.005].index).mean()),
            "top_frequency": float(counts.iloc[0]) if len(counts) else 1.0,
        })
    details.sort(key=lambda item: item["unseen_test_row_ratio"], reverse=True)
    return {
        "categorical_details": details,
        "high_unseen_columns": [
            item for item in details if item["unseen_test_row_ratio"] >= 0.05
        ],
    }


if __name__ == "__main__":
    run_standalone("categories", analyze)
