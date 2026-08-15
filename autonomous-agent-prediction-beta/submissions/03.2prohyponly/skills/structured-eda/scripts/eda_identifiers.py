from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
from eda_common import TaskContext, run_standalone


def analyze(ctx: TaskContext) -> dict:
    low_card_integer, id_like, monotonic = [], [], []
    id_tokens = ("id", "index", "key", "uuid", "record", "row")
    for column in ctx.features:
        series = ctx.train[column]
        non_missing = int(series.notna().sum())
        unique = int(series.nunique(dropna=True))
        unique_ratio = unique / max(non_missing, 1)
        name_hint = any(token in str(column).lower() for token in id_tokens)
        if pd.api.types.is_integer_dtype(series) and 2 <= unique <= max(
            12, min(50, int(len(series) ** 0.5))
        ):
            low_card_integer.append({"column": column, "cardinality": unique})
        if unique_ratio >= 0.98:
            id_like.append({
                "column": column,
                "unique_ratio": unique_ratio,
                "name_hint": name_hint,
                "also_unique_in_test": bool(ctx.test[column].nunique(dropna=True) >= 0.98 * max(ctx.test[column].notna().sum(), 1)),
            })
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
            if len(values) >= 8 and (
                np.all(np.diff(values) >= 0) or np.all(np.diff(values) <= 0)
            ):
                monotonic.append(column)
    return {
        "low_cardinality_integer_columns": low_card_integer,
        "suspected_id_columns": id_like,
        "monotonic_index_like_columns": monotonic,
    }


if __name__ == "__main__":
    run_standalone("identifiers", analyze)
