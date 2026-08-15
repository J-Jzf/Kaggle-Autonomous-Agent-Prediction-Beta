from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import hashlib
import numpy as np
import pandas as pd
from eda_common import SEED, TaskContext, run_standalone


def analyze(ctx: TaskContext) -> dict:
    constants, near_constants, high_missing = [], [], []
    for column in ctx.features:
        series = ctx.train[column]
        unique = int(series.nunique(dropna=False))
        if unique <= 1:
            constants.append(column)
        else:
            dominant = float(series.value_counts(dropna=False, normalize=True).iloc[0])
            if dominant >= 0.995:
                near_constants.append({"column": column, "dominant_ratio": dominant})
        missing = float(series.isna().mean())
        if missing >= 0.50:
            high_missing.append({"column": column, "missing_ratio": missing})

    rng = np.random.default_rng(SEED)
    sample_index = (
        np.sort(rng.choice(len(ctx.train), 5000, replace=False))
        if len(ctx.train) > 5000 else np.arange(len(ctx.train))
    )
    signatures: dict[str, list[str]] = {}
    for column in ctx.features[:400]:
        hashed = pd.util.hash_pandas_object(
            ctx.train.iloc[sample_index][column], index=False
        ).to_numpy()
        signature = hashlib.sha1(hashed.tobytes()).hexdigest()
        signatures.setdefault(signature, []).append(column)
    duplicate_groups = [columns for columns in signatures.values() if len(columns) > 1]
    return {
        "constant_columns": constants,
        "near_constant_columns": near_constants,
        "high_missing_columns": high_missing,
        "duplicate_column_groups_sampled": duplicate_groups,
        "all_missing_test_columns": [
            column for column in ctx.features if ctx.test[column].isna().all()
        ],
    }


if __name__ == "__main__":
    run_standalone("quality", analyze)
