from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
from eda_common import SEED, TaskContext, run_standalone


def analyze(ctx: TaskContext) -> dict:
    columns = ctx.features[:80]
    train_sample = (
        ctx.train[columns].sample(20000, random_state=SEED)
        if len(ctx.train) > 20000 else ctx.train[columns]
    )
    test_sample = (
        ctx.test[columns].sample(20000, random_state=SEED + 1)
        if len(ctx.test) > 20000 else ctx.test[columns]
    )
    train_hash = pd.util.hash_pandas_object(train_sample, index=False)
    test_hash = pd.util.hash_pandas_object(test_sample, index=False)
    train_duplicate_ratio = float(train_hash.duplicated(keep=False).mean())
    overlap_ratio = float(test_hash.isin(set(train_hash.to_numpy())).mean())

    group_tokens = ("group", "user", "customer", "account", "patient", "entity", "device", "session")
    group_candidates = []
    for column in ctx.features:
        unique = int(ctx.train[column].nunique(dropna=True))
        repeated_ratio = 1.0 - unique / max(ctx.train[column].notna().sum(), 1)
        name_hint = any(token in str(column).lower() for token in group_tokens)
        if 2 <= unique <= max(3, len(ctx.train) // 2) and (
            name_hint or repeated_ratio >= 0.20
        ):
            group_candidates.append({
                "column": column,
                "groups": unique,
                "repeated_ratio": repeated_ratio,
                "name_hint": name_hint,
            })
    group_candidates.sort(
        key=lambda item: (item["name_hint"], item["repeated_ratio"]), reverse=True
    )

    time_candidates = []
    for column in ctx.types["datetime"]:
        train_time = pd.to_datetime(ctx.train[column], errors="coerce", format="mixed")
        test_time = pd.to_datetime(ctx.test[column], errors="coerce", format="mixed")
        if train_time.notna().any() and test_time.notna().any():
            time_candidates.append({
                "column": column,
                "train_min": str(train_time.min()),
                "train_max": str(train_time.max()),
                "test_min": str(test_time.min()),
                "test_max": str(test_time.max()),
                "test_after_train": bool(test_time.min() > train_time.max()),
                "train_monotonic": bool(train_time.dropna().is_monotonic_increasing),
            })
    return {
        "train_duplicate_row_ratio_sampled": train_duplicate_ratio,
        "test_rows_overlapping_train_ratio_sampled": overlap_ratio,
        "possible_group_columns": group_candidates[:30],
        "possible_time_columns": time_candidates,
        "has_group_structure": bool(group_candidates),
        "has_time_structure": bool(time_candidates),
    }


if __name__ == "__main__":
    run_standalone("structure", analyze)
