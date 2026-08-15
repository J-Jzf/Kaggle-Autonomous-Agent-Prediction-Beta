from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
from eda_common import TaskContext, run_standalone


def analyze(ctx: TaskContext) -> dict:
    counts = np.bincount(ctx.y, minlength=2)
    return {
        "rows_train": len(ctx.train),
        "rows_test": len(ctx.test),
        "feature_count": len(ctx.features),
        "id_column": ctx.id_col,
        "target_column": ctx.target_col,
        "target_mapping": ctx.target_mapping,
        "class_counts": {"0": int(counts[0]), "1": int(counts[1])},
        "positive_rate": float(np.mean(ctx.y)),
        "minority_count": int(counts.min()),
        "imbalance_ratio": float(counts.max() / max(counts.min(), 1)),
        "train_memory_mb": float(ctx.train.memory_usage(deep=True).sum() / 2**20),
        "test_memory_mb": float(ctx.test.memory_usage(deep=True).sum() / 2**20),
        "paths": {
            "train": ctx.train_path,
            "test": ctx.test_path,
            "sample_submission": ctx.sample_path,
        },
    }


if __name__ == "__main__":
    run_standalone("basic", analyze)
