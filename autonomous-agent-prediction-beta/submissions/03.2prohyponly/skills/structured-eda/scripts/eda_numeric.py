from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
from eda_common import TaskContext, run_standalone, safe_auc


def analyze(ctx: TaskContext) -> dict:
    details, missing_signal = [], []
    for column in ctx.types["numeric"][:200]:
        series = pd.to_numeric(ctx.train[column], errors="coerce")
        values = series.dropna()
        if len(values) == 0:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        if iqr > 0:
            outlier = float(((values < q1 - 3 * iqr) | (values > q3 + 3 * iqr)).mean())
        else:
            outlier = 0.0
        skew = float(values.skew()) if len(values) >= 3 else 0.0
        details.append({
            "column": column,
            "skew": skew,
            "outlier_3iqr_ratio": outlier,
            "missing_ratio": float(series.isna().mean()),
            "unique": int(values.nunique()),
            "median": float(values.median()),
        })
        indicator = series.isna().astype(float).to_numpy()
        if 0 < indicator.sum() < len(indicator):
            score = safe_auc(ctx.y, indicator)
            if score >= 0.55:
                missing_signal.append({"column": column, "missing_indicator_auc": score})
    details.sort(key=lambda item: abs(item["skew"]), reverse=True)
    missing_signal.sort(key=lambda item: item["missing_indicator_auc"], reverse=True)
    return {
        "numeric_details": details,
        "highly_skewed": [item for item in details if abs(item["skew"]) >= 2.0],
        "heavy_outlier_columns": [item for item in details if item["outlier_3iqr_ratio"] >= 0.01],
        "predictive_missingness": missing_signal,
    }


if __name__ == "__main__":
    run_standalone("numeric", analyze)
