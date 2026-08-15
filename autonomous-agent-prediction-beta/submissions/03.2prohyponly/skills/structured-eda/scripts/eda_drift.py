from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import time
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from eda_common import SEED, TaskContext, run_standalone


def _sample(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame.reset_index(drop=True)
    return frame.sample(limit, random_state=seed).reset_index(drop=True)


def analyze(ctx: TaskContext) -> dict:
    started = time.time()
    train = _sample(ctx.train, 6000, SEED)
    test = _sample(ctx.test, 6000, SEED + 1)
    numeric = []
    for column in ctx.types["numeric"][:80]:
        a = pd.to_numeric(train[column], errors="coerce").dropna()
        b = pd.to_numeric(test[column], errors="coerce").dropna()
        if len(a) >= 5 and len(b) >= 5:
            statistic, pvalue = ks_2samp(a, b)
            numeric.append({
                "column": column,
                "ks": float(statistic),
                "pvalue": float(pvalue),
                "median_shift_iqr": float(
                    abs(a.median() - b.median()) / (abs(a.quantile(0.75) - a.quantile(0.25)) + 1e-8)
                ),
            })
    numeric.sort(key=lambda item: item["ks"], reverse=True)

    categorical = []
    category_columns = (
        ctx.types["categorical"] + ctx.types["boolean"] + ctx.types["text"]
    )[:60]
    for column in category_columns:
        a = train[column].fillna("__MISSING__").astype(str)
        b = test[column].fillna("__MISSING__").astype(str)
        levels = pd.Index(pd.unique(pd.concat([a, b], ignore_index=True)))
        pa = a.value_counts(normalize=True).reindex(levels, fill_value=0.0)
        pb = b.value_counts(normalize=True).reindex(levels, fill_value=0.0)
        total_variation = float(0.5 * np.abs(pa.to_numpy() - pb.to_numpy()).sum())
        categorical.append({"column": column, "total_variation": total_variation})
    categorical.sort(key=lambda item: item["total_variation"], reverse=True)

    adversarial_auc = None
    adversarial_error = None
    columns = ctx.features[:80]
    combined = pd.concat([train[columns], test[columns]], ignore_index=True)
    domain = np.r_[np.zeros(len(train), dtype=int), np.ones(len(test), dtype=int)]
    matrix = []
    for column in columns:
        series = combined[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            median = float(values.median()) if values.notna().any() else 0.0
            matrix.append(values.fillna(median).to_numpy(float))
        else:
            codes, _ = pd.factorize(series.fillna("__MISSING__").astype(str), sort=True)
            matrix.append(codes.astype(float))
    if matrix and np.bincount(domain).min() >= 2:
        X = np.column_stack(matrix)
        fit_index, valid_index = train_test_split(
            np.arange(len(domain)), test_size=0.25, stratify=domain, random_state=SEED + 22
        )
        try:
            model = HistGradientBoostingClassifier(
                max_iter=120, max_leaf_nodes=15, learning_rate=0.07,
                l2_regularization=4.0, early_stopping=True, random_state=SEED,
            )
            model.fit(X[fit_index], domain[fit_index])
            raw_auc = float(
                roc_auc_score(domain[valid_index], model.predict_proba(X[valid_index])[:, 1])
            )
            adversarial_auc = max(raw_auc, 1.0 - raw_auc)
        except Exception as exc:
            adversarial_error = f"{type(exc).__name__}:{exc}"
    return {
        "numeric_drift": numeric[:50],
        "categorical_drift": categorical[:40],
        "adversarial_validation_auc": adversarial_auc,
        "adversarial_error": adversarial_error,
        "high_drift": bool(adversarial_auc is not None and adversarial_auc >= 0.75),
        "seconds": round(time.time() - started, 3),
    }


if __name__ == "__main__":
    run_standalone("drift", analyze)
