"""Write a valid prior first, then replace it with a bounded quick model when possible."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from model_common import SEED, load_task, write_submission


def quick_matrix(task):
    train_columns, test_columns = [], []
    for column in task.features[:120]:
        combined = pd.concat([task.train[column], task.test[column]], ignore_index=True)
        if pd.api.types.is_numeric_dtype(combined):
            values = pd.to_numeric(combined, errors="coerce")
            median = float(values.iloc[: len(task.train)].median())
            if not np.isfinite(median):
                median = 0.0
            values = values.fillna(median)
        else:
            codes, _ = pd.factorize(combined.fillna("__MISSING__").astype(str), sort=True)
            values = pd.Series(codes, dtype=float)
        train_columns.append(values.iloc[: len(task.train)].to_numpy(float))
        test_columns.append(values.iloc[len(task.train):].to_numpy(float))
    if not train_columns:
        return np.zeros((len(task.train), 1)), np.zeros((len(task.test), 1))
    return np.column_stack(train_columns), np.column_stack(test_columns)


def main():
    task = load_task()
    output = task.root / "quick_baseline.csv"
    prior = float(np.clip(np.mean(task.y), 1e-6, 1 - 1e-6))
    write_submission(output, np.full(len(task.test), prior), task)
    method = "prior"
    error = None
    try:
        from catboost import CatBoostClassifier
        features = task.train[task.features].copy()
        test = task.test[task.features].copy()
        cats = []
        for column in task.features:
            if not pd.api.types.is_numeric_dtype(features[column]):
                features[column] = features[column].fillna("__MISSING__").astype(str)
                test[column] = test[column].fillna("__MISSING__").astype(str)
                cats.append(column)
            else:
                features[column] = pd.to_numeric(features[column], errors="coerce")
                test[column] = pd.to_numeric(test[column], errors="coerce")
        model = CatBoostClassifier(
            iterations=260, depth=6, learning_rate=0.06, loss_function="Logloss",
            eval_metric="AUC", l2_leaf_reg=6.0, random_seed=SEED, verbose=False,
            allow_writing_files=False, thread_count=4,
        )
        model.fit(features, task.y, cat_features=cats)
        prediction = model.predict_proba(test)[:, 1]
        if np.std(prediction) > 1e-9:
            write_submission(output, prediction, task)
            method = "catboost"
    except Exception as cat_error:
        try:
            train_matrix, test_matrix = quick_matrix(task)
            model = HistGradientBoostingClassifier(
                learning_rate=0.07, max_iter=180, max_leaf_nodes=15,
                l2_regularization=4.0, early_stopping=True, random_state=SEED,
            )
            model.fit(train_matrix, task.y)
            prediction = model.predict_proba(test_matrix)[:, 1]
            if np.std(prediction) > 1e-9:
                write_submission(output, prediction, task)
                method = "histgb"
        except Exception as hist_error:
            error = {
                "catboost": f"{type(cat_error).__name__}:{cat_error}",
                "histgb": f"{type(hist_error).__name__}:{hist_error}",
            }
    print("QUICK_MANIFEST=" + json.dumps({
        "candidate": str(output.resolve()), "method": method, "error": error,
        "rows": len(task.train), "features": len(task.features),
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
