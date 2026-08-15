from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.feature_selection import mutual_info_classif

from eda_common import SEED, TaskContext, run_standalone, safe_auc


def _sample_indices(y: np.ndarray, limit: int) -> np.ndarray:
    if len(y) <= limit:
        return np.arange(len(y))
    indices, _ = train_test_split(
        np.arange(len(y)), train_size=limit, stratify=y, random_state=SEED
    )
    return np.sort(indices)


def _ordinal_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = []
    for column in columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            median = float(numeric.median()) if numeric.notna().any() else 0.0
            values.append(numeric.fillna(median).to_numpy(float))
        else:
            codes, _ = pd.factorize(series.fillna("__MISSING__").astype(str), sort=True)
            values.append(codes.astype(float))
    return np.column_stack(values) if values else np.zeros((len(frame), 1))


def _categorical_oof_auc(series: pd.Series, y: np.ndarray) -> float:
    minority = int(np.bincount(y, minlength=2).min())
    if minority < 2:
        return 0.5
    splitter = StratifiedKFold(
        n_splits=max(2, min(3, minority)), shuffle=True, random_state=SEED
    )
    values = series.fillna("__MISSING__").astype(str).reset_index(drop=True)
    prediction = np.zeros(len(values))
    for fit_index, valid_index in splitter.split(np.zeros(len(y)), y):
        prior = float(np.mean(y[fit_index]))
        stats = pd.DataFrame({
            "key": values.iloc[fit_index].to_numpy(), "y": y[fit_index]
        }).groupby("key", sort=False).y.agg(["sum", "count"])
        mapping = (stats["sum"] + 12.0 * prior) / (stats["count"] + 12.0)
        prediction[valid_index] = (
            values.iloc[valid_index].map(mapping).fillna(prior).to_numpy()
        )
    return safe_auc(y, prediction)


def analyze(ctx: TaskContext) -> dict:
    started = time.time()
    indices = _sample_indices(ctx.y, 8000)
    frame = ctx.train.iloc[indices].reset_index(drop=True)
    y = ctx.y[indices]
    numeric_auc = []
    for column in ctx.types["numeric"][:120]:
        values = pd.to_numeric(frame[column], errors="coerce")
        median = float(values.median()) if values.notna().any() else 0.0
        numeric_auc.append({
            "column": column,
            "auc": safe_auc(y, values.fillna(median).to_numpy()),
        })
    numeric_auc.sort(key=lambda item: item["auc"], reverse=True)

    categorical_auc = []
    category_columns = (
        ctx.types["categorical"] + ctx.types["boolean"] + ctx.types["text"]
    )[:30]
    for column in category_columns:
        categorical_auc.append({
            "column": column,
            "auc": _categorical_oof_auc(frame[column], y),
        })
    categorical_auc.sort(key=lambda item: item["auc"], reverse=True)

    mi_columns = ctx.features[:100]
    mi_matrix = _ordinal_matrix(frame, mi_columns)
    discrete = [
        column not in ctx.types["numeric"] for column in mi_columns
    ]
    try:
        mi = mutual_info_classif(
            mi_matrix, y, discrete_features=discrete, random_state=SEED
        )
    except Exception:
        mi = np.zeros(len(mi_columns))
    mutual_information = [
        {"column": column, "mi": float(value)}
        for column, value in sorted(
            zip(mi_columns, mi), key=lambda item: item[1], reverse=True
        )[:40]
    ]

    probes: dict[str, float | str | None] = {
        "logistic_auc": None,
        "histgb_auc": None,
        "spline_auc": None,
    }
    counts = np.bincount(y, minlength=2)
    if counts.min() >= 2 and len(y) >= 40:
        fit_index, valid_index = train_test_split(
            np.arange(len(y)), test_size=0.24, stratify=y, random_state=SEED + 9
        )
        cats = [
            column for column in ctx.types["categorical"] + ctx.types["boolean"]
            if column in frame.columns
        ][:40]
        nums = [column for column in ctx.types["numeric"] if column in frame.columns][:60]
        transformer = ColumnTransformer([
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler()),
                ]),
                nums,
            ),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore", min_frequency=2, max_categories=64
                        ),
                    ),
                ]),
                cats,
            ),
        ])
        logistic = Pipeline([
            ("features", transformer),
            ("model", LogisticRegression(C=0.4, max_iter=800, solver="liblinear")),
        ])
        try:
            logistic.fit(frame.iloc[fit_index], y[fit_index])
            probes["logistic_auc"] = float(
                roc_auc_score(y[valid_index], logistic.predict_proba(frame.iloc[valid_index])[:, 1])
            )
        except Exception as exc:
            probes["logistic_error"] = f"{type(exc).__name__}:{exc}"

        probe_columns = (nums + cats)[:60]
        matrix = _ordinal_matrix(frame, probe_columns)
        try:
            hist = HistGradientBoostingClassifier(
                learning_rate=0.07, max_iter=140, max_leaf_nodes=15,
                l2_regularization=3.0, early_stopping=True, random_state=SEED,
            )
            hist.fit(matrix[fit_index], y[fit_index])
            probes["histgb_auc"] = float(
                roc_auc_score(y[valid_index], hist.predict_proba(matrix[valid_index])[:, 1])
            )
        except Exception as exc:
            probes["histgb_error"] = f"{type(exc).__name__}:{exc}"

        spline_columns = nums[: min(12, len(nums))]
        if spline_columns:
            spline = Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "spline",
                    SplineTransformer(n_knots=5, degree=3, include_bias=False),
                ),
                ("scale", StandardScaler(with_mean=False)),
                (
                    "model",
                    LogisticRegression(C=0.2, max_iter=1200, solver="liblinear"),
                ),
            ])
            try:
                spline.fit(frame.iloc[fit_index][spline_columns], y[fit_index])
                probes["spline_auc"] = float(
                    roc_auc_score(
                        y[valid_index],
                        spline.predict_proba(frame.iloc[valid_index][spline_columns])[:, 1],
                    )
                )
            except Exception as exc:
                probes["spline_error"] = f"{type(exc).__name__}:{exc}"

    return {
        "univariate_numeric_auc": numeric_auc[:40],
        "univariate_categorical_oof_auc": categorical_auc[:30],
        "mutual_information": mutual_information,
        "simple_model_probes": probes,
        "sample_rows": len(indices),
        "seconds": round(time.time() - started, 3),
    }


if __name__ == "__main__":
    run_standalone("signals", analyze)
