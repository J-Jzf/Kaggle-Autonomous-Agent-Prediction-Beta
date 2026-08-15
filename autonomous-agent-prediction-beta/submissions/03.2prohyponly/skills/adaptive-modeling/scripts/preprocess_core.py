"""Reusable route-specific preprocessing artifact builders."""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model_common import Task, artifact_dir, write_json


def _date_parts(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]):
    train = train.copy()
    test = test.copy()
    created = []
    for column in columns:
        a = pd.to_datetime(train[column], errors="coerce", format="mixed")
        b = pd.to_datetime(test[column], errors="coerce", format="mixed")
        reference = a.min()
        for suffix, left, right in [
            ("year", a.dt.year, b.dt.year),
            ("month", a.dt.month, b.dt.month),
            ("day", a.dt.day, b.dt.day),
            ("dow", a.dt.dayofweek, b.dt.dayofweek),
            ("hour", a.dt.hour, b.dt.hour),
            (
                "elapsed_days",
                (a - reference).dt.total_seconds() / 86400.0,
                (b - reference).dt.total_seconds() / 86400.0,
            ),
        ]:
            name = f"{column}__{suffix}"
            train[name] = left
            test[name] = right
            created.append(name)
        for suffix, left, right, period in [
            ("month", a.dt.month, b.dt.month, 12.0),
            ("dow", a.dt.dayofweek, b.dt.dayofweek, 7.0),
            ("hour", a.dt.hour, b.dt.hour, 24.0),
        ]:
            radians_left = 2.0 * np.pi * left / period
            radians_right = 2.0 * np.pi * right / period
            for name, values_left, values_right in [
                (f"{column}__{suffix}_sin", np.sin(radians_left), np.sin(radians_right)),
                (f"{column}__{suffix}_cos", np.cos(radians_left), np.cos(radians_right)),
            ]:
                train[name] = values_left
                test[name] = values_right
                created.append(name)
        train.drop(columns=[column], inplace=True)
        test.drop(columns=[column], inplace=True)
    return train, test, created


def _numeric_values(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _integer_like(values: pd.Series) -> bool:
    observed = values.dropna()
    if len(observed) < 4:
        return False
    return bool(np.isclose(observed.to_numpy(float), np.round(observed.to_numpy(float))).mean() >= 0.995)


def _string_values(values: pd.Series) -> pd.Series:
    return values.astype("object").where(values.notna(), "__MISSING__").astype(str)


def _profile_ranked_columns(task: Task, names: list[str], limit: int) -> list[str]:
    """Use EDA mutual information to bound derived interactions when available."""
    path = task.root / "eda_profile.json"
    if not path.is_file():
        return []
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        ranked = profile.get("tools", {}).get("signals", {}).get("mutual_information", [])
    except (OSError, ValueError, TypeError):
        return []
    allowed = set(names)
    selected = [item.get("column") for item in ranked if item.get("column") in allowed]
    return list(dict.fromkeys(selected))[:limit]


def _profile_ranked_categories(task: Task, names: list[str], limit: int) -> list[str]:
    path = task.root / "eda_profile.json"
    if not path.is_file():
        return []
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        ranked = profile.get("tools", {}).get("signals", {}).get("univariate_categorical_oof_auc", [])
    except (OSError, ValueError, TypeError):
        return []
    allowed = set(names)
    selected = [item.get("column") for item in ranked if item.get("column") in allowed]
    return list(dict.fromkeys(selected))[:limit]


def _quantile_bins(train: pd.Series, test: pd.Series, bins: int = 5) -> tuple[pd.Series, pd.Series]:
    values = train.dropna()
    if values.nunique() < 3:
        return _string_values(train), _string_values(test)
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return _string_values(train), _string_values(test)
    edges[0], edges[-1] = -np.inf, np.inf
    return (
        _string_values(pd.cut(train, edges, include_lowest=True, duplicates="drop")),
        _string_values(pd.cut(test, edges, include_lowest=True, duplicates="drop")),
    )


def _add_type_aware_features(
    task: Task, train: pd.DataFrame, test: pd.DataFrame, types: dict[str, list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Create bounded, label-free features shared by every routed representation."""
    types = {name: list(columns) for name, columns in types.items()}
    numeric = [column for column in types.get("numeric", []) if column in train.columns]
    original_categorical = [
        column for column in types.get("categorical", []) + types.get("boolean", [])
        if column in train.columns
    ]
    numeric_added, categorical_added = [], []
    cardinality_limit = max(12, min(40, int(len(train) ** 0.5)))
    count_candidates, low_cardinality, skewed = [], [], []

    for column in numeric:
        left, right = _numeric_values(train, column), _numeric_values(test, column)
        train[column], test[column] = left, right
        observed = left.dropna()
        unique = int(observed.nunique())
        if 2 <= unique <= cardinality_limit:
            low_cardinality.append(column)
        if (
            _integer_like(left)
            and observed.ge(0).all()
            and 2 <= unique <= min(256, max(24, len(train) // 5))
        ):
            count_candidates.append(column)
        if len(observed) >= 8:
            skew = float(observed.skew())
            if np.isfinite(skew) and abs(skew) >= 2.0:
                skewed.append((abs(skew), column))

    for column in low_cardinality[:24]:
        name = f"{column}__as_category"
        train[name] = _string_values(train[column])
        test[name] = _string_values(test[column])
        categorical_added.append(name)

    for column in count_candidates[:20]:
        values_train, values_test = train[column], test[column]
        for suffix, left, right in [
            ("log1p", np.log1p(values_train.clip(lower=0)), np.log1p(values_test.clip(lower=0))),
            ("sqrt", np.sqrt(values_train.clip(lower=0)), np.sqrt(values_test.clip(lower=0))),
            ("is_zero", (values_train == 0).astype(np.float32), (values_test == 0).astype(np.float32)),
        ]:
            name = f"{column}__{suffix}"
            train[name], test[name] = left, right
            numeric_added.append(name)
        name = f"{column}__qbin"
        train[name], test[name] = _quantile_bins(values_train, values_test)
        categorical_added.append(name)

    for _, column in sorted(skewed, reverse=True)[:16]:
        if f"{column}__log1p" in train.columns:
            continue
        name = f"{column}__signed_log1p"
        train[name] = np.sign(train[column]) * np.log1p(np.abs(train[column]))
        test[name] = np.sign(test[column]) * np.log1p(np.abs(test[column]))
        numeric_added.append(name)

    if len(numeric) >= 3:
        row_values_train = train[numeric].replace([np.inf, -np.inf], np.nan)
        row_values_test = test[numeric].replace([np.inf, -np.inf], np.nan)
        row_features = {
            "row_missing_count": (row_values_train.isna().sum(axis=1), row_values_test.isna().sum(axis=1)),
            "row_zero_count": ((row_values_train == 0).sum(axis=1), (row_values_test == 0).sum(axis=1)),
            "row_mean": (row_values_train.mean(axis=1), row_values_test.mean(axis=1)),
            "row_std": (row_values_train.std(axis=1), row_values_test.std(axis=1)),
            "row_min": (row_values_train.min(axis=1), row_values_test.min(axis=1)),
            "row_max": (row_values_train.max(axis=1), row_values_test.max(axis=1)),
            "row_range": (
                row_values_train.max(axis=1) - row_values_train.min(axis=1),
                row_values_test.max(axis=1) - row_values_test.min(axis=1),
            ),
        }
        for suffix, (left, right) in row_features.items():
            name = f"__{suffix}"
            train[name], test[name] = left, right
            numeric_added.append(name)

    interaction_numeric = _profile_ranked_columns(task, numeric, limit=4)
    for left_column, right_column in list(itertools.combinations(interaction_numeric, 2))[:3]:
        left_train, right_train = train[left_column], train[right_column]
        left_test, right_test = test[left_column], test[right_column]
        for suffix, values_train, values_test in [
            ("diff", left_train - right_train, left_test - right_test),
            ("product", left_train * right_train, left_test * right_test),
            (
                "ratio",
                left_train / (np.abs(right_train) + 1e-6),
                left_test / (np.abs(right_test) + 1e-6),
            ),
        ]:
            name = f"{left_column}__{right_column}__{suffix}"
            train[name] = values_train.replace([np.inf, -np.inf], np.nan).clip(-1e12, 1e12)
            test[name] = values_test.replace([np.inf, -np.inf], np.nan).clip(-1e12, 1e12)
            numeric_added.append(name)

    interaction_categories = _profile_ranked_categories(task, original_categorical, limit=4)
    for left_column, right_column in list(itertools.combinations(interaction_categories, 2))[:3]:
        left_train = train[left_column].fillna("__MISSING__").astype(str)
        right_train = train[right_column].fillna("__MISSING__").astype(str)
        name = f"{left_column}__{right_column}__cross"
        crossed_train = left_train.str.cat(right_train, sep="\x1f")
        if crossed_train.nunique(dropna=False) > min(300, max(40, len(train) // 5)):
            continue
        train[name] = crossed_train
        test[name] = test[left_column].fillna("__MISSING__").astype(str).str.cat(
            test[right_column].fillna("__MISSING__").astype(str), sep="\x1f"
        )
        categorical_added.append(name)

    types["numeric"] = list(dict.fromkeys(numeric + numeric_added))
    types["categorical"] = list(dict.fromkeys(types.get("categorical", []) + categorical_added))
    return train, test, types


def _base_frames(task: Task):
    train = task.train[task.features].copy()
    test = task.test[task.features].copy()
    train, test, date_columns = _date_parts(train, test, task.types.get("datetime", []))
    types = {
        key: [column for column in values if column in train.columns]
        for key, values in task.types.items()
    }
    types["numeric"] = list(dict.fromkeys(types.get("numeric", []) + date_columns))
    types["datetime"] = []
    return _add_type_aware_features(task, train, test, types)


def prepare_native_tree(task: Task) -> dict:
    directory = artifact_dir(task.root)
    train, test, types = _base_frames(task)
    categorical = list(dict.fromkeys(
        types.get("categorical", []) + types.get("boolean", []) + types.get("text", [])
    ))
    for column in categorical:
        train[column] = train[column].fillna("__MISSING__").astype(str)
        test[column] = test[column].fillna("__MISSING__").astype(str)
    numeric = [column for column in train.columns if column not in categorical]
    for column in numeric:
        train[column] = pd.to_numeric(train[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        test[column] = pd.to_numeric(test[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if train[column].isna().any() or test[column].isna().any():
            train[f"{column}__missing"] = train[column].isna().astype(np.int8)
            test[f"{column}__missing"] = test[column].isna().astype(np.int8)
    train_path = directory / "native_tree_train.pkl"
    test_path = directory / "native_tree_test.pkl"
    train.to_pickle(train_path)
    test.to_pickle(test_path)
    metadata = {
        "name": "native_tree",
        "train": str(train_path),
        "test": str(test_path),
        "categorical": categorical,
        "columns": list(train.columns),
        "rows_train": len(train),
        "rows_test": len(test),
    }
    write_json(directory / "native_tree.json", metadata)
    return metadata


def prepare_tree_matrix(task: Task) -> dict:
    directory = artifact_dir(task.root)
    train, test, types = _base_frames(task)
    categorical = list(dict.fromkeys(
        types.get("categorical", []) + types.get("boolean", []) + types.get("text", [])
    ))
    for column in list(train.columns):
        if column in categorical:
            combined = pd.concat([train[column], test[column]], ignore_index=True)
            codes, _ = pd.factorize(combined.fillna("__MISSING__").astype(str), sort=True)
            train[column] = codes[: len(train)].astype(np.float32)
            test[column] = codes[len(train):].astype(np.float32)
        else:
            train[column] = pd.to_numeric(train[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            test[column] = pd.to_numeric(test[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if train[column].isna().any() or test[column].isna().any():
                train[f"{column}__missing"] = train[column].isna().astype(np.float32)
                test[f"{column}__missing"] = test[column].isna().astype(np.float32)
    train = train.astype(np.float32)
    test = test.astype(np.float32)
    train_path = directory / "tree_matrix_train.pkl"
    test_path = directory / "tree_matrix_test.pkl"
    train.to_pickle(train_path)
    test.to_pickle(test_path)
    metadata = {
        "name": "tree_matrix",
        "train": str(train_path),
        "test": str(test_path),
        "categorical": [column for column in categorical if column in train.columns],
        "columns": list(train.columns),
        "rows_train": len(train),
        "rows_test": len(test),
    }
    write_json(directory / "tree_matrix.json", metadata)
    return metadata


def _frequency_dense(task: Task, smooth: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train, test, types = _base_frames(task)
    numeric = [column for column in train.columns if column not in (
        types.get("categorical", []) + types.get("boolean", []) + types.get("text", [])
    )]
    if smooth:
        variances = []
        for column in numeric:
            series = pd.to_numeric(train[column], errors="coerce")
            variances.append((float(series.var()) if series.notna().any() else 0.0, column))
        numeric = [column for _, column in sorted(variances, reverse=True)[:24]]
    train_columns, test_columns, names = [], [], []
    for column in numeric:
        a = pd.to_numeric(train[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        b = pd.to_numeric(test[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        train_columns.append(a.to_numpy(float))
        test_columns.append(b.to_numpy(float))
        names.append(column)
    if not smooth:
        category_columns = (
            types.get("categorical", []) + types.get("boolean", [])
        )[:20]
        for column in category_columns:
            a = train[column].fillna("__MISSING__").astype(str)
            b = test[column].fillna("__MISSING__").astype(str)
            frequency = a.value_counts(normalize=True)
            train_columns.append(a.map(frequency).fillna(0.0).to_numpy(float))
            test_columns.append(b.map(frequency).fillna(0.0).to_numpy(float))
            names.append(f"{column}__frequency")
    if not train_columns:
        train_columns = [np.zeros(len(train))]
        test_columns = [np.zeros(len(test))]
        names = ["constant"]
    return np.column_stack(train_columns), np.column_stack(test_columns), names


def prepare_dense_robust(task: Task) -> dict:
    directory = artifact_dir(task.root)
    train, test, names = _frequency_dense(task, smooth=False)
    train_path = directory / "dense_robust_train.npy"
    test_path = directory / "dense_robust_test.npy"
    np.save(train_path, train.astype(np.float32))
    np.save(test_path, test.astype(np.float32))
    metadata = {
        "name": "dense_robust", "train": str(train_path), "test": str(test_path),
        "columns": names, "rows_train": len(train), "rows_test": len(test),
        "fold_transform": "median_impute_plus_quantile_normal",
    }
    write_json(directory / "dense_robust.json", metadata)
    return metadata


def prepare_smooth_numeric(task: Task) -> dict:
    directory = artifact_dir(task.root)
    train, test, names = _frequency_dense(task, smooth=True)
    train_path = directory / "smooth_numeric_train.npy"
    test_path = directory / "smooth_numeric_test.npy"
    np.save(train_path, train.astype(np.float32))
    np.save(test_path, test.astype(np.float32))
    metadata = {
        "name": "smooth_numeric", "train": str(train_path), "test": str(test_path),
        "columns": names, "rows_train": len(train), "rows_test": len(test),
        "fold_transform": "median_impute_plus_spline",
    }
    write_json(directory / "smooth_numeric.json", metadata)
    return metadata


def prepare_sparse_text(task: Task) -> dict:
    directory = artifact_dir(task.root)
    train, test, types = _base_frames(task)
    numeric = [column for column in types.get("numeric", []) if column in train.columns][:80]
    categorical = [
        column for column in types.get("categorical", []) + types.get("boolean", [])
        if column in train.columns
    ][:100]
    text = [column for column in types.get("text", []) if column in train.columns][:12]
    blocks_train, blocks_test, names = [], [], []
    if numeric:
        pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler(with_mean=False)),
        ])
        blocks_train.append(sparse.csr_matrix(pipeline.fit_transform(train[numeric])))
        blocks_test.append(sparse.csr_matrix(pipeline.transform(test[numeric])))
        names.append("numeric")
    if categorical:
        encoder = OneHotEncoder(
            handle_unknown="ignore", min_frequency=2, max_categories=128, dtype=np.float32
        )
        blocks_train.append(encoder.fit_transform(train[categorical].fillna("__MISSING__").astype(str)))
        blocks_test.append(encoder.transform(test[categorical].fillna("__MISSING__").astype(str)))
        names.append("categorical_onehot")
    for column in text:
        vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_features=2500,
            sublinear_tf=True, dtype=np.float32,
        )
        a = train[column].fillna("").astype(str)
        b = test[column].fillna("").astype(str)
        try:
            blocks_train.append(vectorizer.fit_transform(a))
            blocks_test.append(vectorizer.transform(b))
            names.append(f"text::{column}")
        except ValueError:
            continue
    if not blocks_train:
        blocks_train = [sparse.csr_matrix(np.zeros((len(train), 1), dtype=np.float32))]
        blocks_test = [sparse.csr_matrix(np.zeros((len(test), 1), dtype=np.float32))]
        names = ["constant"]
    train_matrix = sparse.hstack(blocks_train, format="csr", dtype=np.float32)
    test_matrix = sparse.hstack(blocks_test, format="csr", dtype=np.float32)
    train_path = directory / "sparse_text_train.npz"
    test_path = directory / "sparse_text_test.npz"
    sparse.save_npz(train_path, train_matrix)
    sparse.save_npz(test_path, test_matrix)
    metadata = {
        "name": "sparse_text", "train": str(train_path), "test": str(test_path),
        "blocks": names, "matrix_features": int(train_matrix.shape[1]),
        "rows_train": len(train), "rows_test": len(test),
    }
    write_json(directory / "sparse_text.json", metadata)
    return metadata
