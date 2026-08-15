"""Shared, hidden-label-safe loading and schema utilities."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BAD_TOKENS = ("solution", "answer", "truth", "ground", "labelled_test")
SEED = 20260727


def runtime_workdir() -> Path:
    override = os.environ.get("ADAPTIVE_TABULAR_WORKDIR")
    if override:
        path = Path(override).expanduser().resolve()
        if path.is_dir():
            return path
    work = Path("/work")
    if work.is_dir() and any("train" in p.name.lower() for p in work.glob("*.csv")):
        return work
    return Path.cwd()


def safe_csvs(root: Path) -> list[str]:
    paths = glob.glob(str(root / "**" / "*.csv"), recursive=True)
    return [
        path for path in paths
        if not any(token in Path(path).name.lower() for token in BAD_TOKENS)
    ]


def discover_files(root: Path) -> tuple[str, str, str | None]:
    paths = safe_csvs(root)

    def pick(required: tuple[str, ...], forbidden: tuple[str, ...] = ()) -> str | None:
        ordered = sorted(paths, key=lambda value: (len(Path(value).parts), len(value)))
        for path in ordered:
            name = Path(path).name.lower()
            if any(token in name for token in required) and not any(
                token in name for token in forbidden
            ):
                return path
        return None

    train = pick(("train",), ("sample", "submission"))
    test = pick(("test",), ("sample", "submission"))
    sample = pick(("sample_submission", "samplesubmission", "sample-submission"))
    if train is None or test is None:
        raise FileNotFoundError(f"train/test CSV not found; safe CSV count={len(paths)}")
    return train, test, sample


def infer_id(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None) -> str | None:
    if sample is not None and len(sample.columns) and sample.columns[0] in test.columns:
        return str(sample.columns[0])
    preferred = ("row_id", "id", "sample_id", "record_id", "uid", "index")
    named = [
        str(column) for column in test.columns
        if str(column).lower() in preferred or str(column).lower().endswith("_id")
    ]
    if named:
        return named[0]
    return None


def infer_target(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample: pd.DataFrame | None,
    id_col: str | None,
) -> str:
    train_only = [c for c in train.columns if c not in test.columns and c != id_col]
    preferred = ("target", "label", "class", "outcome", "response", "y")
    for column in train_only:
        if str(column).lower() in preferred:
            return str(column)
    binary = [c for c in train_only if train[c].nunique(dropna=True) == 2]
    if len(train_only) == 1:
        return str(train_only[0])
    if len(binary) == 1:
        return str(binary[0])
    if sample is not None:
        candidates = [c for c in sample.columns[1:] if c in train.columns]
        if len(candidates) == 1:
            return str(candidates[0])
    raise ValueError(f"binary target is ambiguous; train-only columns={train_only}")


def normalize_binary(series: pd.Series) -> tuple[np.ndarray, dict[str, Any]]:
    if series.isna().any():
        raise ValueError("target contains missing values")
    values = list(pd.unique(series))
    if len(values) != 2:
        raise ValueError(f"expected binary target, found {len(values)} values")
    if pd.api.types.is_numeric_dtype(series) and set(values).issubset({0, 1, 0.0, 1.0}):
        y = series.astype(int).to_numpy()
        positive = 1
    else:
        positive = sorted(values, key=lambda value: str(value))[-1]
        y = (series == positive).astype(int).to_numpy()
    return y, {"values": [str(v) for v in values], "positive": str(positive)}


def _datetime_like(series: pd.Series, name: str) -> bool:
    tokens = ("date", "time", "timestamp", "created", "updated", "day", "month", "year")
    name_hint = any(token in name.lower() for token in tokens)
    sample = series.dropna().astype(str).head(400)
    if len(sample) < 8:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    ratio = float(parsed.notna().mean())
    return ratio >= (0.72 if name_hint else 0.92) and parsed.nunique() >= 3


def detect_types(train: pd.DataFrame, features: list[str]) -> dict[str, list[str]]:
    result = {"numeric": [], "categorical": [], "boolean": [], "datetime": [], "text": []}
    for column in features:
        series = train[column]
        if pd.api.types.is_bool_dtype(series):
            result["boolean"].append(column)
        elif pd.api.types.is_numeric_dtype(series):
            result["numeric"].append(column)
        elif _datetime_like(series, str(column)):
            result["datetime"].append(column)
        else:
            sample = series.dropna().astype(str).head(1000)
            median_length = float(sample.str.len().median()) if len(sample) else 0.0
            mean_words = float(sample.str.split().str.len().mean()) if len(sample) else 0.0
            unique_ratio = float(series.nunique(dropna=True) / max(series.notna().sum(), 1))
            if median_length >= 28 or mean_words >= 4.0 or (
                median_length >= 12 and unique_ratio >= 0.55
            ):
                result["text"].append(column)
            else:
                result["categorical"].append(column)
    return result


@dataclass
class TaskContext:
    root: Path
    train_path: str
    test_path: str
    sample_path: str | None
    train: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame | None
    id_col: str | None
    target_col: str
    features: list[str]
    y: np.ndarray
    target_mapping: dict[str, Any]
    types: dict[str, list[str]]


def load_context() -> TaskContext:
    root = runtime_workdir()
    train_path, test_path, sample_path = discover_files(root)
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    sample = pd.read_csv(sample_path, low_memory=False) if sample_path else None
    id_col = infer_id(train, test, sample)
    target_col = infer_target(train, test, sample, id_col)
    features = [c for c in test.columns if c in train.columns and c != id_col]
    if not features:
        raise ValueError("no shared modeling features")
    y, mapping = normalize_binary(train[target_col])
    types = detect_types(train, features)
    return TaskContext(
        root, train_path, test_path, sample_path, train, test, sample,
        id_col, target_col, features, y, mapping, types,
    )


def safe_auc(y: np.ndarray, values: np.ndarray) -> float:
    try:
        score = float(roc_auc_score(y, np.asarray(values, dtype=float)))
        return max(score, 1.0 - score)
    except Exception:
        return 0.5


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, ensure_ascii=False, sort_keys=True, indent=2)
    temporary.replace(path)
    return str(path)


def run_standalone(tool_name: str, analyzer) -> None:
    import asyncio
    context = load_context()
    result = asyncio.run(asyncio.to_thread(analyzer, context))
    path = context.root / "eda_parts" / f"{tool_name}.json"
    write_json(path, result)
    print(f"EDA_TOOL={json.dumps({'tool': tool_name, 'path': str(path)}, separators=(',', ':'))}")
