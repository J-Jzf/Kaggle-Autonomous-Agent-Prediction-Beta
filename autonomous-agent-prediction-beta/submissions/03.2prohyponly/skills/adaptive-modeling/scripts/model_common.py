"""Task discovery, submission writing, and artifact helpers."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BAD_TOKENS = ("solution", "answer", "truth", "ground", "labelled_test")
SEED = 20260727


def runtime_workdir() -> Path:
    override = os.environ.get("ADAPTIVE_TABULAR_WORKDIR")
    if override:
        candidate = Path(override).expanduser().resolve()
        if candidate.is_dir():
            return candidate
    work = Path("/work")
    if work.is_dir() and any("train" in p.name.lower() for p in work.glob("*.csv")):
        return work
    return Path.cwd()


def discover(root: Path) -> tuple[str, str, str | None]:
    paths = [
        path for path in glob.glob(str(root / "**" / "*.csv"), recursive=True)
        if not any(token in Path(path).name.lower() for token in BAD_TOKENS)
    ]

    def pick(required, forbidden=()):
        for path in sorted(paths, key=lambda value: (len(Path(value).parts), len(value))):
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
        raise FileNotFoundError("visible train/test CSV files were not found")
    return train, test, sample


def infer_id(train, test, sample):
    if sample is not None and len(sample.columns) and sample.columns[0] in test.columns:
        return str(sample.columns[0])
    preferred = ("row_id", "id", "sample_id", "record_id", "uid", "index")
    for column in test.columns:
        name = str(column).lower()
        if name in preferred or name.endswith("_id"):
            return str(column)
    return None


def infer_target(train, test, sample, id_col):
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
    raise ValueError(f"binary target is ambiguous: {train_only}")


def normalize_target(series):
    if series.isna().any():
        raise ValueError("target contains missing values")
    values = list(pd.unique(series))
    if len(values) != 2:
        raise ValueError(f"expected two target values, found {len(values)}")
    if pd.api.types.is_numeric_dtype(series) and set(values).issubset({0, 1, 0.0, 1.0}):
        return series.astype(int).to_numpy()
    positive = sorted(values, key=lambda value: str(value))[-1]
    return (series == positive).astype(int).to_numpy()


@dataclass
class Task:
    root: Path
    train: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame | None
    id_col: str | None
    target_col: str
    features: list[str]
    y: np.ndarray
    types: dict[str, list[str]]


def load_task() -> Task:
    root = runtime_workdir()
    train_path, test_path, sample_path = discover(root)
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    sample = pd.read_csv(sample_path, low_memory=False) if sample_path else None
    id_col = infer_id(train, test, sample)
    target_col = infer_target(train, test, sample, id_col)
    features = [c for c in test.columns if c in train.columns and c != id_col]
    y = normalize_target(train[target_col])
    profile_path = root / "eda_profile.json"
    types = {"numeric": [], "categorical": [], "boolean": [], "datetime": [], "text": []}
    if profile_path.is_file():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        types.update(profile.get("tools", {}).get("types", {}).get("columns", {}))
    else:
        for column in features:
            if pd.api.types.is_bool_dtype(train[column]):
                types["boolean"].append(column)
            elif pd.api.types.is_numeric_dtype(train[column]):
                types["numeric"].append(column)
            else:
                types["categorical"].append(column)
    return Task(root, train, test, sample, id_col, target_col, features, y, types)


def write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    temp.replace(path)
    return str(path)


def read_route(root: Path) -> dict:
    path = root / "routing_plan.json"
    if not path.is_file():
        raise FileNotFoundError("routing_plan.json is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def artifact_dir(root: Path) -> Path:
    path = root / "adaptive_artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_submission(path: Path, predictions, task: Task) -> str:
    values = np.asarray(predictions, dtype=float)
    values = np.nan_to_num(values, nan=0.5, posinf=1.0, neginf=0.0)
    values = np.clip(values, 1e-6, 1.0 - 1e-6)
    if len(values) != len(task.test):
        raise ValueError(f"prediction rows={len(values)}, test rows={len(task.test)}")
    if task.sample is not None:
        output = task.sample.copy()
        if len(output) != len(task.test):
            raise ValueError("sample submission length differs from test")
        prediction_columns = [c for c in output.columns if c != task.id_col]
        if not prediction_columns:
            prediction_columns = [output.columns[-1]]
        output[prediction_columns[-1]] = values
    else:
        ids = (
            task.test[task.id_col]
            if task.id_col and task.id_col in task.test.columns
            else np.arange(len(task.test))
        )
        output = pd.DataFrame({task.id_col or "row_id": ids, task.target_col: values})
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
    return str(path.resolve())


def valid_split_count(y: np.ndarray, requested: int) -> int:
    minority = int(np.bincount(np.asarray(y, dtype=int), minlength=2).min())
    if minority < 2:
        return 0
    return max(2, min(requested, minority))
