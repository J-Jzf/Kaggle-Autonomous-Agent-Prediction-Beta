"""Model implementations shared by the probe and finalist stages."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler
from sklearn.svm import SVC

from model_common import SEED, Task, artifact_dir
from preprocess_core import (
    prepare_dense_robust,
    prepare_native_tree,
    prepare_smooth_numeric,
    prepare_sparse_text,
    prepare_tree_matrix,
)

PREPARERS = {
    "native_tree": prepare_native_tree,
    "tree_matrix": prepare_tree_matrix,
    "dense_robust": prepare_dense_robust,
    "smooth_numeric": prepare_smooth_numeric,
    "sparse_text": prepare_sparse_text,
}
MODEL_PREPROCESSOR = {
    "catboost": "native_tree",
    "lightgbm_categorical": "tree_matrix",
    "target_lgbm": "native_tree",
    "lightgbm": "tree_matrix",
    "xgboost": "tree_matrix",
    "histgb": "tree_matrix",
    "logistic": "dense_robust",
    "gam": "smooth_numeric",
    "spline_gam": "smooth_numeric",
    "rbf_svm": "dense_robust",
    "qda": "dense_robust",
    "rsfc_lite": "native_tree",
    "sparse_logistic": "sparse_text",
    "sparse_logistic_strong": "sparse_text",
    "sparse_logistic_l1": "sparse_text",
}


class ArtifactStore:
    def __init__(self, task: Task):
        self.task = task
        self.cache = {}

    def ensure(self, name: str):
        directory = artifact_dir(self.task.root)
        metadata_path = directory / f"{name}.json"
        if not metadata_path.is_file():
            PREPARERS[name](self.task)
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    def load(self, name: str):
        if name in self.cache:
            return self.cache[name]
        metadata = self.ensure(name)
        if name in {"native_tree", "tree_matrix"}:
            train = pd.read_pickle(metadata["train"])
            test = pd.read_pickle(metadata["test"])
        elif name in {"dense_robust", "smooth_numeric"}:
            train = np.load(metadata["train"])
            test = np.load(metadata["test"])
        elif name == "sparse_text":
            train = sparse.load_npz(metadata["train"])
            test = sparse.load_npz(metadata["test"])
        else:
            raise KeyError(name)
        if train.shape[0] != len(self.task.train) or test.shape[0] != len(self.task.test):
            raise ValueError(f"artifact {name} row count mismatch")
        self.cache[name] = (train, test, metadata)
        return self.cache[name]


def _dense_quantile(train, valid, test, seed):
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    train_i = imputer.fit_transform(train)
    valid_i = imputer.transform(valid)
    test_i = imputer.transform(test)
    quantile = QuantileTransformer(
        n_quantiles=max(10, min(256, len(train_i))),
        output_distribution="normal",
        subsample=None,
        random_state=seed,
    )
    return (
        quantile.fit_transform(train_i).astype(np.float32),
        quantile.transform(valid_i).astype(np.float32),
        quantile.transform(test_i).astype(np.float32),
    )


def _key_mapping(key: pd.Series, y: np.ndarray, alpha: float = 15.0):
    prior = float(np.mean(y))
    stats = pd.DataFrame({"key": key.to_numpy(), "y": y}).groupby(
        "key", sort=False
    ).y.agg(["sum", "count"])
    mapping = (stats["sum"] + alpha * prior) / (stats["count"] + alpha)
    frequency = stats["count"] / max(len(key), 1)
    return mapping, frequency, prior


def _discrete_frames(
    train: pd.DataFrame,
    test: pd.DataFrame,
    fit_index: np.ndarray,
    candidate_columns: list[str],
    numeric_columns: set[str],
):
    train_result, test_result = {}, {}
    for column in candidate_columns:
        if column in numeric_columns:
            fit_values = pd.to_numeric(train.iloc[fit_index][column], errors="coerce").dropna()
            if len(fit_values) >= 8:
                edges = np.unique(np.quantile(fit_values, np.linspace(0, 1, 13)))
            else:
                edges = np.array([])
            if len(edges) >= 3:
                edges[0], edges[-1] = -np.inf, np.inf
                train_result[column] = pd.cut(
                    pd.to_numeric(train[column], errors="coerce"),
                    edges, include_lowest=True, duplicates="drop",
                ).astype(str).fillna("__MISSING__")
                test_result[column] = pd.cut(
                    pd.to_numeric(test[column], errors="coerce"),
                    edges, include_lowest=True, duplicates="drop",
                ).astype(str).fillna("__MISSING__")
                continue
        train_result[column] = train[column].fillna("__MISSING__").astype(str)
        test_result[column] = test[column].fillna("__MISSING__").astype(str)
    return train_result, test_result


def _interaction_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    fit_index: np.ndarray,
    valid_index: np.ndarray,
    categorical: list[str],
    rsfc: bool,
    seed: int,
):
    numeric = [column for column in train.columns if column not in categorical]
    candidate_columns = list(categorical)
    if rsfc:
        candidate_columns += [
            column for column in numeric
            if train.iloc[fit_index][column].nunique(dropna=True) >= 3
        ][:18]
    candidate_columns = list(dict.fromkeys(candidate_columns))[:32]
    if not candidate_columns:
        candidate_columns = numeric[: min(8, len(numeric))]
    discrete_train, discrete_test = _discrete_frames(
        train, test, fit_index, candidate_columns, set(numeric)
    )
    y_fit = y[fit_index]
    scored = []
    for column in candidate_columns:
        codes, _ = pd.factorize(
            discrete_train[column].iloc[fit_index], sort=True
        )
        try:
            score = float(mutual_info_classif(
                codes.reshape(-1, 1), y_fit, discrete_features=True, random_state=seed
            )[0])
        except Exception:
            score = 0.0
        scored.append((score, column))
    selected = [column for _, column in sorted(scored, reverse=True)[:7]]
    definitions: list[tuple[str, ...]] = [(column,) for column in selected]
    definitions += list(itertools.combinations(selected, 2))
    if rsfc:
        definitions += list(itertools.combinations(selected[:5], 3))
    definitions = definitions[: (40 if rsfc else 28)]

    fit_blocks, valid_blocks, test_blocks = [], [], []
    minority = int(np.bincount(y_fit, minlength=2).min())
    inner_splits = max(2, min(3, minority)) if minority >= 2 else 0
    for definition in definitions:
        full_key = discrete_train[definition[0]]
        test_key = discrete_test[definition[0]]
        for column in definition[1:]:
            full_key = full_key.str.cat(discrete_train[column], sep="\x1f")
            test_key = test_key.str.cat(discrete_test[column], sep="\x1f")
        fit_key = full_key.iloc[fit_index].reset_index(drop=True)
        valid_key = full_key.iloc[valid_index].reset_index(drop=True)
        test_key = test_key.reset_index(drop=True)
        mapping, frequency, prior = _key_mapping(fit_key, y_fit)
        fit_frequency = fit_key.map(frequency).fillna(0.0).to_numpy(np.float32)
        valid_frequency = valid_key.map(frequency).fillna(0.0).to_numpy(np.float32)
        test_frequency = test_key.map(frequency).fillna(0.0).to_numpy(np.float32)
        fit_te = np.full(len(fit_key), prior, dtype=np.float32)
        if inner_splits:
            inner = StratifiedKFold(
                n_splits=inner_splits, shuffle=True, random_state=seed + 101
            )
            for inner_fit, inner_valid in inner.split(np.zeros(len(y_fit)), y_fit):
                inner_mapping, _, inner_prior = _key_mapping(
                    fit_key.iloc[inner_fit], y_fit[inner_fit]
                )
                fit_te[inner_valid] = (
                    fit_key.iloc[inner_valid].map(inner_mapping).fillna(inner_prior).to_numpy(np.float32)
                )
        valid_te = valid_key.map(mapping).fillna(prior).to_numpy(np.float32)
        test_te = test_key.map(mapping).fillna(prior).to_numpy(np.float32)
        fit_blocks.extend([fit_frequency, fit_te])
        valid_blocks.extend([valid_frequency, valid_te])
        test_blocks.extend([test_frequency, test_te])

    for column in numeric[:30]:
        fit_values = pd.to_numeric(train.iloc[fit_index][column], errors="coerce")
        median = float(fit_values.median()) if fit_values.notna().any() else 0.0
        fit_blocks.append(fit_values.fillna(median).to_numpy(np.float32))
        valid_blocks.append(
            pd.to_numeric(train.iloc[valid_index][column], errors="coerce").fillna(median).to_numpy(np.float32)
        )
        test_blocks.append(
            pd.to_numeric(test[column], errors="coerce").fillna(median).to_numpy(np.float32)
        )
    if not fit_blocks:
        fit_blocks = [np.zeros(len(fit_index), dtype=np.float32)]
        valid_blocks = [np.zeros(len(valid_index), dtype=np.float32)]
        test_blocks = [np.zeros(len(test), dtype=np.float32)]
    return (
        np.column_stack(fit_blocks).astype(np.float32),
        np.column_stack(valid_blocks).astype(np.float32),
        np.column_stack(test_blocks).astype(np.float32),
    )


def _fold_category_statistics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    fit_index: np.ndarray,
    valid_index: np.ndarray,
    categorical: list[str],
    seed: int,
    limit: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build fold-safe frequency and smoothed OOF target encodings."""
    candidates = []
    for column in categorical:
        if column not in train.columns:
            continue
        cardinality = int(train.iloc[fit_index][column].nunique(dropna=True))
        if 2 <= cardinality <= min(2000, max(40, len(fit_index) // 2)):
            candidates.append((cardinality, column))
    columns = [column for _, column in sorted(candidates, reverse=True)[:limit]]
    if not columns:
        empty_fit = np.zeros((len(fit_index), 0), dtype=np.float32)
        return empty_fit, np.zeros((len(valid_index), 0), dtype=np.float32), np.zeros((len(test), 0), dtype=np.float32), []

    y_fit = y[fit_index]
    minority = int(np.bincount(y_fit, minlength=2).min())
    inner_splits = max(2, min(3, minority)) if minority >= 2 else 0
    fit_blocks, valid_blocks, test_blocks, names = [], [], [], []
    for column in columns:
        values = train[column].astype("object").where(
            train[column].notna(), "__MISSING__"
        ).astype(str).reset_index(drop=True)
        test_values = test[column].astype("object").where(
            test[column].notna(), "__MISSING__"
        ).astype(str).reset_index(drop=True)
        fit_values = values.iloc[fit_index].reset_index(drop=True)
        valid_values = values.iloc[valid_index].reset_index(drop=True)
        mapping, frequency, prior = _key_mapping(fit_values, y_fit, alpha=20.0)
        fit_frequency = fit_values.map(frequency).fillna(0.0).to_numpy(np.float32)
        valid_frequency = valid_values.map(frequency).fillna(0.0).to_numpy(np.float32)
        test_frequency = test_values.map(frequency).fillna(0.0).to_numpy(np.float32)

        fit_target = np.full(len(fit_values), prior, dtype=np.float32)
        if inner_splits:
            inner = StratifiedKFold(
                n_splits=inner_splits, shuffle=True, random_state=seed + 211
            )
            for inner_fit, inner_valid in inner.split(np.zeros(len(y_fit)), y_fit):
                inner_mapping, _, inner_prior = _key_mapping(
                    fit_values.iloc[inner_fit], y_fit[inner_fit], alpha=20.0
                )
                fit_target[inner_valid] = (
                    fit_values.iloc[inner_valid].map(inner_mapping).fillna(inner_prior).to_numpy(np.float32)
                )
        valid_target = valid_values.map(mapping).fillna(prior).to_numpy(np.float32)
        test_target = test_values.map(mapping).fillna(prior).to_numpy(np.float32)
        fit_blocks.extend([fit_frequency, fit_target])
        valid_blocks.extend([valid_frequency, valid_target])
        test_blocks.extend([test_frequency, test_target])
        names.extend([f"__fold_frequency_{column}", f"__fold_target_{column}"])

    return (
        np.column_stack(fit_blocks).astype(np.float32),
        np.column_stack(valid_blocks).astype(np.float32),
        np.column_stack(test_blocks).astype(np.float32),
        names,
    )


def _category_stat_frames(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    fit_index: np.ndarray,
    valid_index: np.ndarray,
    categorical: list[str],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fit_frame = train.iloc[fit_index].copy()
    valid_frame = train.iloc[valid_index].copy()
    test_frame = test.copy()
    fit_stats, valid_stats, test_stats, names = _fold_category_statistics(
        train, test, y, fit_index, valid_index, categorical, seed
    )
    for index, name in enumerate(names):
        fit_frame[name] = fit_stats[:, index]
        valid_frame[name] = valid_stats[:, index]
        test_frame[name] = test_stats[:, index]
    return fit_frame, valid_frame, test_frame


def get_param_configs(model_name: str, final: bool, fit_size: int) -> list[dict]:
    """Return the current configuration plus two bounded search variants."""
    if model_name == "catboost":
        if final:
            return [
                {"name": "current", "params": {
                    "iterations": 850, "depth": 6, "learning_rate": 0.035,
                    "l2_leaf_reg": 7.0, "random_strength": 0.35,
                }},
                {"name": "variant_1", "params": {
                    "iterations": 1100, "depth": 5, "learning_rate": 0.025,
                    "l2_leaf_reg": 12.0, "random_strength": 0.20,
                }},
                {"name": "variant_2", "params": {
                    "iterations": 1400, "depth": 7, "learning_rate": 0.020,
                    "l2_leaf_reg": 12.0, "random_strength": 0.50,
                }},
            ]
        return [
            {"name": "current", "params": {
                "iterations": 320, "depth": 6, "learning_rate": 0.06,
                "l2_leaf_reg": 7.0, "random_strength": 0.35,
            }},
            {"name": "variant_1", "params": {
                "iterations": 260, "depth": 5, "learning_rate": 0.08,
                "l2_leaf_reg": 12.0, "random_strength": 0.20,
            }},
            {"name": "variant_2", "params": {
                "iterations": 420, "depth": 7, "learning_rate": 0.04,
                "l2_leaf_reg": 10.0, "random_strength": 0.50,
            }},
        ]

    if model_name in {"lightgbm", "lightgbm_categorical"}:
        large = fit_size >= 2500
        base_leaves = 31 if large else 15
        base_min_child = 30 if large else 18
        if final:
            return [
                {"name": "current", "params": {
                    "n_estimators": 1200, "learning_rate": 0.025,
                    "num_leaves": base_leaves, "min_child_samples": base_min_child,
                    "subsample": 0.86, "colsample_bytree": 0.82,
                    "reg_alpha": 0.15, "reg_lambda": 2.5,
                }},
                {"name": "variant_1", "params": {
                    "n_estimators": 950, "learning_rate": 0.04,
                    "num_leaves": 15 if large else 7, "min_child_samples": 24,
                    "subsample": 0.90, "colsample_bytree": 0.90,
                    "reg_alpha": 0.10, "reg_lambda": 2.0,
                }},
                {"name": "variant_2", "params": {
                    "n_estimators": 1600, "learning_rate": 0.015,
                    "num_leaves": 63 if large else 31, "min_child_samples": 40,
                    "subsample": 0.80, "colsample_bytree": 0.78,
                    "reg_alpha": 0.30, "reg_lambda": 4.0,
                }},
            ]
        return [
            {"name": "current", "params": {
                "n_estimators": 450, "learning_rate": 0.055,
                "num_leaves": base_leaves, "min_child_samples": base_min_child,
                "subsample": 0.86, "colsample_bytree": 0.82,
                "reg_alpha": 0.15, "reg_lambda": 2.5,
            }},
            {"name": "variant_1", "params": {
                "n_estimators": 350, "learning_rate": 0.08,
                "num_leaves": 15, "min_child_samples": 24,
                "subsample": 0.90, "colsample_bytree": 0.90,
                "reg_alpha": 0.10, "reg_lambda": 2.0,
            }},
            {"name": "variant_2", "params": {
                "n_estimators": 650, "learning_rate": 0.04,
                "num_leaves": 63 if large else 31, "min_child_samples": 40,
                "subsample": 0.80, "colsample_bytree": 0.78,
                "reg_alpha": 0.30, "reg_lambda": 4.0,
            }},
        ]

    if model_name in {"target_lgbm", "rsfc_lite"}:
        target = model_name == "target_lgbm"
        base_leaves = 31 if target else 15
        if final:
            return [
                {"name": "current", "params": {
                    "n_estimators": 1100, "learning_rate": 0.028,
                    "num_leaves": base_leaves, "min_child_samples": 24,
                    "subsample": 0.86, "colsample_bytree": 0.78,
                    "reg_alpha": 0.20, "reg_lambda": 3.0,
                }},
                {"name": "variant_1", "params": {
                    "n_estimators": 900, "learning_rate": 0.04,
                    "num_leaves": 31 if target else 15, "min_child_samples": 18,
                    "subsample": 0.90, "colsample_bytree": 0.84,
                    "reg_alpha": 0.10, "reg_lambda": 2.0,
                }},
                {"name": "variant_2", "params": {
                    "n_estimators": 1500, "learning_rate": 0.018,
                    "num_leaves": 63 if target else 31, "min_child_samples": 36,
                    "subsample": 0.80, "colsample_bytree": 0.74,
                    "reg_alpha": 0.35, "reg_lambda": 4.5,
                }},
            ]
        return [
            {"name": "current", "params": {
                "n_estimators": 420, "learning_rate": 0.055,
                "num_leaves": base_leaves, "min_child_samples": 24,
                "subsample": 0.86, "colsample_bytree": 0.78,
                "reg_alpha": 0.20, "reg_lambda": 3.0,
            }},
            {"name": "variant_1", "params": {
                "n_estimators": 320, "learning_rate": 0.08,
                "num_leaves": 15 if target else 7, "min_child_samples": 18,
                "subsample": 0.90, "colsample_bytree": 0.84,
                "reg_alpha": 0.10, "reg_lambda": 2.0,
            }},
            {"name": "variant_2", "params": {
                "n_estimators": 600, "learning_rate": 0.035,
                "num_leaves": 63 if target else 31, "min_child_samples": 36,
                "subsample": 0.80, "colsample_bytree": 0.74,
                "reg_alpha": 0.35, "reg_lambda": 4.5,
            }},
        ]

    if model_name == "xgboost":
        if final:
            return [
                {"name": "current", "params": {
                    "n_estimators": 1200, "learning_rate": 0.028,
                    "max_depth": 5, "min_child_weight": 4,
                    "subsample": 0.86, "colsample_bytree": 0.82,
                    "reg_alpha": 0.08, "reg_lambda": 2.0,
                }},
                {"name": "variant_1", "params": {
                    "n_estimators": 950, "learning_rate": 0.04,
                    "max_depth": 4, "min_child_weight": 6,
                    "subsample": 0.90, "colsample_bytree": 0.90,
                    "reg_alpha": 0.05, "reg_lambda": 2.5,
                }},
                {"name": "variant_2", "params": {
                    "n_estimators": 1600, "learning_rate": 0.018,
                    "max_depth": 6, "min_child_weight": 8,
                    "subsample": 0.80, "colsample_bytree": 0.76,
                    "reg_alpha": 0.15, "reg_lambda": 4.0,
                }},
            ]
        return [
            {"name": "current", "params": {
                "n_estimators": 420, "learning_rate": 0.055,
                "max_depth": 5, "min_child_weight": 4,
                "subsample": 0.86, "colsample_bytree": 0.82,
                "reg_alpha": 0.08, "reg_lambda": 2.0,
            }},
            {"name": "variant_1", "params": {
                "n_estimators": 320, "learning_rate": 0.08,
                "max_depth": 4, "min_child_weight": 6,
                "subsample": 0.90, "colsample_bytree": 0.90,
                "reg_alpha": 0.05, "reg_lambda": 2.5,
            }},
            {"name": "variant_2", "params": {
                "n_estimators": 600, "learning_rate": 0.035,
                "max_depth": 6, "min_child_weight": 8,
                "subsample": 0.80, "colsample_bytree": 0.76,
                "reg_alpha": 0.15, "reg_lambda": 4.0,
            }},
        ]

    if model_name == "histgb":
        base_leaf_nodes = 31 if fit_size >= 3000 else 15
        base_min_leaf = max(12, min(35, fit_size // 80))
        if final:
            return [
                {"name": "current", "params": {
                    "learning_rate": 0.04, "max_iter": 650,
                    "max_leaf_nodes": base_leaf_nodes,
                    "min_samples_leaf": base_min_leaf, "l2_regularization": 4.0,
                }},
                {"name": "variant_1", "params": {
                    "learning_rate": 0.06, "max_iter": 500,
                    "max_leaf_nodes": 15, "min_samples_leaf": 20,
                    "l2_regularization": 2.0,
                }},
                {"name": "variant_2", "params": {
                    "learning_rate": 0.025, "max_iter": 900,
                    "max_leaf_nodes": 63, "min_samples_leaf": 50,
                    "l2_regularization": 8.0,
                }},
            ]
        return [
            {"name": "current", "params": {
                "learning_rate": 0.07, "max_iter": 220,
                "max_leaf_nodes": base_leaf_nodes,
                "min_samples_leaf": base_min_leaf, "l2_regularization": 4.0,
            }},
            {"name": "variant_1", "params": {
                "learning_rate": 0.09, "max_iter": 180,
                "max_leaf_nodes": 15, "min_samples_leaf": 20,
                "l2_regularization": 2.0,
            }},
            {"name": "variant_2", "params": {
                "learning_rate": 0.045, "max_iter": 350,
                "max_leaf_nodes": 63, "min_samples_leaf": 50,
                "l2_regularization": 8.0,
            }},
        ]

    if model_name == "logistic":
        return [
            {"name": "current", "params": {"C": 0.45}},
            {"name": "variant_1", "params": {"C": 0.10}},
            {"name": "variant_2", "params": {"C": 1.20}},
        ]

    if model_name == "rbf_svm":
        base_c = 2.0 if final else 1.0
        return [
            {"name": "current", "params": {"C": base_c, "gamma": "scale"}},
            {"name": "variant_1", "params": {"C": 0.5, "gamma": "scale"}},
            {"name": "variant_2", "params": {"C": 4.0, "gamma": "scale"}},
        ]

    if model_name == "qda":
        return [
            {"name": "current", "params": {"reg_param": 0.30}},
            {"name": "variant_1", "params": {"reg_param": 0.10}},
            {"name": "variant_2", "params": {"reg_param": 0.60}},
        ]

    if model_name in {"gam", "spline_gam"}:
        spline = model_name == "spline_gam"
        base_knots, base_c = (7, 0.10) if spline else (5, 0.20)
        variants = [(6, 0.07), (9, 0.15)] if spline else [(4, 0.10), (7, 0.40)]
        return [
            {"name": "current", "params": {"knots": base_knots, "C": base_c}},
            {"name": "variant_1", "params": {"knots": variants[0][0], "C": variants[0][1]}},
            {"name": "variant_2", "params": {"knots": variants[1][0], "C": variants[1][1]}},
        ]

    if model_name in {"sparse_logistic", "sparse_logistic_strong", "sparse_logistic_l1"}:
        if model_name == "sparse_logistic_l1":
            base_c, penalty = 0.5, "l1"
            variants = (0.15, 0.90)
        elif model_name == "sparse_logistic_strong":
            base_c, penalty = 1.0, "l2"
            variants = (0.40, 2.00)
        else:
            base_c, penalty = 0.25, "l2"
            variants = (0.10, 0.60)
        return [
            {"name": "current", "params": {"C": base_c, "penalty": penalty}},
            {"name": "variant_1", "params": {"C": variants[0], "penalty": penalty}},
            {"name": "variant_2", "params": {"C": variants[1], "penalty": penalty}},
        ]

    raise KeyError(f"unknown model {model_name}")


def fit_model(
    model_name: str,
    task: Task,
    store: ArtifactStore,
    fit_index: np.ndarray,
    valid_index: np.ndarray,
    final: bool,
    seed: int,
    params: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    y_fit = task.y[fit_index]
    if params is None:
        params = get_param_configs(model_name, final, len(fit_index))[0]["params"]
    if model_name == "catboost":
        from catboost import CatBoostClassifier
        train, test, metadata = store.load("native_tree")
        categorical = metadata["categorical"]
        fit_frame, valid_frame, test_frame = _category_stat_frames(
            train, test, task.y, fit_index, valid_index, categorical, seed
        )
        model = CatBoostClassifier(
            iterations=int(params["iterations"]), depth=int(params["depth"]),
            learning_rate=float(params["learning_rate"]),
            loss_function="Logloss", eval_metric="AUC",
            l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_strength=float(params["random_strength"]), random_seed=seed, verbose=False,
            allow_writing_files=False, thread_count=3,
        )
        model.fit(
            fit_frame, y_fit,
            cat_features=categorical,
            eval_set=(valid_frame, task.y[valid_index]),
            early_stopping_rounds=70, use_best_model=True, verbose=False,
        )
        return (
            model.predict_proba(valid_frame)[:, 1],
            model.predict_proba(test_frame)[:, 1],
        )

    if model_name in {"lightgbm", "lightgbm_categorical"}:
        import lightgbm as lgb
        train, test, metadata = store.load("tree_matrix")
        categorical = metadata["categorical"] if model_name == "lightgbm_categorical" else []
        train_lgb, test_lgb = train.copy(), test.copy()
        for column in categorical:
            train_lgb[column] = train_lgb[column].astype("int64").astype("category")
            test_lgb[column] = test_lgb[column].astype("int64").astype("category")
        stat_categorical = metadata["categorical"]
        fit_frame, valid_frame, test_frame = _category_stat_frames(
            train_lgb, test_lgb, task.y, fit_index, valid_index, stat_categorical, seed
        )
        model = lgb.LGBMClassifier(
            objective="binary", n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            num_leaves=int(params["num_leaves"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params["subsample"]), subsample_freq=1,
            colsample_bytree=float(params["colsample_bytree"]),
            reg_alpha=float(params["reg_alpha"]), reg_lambda=float(params["reg_lambda"]),
            random_state=seed,
            n_jobs=3, verbosity=-1,
        )
        model.fit(
            fit_frame, y_fit,
            eval_set=[(valid_frame, task.y[valid_index])],
            eval_metric="auc", categorical_feature=categorical,
            callbacks=[lgb.early_stopping(70, verbose=False), lgb.log_evaluation(0)],
        )
        return (
            model.predict_proba(valid_frame)[:, 1],
            model.predict_proba(test_frame)[:, 1],
        )

    if model_name in {"target_lgbm", "rsfc_lite"}:
        import lightgbm as lgb
        train, test, metadata = store.load("native_tree")
        fit_matrix, valid_matrix, test_matrix = _interaction_matrices(
            train, test, task.y, fit_index, valid_index,
            metadata["categorical"], model_name == "rsfc_lite", seed,
        )
        model = lgb.LGBMClassifier(
            objective="binary", n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            num_leaves=int(params["num_leaves"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params["subsample"]), subsample_freq=1,
            colsample_bytree=float(params["colsample_bytree"]),
            reg_alpha=float(params["reg_alpha"]), reg_lambda=float(params["reg_lambda"]),
            random_state=seed, n_jobs=3, verbosity=-1,
        )
        model.fit(
            fit_matrix, y_fit,
            eval_set=[(valid_matrix, task.y[valid_index])], eval_metric="auc",
            callbacks=[lgb.early_stopping(70, verbose=False), lgb.log_evaluation(0)],
        )
        return (
            model.predict_proba(valid_matrix)[:, 1],
            model.predict_proba(test_matrix)[:, 1],
        )

    if model_name == "xgboost":
        from xgboost import XGBClassifier
        train, test, metadata = store.load("tree_matrix")
        fit_frame, valid_frame, test_frame = _category_stat_frames(
            train, test, task.y, fit_index, valid_index, metadata["categorical"], seed
        )
        model = XGBClassifier(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_child_weight=float(params["min_child_weight"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            reg_alpha=float(params["reg_alpha"]), reg_lambda=float(params["reg_lambda"]),
            objective="binary:logistic", eval_metric="auc", tree_method="hist",
            max_bin=256, n_jobs=3, random_state=seed,
            early_stopping_rounds=70,
        )
        model.fit(
            fit_frame, y_fit,
            eval_set=[(valid_frame, task.y[valid_index])], verbose=False,
        )
        return (
            model.predict_proba(valid_frame)[:, 1],
            model.predict_proba(test_frame)[:, 1],
        )

    if model_name == "histgb":
        train, test, metadata = store.load("tree_matrix")
        fit_frame, valid_frame, test_frame = _category_stat_frames(
            train, test, task.y, fit_index, valid_index, metadata["categorical"], seed
        )
        imputer = SimpleImputer(strategy="median", add_indicator=True)
        fit_matrix = imputer.fit_transform(fit_frame)
        valid_matrix = imputer.transform(valid_frame)
        test_matrix = imputer.transform(test_frame)
        model = HistGradientBoostingClassifier(
            learning_rate=float(params["learning_rate"]),
            max_iter=int(params["max_iter"]),
            max_leaf_nodes=int(params["max_leaf_nodes"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            early_stopping=True, validation_fraction=0.15,
            random_state=seed,
        )
        model.fit(fit_matrix, y_fit)
        return model.predict_proba(valid_matrix)[:, 1], model.predict_proba(test_matrix)[:, 1]

    if model_name in {"logistic", "rbf_svm", "qda"}:
        train, test, _ = store.load("dense_robust")
        category_columns = task.types.get("categorical", []) + task.types.get("boolean", [])
        fit_stats, valid_stats, test_stats, _ = _fold_category_statistics(
            task.train, task.test, task.y, fit_index, valid_index, category_columns, seed
        )
        fit_raw = train[fit_index]
        valid_raw = train[valid_index]
        test_raw = test
        if fit_stats.shape[1]:
            fit_raw = np.column_stack([fit_raw, fit_stats])
            valid_raw = np.column_stack([valid_raw, valid_stats])
            test_raw = np.column_stack([test_raw, test_stats])
        fit_matrix, valid_matrix, test_matrix = _dense_quantile(
            fit_raw, valid_raw, test_raw, seed
        )
        if model_name == "logistic":
            model = LogisticRegression(
                C=float(params["C"]), max_iter=1800, solver="liblinear",
                class_weight="balanced", random_state=seed,
            )
            model.fit(fit_matrix, y_fit)
            return model.predict_proba(valid_matrix)[:, 1], model.predict_proba(test_matrix)[:, 1]
        if model_name == "rbf_svm":
            model = SVC(
                C=float(params["C"]), gamma=params["gamma"], kernel="rbf",
                probability=False, class_weight="balanced", cache_size=700,
            )
            model.fit(fit_matrix, y_fit)
            return (
                expit(np.clip(model.decision_function(valid_matrix), -15, 15)),
                expit(np.clip(model.decision_function(test_matrix), -15, 15)),
            )
        model = QuadraticDiscriminantAnalysis(reg_param=float(params["reg_param"]))
        model.fit(fit_matrix, y_fit)
        return model.predict_proba(valid_matrix)[:, 1], model.predict_proba(test_matrix)[:, 1]

    if model_name in {"gam", "spline_gam"}:
        train, test, _ = store.load("smooth_numeric")
        knots = int(params["knots"])
        model = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=False)),
            ("spline", SplineTransformer(n_knots=knots, degree=3, include_bias=False)),
            ("scale", StandardScaler(with_mean=False)),
            (
                "model",
                LogisticRegression(
                    C=float(params["C"]),
                    max_iter=2500, solver="liblinear", class_weight="balanced",
                ),
            ),
        ])
        model.fit(train[fit_index], y_fit)
        return (
            model.predict_proba(train[valid_index])[:, 1],
            model.predict_proba(test)[:, 1],
        )

    if model_name in {"sparse_logistic", "sparse_logistic_strong", "sparse_logistic_l1"}:
        train, test, _ = store.load("sparse_text")
        category_columns = task.types.get("categorical", []) + task.types.get("boolean", [])
        fit_stats, valid_stats, test_stats, _ = _fold_category_statistics(
            task.train, task.test, task.y, fit_index, valid_index, category_columns, seed
        )
        fit_matrix = train[fit_index]
        valid_matrix = train[valid_index]
        test_matrix = test
        if fit_stats.shape[1]:
            fit_matrix = sparse.hstack([fit_matrix, sparse.csr_matrix(fit_stats)], format="csr")
            valid_matrix = sparse.hstack([valid_matrix, sparse.csr_matrix(valid_stats)], format="csr")
            test_matrix = sparse.hstack([test_matrix, sparse.csr_matrix(test_stats)], format="csr")
        model = LogisticRegression(
            C=float(params["C"]), penalty=params["penalty"],
            max_iter=1800, solver="liblinear", class_weight="balanced",
            random_state=seed,
        )
        model.fit(fit_matrix, y_fit)
        return (
            model.predict_proba(valid_matrix)[:, 1],
            model.predict_proba(test_matrix)[:, 1],
        )
    raise KeyError(f"unknown model {model_name}")
