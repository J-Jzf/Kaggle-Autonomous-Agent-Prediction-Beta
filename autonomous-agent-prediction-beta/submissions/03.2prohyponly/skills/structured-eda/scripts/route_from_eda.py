"""Convert structured EDA output into a bounded model/preprocessing route."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import json

from eda_common import runtime_workdir, write_json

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


def main():
    root = runtime_workdir()
    profile_path = root / "eda_profile.json"
    if not profile_path.is_file():
        raise FileNotFoundError("eda_profile.json is missing")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    tools = profile.get("tools", {})
    basic = tools.get("basic", {})
    types = tools.get("types", {})
    signals = tools.get("signals", {})
    drift = tools.get("drift", {})
    rows = int(basic.get("rows_train", 0))
    features = int(basic.get("feature_count", 0))
    minority = int(basic.get("minority_count", 0))
    ratios = types.get("ratios", {})
    numeric_ratio = float(ratios.get("numeric", 0.0))
    categorical_ratio = float(ratios.get("categorical", 0.0)) + float(
        ratios.get("boolean", 0.0)
    )
    text_ratio = float(ratios.get("text", 0.0))
    high_card = len(types.get("high_cardinality_categorical_or_text", []))

    reasons = []
    if text_ratio >= 0.10 or (features >= 120 and high_card >= 2):
        route = "high_dimensional_sparse_text"
        candidates = ["sparse_logistic", "sparse_logistic_strong", "sparse_logistic_l1"]
        if features <= 300:
            candidates.append("catboost")
        reasons.append("text/high-cardinality sparse evidence")
    elif categorical_ratio >= 0.60 and numeric_ratio < 0.40:
        route = "categorical_dominant"
        candidates = ["catboost", "lightgbm_categorical", "target_lgbm"]
        reasons.append("categorical and boolean ratio >= 0.60")
    elif numeric_ratio >= 0.75 and rows >= 3500:
        route = "numeric_large"
        candidates = ["lightgbm", "xgboost", "histgb"]
        reasons.append("numeric ratio >= 0.75 with at least 3500 rows")
    elif numeric_ratio >= 0.75:
        route = "numeric_small"
        candidates = ["logistic", "gam", "rbf_svm"]
        if features <= 40 and rows <= 3500:
            candidates.append("qda")
        reasons.append("numeric ratio >= 0.75 with a small sample")
    else:
        route = "mixed_schema"
        candidates = ["catboost", "lightgbm", "rsfc_lite"]
        reasons.append("mixed numeric/categorical schema")

    probes = signals.get("simple_model_probes", {})
    spline_auc = probes.get("spline_auc")
    linear_auc = probes.get("logistic_auc")
    hist_auc = probes.get("histgb_auc")
    comparison = [value for value in (linear_auc, hist_auc) if isinstance(value, (int, float))]
    smooth = bool(
        isinstance(spline_auc, (int, float))
        and spline_auc >= 0.56
        and (not comparison or spline_auc >= max(comparison) + 0.002)
    )
    if smooth and route in {"numeric_large", "numeric_small", "mixed_schema"}:
        if "gam" not in candidates:
            candidates.append("spline_gam")
        reasons.append("spline probe indicates smooth nonlinear signal")
    route_expansions = {
        "high_dimensional_sparse_text": [
            "catboost", "lightgbm_categorical", "target_lgbm", "lightgbm", "xgboost",
        ],
        "categorical_dominant": [
            "rsfc_lite", "lightgbm", "histgb", "logistic", "sparse_logistic",
        ],
        "numeric_large": [
            "catboost", "rsfc_lite", "target_lgbm", "logistic", "rbf_svm",
        ],
        "numeric_small": [
            "histgb", "lightgbm", "xgboost", "catboost", "rsfc_lite",
        ],
        "mixed_schema": [
            "target_lgbm", "xgboost", "histgb", "logistic", "rbf_svm",
        ],
    }
    for model in route_expansions[route]:
        if model not in candidates:
            candidates.append(model)
    candidates = candidates[:8]
    preprocessors = []
    for model in candidates:
        prep = MODEL_PREPROCESSOR[model]
        if prep not in preprocessors:
            preprocessors.append(prep)

    strategy = "holdout" if rows >= 12000 else "two_fold"
    final_folds = 5 if rows <= 5000 and minority >= 5 else 4
    if minority < 3:
        final_folds = 2
    plan = {
        "primary_route": route,
        "reasons": reasons,
        "probe_candidates": candidates,
        "preprocessors": preprocessors,
        "model_preprocessor": {model: MODEL_PREPROCESSOR[model] for model in candidates},
        "probe_strategy": strategy,
        "final_folds": final_folds,
        "finalist_count": min(4, max(2, len(candidates))),
        "high_drift": bool(drift.get("high_drift", False)),
        "adversarial_auc": drift.get("adversarial_validation_auc"),
        "rows": rows,
        "features": features,
        "minority_count": minority,
    }
    path = write_json(root / "routing_plan.json", plan)
    manifest = dict(plan)
    manifest["path"] = path
    print("ROUTE_MANIFEST=" + json.dumps(manifest, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
