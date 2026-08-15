---
name: structured-eda
description: Profiles unknown binary tabular train/test tasks with nine independently callable, asynchronous-safe EDA scripts, then converts the profile into a deterministic ROC-AUC model and preprocessing route. Use before any model or preprocessing choice.
---

# Structured EDA

Use the supplied scripts without editing them.

## Non-negotiable immutability

- Do not modify, patch, overwrite, rename, move, or delete any bundled script, `SKILL.md`, reference, agent configuration, prompt, input CSV, or other submission file.
- Do not use `write_file`, `edit_file`, shell redirection, or generated replacement code to change this Skill or work around a script failure.
- Do not install packages, access the internet, or read files whose names suggest solution, answer, truth, ground truth, or labelled test data.
- Only call the existing Skill scripts. Their expected JSON/CSV/NPY/PKL artifacts under the runtime work directory are permitted outputs and are not source modifications.
- If a script fails, preserve the error and continue only through an existing documented fallback. Never repair or rewrite a script during evaluation.

## Required order

1. Run `scripts/run_eda_async.py` once.
2. Confirm that `EDA_MANIFEST` lists the completed tools and any captured errors.
3. Run `scripts/route_from_eda.py` once.
4. Use only the candidates and preprocessors in `ROUTE_MANIFEST`.

Do not rerun individual tools after a successful asynchronous profile, and do not invent missing statistics, routes, candidates, or artifact paths.

## Script catalog

### `scripts/eda_common.py`

Internal support module; do not call it directly. It discovers only visible safe CSV files, infers the ID and binary target, normalizes the target, detects numeric/categorical/boolean/datetime/text types, creates the shared `TaskContext`, provides safe AUC and JSON conversion helpers, and writes standalone tool results to `eda_parts/<tool>.json`.

### `scripts/eda_basic.py`

Independently callable tool. Reports train/test row counts, feature count, inferred ID and target, target mapping, class counts, positive rate, minority count, imbalance ratio, memory use, and visible input paths. Emits the `basic` EDA part.

### `scripts/eda_types.py`

Independently callable tool. Reports the columns, counts, and ratios for numeric, categorical, boolean, datetime, and text types, plus low-cardinality numeric and high-cardinality categorical/text columns. Emits the `types` EDA part.

### `scripts/eda_quality.py`

Independently callable tool. Detects constant, near-constant, highly missing, all-missing-in-test, and sampled duplicate-column groups. Emits the `quality` EDA part.

### `scripts/eda_identifiers.py`

Independently callable tool. Detects low-cardinality integers, near-unique ID-like columns, IDs that are also unique in test, and monotonic numeric index-like columns. Emits the `identifiers` EDA part.

### `scripts/eda_numeric.py`

Independently callable tool. Reports per-column skew, three-IQR extreme-value ratio, missingness, cardinality, and median; flags highly skewed and heavy-outlier columns and missing indicators with predictive univariate AUC. Emits the `numeric` EDA part.

### `scripts/eda_categories.py`

Independently callable tool. Reports train/test cardinality, unseen test values and rows, rare training rows, and top-category frequency for categorical, boolean, and text columns. Emits the `categories` EDA part.

### `scripts/eda_signals.py`

Independently callable bounded signal probe. Computes numeric univariate AUC, fold-safe categorical target-encoding AUC, mutual information, and cheap logistic, histogram-gradient-boosting, and spline-logistic holdout probes. Emits the `signals` EDA part; its scores are routing evidence, not submission candidates.

### `scripts/eda_drift.py`

Independently callable bounded drift probe. Computes numeric KS and normalized median shifts, categorical total-variation distance, and a sampled adversarial-validation AUC. Emits the `drift` EDA part and a `high_drift` indicator.

### `scripts/eda_structure.py`

Independently callable structure probe. Estimates duplicate rows and train/test row overlap, detects repeated group/entity columns, and identifies datetime ranges, temporal separation, and monotonic time columns. Emits the `structure` EDA part.

### `scripts/run_eda_async.py`

Primary EDA entry point. Loads the data once, executes the nine `analyze` functions concurrently, captures per-tool failures without editing code, writes `eda_parts/*.json` and `eda_profile.json`, and prints one final `EDA_MANIFEST` JSON line.

### `scripts/route_from_eda.py`

Deterministic routing entry point. Reads `eda_profile.json`, chooses one bounded data-profile route, maps up to eight probe models to reusable preprocessors, selects holdout or two-fold probing and the finalist fold count, writes `routing_plan.json`, and prints one `ROUTE_MANIFEST` JSON line.

## Built-in routing interpretation

Use this table only to interpret the emitted route; do not edit the routing table or replace the
route chosen by `scripts/route_from_eda.py`.

| Profile | Priority probes |
|---|---|
| Categorical-dominant | CatBoost, categorical LightGBM, target-encoded LightGBM |
| Numeric, larger sample | LightGBM, XGBoost, histogram gradient boosting |
| Numeric, smaller sample | Logistic regression, spline GAM, RBF-SVM, QDA |
| Mixed numeric/categorical | CatBoost, LightGBM, compact RSFC |
| High-dimensional sparse/text | One-hot/TF-IDF logistic variants |
| Smooth nonlinear evidence | Add spline GAM to the applicable numeric route |

Probe up to eight initial-route candidates. Use a stratified holdout for large data and two-fold
stratified CV otherwise. Admit two or three finalists using ROC-AUC with a fold-variance penalty.
