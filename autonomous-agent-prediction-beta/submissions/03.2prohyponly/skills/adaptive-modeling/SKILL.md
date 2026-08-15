---
name: adaptive-modeling
description: Executes a profile-routed ROC-AUC tabular pipeline with a guaranteed quick candidate, five reusable preprocessing scripts, bounded finalist searches, and a hyperparameter-only runtime-workspace continuous optimization stage that preserves incumbent submissions. Use after structured-eda writes routing_plan.json.
---

# Adaptive Modeling

Use the supplied scripts without editing them. The continuous-optimization stage is the sole exception: it makes a runtime copy of the supplied pipeline and edits only that copy.

## Non-negotiable immutability

- Do not modify, patch, overwrite, rename, move, or delete any bundled script, `SKILL.md`, reference, agent configuration, prompt, input CSV, or other submission file during evaluation.
- Do not use `write_file`, `edit_file`, shell redirection, or generated replacement code to change this Skill, add models, or work around a failure. The bounded parameter search is implemented by the supplied modeling scripts and must be used as provided.
- Do not install packages, access the internet, or inspect hidden-label files.
- Only call the existing Skill scripts. Their expected runtime models, preprocessing artifacts, manifests, and prediction CSVs under the runtime work directory are permitted outputs and are not source modifications.
- The continuous-optimization controller has one narrow runtime exception: after calling `scripts/prepare_continuous_opt.py`, it may edit only `/work/continuous_opt_workspace/modeling.py:get_param_configs()` and `experiment_plan.json`. The workspace is a copy; it may be snapshotted to or restored from `/work/continuous_opt_best/` by the control mode of `scripts/run_continuous_opt.py`. It must never alter a bundled file, the original run's artifact, finalist CSV, manifest, or submission record.
- If a bundled model or script fails, keep the recorded error and use only an existing fallback. The continuous stage fixes the original four Finalist models, route, preprocessing artifacts, Probe result, Finalist retention, and rank-blend rules. The runner validates locked files and the unchanged AST of `modeling.py` outside `get_param_configs()`.

## Required order

1. Run `scripts/quick_baseline.py` and pass its exact candidate path to the competition `submit_predictions` tool.
2. Run `scripts/show_route.py`.
3. Run each preprocessor named in `ROUTE_VIEW.preprocessors` exactly once and no others.
4. Run `scripts/run_probes.py` once.
5. Run `scripts/train_finalists.py` once.
6. Run `scripts/show_finalists.py`, then pass each selected exact candidate path to `submit_predictions`.
7. After at least one incumbent submission succeeds, run `scripts/prepare_continuous_opt.py` once. The continuous agent may edit only `modeling.py:get_param_configs()` in the copied workspace and then run `scripts/run_continuous_opt.py` for bounded, unique hyperparameter-only Finalist experiments while its prompt's time guard allows it. Before every trial it must read the complete `continuous_opt_history.json`, whose initial best is the original full pipeline. It snapshots only a strict public-score improvement and restores the workspace after an equal, lower, or missing score. Each trial uses exactly the four models admitted by the initial Finalist plan; it never edits features, selects models, reruns Probe, changes Finalist retention, or changes rank blend. Its experiment plan must contain empty feature/model-selection lists and one model-specific OOF/fold diagnosis for each fixed model. Each fixed model must return exactly three distinct Finalist parameter dictionaries, covering anchor, conservative/regularized, and higher-capacity/alternate-fit directions. The source lock, AST contract, and parameter-diversity check enforce this scope.
8. Leave final ID selection to the existing selection controller; the optimizer never calls `select_submission`.

Writing a prediction CSV or printing a manifest is not a submission. Never submit probe artifacts, internal state files, manifests, or invented paths. The original pipeline and every continuous experiment use the fixed built-in equal-rank OOF blend; they may not introduce stacking or change finalist retention.

## Script catalog

### `scripts/model_common.py`

Internal support module; do not call it directly. It discovers visible safe train/test/sample CSVs, infers ID and binary target, loads EDA types, exposes the shared `Task`, reads the routing plan, manages the artifact directory, validates and writes schema-aligned prediction CSVs, and bounds stratified fold counts.

### `scripts/preprocess_core.py`

Internal preprocessing library; do not call it directly. It expands bounded type-aware features: datetime parts and cycles, count transforms/bins, low-cardinality numeric category views, skew transforms, row summaries, and EDA-ranked interactions. It then implements the five reusable artifact builders: native tree frames, numeric tree matrices, dense robust matrices, smooth numeric matrices, and sparse one-hot/TF-IDF matrices. It writes artifacts and metadata under `adaptive_artifacts/`.

### `scripts/modeling.py`

Internal model library; do not call it directly. `ArtifactStore` creates or reuses the exact routed preprocessor artifact. `fit_model` implements the bounded CatBoost, LightGBM, target-encoded LightGBM, XGBoost, HistGB, logistic, RBF-SVM, QDA, spline/GAM, RSFC-lite, and sparse-logistic branches. Fold-sensitive scaling, binning, target encoding, and interaction selection are fitted inside each training fold.

### `scripts/quick_baseline.py`

First executable entry point. Writes a valid class-prior `quick_baseline.csv` before training, then attempts bounded CatBoost and falls back to histogram gradient boosting if needed. It always retains the prior when both models fail and prints one `QUICK_MANIFEST` containing the exact candidate path and method.

### `scripts/show_route.py`

Reads `routing_plan.json` and prints one compact `ROUTE_VIEW` with the primary route, ordered probe candidates, exact preprocessor list, and model-to-preprocessor mapping. Do not alter this list.

### `scripts/prep_native_tree.py`

Wrapper for `prepare_native_tree`. Preserves categorical strings, converts enriched numeric values, adds missing indicators, writes reusable PKL frames and metadata, and prints `PREPROCESS_MANIFEST`. Model training later appends fold-safe categorical frequency and smoothed target-encoding statistics. Use only when `native_tree` appears in `ROUTE_VIEW.preprocessors`.

### `scripts/prep_tree_matrix.py`

Wrapper for `prepare_tree_matrix`. Converts enriched categories to shared deterministic integer codes, converts numeric values, adds missing indicators, writes float32 PKL matrices and metadata, and prints `PREPROCESS_MANIFEST`. Model training later appends fold-safe categorical frequency and smoothed target-encoding statistics. Use only when `tree_matrix` is routed.

### `scripts/prep_dense_robust.py`

Wrapper for `prepare_dense_robust`. Creates enriched numeric plus categorical-frequency dense arrays for fold-local median imputation and quantile normalization, writes NPY artifacts and metadata, and prints `PREPROCESS_MANIFEST`. Model training appends fold-safe categorical statistics. Use only when `dense_robust` is routed.

### `scripts/prep_smooth_numeric.py`

Wrapper for `prepare_smooth_numeric`. Selects a bounded set of high-variance numeric/date-derived features for fold-local imputation and spline expansion, writes NPY artifacts and metadata, and prints `PREPROCESS_MANIFEST`. Use only when `smooth_numeric` is routed.

### `scripts/prep_sparse_text.py`

Wrapper for `prepare_sparse_text`. Builds a reusable sparse matrix from enriched scaled numeric values, bounded one-hot categories, and per-text-column word/bigram TF-IDF, writes CSR NPZ artifacts and metadata, and prints `PREPROCESS_MANIFEST`. Model training appends fold-safe categorical statistics. Use only when `sparse_text` is routed.

### `scripts/run_probes.py`

Runs up to eight routed candidates with one baseline configuration each using one stratified holdout or two-fold stratified CV. Different models run in bounded model-level parallelism (at most four workers), while each model's configurations and folds remain serial. It gives the six best baseline models two additional configurations, selects the best configuration per model, ranks those model-level results by mean ROC-AUC minus a fold-instability penalty, writes `probe_results.json` and `finalist_plan.json`, and prints one `PROBE_MANIFEST`. Probe outputs are not submission files.

### `scripts/train_finalists.py`

Fully cross-validates up to four admitted finalist models with the current configuration plus two local configurations each. Different models run in bounded model-level parallelism (at most four workers), while each model's configurations and folds remain serial. It retains each model's best configuration plus the two best configurations overall, resulting in four or five retained configurations when all models succeed. It records OOF AUC and fold variability, writes schema-valid candidate CSVs, persists selected OOF/test state, creates the equal-rank OOF blend when at least two retained configurations succeed, and writes `finalist_manifest.json`. If no finalist succeeds, it writes the existing class-prior fallback. It prints one `FINALIST_MANIFEST` with exact candidate paths.

### `scripts/show_finalists.py`

Reads `finalist_manifest.json` and prints one `FINALIST_VIEW` containing at most three ordered candidate paths and their metrics. Pass only those exact string paths to `submit_predictions`; this script does not itself submit predictions.

### `scripts/prepare_continuous_opt.py`

Creates the runtime-editable optimization workspace after finalist training. It copies the fixed model/preprocessing/Finalist support scripts, the original `adaptive_artifacts/`, route, Finalist plan, Probe results, and original-run observations into `/work/continuous_opt_workspace/`; only `modeling.py:get_param_configs()` and `experiment_plan.json` are editable. It creates `/work/continuous_opt_best/`, `/work/continuous_opt_trials/`, `continuous_opt_history.json`, and `continuous_opt_context.json`. The history's `initial_best` stores the original route, complete Probe/Finalist results, OOF metrics, and initial experiment description; the best workspace therefore begins as the original full pipeline. It prints `CONTINUOUS_OPT_BOOTSTRAP`; the original pipeline remains untouched.

### `scripts/run_continuous_opt.py`

Validates the copied workspace's locked sources and the fixed four-model Finalist plan, then reuses the original preprocessing artifacts and runs only `train_finalists.py`. It skips preprocessing and Probe. It freezes the resulting candidate CSVs, fixed route, original Probe results, Finalist parameter/OOF results, blend result, and experiment plan under a uniquely named directory in `/work/continuous_opt_trials/`. It appends the hyperparameter experiment description, fixed model portfolio, Finalist parameter/OOF results, blend result, and failures to
`/work/continuous_opt_history.json`, then prints `CONTINUOUS_OPT_MANIFEST`. It never submits predictions itself.

The same script also provides the runtime controller when copied as `/work/continuous_opt_control.py`: `snapshot`, `restore`, and `status`. Its initial best is the original full-pipeline workspace. `snapshot` replaces it only after a strict public-score improvement; `restore` discards an unsuccessful workspace change by copying the recorded best workspace back. It never touches the original pipeline.

## Built-in preprocessing contracts

Do not substitute a different preprocessor for the emitted mapping.

- Shared label-free expansion: datetime parts/cycles; count `log1p`, square-root, zero flags and quantile bins; low-cardinality numeric category shadows; selected skew transforms; row summaries; and EDA-ranked bounded numeric/category interactions. Original features remain present.
- `native_tree`: enriched pandas frames; strings remain categorical and numeric NaNs remain missing.
- `tree_matrix`: enriched reusable float matrix; categories use deterministic train+test codes, numeric NaNs remain.
- `dense_robust`: enriched raw numeric/frequency matrix; each model fold fits imputation and quantile scaling.
- `smooth_numeric`: bounded enriched numeric matrix; each fold fits imputation, splines, and scaling.
- `sparse_text`: CSR matrix with fold-label-free one-hot, TF-IDF, and enriched scaled numeric blocks.
- Fold-safe categorical statistics: compatible tree, dense, and sparse model branches append bounded training-fold frequency and smoothed inner-OOF target-encoding columns. Validation and test rows use only mappings fitted on the current outer training fold.

All artifact metadata records row counts and feature names. Model runners reject incompatible shapes.
