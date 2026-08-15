"""Run one isolated hyperparameter-only Finalist and fixed-blend experiment."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import hashlib
import ast
from pathlib import Path


SUPPORTED_MODELS = {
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
PREPROCESSOR_SCRIPTS = {
    "native_tree": "prep_native_tree.py",
    "tree_matrix": "prep_tree_matrix.py",
    "dense_robust": "prep_dense_robust.py",
    "smooth_numeric": "prep_smooth_numeric.py",
    "sparse_text": "prep_sparse_text.py",
}
HISTORY_NAME = "continuous_opt_history.json"
LOCKED_SOURCES_NAME = "continuous_opt_locked_sources.json"
CHANGE_FIELDS = (
    "model_parameter_changes",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> str:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return str(path.resolve())


def _source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _modeling_non_parameter_ast_hash(path: Path) -> str:
    """Hash modeling logic outside get_param_configs, the only editable function."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        ast.Pass() if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "get_param_configs" else node
        for node in tree.body
    ]
    payload = ast.dump(tree, include_attributes=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_locked_sources(root: Path, workspace: Path) -> None:
    """Keep all non-hyperparameter inputs and code outside optimizer scope."""
    lock_path = root / LOCKED_SOURCES_NAME
    payload = _read_json(lock_path)
    locked = payload.get("sha256", {})
    if not isinstance(locked, dict) or not locked:
        raise ValueError("continuous optimization locked-source contract is missing")
    for relative, expected in locked.items():
        path = workspace / relative
        if not isinstance(expected, str) or not path.is_file() or _source_hash(path) != expected:
            raise ValueError(f"continuous optimization may not modify locked input: {relative}")
    expected_ast = payload.get("modeling_non_parameter_ast_sha256")
    if _modeling_non_parameter_ast_hash(workspace / "modeling.py") != expected_ast:
        raise ValueError("continuous optimization may modify only modeling.py:get_param_configs")
    finalist_models = payload.get("finalist_models")
    if not isinstance(finalist_models, list) or len(finalist_models) != 4:
        raise ValueError("the initial Finalist plan must contain exactly four models")
    plan = _read_json(workspace / "finalist_plan.json")
    if plan.get("models") != finalist_models:
        raise ValueError("continuous optimization may not change the initial Finalist model portfolio")


def initialize_history(
    root: Path,
    experiment_plan: dict,
    route: dict,
    probe_results: dict,
    finalist_manifest: dict,
) -> str:
    """Start a history whose incumbent is the untouched original full pipeline."""
    payload = {
        "version": 1,
        "initial_best": {
            "kind": "original_first_pass",
            "status": "incumbent",
            "experiment_plan": experiment_plan,
            "route": route,
            "probe_results": probe_results,
            "finalist_manifest": finalist_manifest,
        },
        "trials": [],
    }
    return _write_json(root / HISTORY_NAME, payload)


def append_history_entry(root: Path, entry: dict) -> str:
    """Append a complete trial summary without overwriting earlier experiments."""
    path = root / HISTORY_NAME
    if not path.is_file():
        raise FileNotFoundError("continuous optimization history is missing; run bootstrap first")
    payload = _read_json(path)
    trial_name = entry.get("trial_name")
    if not isinstance(trial_name, str) or not trial_name:
        raise ValueError("history entry requires a trial_name")
    if any(item.get("trial_name") == trial_name for item in payload.get("trials", [])):
        raise ValueError(f"history already contains trial: {trial_name}")
    payload.setdefault("trials", []).append(entry)
    return _write_json(path, payload)


def validate_route_plan(route: dict) -> dict:
    """Reject invalid model/preprocessor plans before expensive training starts."""
    if not isinstance(route, dict):
        raise ValueError("routing_plan.json must contain a JSON object")
    models = route.get("probe_candidates")
    if not isinstance(models, list) or len(models) != 6:
        raise ValueError("continuous probe_candidates must contain exactly six models")
    if len(set(models)) != len(models) or any(model not in SUPPORTED_MODELS for model in models):
        raise ValueError("probe_candidates contains duplicate or unsupported model names")
    mapping = route.get("model_preprocessor")
    if not isinstance(mapping, dict):
        raise ValueError("model_preprocessor is required")
    expected_preprocessors = []
    for model in models:
        expected = SUPPORTED_MODELS[model]
        if mapping.get(model) != expected:
            raise ValueError(f"{model} must use {expected}")
        if expected not in expected_preprocessors:
            expected_preprocessors.append(expected)
    if route.get("preprocessors") != expected_preprocessors:
        raise ValueError("preprocessors must be the ordered unique preprocessors required by probe_candidates")
    if route.get("probe_strategy") not in {"holdout", "two_fold"}:
        raise ValueError("probe_strategy must be holdout or two_fold")
    try:
        final_folds = int(route.get("final_folds"))
        finalist_count = int(route.get("finalist_count"))
    except (TypeError, ValueError) as exc:
        raise ValueError("final_folds and finalist_count must be integers") from exc
    if not 2 <= final_folds <= 5:
        raise ValueError("final_folds must be between two and five")
    if not 1 <= finalist_count <= min(4, len(models)):
        raise ValueError("finalist_count must be between one and four and no greater than model count")
    return route


def _runtime_root() -> Path:
    override = os.environ.get("ADAPTIVE_TABULAR_WORKDIR")
    if override:
        return Path(override).expanduser().resolve()
    candidate = Path("/work")
    return candidate if candidate.is_dir() else Path.cwd()


def _clean_trial_outputs(workspace: Path) -> None:
    artifact_dir = workspace / "adaptive_artifacts"
    if artifact_dir.exists():
        shutil.rmtree(artifact_dir)
    for path in workspace.glob("finalist_*.csv"):
        path.unlink()
    for name in ("finalist_manifest.json", "finalist_state.npz"):
        path = workspace / name
        if path.exists():
            path.unlink()


def _run(workspace: Path, script: str) -> dict:
    environment = dict(os.environ)
    environment["ADAPTIVE_TABULAR_WORKDIR"] = str(workspace)
    started = time.time()
    result = subprocess.run(
        [sys.executable, str(workspace / script)],
        cwd=workspace,
        env=environment,
        text=True,
        capture_output=True,
    )
    payload = {
        "script": script,
        "seconds": round(time.time() - started, 3),
        "returncode": result.returncode,
    }
    if result.returncode:
        tail = (result.stdout + "\n" + result.stderr)[-3000:]
        raise RuntimeError(f"{script} failed with exit={result.returncode}: {tail}")
    return payload


def _trial_name(workspace: Path) -> tuple[str, dict]:
    payload = _read_json(workspace / "experiment_plan.json")
    name = str(payload.get("trial_name", ""))
    if not name or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in name):
        raise ValueError("experiment_plan.json requires a safe non-empty trial_name")
    if payload.get("feature_changes") != []:
        raise ValueError("continuous hyperparameter trials may not change feature engineering")
    if payload.get("model_selection_changes") != []:
        raise ValueError("continuous hyperparameter trials may not change model selection")
    value = payload.get("model_parameter_changes")
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError("experiment_plan.json requires a non-empty string list: model_parameter_changes")
    finalist_models = _read_json(workspace / "finalist_plan.json").get("models")
    if not isinstance(finalist_models, list) or len(finalist_models) != 4:
        raise ValueError("the fixed Finalist plan must contain exactly four models")
    for model_name in finalist_models:
        marker = f"MODEL:{model_name}"
        if not any(item.strip().startswith(marker) for item in value):
            raise ValueError(
                f"model_parameter_changes must include a targeted diagnosis for {model_name}"
            )
    return name, payload


def _copy_result(source: Path, destination: Path) -> str:
    target = destination / source.name
    shutil.copy2(source, target)
    return str(target.resolve())


def validate_parameter_diversity(finalist: dict, finalist_models: list[str]) -> None:
    """Require exactly three distinct parameter dictionaries for every fixed finalist model."""
    results = finalist.get("search_results", [])
    for model_name in finalist_models:
        signatures = {
            json.dumps(item.get("params", {}), sort_keys=True, default=str)
            for item in results
            if item.get("model") == model_name
        }
        if len(signatures) != 3:
            raise ValueError(
                f"{model_name} must have exactly three distinct Finalist parameter combinations"
            )


def _replace_copy(source: Path, destination: Path) -> None:
    temporary = destination.with_name(destination.name + "_temporary")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(source, temporary, symlinks=True)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.replace(destination)


def run_workspace_control(root: Path, command: str) -> dict:
    """Snapshot, restore, or inspect the runtime-only best workspace."""
    if command not in {"snapshot", "restore", "status"}:
        raise ValueError("workspace control command must be snapshot, restore, or status")
    workspace = root / "continuous_opt_workspace"
    best = root / "continuous_opt_best"
    if not workspace.is_dir() or not best.is_dir():
        raise FileNotFoundError("continuous optimization workspace or best snapshot is missing")
    if command == "snapshot":
        _replace_copy(workspace, best)
    elif command == "restore":
        _replace_copy(best, workspace)
    return {"command": command, "workspace": str(workspace), "best": str(best)}


def _control_main(command: str) -> None:
    payload = run_workspace_control(Path(__file__).resolve().parent, command)
    print("CONTINUOUS_OPT_CONTROL=" + json.dumps(payload, sort_keys=True, separators=(",", ":")))


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] in {"snapshot", "restore", "status"}:
        _control_main(sys.argv[1])
        return
    if len(sys.argv) != 1:
        raise SystemExit("usage: run_continuous_opt.py [snapshot|restore|status]")
    started = time.time()
    root: Path | None = None
    trial_name: str | None = None
    experiment_plan: dict | None = None
    route: dict | None = None
    try:
        root = _runtime_root()
        workspace = root / "continuous_opt_workspace"
        trials = root / "continuous_opt_trials"
        if not workspace.is_dir():
            raise FileNotFoundError("continuous optimization workspace is missing; run bootstrap first")
        trial_name, experiment_plan = _trial_name(workspace)
        destination = trials / trial_name
        if destination.exists():
            raise FileExistsError(f"trial already exists: {trial_name}")
        validate_locked_sources(root, workspace)
        _clean_trial_outputs(workspace)
        route = _read_json(workspace / "routing_plan.json")
        finalist_plan = _read_json(workspace / "finalist_plan.json")
        stages = [{
            "stage": "preprocess",
            "status": "reused_original_artifacts",
        }, {
            "stage": "probe",
            "status": "not_rerun_fixed_initial_probe",
        }]
        stages.append(_run(workspace, "train_finalists.py"))
        finalist_path = workspace / "finalist_manifest.json"
        finalist = _read_json(finalist_path)
        validate_parameter_diversity(finalist, finalist_plan.get("models", []))
        candidates = [Path(value) for value in finalist.get("candidates", [])]
        if not candidates or not all(path.is_file() for path in candidates):
            raise ValueError("finalist manifest did not produce valid candidate CSV paths")
        destination.mkdir(parents=True)
        copied_candidates = [_copy_result(path, destination) for path in candidates]
        for name in ("probe_results.json", "finalist_plan.json", "finalist_manifest.json", "finalist_state.npz", "experiment_plan.json", "routing_plan.json"):
            path = workspace / name
            if path.is_file():
                _copy_result(path, destination)
        probe_results = _read_json(workspace / "probe_results.json")
        history_path = append_history_entry(root, {
            "trial_name": trial_name,
            "status": "completed",
            "optimization_scope": "hyperparameters_only",
            "fixed_finalist_models": finalist_plan.get("models", []),
            "experiment_plan": experiment_plan,
            "route": route,
            "probe_results": probe_results,
            "finalist_plan": finalist_plan,
            "finalist_manifest": finalist,
            "trial_directory": str(destination.resolve()),
        })
        best_oof = max((float(item.get("oof_auc", 0.0)) for item in finalist.get("metrics", [])), default=0.0)
        payload = {
            "ok": True,
            "trial_name": trial_name,
            "experiment_plan": experiment_plan,
            "candidates": copied_candidates,
            "best_oof_auc": best_oof,
            "route": {
                "probe_candidates": route["probe_candidates"],
                "preprocessors": route["preprocessors"],
                "probe_strategy": route["probe_strategy"],
                "final_folds": route["final_folds"],
                "finalist_count": route["finalist_count"],
            },
            "optimization_scope": "hyperparameters_only",
            "fixed_finalist_models": finalist_plan.get("models", []),
            "stages": stages,
            "trial_directory": str(destination.resolve()),
            "history_path": history_path,
            "seconds": round(time.time() - started, 3),
        }
    except Exception as exc:
        error = f"{type(exc).__name__}:{exc}"
        history_path = None
        if root is not None and trial_name and experiment_plan is not None:
            try:
                workspace = root / "continuous_opt_workspace"
                history_path = append_history_entry(root, {
                    "trial_name": trial_name,
                    "status": "failed",
                    "optimization_scope": "hyperparameters_only",
                    "experiment_plan": experiment_plan,
                    "route": route or {},
                    "probe_results": _read_json(workspace / "probe_results.json") if (workspace / "probe_results.json").is_file() else {},
                    "finalist_plan": _read_json(workspace / "finalist_plan.json") if (workspace / "finalist_plan.json").is_file() else {},
                    "finalist_manifest": _read_json(workspace / "finalist_manifest.json") if (workspace / "finalist_manifest.json").is_file() else {},
                    "error": error,
                })
            except Exception:
                history_path = None
        payload = {"ok": False, "error": error, "history_path": history_path, "seconds": round(time.time() - started, 3)}
    print("CONTINUOUS_OPT_MANIFEST=" + json.dumps(payload, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
