"""Create an isolated runtime workspace for hyperparameter-only Finalist trials."""
from __future__ import annotations

import json
import os
import shutil
import sys
import hashlib
import ast
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_common import discover, runtime_workdir, write_json
from run_continuous_opt import initialize_history


WORKSPACE_SCRIPTS = (
    "model_common.py",
    "preprocess_core.py",
    "modeling.py",
    "prep_native_tree.py",
    "prep_tree_matrix.py",
    "prep_dense_robust.py",
    "prep_smooth_numeric.py",
    "prep_sparse_text.py",
    "train_finalists.py",
)
WORKSPACE_NAME = "continuous_opt_workspace"
BEST_NAME = "continuous_opt_best"
TRIALS_NAME = "continuous_opt_trials"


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


def _remove_generated(path: Path) -> None:
    if path.name not in {WORKSPACE_NAME, BEST_NAME}:
        raise ValueError(f"refusing to remove unexpected runtime path: {path}")
    if path.exists():
        shutil.rmtree(path)


def _link_visible_data(source_root: Path, workspace: Path) -> None:
    train_path, test_path, sample_path = discover(source_root)
    for value in (train_path, test_path, sample_path):
        if not value:
            continue
        source = Path(value).resolve()
        destination = workspace / source.name
        try:
            os.symlink(source, destination)
        except OSError:
            shutil.copy2(source, destination)


def _guide() -> str:
    return """# Continuous Optimization Workspace

This directory is a disposable runtime copy. The only editable source is `modeling.py`, and
the only editable function is `get_param_configs()`. All other files and the original
preprocessed artifacts are fixed inputs for this stage.

## Fixed finalist portfolio

The four models in the original `finalist_plan.json` are the only models used by every
continuous trial. They cannot be replaced, reordered, or supplemented. The original
`routing_plan.json`, `probe_results.json`, `finalist_plan.json`, preprocessing scripts,
`train_finalists.py`, and `adaptive_artifacts/` are locked.

## The only permitted change

- `modeling.py`: adjust only bounded configurations returned by `get_param_configs()` for the
  fixed four finalist models. Do not change imports, preprocessors, model implementations,
  fitting logic, or any other function. For every fixed finalist model, keep exactly three
  distinct parameter dictionaries: a current/anchor configuration, a conservative or stronger-
  regularization configuration, and a capacity/fit configuration. The runner rejects duplicate
  parameter dictionaries.
- `experiment_plan.json`: record a unique trial name, hypothesis, empty `feature_changes` and
  `model_selection_changes`, and a non-empty `model_parameter_changes` list. Include one entry
  per fixed model using this format: `MODEL:<name> | DIAGNOSIS:<OOF/fold evidence> |
  DIRECTION:<model-specific direction> | CHANGES:<parameter values>`. The diagnosis must explain
  why that model's parameter direction was chosen from its own OOF AUC and fold variability.

The runner does not run preprocessing or Probe. It reuses the original preprocessed artifacts,
runs only the fixed Finalist training and its unchanged equal-rank blend, and snapshots result
files under `continuous_opt_trials/`. Original pipeline files outside this workspace are never
changed. A source-contract check rejects edits outside `get_param_configs()`.
"""


def main() -> None:
    root = runtime_workdir()
    workspace = root / WORKSPACE_NAME
    best = root / BEST_NAME
    trials = root / TRIALS_NAME
    try:
        required = (
            "eda_profile.json", "routing_plan.json", "probe_results.json",
            "finalist_plan.json", "finalist_manifest.json",
        )
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"original full-pipeline observations are missing: {','.join(missing)}")
        if not (root / "adaptive_artifacts").is_dir():
            raise FileNotFoundError("original preprocessed adaptive_artifacts are missing")
        initial_finalist_plan = json.loads(
            (root / "finalist_plan.json").read_text(encoding="utf-8")
        )
        if not isinstance(initial_finalist_plan.get("models"), list) or len(initial_finalist_plan["models"]) != 4:
            raise ValueError("the original Finalist plan must contain exactly four models")
        _remove_generated(workspace)
        _remove_generated(best)
        trials.mkdir(parents=True, exist_ok=True)
        workspace.mkdir(parents=True)
        for name in WORKSPACE_SCRIPTS:
            shutil.copy2(SCRIPT_DIR / name, workspace / name)
        shutil.copy2(root / "eda_profile.json", workspace / "eda_profile.json")
        shutil.copy2(root / "routing_plan.json", workspace / "routing_plan.json")
        shutil.copy2(root / "finalist_plan.json", workspace / "finalist_plan.json")
        shutil.copy2(root / "routing_plan.json", workspace / "original_routing_plan.json")
        shutil.copytree(root / "adaptive_artifacts", workspace / "adaptive_artifacts", symlinks=True)
        for name in ("probe_results.json", "finalist_manifest.json", "finalist_state.npz"):
            source = root / name
            if source.is_file():
                shutil.copy2(source, workspace / f"original_{name}")
        _link_visible_data(root, workspace)
        (workspace / "experiment_plan.json").write_text(
            json.dumps(
                {
                    "trial_name": "trial_001",
                    "hypothesis": "Replace this placeholder with one measured hyperparameter change for the fixed four finalists.",
                    "feature_changes": [],
                    "model_selection_changes": [],
                    "model_parameter_changes": ["REPLACE: one bounded finalist hyperparameter combination"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (workspace / "CONTINUOUS_OPT_GUIDE.md").write_text(_guide(), encoding="utf-8")
        shutil.copytree(workspace, best, symlinks=True)
        shutil.copy2(SCRIPT_DIR / "run_continuous_opt.py", root / "continuous_opt_control.py")
        locked_files = [name for name in WORKSPACE_SCRIPTS if name != "modeling.py"] + [
            "routing_plan.json", "finalist_plan.json", "probe_results.json",
        ]
        locked_files += [
            str(path.relative_to(workspace))
            for path in sorted((workspace / "adaptive_artifacts").rglob("*"))
            if path.is_file()
        ]
        write_json(root / "continuous_opt_locked_sources.json", {
            "sha256": {
                relative: hashlib.sha256((workspace / relative).read_bytes()).hexdigest()
                for relative in locked_files
            },
            "modeling_non_parameter_ast_sha256": _modeling_non_parameter_ast_hash(
                workspace / "modeling.py"
            ),
            "finalist_models": initial_finalist_plan["models"],
        })
        history_path = initialize_history(
            root,
            {
                "hypothesis": "Original full first-pass pipeline; this is the initial incumbent and best workspace.",
                "feature_changes": [
                    "ADD: Original type-aware enrichment includes datetime parts/cycles, count transforms and bins, low-cardinality numeric category views, skew transforms, row summaries, and EDA-ranked interactions.",
                    "ADD: Original routed representations include native tree, tree matrix, dense robust, smooth numeric, and sparse text where selected by the first-pass route.",
                ],
                "model_selection_changes": ["Original first-pass EDA route selected its bounded model portfolio."],
                "model_parameter_changes": ["Original route and bounded model parameter search."],
            },
            json.loads((root / "routing_plan.json").read_text(encoding="utf-8")),
            json.loads((root / "probe_results.json").read_text(encoding="utf-8")),
            json.loads((root / "finalist_manifest.json").read_text(encoding="utf-8")),
        )
        context = {
            "workspace": str(workspace),
            "best_workspace": str(best),
            "trials_directory": str(trials),
            "guide": str(workspace / "CONTINUOUS_OPT_GUIDE.md"),
            "original_eda": str(root / "eda_profile.json"),
            "original_route": str(root / "routing_plan.json"),
            "original_probe": str(root / "probe_results.json"),
            "original_finalists": str(root / "finalist_manifest.json"),
            "control": str(root / "continuous_opt_control.py"),
            "history": history_path,
            "locked_sources": str(root / "continuous_opt_locked_sources.json"),
            "workspace_scripts": list(WORKSPACE_SCRIPTS),
        }
        context_path = write_json(root / "continuous_opt_context.json", context)
        payload = {"ready": True, "context_path": context_path, **context}
    except Exception as exc:
        payload = {"ready": False, "error": f"{type(exc).__name__}:{exc}"}
    print("CONTINUOUS_OPT_BOOTSTRAP=" + json.dumps(payload, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
