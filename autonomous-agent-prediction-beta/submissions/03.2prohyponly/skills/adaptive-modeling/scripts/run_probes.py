"""Run routed holdout/two-fold probes and admit stable ROC-AUC finalists."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from model_common import SEED, load_task, read_route, valid_split_count, write_json
from modeling import ArtifactStore, fit_model, get_param_configs


MAX_PARALLEL_MODELS = 4


def make_splits(y, strategy):
    if int(np.bincount(y, minlength=2).min()) < 2:
        return []
    if strategy == "holdout":
        fit, valid = train_test_split(
            np.arange(len(y)), test_size=0.24, stratify=y, random_state=SEED + 41
        )
        return [(fit, valid)]
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED + 41)
    return list(splitter.split(np.zeros(len(y)), y))


def main():
    started = time.time()
    task = load_task()
    route = read_route(task.root)
    splits = make_splits(task.y, route["probe_strategy"])
    results, errors = [], {}
    probe_models = route["probe_candidates"][:8]
    fit_size = len(splits[0][0]) if splits else len(task.train)
    configs_by_model = {
        model_name: get_param_configs(model_name, final=False, fit_size=fit_size)
        for model_name in probe_models
    }

    def run_model_configs(model_name, configs):
        """Run one model's configurations serially in its own worker-local artifact store."""
        store = ArtifactStore(task)
        model_results, model_errors = [], {}
        for config in configs:
            trial_started = time.time()
            fold_scores = []
            try:
                if not splits:
                    raise ValueError("minority class has fewer than two rows")
                for fold, (fit_index, valid_index) in enumerate(splits):
                    valid_prediction, _ = fit_model(
                        model_name, task, store, np.asarray(fit_index), np.asarray(valid_index),
                        final=False, seed=SEED + 100 * fold, params=config["params"],
                    )
                    fold_scores.append(float(roc_auc_score(task.y[valid_index], valid_prediction)))
                mean_auc = float(np.mean(fold_scores))
                std_auc = float(np.std(fold_scores))
                model_results.append({
                    "model": model_name,
                    "config": config["name"],
                    "params": config["params"],
                    "mean_auc": mean_auc,
                    "fold_auc": fold_scores,
                    "fold_std": std_auc,
                    "robust_score": mean_auc - 0.35 * std_auc,
                    "seconds": round(time.time() - trial_started, 3),
                })
            except Exception as exc:
                error_key = f"{model_name}:{config['name']}"
                model_errors[error_key] = f"{type(exc).__name__}:{exc}"
        return model_results, model_errors

    def run_model_batch(models, config_selector):
        batch_results, batch_errors = {}, {}
        with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_MODELS, len(models))) as executor:
            futures = {
                model_name: executor.submit(
                    run_model_configs, model_name, config_selector(model_name)
                )
                for model_name in models
            }
            for model_name in models:
                batch_results[model_name], batch_errors[model_name] = futures[model_name].result()
        for model_name in models:
            for result in batch_results[model_name]:
                results.append(result)
                print(
                    f"PROBE model={model_name} config={result['config']} "
                    f"mean_auc={result['mean_auc']:.6f} std={result['fold_std']:.6f} "
                    f"robust={result['robust_score']:.6f}"
                )
            for error_key, message in batch_errors[model_name].items():
                errors[error_key] = message
                print(f"PROBE_ERROR model={model_name} config={error_key.split(':', 1)[1]} error={message}")

    run_model_batch(probe_models, lambda model_name: [configs_by_model[model_name][0]])
    baseline_results = [
        result for result in results
        if result["config"] == configs_by_model[result["model"]][0]["name"]
    ]
    baseline_results.sort(
        key=lambda item: (item["robust_score"], item["mean_auc"]), reverse=True
    )
    expansion_models = [item["model"] for item in baseline_results[:6]]
    run_model_batch(expansion_models, lambda model_name: configs_by_model[model_name][1:])

    best_by_model = {}
    for result in results:
        previous = best_by_model.get(result["model"])
        if previous is None or (
            result["robust_score"], result["mean_auc"]
        ) > (previous["robust_score"], previous["mean_auc"]):
            best_by_model[result["model"]] = result
    best_results = sorted(
        best_by_model.values(),
        key=lambda item: (item["robust_score"], item["mean_auc"]),
        reverse=True,
    )
    count = min(int(route.get("finalist_count", 4)), len(best_results))
    finalists = [item["model"] for item in best_results[:count]]
    if not finalists:
        finalists = ["histgb"]
    probe_path = write_json(task.root / "probe_results.json", {
        "route": route["primary_route"], "strategy": route["probe_strategy"],
        "baseline_models": probe_models,
        "expanded_models": expansion_models,
        "results": results, "best_by_model": best_by_model,
        "errors": errors, "seconds": round(time.time() - started, 3),
    })
    finalist_plan = {
        "models": finalists,
        "final_folds": route.get("final_folds", 4),
        "route": route["primary_route"],
        "source_probe": probe_path,
        "probe_metrics": best_by_model,
    }
    finalist_path = write_json(task.root / "finalist_plan.json", finalist_plan)
    print("PROBE_MANIFEST=" + json.dumps({
        "finalists": finalists, "strategy": route["probe_strategy"],
        "baseline_models": probe_models, "expanded_models": expansion_models,
        "results": results, "best_by_model": best_by_model,
        "errors": errors, "finalist_plan": finalist_path,
        "seconds": round(time.time() - started, 3),
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
