"""Fully cross-validate only admitted finalists and write submission CSVs."""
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
from sklearn.model_selection import StratifiedKFold

from model_common import (
    SEED, load_task, valid_split_count, write_json, write_submission,
)
from modeling import ArtifactStore, fit_model, get_param_configs


MAX_PARALLEL_MODELS = 4


def rank_percentile(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return values.copy()

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]

    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:] - 1, values.size - 1]
    sorted_ranks = np.repeat(
        (starts + ends) / 2.0,
        ends - starts + 1,
    )

    ranks = np.empty(values.size, dtype=float)
    ranks[order] = sorted_ranks
    return ranks / max(len(values) - 1, 1)


def main():
    started = time.time()
    task = load_task()
    plan_path = task.root / "finalist_plan.json"
    if not plan_path.is_file():
        plan = {"models": ["histgb"], "final_folds": 2, "route": "fallback"}
    else:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    requested_folds = int(plan.get("final_folds", 3))
    folds = valid_split_count(task.y, requested_folds)
    candidates, errors, state, search_results = [], {}, {}, []
    trial_states = {}
    if folds >= 2:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED + 77)
        split_list = list(splitter.split(np.zeros(len(task.y)), task.y))
        finalist_models = plan.get("models", [])[:4]

        def run_model_configs(model_name):
            """Run one finalist model's parameter configurations in one worker."""
            store = ArtifactStore(task)
            model_results, model_errors, model_states = [], {}, {}
            fit_size = len(split_list[0][0])
            configs = get_param_configs(model_name, final=True, fit_size=fit_size)
            for config in configs:
                config_name = config["name"]
                trial_key = f"{model_name}__{config_name}"
                model_started = time.time()
                oof = np.zeros(len(task.train), dtype=float)
                prediction = np.zeros(len(task.test), dtype=float)
                fold_scores = []
                try:
                    for fold, (fit_index, valid_index) in enumerate(split_list):
                        valid_prediction, test_prediction = fit_model(
                            model_name, task, store, fit_index, valid_index,
                            final=True, seed=SEED + 1000 + fold,
                            params=config["params"],
                        )
                        oof[valid_index] = valid_prediction
                        prediction += test_prediction / folds
                        fold_scores.append(float(roc_auc_score(task.y[valid_index], valid_prediction)))
                    score = float(roc_auc_score(task.y, oof))
                    result = {
                        "key": trial_key, "model": model_name, "config": config_name,
                        "params": config["params"], "oof_auc": score,
                        "fold_auc": fold_scores, "fold_std": float(np.std(fold_scores)),
                        "seconds": round(time.time() - model_started, 3),
                    }
                    model_results.append(result)
                    model_states[trial_key] = {
                        "oof": oof.astype(np.float32),
                        "test": prediction.astype(np.float32),
                    }
                except Exception as exc:
                    model_errors[trial_key] = f"{type(exc).__name__}:{exc}"
            return model_results, model_errors, model_states

        if finalist_models:
            with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_MODELS, len(finalist_models))) as executor:
                futures = {model_name: executor.submit(run_model_configs, model_name) for model_name in finalist_models}
                for model_name in finalist_models:
                    model_results, model_errors, model_states = futures[model_name].result()
                    search_results.extend(model_results)
                    errors.update(model_errors)
                    trial_states.update(model_states)
                    for result in model_results:
                        print(
                            f"FINALIST model={model_name} config={result['config']} "
                            f"oof_auc={result['oof_auc']:.6f}"
                        )
                    for trial_key, message in model_errors.items():
                        print(
                            f"FINALIST_ERROR model={model_name} config={trial_key.split('__', 1)[1]} "
                            f"error={message}"
                        )

    if search_results:
        best_by_model = {}
        for result in search_results:
            previous = best_by_model.get(result["model"])
            if previous is None or (
                result["oof_auc"], -result["fold_std"]
            ) > (previous["oof_auc"], -previous["fold_std"]):
                best_by_model[result["model"]] = result
        selected_keys = [best_by_model[model]["key"] for model in plan.get("models", [])[:4]
                         if model in best_by_model]
        ranked_trials = sorted(
            search_results,
            key=lambda item: (item["oof_auc"], -item["fold_std"]),
            reverse=True,
        )
        for result in ranked_trials[:2]:
            if result["key"] not in selected_keys:
                selected_keys.append(result["key"])
        selected_trials = sorted(
            [result for result in search_results if result["key"] in selected_keys],
            key=lambda item: (item["oof_auc"], -item["fold_std"]),
            reverse=True,
        )
        for result in selected_trials:
            trial_key = result["key"]
            path = write_submission(
                task.root / f"finalist_{result['model']}_{result['config']}.csv",
                trial_states[trial_key]["test"], task,
            )
            item = dict(result)
            item["path"] = path
            candidates.append(item)
            state[f"{trial_key}_oof"] = trial_states[trial_key]["oof"]
            state[f"{trial_key}_test"] = trial_states[trial_key]["test"]
        print(
            "FINALIST_SELECTED=" + json.dumps(
                [item["key"] for item in selected_trials],
                separators=(",", ":"),
            )
        )
    if not candidates:
        prior = float(np.mean(task.y))
        path = write_submission(
            task.root / "finalist_prior_fallback.csv",
            np.full(len(task.test), prior), task,
        )
        candidates = [{
            "model": "prior_fallback", "path": path, "oof_auc": 0.5,
            "fold_auc": [], "fold_std": 0.0, "seconds": 0.0,
        }]

    blend_candidates = [
        item for item in candidates
        if item["model"] != "prior_fallback"
        and f'{item["key"]}_oof' in state
        and f'{item["key"]}_test' in state
    ]
    if len(blend_candidates) >= 2:
        blend_keys = [item["key"] for item in blend_candidates]
        blend_oof = np.mean(
            [rank_percentile(state[f"{key}_oof"]) for key in blend_keys],
            axis=0,
        )
        blend_test = np.mean(
            [rank_percentile(state[f"{key}_test"]) for key in blend_keys],
            axis=0,
        )
        blend_path = write_submission(
            task.root / "finalist_oof_rank_blend.csv", blend_test, task
        )
        blend_score = float(roc_auc_score(task.y, blend_oof))
        state["oof_rank_blend_oof"] = blend_oof.astype(np.float32)
        state["oof_rank_blend_test"] = blend_test.astype(np.float32)
        candidates.append({
            "key": "oof_rank_blend", "model": "oof_rank_blend", "config": "equal_rank",
            "path": blend_path,
            "oof_auc": blend_score, "fold_auc": [], "fold_std": 0.0,
            "components": [item["key"] for item in blend_candidates],
            "blend": "equal_rank",
            "seconds": 0.0,
        })
        print(
            f"FINALIST blend=oof_rank_blend components={','.join(blend_keys)} "
            f"oof_auc={blend_score:.6f}"
        )

    candidates.sort(key=lambda item: (item["oof_auc"], -item["fold_std"]), reverse=True)
    if state:
        np.savez_compressed(task.root / "finalist_state.npz", **state)
    blend_candidate = next(
        (item for item in candidates if item["model"] == "oof_rank_blend"),
        None,
    )
    if blend_candidate is not None:
        submission_candidates = [
            item for item in candidates if item["model"] != "oof_rank_blend"
        ][:2]
        submission_candidates.append(blend_candidate)
    else:
        submission_candidates = candidates[:3]
    manifest_payload = {
        "candidates": [item["path"] for item in submission_candidates],
        "metrics": candidates,
        "search_results": search_results,
        "errors": errors,
        "folds": folds,
        "route": plan.get("route"),
        "seconds": round(time.time() - started, 3),
    }
    manifest_path = write_json(task.root / "finalist_manifest.json", manifest_payload)
    manifest_payload["manifest_path"] = manifest_path
    print("FINALIST_MANIFEST=" + json.dumps(
        manifest_payload, sort_keys=True, separators=(",", ":")
    ))


if __name__ == "__main__":
    main()
