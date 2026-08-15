import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEARCH_PATH = (
    ROOT
    / "autonomous-agent-prediction-beta"
    / "submissions"
    / "01_baseline"
    / "agent"
    / "skills"
    / "tabular-modeling"
    / "scripts"
    / "search_candidates.py"
)
SKLEARN_AVAILABLE = importlib.util.find_spec("sklearn") is not None


def load_search_module():
    spec = importlib.util.spec_from_file_location("search_candidates", SEARCH_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load search module from {SEARCH_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_dataset(root: Path):
    rng = np.random.default_rng(7)
    rows = 36
    numeric = rng.normal(size=rows)
    category = np.array(["a", "b", "c"] * 12, dtype=object)
    category[2] = None
    numeric[5] = np.nan
    target = ((numeric.copy() + rng.normal(scale=0.4, size=rows)) > 0).astype(int)
    target[5] = 1
    train = pd.DataFrame({"row_id": [f"tr_{i}" for i in range(rows)], "value": numeric, "category": category, "target": target})
    test = pd.DataFrame({"row_id": [f"te_{i}" for i in range(6)], "value": rng.normal(size=6), "category": ["a", "b", "new", None, "c", "a"]})
    sample = pd.DataFrame({"row_id": test["row_id"], "target": 0.0})
    train_path = root / "train.csv"
    test_path = root / "test.csv"
    sample_path = root / "sample_submission.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    sample.to_csv(sample_path, index=False)
    return train_path, test_path, sample_path


class ModelSearchTests(unittest.TestCase):
    @unittest.skipUnless(SKLEARN_AVAILABLE, "scikit-learn is required for model fitting")
    def test_search_writes_valid_candidates_and_summary(self):
        module = load_search_module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_path, test_path, sample_path = write_dataset(root)
            result = module.search_candidates(
                train_path,
                test_path,
                sample_path,
                root / "output",
                seed=42,
                folds=3,
                max_candidates=3,
                max_blend_candidates=3,
            )

            self.assertGreaterEqual(result["successful_candidates"], 1)
            self.assertTrue(Path(result["experiment_log"]).is_file())
            self.assertTrue(Path(result["search_summary"]).is_file())
            records = [record for record in result["candidates"] if record["status"] == "ok"]
            self.assertTrue(records)
            for record in records:
                prediction = pd.read_csv(record["path"])
                self.assertEqual(list(prediction.columns), ["row_id", "target"])
                self.assertEqual(len(prediction), 6)
                self.assertTrue(np.isfinite(prediction["target"]).all())
                self.assertTrue(((prediction["target"] >= 0) & (prediction["target"] <= 1)).all())

    @unittest.skipUnless(SKLEARN_AVAILABLE, "scikit-learn is required for model fitting")
    def test_search_is_reproducible_for_same_seed(self):
        module = load_search_module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_path, test_path, sample_path = write_dataset(root)
            first = module.search_candidates(train_path, test_path, sample_path, root / "first", seed=11, folds=3, max_candidates=2)
            second = module.search_candidates(train_path, test_path, sample_path, root / "second", seed=11, folds=3, max_candidates=2)
            first_scores = [round(item["cv_roc_auc"], 12) for item in first["candidates"] if item["status"] == "ok"]
            second_scores = [round(item["cv_roc_auc"], 12) for item in second["candidates"] if item["status"] == "ok"]
            self.assertEqual(first_scores, second_scores)

    def test_blend_weights_are_constrained(self):
        module = load_search_module()
        y = np.array([0, 1, 0, 1, 0, 1])
        oof = np.array(
            [
                [0.1, 0.9, 0.2, 0.8, 0.3, 0.7],
                [0.2, 0.8, 0.3, 0.7, 0.4, 0.6],
            ]
        )
        result = module.search_blend_weights(oof, y, ["a", "b"], step=0.1, max_components=2)
        self.assertTrue(result["weights"])
        self.assertAlmostEqual(sum(result["weights"].values()), 1.0)
        self.assertTrue(all(weight >= 0 for weight in result["weights"].values()))

    def test_optional_dependency_status_is_explicit(self):
        module = load_search_module()
        statuses = module.optional_dependency_status()
        self.assertEqual(set(statuses), {"catboost", "lightgbm", "xgboost"})
        for package, status in statuses.items():
            self.assertIn("available", status, package)
            self.assertIn("reason", status, package)


if __name__ == "__main__":
    unittest.main()
