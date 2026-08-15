import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_PATH = ROOT / "autonomous-agent-prediction-beta" / "evaluate_prediction.py"


def load_evaluator():
    spec = importlib.util.spec_from_file_location("offline_evaluator", EVALUATOR_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load evaluator from {EVALUATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OfflineEvaluatorTests(unittest.TestCase):
    def test_reports_roc_auc_and_accuracy_for_all_and_splits(self):
        evaluator = load_evaluator()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            solution_path = root / "solution.csv"
            prediction_path = root / "prediction.csv"
            pd.DataFrame(
                {
                    "row_id": ["a", "b", "c", "d"],
                    "target": [1, 0, 1, 0],
                    "Usage": ["Public", "Public", "Private", "Private"],
                }
            ).to_csv(solution_path, index=False)
            pd.DataFrame(
                {"row_id": ["a", "b", "c", "d"], "target": [0.9, 0.2, 0.4, 0.1]}
            ).to_csv(prediction_path, index=False)

            result = evaluator.evaluate_prediction(prediction_path, solution_path, "all")
            public = evaluator.evaluate_prediction(prediction_path, solution_path, "public")

            self.assertAlmostEqual(result["roc_auc"], 0.75)
            self.assertAlmostEqual(result["accuracy"], 0.75)
            self.assertEqual(result["rows"], 4)
            self.assertAlmostEqual(public["roc_auc"], 1.0)
            self.assertAlmostEqual(public["accuracy"], 1.0)

    def test_rejects_id_mismatch(self):
        evaluator = load_evaluator()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            solution_path = root / "solution.csv"
            prediction_path = root / "prediction.csv"
            pd.DataFrame(
                {"row_id": ["a"], "target": [1], "Usage": ["Public"]}
            ).to_csv(solution_path, index=False)
            pd.DataFrame({"row_id": ["wrong"], "target": [0.5]}).to_csv(
                prediction_path, index=False
            )

            with self.assertRaises(ValueError):
                evaluator.evaluate_prediction(prediction_path, solution_path, "all")


if __name__ == "__main__":
    unittest.main()
