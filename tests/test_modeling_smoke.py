import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SKLEARN_AVAILABLE = importlib.util.find_spec("sklearn") is not None


ROOT = Path(__file__).resolve().parents[1]
MODELER_PATH = (
    ROOT
    / "autonomous-agent-prediction-beta"
    / "submissions"
    / "01_baseline"
    / "agent"
    / "skills"
    / "tabular-modeling"
    / "scripts"
    / "train_candidates.py"
)


def load_modeler():
    spec = importlib.util.spec_from_file_location("candidate_modeler", MODELER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load modeler from {MODELER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ModelingSmokeTests(unittest.TestCase):
    @unittest.skipUnless(SKLEARN_AVAILABLE, "scikit-learn is required for model fitting")
    def test_mixed_type_data_produces_finite_candidate(self):
        modeler = load_modeler()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_path = root / "train.csv"
            test_path = root / "test.csv"
            sample_path = root / "sample_submission.csv"
            output_dir = root / "output"

            rows = 80
            train = pd.DataFrame(
                {
                    "row_id": [f"train_{i}" for i in range(rows)],
                    "numeric": np.linspace(-2, 2, rows),
                    "category": ["cat_0", "cat_1", "cat_2", None] * 20,
                    "ordinal": ["ord_0", "ord_1", "ord_2", None] * 20,
                    "target": [i % 2 for i in range(rows)],
                }
            )
            test = pd.DataFrame(
                {
                    "row_id": [f"test_{i}" for i in range(20)],
                    "numeric": np.linspace(-1.5, 1.5, 20),
                    "category": ["cat_0", "cat_1", None, "cat_unseen"] * 5,
                    "ordinal": ["ord_0", None, "ord_2", "ord_3"] * 5,
                }
            )
            sample = pd.DataFrame(
                {"row_id": test["row_id"], "target": np.zeros(len(test))}
            )
            train.to_csv(train_path, index=False)
            test.to_csv(test_path, index=False)
            sample.to_csv(sample_path, index=False)

            result = modeler.train_candidates(
                train_path, test_path, sample_path, output_dir, seed=7, folds=3
            )

            self.assertGreaterEqual(result["successful_candidates"], 1)
            for candidate in result["candidates"]:
                values = pd.read_csv(candidate["path"])["target"].to_numpy(dtype=float)
                self.assertEqual(len(values), len(test))
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue(((values >= 0) & (values <= 1)).all())


if __name__ == "__main__":
    unittest.main()
