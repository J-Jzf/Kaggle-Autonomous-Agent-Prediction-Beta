import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = (
    ROOT
    / "autonomous-agent-prediction-beta"
    / "submissions"
    / "01_baseline"
    / "agent"
    / "skills"
    / "submission-check"
    / "scripts"
    / "validate_submission.py"
)


def load_validator():
    spec = importlib.util.spec_from_file_location("submission_validator", VALIDATOR_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load validator from {VALIDATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class SubmissionContractTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(self.temp_dir.name)
        self.sample_path = tmp_path / "sample_submission.csv"
        self.test_path = tmp_path / "test.csv"
        self.valid_path = tmp_path / "valid.csv"
        pd.DataFrame({"row_id": ["a", "b", "c"], "target": [0, 0, 0]}).to_csv(
            self.sample_path, index=False
        )
        pd.DataFrame(
            {"row_id": ["a", "b", "c"], "feature_0": [1.0, 2.0, 3.0]}
        ).to_csv(self.test_path, index=False)
        pd.DataFrame({"row_id": ["a", "b", "c"], "target": [0.1, 0.8, 0.4]}).to_csv(
            self.valid_path, index=False
        )
        self.validator = load_validator()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_valid_submission_matches_contract(self):
        result = self.validator.validate_submission(
            self.valid_path, self.sample_path, self.test_path
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["summary"]["rows"], 3)

    def test_reordered_columns_are_rejected(self):
        path = self.valid_path.with_name("reordered.csv")
        pd.DataFrame({"target": [0.1, 0.8, 0.4], "row_id": ["a", "b", "c"]}).to_csv(
            path, index=False
        )
        result = self.validator.validate_submission(path, self.sample_path, self.test_path)
        self.assertFalse(result["ok"])
        self.assertTrue(any("columns" in error for error in result["errors"]))

    def test_wrong_row_count_is_rejected(self):
        path = self.valid_path.with_name("short.csv")
        pd.DataFrame({"row_id": ["a", "b"], "target": [0.1, 0.8]}).to_csv(
            path, index=False
        )
        result = self.validator.validate_submission(path, self.sample_path, self.test_path)
        self.assertFalse(result["ok"])
        self.assertTrue(any("row" in error.lower() for error in result["errors"]))

    def test_ids_must_match_test_order_and_be_unique(self):
        path = self.valid_path.with_name("bad_ids.csv")
        pd.DataFrame({"row_id": ["a", "a", "c"], "target": [0.1, 0.8, 0.4]}).to_csv(
            path, index=False
        )
        result = self.validator.validate_submission(path, self.sample_path, self.test_path)
        self.assertFalse(result["ok"])
        self.assertTrue(any("row_id" in error for error in result["errors"]))

    def test_target_must_be_finite_numeric_probability(self):
        for suffix, values in {
            "nan": [0.1, np.nan, 0.4],
            "infinity": [0.1, np.inf, 0.4],
            "text": ["not-a-number", 0.8, 0.4],
        }.items():
            with self.subTest(suffix=suffix):
                path = self.valid_path.with_name(f"bad_target_{suffix}.csv")
                pd.DataFrame({"row_id": ["a", "b", "c"], "target": values}).to_csv(
                    path, index=False
                )
                result = self.validator.validate_submission(
                    path, self.sample_path, self.test_path
                )
                self.assertFalse(result["ok"])
                self.assertTrue(any("target" in error.lower() for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
