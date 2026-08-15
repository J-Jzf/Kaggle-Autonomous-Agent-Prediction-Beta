import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = (
    ROOT
    / "autonomous-agent-prediction-beta"
    / "submissions"
    / "01_baseline"
    / "agent"
    / "skills"
    / "tabular-modeling"
    / "scripts"
    / "feature_engineering.py"
)


def load_feature_module():
    spec = importlib.util.spec_from_file_location("feature_engineering", FEATURE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load feature builder from {FEATURE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FeatureEngineeringTests(unittest.TestCase):
    def test_fit_transform_adds_missing_and_row_features(self):
        module = load_feature_module()
        frame = pd.DataFrame(
            {
                "amount": [1.0, np.nan, 3.0, 4.0],
                "count": [2.0, 4.0, np.nan, 8.0],
                "category": ["common", "common", "rare", None],
            }
        )

        builder = module.FeatureBuilder(rare_min_count=2, add_row_stats=True)
        transformed = builder.fit_transform(frame)

        self.assertIn("amount__missing", transformed.columns)
        self.assertIn("count__missing", transformed.columns)
        self.assertIn("__row_missing_count", transformed.columns)
        self.assertIn("__row_missing_ratio", transformed.columns)
        self.assertIn("__row_numeric_mean", transformed.columns)
        self.assertIn("category__frequency", transformed.columns)
        engineered = transformed[
            [
                "amount__missing",
                "count__missing",
                "__row_missing_count",
                "__row_missing_ratio",
                "__row_numeric_mean",
                "__row_numeric_std",
                "category__frequency",
            ]
        ]
        self.assertTrue(np.isfinite(engineered).to_numpy().all())
        self.assertIn("__RARE__", set(transformed["category"].astype(str)))

    def test_transform_handles_unseen_categories_without_using_transform_statistics(self):
        module = load_feature_module()
        train = pd.DataFrame({"category": ["a", "a", "b"], "value": [1.0, 2.0, 3.0]})
        unseen = pd.DataFrame({"category": ["new"], "value": [4.0]})

        builder = module.FeatureBuilder(rare_min_count=1, add_row_stats=False)
        builder.fit(train)
        transformed = builder.transform(unseen)

        self.assertEqual(float(transformed.loc[0, "category__frequency"]), 0.0)
        self.assertEqual(transformed.loc[0, "category"], "__RARE__")

    def test_builder_does_not_require_or_consume_target(self):
        module = load_feature_module()
        frame = pd.DataFrame({"feature": [1.0, 2.0, np.nan]})
        builder = module.FeatureBuilder()
        transformed = builder.fit_transform(frame)

        self.assertNotIn("target", transformed.columns)
        self.assertTrue(np.isfinite(transformed["feature__missing"]).all())


if __name__ == "__main__":
    unittest.main()
