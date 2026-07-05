import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from crime_project import (  # noqa: E402
    TARGET,
    RidgeRegressor,
    load_dataset,
    regression_metrics,
    split_by_official_fold,
)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data_dir = PROJECT_DIR / "communities_and_crime"
        cls.frame = load_dataset(data_dir / "communities.data", data_dir / "communities.names")

    def test_dataset_schema(self):
        self.assertEqual(self.frame.shape, (1994, 128))
        self.assertIn(TARGET, self.frame.columns)

    def test_split_has_no_overlap(self):
        train, test = split_by_official_fold(self.frame)
        self.assertEqual(len(train) + len(test), len(self.frame))
        self.assertTrue(set(train["fold"]).isdisjoint(set(test["fold"])))

    def test_model_predictions_are_finite_and_bounded(self):
        train, test = split_by_official_fold(self.frame)
        predictions = RidgeRegressor(alpha=10.0).fit(train).predict(test)
        self.assertEqual(len(predictions), len(test))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue(((predictions >= 0) & (predictions <= 1)).all())

    def test_metrics_perfect_prediction(self):
        values = np.array([0.1, 0.4, 0.8])
        metrics = regression_metrics(values, values)
        self.assertEqual(metrics["mae"], 0.0)
        self.assertEqual(metrics["rmse"], 0.0)
        self.assertEqual(metrics["r2"], 1.0)


if __name__ == "__main__":
    unittest.main()
