"""Paired comparisons respect the direction of each task's metric."""

import unittest

import pandas as pd

from datasentry.reporting import summarize_results


class ReportingTests(unittest.TestCase):
    def test_regression_lower_rmse_is_positive_improvement(self):
        rows = pd.DataFrame([
            {"task": "regression", "seed": 11, "mechanism": "mcar", "level": 0.1,
             "model": "ridge", "strategy": "median", "rmse": 4.0},
            {"task": "regression", "seed": 11, "mechanism": "mcar", "level": 0.1,
             "model": "ridge", "strategy": "knn", "rmse": 3.0},
        ])
        summary, metric = summarize_results(rows)
        self.assertEqual(metric, "rmse")
        self.assertEqual(float(summary.loc[summary.strategy.eq("knn"), "improvement_mean"].iloc[0]), 1.0)

    def test_classification_higher_macro_f1_is_positive_improvement(self):
        rows = pd.DataFrame([
            {"task": "classification", "seed": 11, "mechanism": "mcar", "level": 0.1,
             "model": "logistic", "strategy": "median", "macro_f1": 0.2},
            {"task": "classification", "seed": 11, "mechanism": "mcar", "level": 0.1,
             "model": "logistic", "strategy": "iqr", "macro_f1": 0.3},
        ])
        summary, metric = summarize_results(rows)
        self.assertEqual(metric, "macro_f1")
        self.assertAlmostEqual(float(summary.loc[summary.strategy.eq("iqr"), "improvement_mean"].iloc[0]), 0.1)

    def test_missing_baseline_is_rejected(self):
        rows = pd.DataFrame([{"task": "classification", "seed": 11, "mechanism": "mcar",
                              "level": 0.1, "model": "logistic", "strategy": "knn", "macro_f1": 0.3}])
        with self.assertRaisesRegex(ValueError, "baseline"):
            summarize_results(rows)

    def test_mismatched_split_or_mask_hash_is_rejected(self):
        base = {"task": "regression", "seed": 11, "mechanism": "mcar",
                "level": 0.1, "model": "ridge"}
        for hash_column in ("split_sha256", "mask_sha256"):
            rows = pd.DataFrame([
                {**base, "strategy": "median", "rmse": 4.0,
                 "split_sha256": "same", "mask_sha256": "same"},
                {**base, "strategy": "knn", "rmse": 3.0,
                 "split_sha256": "same", "mask_sha256": "same"},
            ])
            rows.loc[1, hash_column] = "different"
            with self.subTest(hash_column=hash_column):
                with self.assertRaisesRegex(ValueError, hash_column):
                    summarize_results(rows)


if __name__ == "__main__":
    unittest.main()
