"""Small end-to-end cases found during the project backend audit."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from datasentry.dataset import read_csv_bytes
from datasentry.experiment import (ExperimentConfig, make_group_stratified_split,
                                  run_experiment)
from datasentry.reporting import summarize_results


DATA = Path(__file__).resolve().parents[1] / "data"


class ProjectBackendQATests(unittest.TestCase):
    def test_small_two_class_table_can_use_mlp(self):
        """The internal early-stop split used to fail with one validation row."""
        frame = pd.DataFrame({"x": range(10), "target": ["a", "b"] * 5})
        config = ExperimentConfig(task="classification", seeds=(11,), levels=(0.0,),
                                  mechanisms=("mcar",), strategies=("median",),
                                  models=("mlp",))
        result = run_experiment(frame, "target", config)
        self.assertEqual(len(result), 1)
        self.assertTrue(np.isfinite(result.macro_f1).all())
        self.assertEqual(result.task.iloc[0], "classification")

    def test_wine_grouped_splits_represent_all_six_classes(self):
        frame = pd.read_csv(DATA / "winequality-red.csv")
        features = frame.drop(columns="quality")
        target = frame.quality
        groups = features.groupby(list(features.columns), dropna=False, sort=False).ngroup()
        for seed in (11, 23, 37, 53, 71):
            train, test = make_group_stratified_split(features, target, seed, 0.2)
            self.assertEqual(set(target.iloc[train]), {3, 4, 5, 6, 7, 8})
            self.assertEqual(set(target.iloc[test]), {3, 4, 5, 6, 7, 8})
            self.assertFalse(set(groups.iloc[train]).intersection(groups.iloc[test]))

    def test_energy_categorical_codes_are_not_numerically_corrupted(self):
        frame = pd.read_csv(DATA / "energy-heating.csv")
        config = ExperimentConfig(seeds=(11,), levels=(0.15,), mechanisms=("extreme",),
                                  strategies=("median",), models=("ridge",),
                                  categorical_columns=("X6", "X8"))
        result = run_experiment(frame, "heating_load", config)
        expected = round(0.15 * int(result.train_rows.iloc[0]) * 6)
        self.assertEqual(int(result.affected_cells.iloc[0]), expected)
        self.assertTrue(np.isfinite(result.rmse).all())

    def test_uploaded_semicolon_csv_completes_classification_comparison(self):
        source = pd.DataFrame({
            "measurement": np.arange(90, dtype=float),
            "group": np.tile(["north", "south", "west"], 30),
            "label": np.tile(["A", "B", "C"], 30),
        })
        frame = read_csv_bytes(source.to_csv(index=False, sep=";").encode("utf-8"))
        config = ExperimentConfig(task="classification", seeds=(11,), levels=(0.15,),
                                  mechanisms=("mcar",), strategies=("median", "validated"),
                                  models=("logistic",))
        result = run_experiment(frame, "label", config)
        summary, metric = summarize_results(result)
        self.assertEqual(len(result), 2)
        self.assertEqual(metric, "macro_f1")
        self.assertEqual(len(summary), 2)
        self.assertEqual(result.split_sha256.nunique(), 1)
        self.assertEqual(result.mask_sha256.nunique(), 1)
        self.assertTrue(np.isfinite(result.macro_f1).all())


if __name__ == "__main__":
    unittest.main()
