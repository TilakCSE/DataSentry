"""Checks for bounded, non-mutating CSV ingestion."""

import unittest

import pandas as pd

from datasentry.dataset import (InteractiveRunLimits, UploadLimits,
                               check_interactive_run, read_csv_bytes)
from datasentry.experiment import ExperimentConfig


class DatasetTests(unittest.TestCase):
    def test_semicolon_csv_and_utf8_bom(self):
        frame = read_csv_bytes(b"\xef\xbb\xbffirst;target\n1;yes\n2;no\n")
        self.assertEqual(frame.columns.tolist(), ["first", "target"])
        self.assertEqual(len(frame), 2)

    def test_duplicate_header_is_rejected_before_pandas_renames_it(self):
        with self.assertRaisesRegex(ValueError, "duplicate column"):
            read_csv_bytes(b"value,value,target\n1,2,yes\n")

    def test_upload_limits_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "more than 2 rows"):
            read_csv_bytes(b"x,y\n1,a\n2,b\n3,c\n", limits=UploadLimits(max_rows=2))
        with self.assertRaisesRegex(ValueError, "upload limit"):
            read_csv_bytes(b"x,y\n1,a\n", limits=UploadLimits(max_bytes=5))

    def test_interactive_budget_counts_inner_validation_fits(self):
        frame = pd.DataFrame({"x": range(20), "category": ["a", "b"] * 10,
                              "target": [0, 1] * 10})
        config = ExperimentConfig(task="classification", seeds=(11,), levels=(0.0,),
                                  mechanisms=("mcar",), strategies=("median", "validated"),
                                  models=("logistic",))
        self.assertEqual(check_interactive_run(frame, "target", config), 11)
        with self.assertRaisesRegex(ValueError, "model fits"):
            check_interactive_run(frame, "target", config, InteractiveRunLimits(max_fits=10))


if __name__ == "__main__":
    unittest.main()
