"""Regression checks for input validation and CSV/ZIP equivalence."""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from housing_price_final import FEATURES, load_data


ROOT = Path(__file__).resolve().parents[1]


class DataValidationTests(unittest.TestCase):
    def test_supplied_data(self):
        data, audit = load_data(ROOT / "train.csv")
        self.assertEqual(data.shape, (1460, 82))
        self.assertEqual(audit["exact_duplicates"], 0)
        self.assertEqual(audit["garage_type_unresolved"], 0)
        self.assertNotIn("SalePrice", FEATURES)
        self.assertNotIn("Id", FEATURES)
        self.assertTrue(data.HouseAge.eq(data.YrSold - data.YearBuilt).all())

    def test_zip_matches_csv(self):
        expected, audit = load_data(ROOT / "train.csv")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.zip"
            with ZipFile(path, "w") as archive:
                archive.write(ROOT / "train.csv", "nested/train.csv")
            actual, zipped_audit = load_data(path)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(audit["sha256_csv"], zipped_audit["sha256_csv"])

    def test_invalid_data_rejected(self):
        original = pd.read_csv(ROOT / "train.csv").head(10)
        for case in ("negative_target", "duplicate_id", "future_construction", "missing_column"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                data = original.copy()
                if case == "negative_target":
                    data.loc[0, "SalePrice"] = -1
                elif case == "duplicate_id":
                    data.loc[1, "Id"] = data.loc[0, "Id"]
                elif case == "future_construction":
                    data.loc[0, "YearBuilt"] = data.loc[0, "YrSold"] + 1
                else:
                    data = data.drop(columns="OverallQual")
                path = Path(folder) / "train.csv"
                data.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_data(path)


if __name__ == "__main__":
    unittest.main()
