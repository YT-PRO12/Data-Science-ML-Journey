"""Missing-value handling should preserve row identity and source data."""
import unittest
import pandas as pd


class MissingValueContracts(unittest.TestCase):
    def test_isna_counts_missing_values_by_column(self):
        frame = pd.DataFrame({
            "score": [90.0, None, 75.0],
            "attendance": [0.9, 0.8, None],
        })
        self.assertEqual(frame.isna().sum().to_dict(), {"score": 1, "attendance": 1})

    def test_fillna_returns_clean_values_without_changing_source(self):
        frame = pd.DataFrame({"score": [90.0, None]}, index=["s1", "s2"])
        filled = frame.fillna({"score": 0.0})
        self.assertEqual(filled.loc["s2", "score"], 0.0)
        self.assertTrue(pd.isna(frame.loc["s2", "score"]))
        self.assertEqual(list(filled.index), ["s1", "s2"])


if __name__ == "__main__":
    unittest.main()