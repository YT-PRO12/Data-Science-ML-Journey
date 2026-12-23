"""Pandas loc selects labels while iloc selects integer positions."""
import unittest
import pandas as pd


class LabelPositionSelectionContracts(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {"student": ["Asha", "Ravi"], "score": [82, 91]},
            index=["row-b", "row-a"],
        )

    def test_loc_uses_index_labels(self):
        self.assertEqual(self.frame.loc["row-a", "student"], "Ravi")

    def test_iloc_uses_zero_based_positions(self):
        self.assertEqual(self.frame.iloc[0, 0], "Asha")
        self.assertEqual(self.frame.iloc[1, 1], 91)

    def test_boolean_filter_preserves_original_index_labels(self):
        selected = self.frame.loc[self.frame["score"] >= 90]
        self.assertEqual(list(selected.index), ["row-a"])


if __name__ == "__main__":
    unittest.main()