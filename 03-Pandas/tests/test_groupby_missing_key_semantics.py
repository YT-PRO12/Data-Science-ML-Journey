"""GroupBy dropna and aggregation methods have distinct semantics."""
import unittest
import pandas as pd


class GroupByMissingKeySemantics(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "campus": ["north", None, "north", None],
            "score": [80.0, 70.0, None, 90.0],
        })

    def test_dropna_false_keeps_a_group_for_missing_keys(self):
        grouped = self.frame.groupby("campus", dropna=False).size()
        self.assertEqual(int(grouped.loc["north"]), 2)
        self.assertEqual(int(grouped.loc[float("nan")]), 2)

    def test_size_counts_rows_while_count_skips_missing_values(self):
        grouped = self.frame.groupby("campus", dropna=False)
        sizes = grouped.size()
        score_counts = grouped["score"].count()
        self.assertEqual(int(sizes.loc["north"]), 2)
        self.assertEqual(int(score_counts.loc["north"]), 1)


if __name__ == "__main__":
    unittest.main()