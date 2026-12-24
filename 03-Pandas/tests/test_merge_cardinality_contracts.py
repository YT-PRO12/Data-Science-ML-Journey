"""Merge validation catches duplicate keys before they multiply records."""
import unittest
import pandas as pd
from pandas.errors import MergeError


class MergeCardinalityContracts(unittest.TestCase):
    def test_one_to_one_validation_rejects_duplicate_dimension_keys(self):
        facts = pd.DataFrame({"student_id": [1, 2], "score": [80, 90]})
        dimension = pd.DataFrame({
            "student_id": [1, 1, 2],
            "campus": ["north", "west", "south"],
        })
        with self.assertRaises(MergeError):
            facts.merge(dimension, on="student_id", validate="one_to_one")

    def test_left_merge_preserves_unmatched_fact_rows(self):
        facts = pd.DataFrame({"student_id": [1, 2, 3], "score": [80, 90, 75]})
        dimension = pd.DataFrame({
            "student_id": [1, 3],
            "campus": ["north", "south"],
        })
        merged = facts.merge(dimension, on="student_id", how="left", validate="one_to_one")
        self.assertEqual(list(merged["student_id"]), [1, 2, 3])
        self.assertTrue(pd.isna(merged.loc[1, "campus"]))


if __name__ == "__main__":
    unittest.main()