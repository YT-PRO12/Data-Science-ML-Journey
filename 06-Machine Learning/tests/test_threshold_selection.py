"""Threshold selection must be reproducible and confined to validation data."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from threshold_selection import evaluate_threshold, select_threshold


class ThresholdSelectionTests(unittest.TestCase):
    def test_selects_the_best_f1_threshold_that_meets_recall_floor(self):
        labels = [0, 0, 0, 1, 1]
        probabilities = [0.1, 0.2, 0.35, 0.6, 0.9]

        selected = select_threshold(labels, probabilities, min_recall=1.0)

        self.assertEqual(selected["threshold"], 0.6)
        self.assertEqual(selected["validation_precision"], 1.0)
        self.assertEqual(selected["validation_recall"], 1.0)
        self.assertEqual(selected["validation_f1"], 1.0)

    def test_precision_floor_can_make_the_validation_policy_infeasible(self):
        with self.assertRaisesRegex(ValueError, "No validation threshold"):
            select_threshold(
                [0, 0, 0, 1, 1],
                [0.1, 0.2, 0.35, 0.6, 0.9],
                min_recall=1.0,
                min_precision=1.01,
            )

    def test_fixed_threshold_reports_confusion_matrix_and_specificity(self):
        result = evaluate_threshold(
            [0, 0, 0, 1, 1],
            [0.1, 0.7, 0.2, 0.6, 0.9],
            0.6,
        )

        self.assertEqual(result["true_positive"], 2)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["true_negative"], 2)
        self.assertEqual(result["false_negative"], 0)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["specificity"], 2 / 3)

    def test_zero_positive_predictions_do_not_divide_by_zero(self):
        result = evaluate_threshold([0, 1], [0.1, 0.2], 0.9)
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["f1"], 0.0)

    def test_rejects_degenerate_labels_invalid_probabilities_and_bad_floors(self):
        with self.assertRaises(ValueError):
            select_threshold([0, 0], [0.1, 0.2])
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [0.1, float("nan")])
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [0.1, 1.2])
        with self.assertRaises(ValueError):
            select_threshold([False, True], [0.1, 0.9])
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [0.1, 0.9], min_recall=True)
        with self.assertRaises(ValueError):
            evaluate_threshold([0, 1], [0.1, 0.9], 1.1)


if __name__ == "__main__":
    unittest.main()