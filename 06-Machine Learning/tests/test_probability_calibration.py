"""Probability calibration summaries must be finite and position-stable."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_metrics import probability_calibration


class ProbabilityCalibrationTests(unittest.TestCase):
    def test_reports_brier_score_ece_and_reliability_bins(self):
        result = probability_calibration(
            [0, 0, 1, 1],
            [0.0, 0.25, 0.75, 1.0],
            n_bins=4,
        )

        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["n_bins"], 4)
        self.assertAlmostEqual(result["brier_score"], 0.03125)
        self.assertAlmostEqual(result["expected_calibration_error"], 0.125)
        self.assertEqual([item["count"] for item in result["bins"]], [1, 1, 0, 2])
        self.assertAlmostEqual(result["bins"][-1]["mean_probability"], 0.875)

    def test_empty_bins_are_preserved_without_fabricated_statistics(self):
        result = probability_calibration([0, 1], [0.1, 0.9], n_bins=4)

        self.assertEqual(len(result["bins"]), 4)
        self.assertEqual(result["bins"][1]["count"], 0)
        self.assertIsNone(result["bins"][1]["mean_probability"])
        self.assertIsNone(result["bins"][1]["observed_frequency"])
        self.assertIsNone(result["bins"][1]["absolute_gap"])

    def test_single_class_holdout_is_reported_without_division_errors(self):
        result = probability_calibration([0, 0, 0], [0.1, 0.2, 0.3], n_bins=3)
        self.assertAlmostEqual(result["brier_score"], (0.01 + 0.04 + 0.09) / 3)
        self.assertGreaterEqual(result["expected_calibration_error"], 0.0)

    def test_rejects_malformed_labels_probabilities_and_bin_counts(self):
        invalid_cases = [
            ([0, 1], [0.1]),
            ([], []),
            ([False, True], [0.1, 0.9]),
            ([0, 2], [0.1, 0.9]),
            ([0, 1], [0.1, float("nan")]),
            ([0, 1], [-0.1, 0.9]),
            ([0, 1], [0.1, 1.1]),
        ]
        for labels, scores in invalid_cases:
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):
                    probability_calibration(labels, scores)

        for bins in [True, 1, 101, 2.5, None]:
            with self.subTest(bins=bins):
                with self.assertRaises(ValueError):
                    probability_calibration([0, 1], [0.1, 0.9], n_bins=bins)


if __name__ == "__main__":
    unittest.main()
