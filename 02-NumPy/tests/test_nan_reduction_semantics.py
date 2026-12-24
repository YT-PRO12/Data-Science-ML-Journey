"""NaN-aware reductions should be explicit about missing numeric values."""
import unittest
import numpy as np


class NaNReductionSemantics(unittest.TestCase):
    def test_ordinary_mean_propagates_nan_while_nanmean_skips_it(self):
        values = np.array([2.0, np.nan, 6.0])
        self.assertTrue(np.isnan(np.mean(values)))
        self.assertEqual(np.nanmean(values), 4.0)

    def test_nanmean_can_reduce_by_axis_and_keep_dimensions(self):
        values = np.array([[1.0, np.nan], [3.0, 5.0]])
        reduced = np.nanmean(values, axis=0, keepdims=True)
        self.assertEqual(reduced.shape, (1, 2))
        np.testing.assert_allclose(reduced, [[2.0, 5.0]])

    def test_nan_aware_reduction_does_not_mutate_the_source(self):
        values = np.array([1.0, np.nan, 3.0])
        original = values.copy()
        _ = np.nanmedian(values)
        np.testing.assert_equal(values, original)


if __name__ == "__main__":
    unittest.main()