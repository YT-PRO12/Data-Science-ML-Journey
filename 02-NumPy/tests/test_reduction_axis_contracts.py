"""Reduction axes describe which dimension is collapsed."""
import unittest
import numpy as np


class ReductionAxisContracts(unittest.TestCase):
    def test_axis_zero_reduces_rows_and_preserves_columns(self):
        values = np.array([[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(np.sum(values, axis=0), [5, 7, 9])

    def test_axis_one_reduces_columns_and_preserves_rows(self):
        values = np.array([[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(np.sum(values, axis=1), [6, 15])

    def test_keepdims_preserves_the_reduced_axis(self):
        values = np.array([[1, 2, 3], [4, 5, 6]])
        reduced = np.mean(values, axis=1, keepdims=True)
        self.assertEqual(reduced.shape, (2, 1))
        np.testing.assert_allclose(reduced, [[2], [5]])


if __name__ == "__main__":
    unittest.main()