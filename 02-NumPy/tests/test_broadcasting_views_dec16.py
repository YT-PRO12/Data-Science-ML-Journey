"""Exercise broadcasting shape rules and view-versus-copy behavior."""
import unittest
import numpy as np


class BroadcastingAndViewTests(unittest.TestCase):
    def test_column_broadcasting_preserves_matrix_shape(self):
        matrix = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        offsets = np.array([[10], [20]], dtype=np.int64)
        result = matrix + offsets
        self.assertEqual(result.shape, (2, 3))
        np.testing.assert_array_equal(result, [[11, 12, 13], [24, 25, 26]])
        np.testing.assert_array_equal(matrix, [[1, 2, 3], [4, 5, 6]])

    def test_incompatible_shapes_raise_without_partial_mutation(self):
        matrix = np.arange(6).reshape(2, 3)
        original = matrix.copy()
        with self.assertRaises(ValueError):
            _ = matrix + np.ones((4, 2))
        np.testing.assert_array_equal(matrix, original)

    def test_slice_is_a_view_and_copy_is_independent(self):
        source = np.arange(6)
        view = source[1:4]
        independent = source[1:4].copy()
        self.assertTrue(np.shares_memory(source, view))
        self.assertFalse(np.shares_memory(source, independent))
        view[0] = 99
        independent[1] = 77
        self.assertEqual(source[1], 99)
        self.assertEqual(source[2], 2)

if __name__ == "__main__":
    unittest.main()