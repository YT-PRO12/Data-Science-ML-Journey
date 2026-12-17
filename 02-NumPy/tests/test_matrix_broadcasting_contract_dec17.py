"""Matrix operations must retain documented NumPy broadcasting shapes."""
import unittest
import numpy as np

class MatrixBroadcastingContracts(unittest.TestCase):
    def test_scalar_broadcast_applies_to_every_matrix_element(self):
        matrix = np.array([[1, 2], [3, 4]], dtype=np.int64)
        result = matrix * 3
        np.testing.assert_array_equal(result, [[3, 6], [9, 12]])
        np.testing.assert_array_equal(matrix, [[1, 2], [3, 4]])

    def test_row_vector_broadcast_aligns_with_last_axis(self):
        matrix = np.array([[1, 2, 3], [4, 5, 6]])
        row = np.array([10, 20, 30])
        np.testing.assert_array_equal(matrix + row, [[11, 22, 33], [14, 25, 36]])

    def test_incompatible_shapes_raise_a_value_error(self):
        with self.assertRaises(ValueError):
            _ = np.ones((2, 3)) + np.ones((2, 2))

if __name__ == "__main__":
    unittest.main()