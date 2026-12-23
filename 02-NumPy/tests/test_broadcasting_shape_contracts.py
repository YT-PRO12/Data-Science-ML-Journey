"""Broadcasting combines compatible trailing dimensions without copying inputs."""
import unittest
import numpy as np


class BroadcastingShapeContracts(unittest.TestCase):
    def test_column_and_row_vectors_broadcast_to_a_matrix(self):
        column = np.array([[1], [2], [3]])
        row = np.array([[10, 20, 30, 40]])
        result = column + row
        np.testing.assert_array_equal(
            result,
            [[11, 21, 31, 41], [12, 22, 32, 42], [13, 23, 33, 43]],
        )
        self.assertEqual(result.shape, (3, 4))

    def test_scalar_broadcast_does_not_change_the_source_array(self):
        values = np.array([1, 2, 3])
        result = values + 5
        np.testing.assert_array_equal(result, [6, 7, 8])
        np.testing.assert_array_equal(values, [1, 2, 3])

    def test_incompatible_dimensions_raise_value_error(self):
        with self.assertRaises(ValueError):
            _ = np.ones((2, 3)) + np.ones((4,))


if __name__ == "__main__":
    unittest.main()