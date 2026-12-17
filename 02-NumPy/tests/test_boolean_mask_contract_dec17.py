"""Boolean indexing preserves source order and returns an isolated array."""
import unittest
import numpy as np

class BooleanMaskContracts(unittest.TestCase):
    def test_mask_keeps_matching_values_in_original_order(self):
        values = np.array([8, 3, 10, 1, 6, 2])
        mask = values % 2 == 0
        selected = values[mask]
        np.testing.assert_array_equal(selected, [8, 10, 6, 2])
        np.testing.assert_array_equal(mask, [True, False, True, False, True, True])

    def test_boolean_index_result_is_not_a_view_of_source(self):
        values = np.array([1, 2, 3, 4])
        selected = values[values > 2]
        self.assertFalse(np.shares_memory(values, selected))
        selected[0] = 99
        np.testing.assert_array_equal(values, [1, 2, 3, 4])

    def test_mask_shape_must_match_indexed_axis(self):
        with self.assertRaises(IndexError):
            _ = np.arange(6).reshape(2, 3)[np.array([True, False, True])]

if __name__ == "__main__":
    unittest.main()