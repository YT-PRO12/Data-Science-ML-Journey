"""Numerical checks for solving small systems with NumPy."""
import unittest
import numpy as np


class LinearSystemStabilityTests(unittest.TestCase):
    def test_solution_reconstructs_original_right_hand_side(self):
        matrix = np.array([[3.0, 1.0], [1.0, 2.0]])
        expected = np.array([9.0, 8.0])
        solution = np.linalg.solve(matrix, expected)
        np.testing.assert_allclose(matrix @ solution, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(solution, [2.0, 3.0], rtol=1e-12, atol=1e-12)

    def test_singular_system_is_reported_instead_of_returning_fake_solution(self):
        singular = np.array([[1.0, 2.0], [2.0, 4.0]])
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.solve(singular, np.array([3.0, 6.0]))

    def test_input_arrays_are_not_modified_by_solver(self):
        matrix = np.array([[2.0, 0.0], [0.0, 4.0]])
        vector = np.array([6.0, 8.0])
        before_matrix = matrix.copy()
        before_vector = vector.copy()
        _ = np.linalg.solve(matrix, vector)
        np.testing.assert_array_equal(matrix, before_matrix)
        np.testing.assert_array_equal(vector, before_vector)

if __name__ == "__main__":
    unittest.main()