"""Shape contracts for row/column reductions and keepdims."""
import unittest
import numpy as np

class MatrixReductionContractTests(unittest.TestCase):
    def test_axis_reductions_keep_distinct_vector_shapes(self):
        values=np.array([[1,2,3],[4,5,6]])
        self.assertEqual(values.sum(axis=0).shape,(3,))
        self.assertEqual(values.sum(axis=1).shape,(2,))
        self.assertEqual(values.sum(axis=0).tolist(),[5,7,9])
        self.assertEqual(values.sum(axis=1).tolist(),[6,15])
    def test_keepdims_preserves_broadcastable_dimensions(self):
        values=np.array([[1,2,3],[4,5,6]])
        means=values.mean(axis=1,keepdims=True)
        self.assertEqual(means.shape,(2,1))
        centered=values-means
        np.testing.assert_allclose(centered.mean(axis=1),[0,0],atol=1e-12)
    def test_reduction_does_not_mutate_source(self):
        values=np.array([[1,2],[3,4]])
        _=values.sum(axis=0)
        np.testing.assert_array_equal(values,[[1,2],[3,4]])

if __name__ == "__main__": unittest.main()