"""Stratification preserves minority-class representation in each split."""
import unittest
import numpy as np
from sklearn.model_selection import train_test_split


class StratifiedSplitReproducibility(unittest.TestCase):
    def test_stratification_preserves_the_class_ratio(self):
        features = np.arange(100).reshape(-1, 1)
        labels = np.array([0] * 90 + [1] * 10)

        _, _, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )

        self.assertEqual(int(np.sum(y_train == 1)), 8)
        self.assertEqual(int(np.sum(y_test == 1)), 2)

    def test_fixed_seed_reproduces_the_same_split(self):
        features = np.arange(50).reshape(-1, 1)
        labels = np.array([0] * 40 + [1] * 10)

        first = train_test_split(
            features, labels, test_size=0.2, random_state=7, stratify=labels
        )
        second = train_test_split(
            features, labels, test_size=0.2, random_state=7, stratify=labels
        )

        for first_part, second_part in zip(first, second):
            np.testing.assert_array_equal(first_part, second_part)


if __name__ == "__main__":
    unittest.main()