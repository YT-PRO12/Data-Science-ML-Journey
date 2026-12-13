"""Contract tests for the recursive factorial learning example."""
import importlib.util
from pathlib import Path
import unittest

MODULE_PATH = Path(__file__).with_name("recursion.py")
SPEC = importlib.util.spec_from_file_location("recursion_example", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FactorialContractTests(unittest.TestCase):
    def test_factorial_reference_values(self):
        self.assertEqual(MODULE.factorial(0), 1)
        self.assertEqual(MODULE.factorial(1), 1)
        self.assertEqual(MODULE.factorial(5), 120)
        self.assertEqual(MODULE.factorial(10), 3628800)

    def test_negative_values_are_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "negative"):
            MODULE.factorial(-1)

    def test_non_integer_and_boolean_values_are_rejected(self):
        for value in (True, False, 2.0, "5", None):
            with self.subTest(value=repr(value)):
                with self.assertRaises(TypeError):
                    MODULE.factorial(value)


if __name__ == "__main__":
    unittest.main()
