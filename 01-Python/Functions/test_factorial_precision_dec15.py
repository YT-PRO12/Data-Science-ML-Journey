"""Exactness and recurrence checks for the recursive factorial exercise."""
import importlib.util
from pathlib import Path
import unittest
SPEC=importlib.util.spec_from_file_location("recursion_example",Path(__file__).with_name("recursion.py"))
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

class FactorialPrecisionTests(unittest.TestCase):
    def test_large_factorial_is_exact_integer(self):
        result=MODULE.factorial(30)
        self.assertIs(type(result),int)
        self.assertEqual(result,265252859812191058636308480000000)
    def test_recurrence_for_a_range_of_inputs(self):
        for n in range(1,15):
            with self.subTest(n=n): self.assertEqual(MODULE.factorial(n),n*MODULE.factorial(n-1))
    def test_zero_and_one_are_identity_cases(self):
        self.assertEqual(MODULE.factorial(0),1)
        self.assertEqual(MODULE.factorial(1),1)

if __name__ == "__main__": unittest.main()