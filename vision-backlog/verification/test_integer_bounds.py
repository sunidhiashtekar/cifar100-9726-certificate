"""Compare signed native bound transfers with exact rational corner arithmetic."""

from fractions import Fraction
from itertools import product
import unittest
import numpy as np

from integer_bounds import Q, array, load_native


class Transfers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_native()

    def test_convolution_shape_and_rounding(self):
        # Two overlapping windows, mixed signs, a padded edge, and possible
        # per-output error. Zero and maximal coefficient residues both occur.
        shape = array([1, 1, 3, 1, 1, 3, 1, 2, 1, 1, 0, 1])
        weights = array([-Q // 3, Q // 5 + 1])
        bias = array([-3])
        err = array([2])
        a = array([-Q // 7, Q + 5, -2 * Q - 9])
        mag = array([Q // 2, Q // 3, 2 * Q])
        dest = np.empty(3, dtype=np.int64)
        gain = np.zeros(1, dtype=np.int64)
        self.assertEqual(
            self.lib.affine(shape, weights, bias, err, a, mag, dest, gain), 0
        )
        for sign in product((-1, 1), repeat=3):
            x = [Fraction(s * int(m), Q) for s, m in zip(sign, mag)]
            outputs = []
            for j in range(3):
                left = x[j - 1] if j else 0
                y = (int(weights[0]) * left + int(weights[1]) * x[j] + int(bias[0])) / Q
                y += Fraction((1 if a[j] > 0 else -1) * int(err[0]), Q)
                outputs.append(y)
            source = sum(Fraction(int(k), Q) * v for k, v in zip(a, outputs))
            target = Fraction(int(gain[0]), Q) + sum(
                Fraction(int(k), Q) * v for k, v in zip(dest, x)
            )
            self.assertLessEqual(source, target)

    def test_element_with_errors(self):
        a = array([-2 * Q - 1, Q // 9 + 1])
        s = array([Q // 5, -Q // 3])
        b = array([-Q // 11, 17])
        err = array([8, 9])
        mag = array([Q, 2 * Q])
        dest = np.empty(2, dtype=np.int64)
        gain = np.zeros(1, dtype=np.int64)
        self.assertEqual(self.lib.element(2, a, s, b, err, mag, dest, gain), 0)
        for signs in product((-1, 1), repeat=2):
            x = [Fraction(si * int(m), Q) for si, m in zip(signs, mag)]
            exact = 0
            for j in range(2):
                y = (int(s[j]) * x[j] + int(b[j])) / Q + Fraction(
                    (1 if a[j] > 0 else -1) * int(err[j]), Q
                )
                exact += Fraction(int(a[j]), Q) * y
            upper = Fraction(int(gain[0]), Q) + sum(
                Fraction(int(k), Q) * v for k, v in zip(dest, x)
            )
            self.assertLessEqual(exact, upper)


if __name__ == "__main__":
    unittest.main()
