"""Check box arithmetic against exact rational corner evaluations."""

from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from check_box import Box, UNIT, bn, conv, dense


class BoxTests(unittest.TestCase):
    def contains(self, result, idx, value):
        self.assertLessEqual(Fraction(result.low[idx], UNIT), value)
        self.assertLessEqual(value, Fraction(result.high[idx], UNIT))

    def test_mixed_sign_affine(self):
        lo = np.array([[-11, 6, 0]], dtype=object)
        hi = np.array([[7, 15, 8]], dtype=object)
        w = np.array([[2.3, -0.25, -0.125], [-0.7, 0.3, 0]], dtype=np.float32)
        result = dense(Box(lo, hi), w)
        for pt in product(*zip(lo[0], hi[0])):
            for j, row in enumerate(w):
                value = sum(
                    Fraction(int(x), UNIT) * Fraction(float(weight))
                    for x, weight in zip(pt, row)
                )
                self.contains(result, (0, j), value)

    def test_signed_scale_and_padding(self):
        low = np.array([[[-UNIT, UNIT // 8]]], dtype=object)
        high = np.array([[[UNIT // 4, UNIT]]], dtype=object)
        weights = np.array([[[[2.0, -1.0]]]], dtype=np.float32)
        result = conv(
            Box(low, high),
            weights,
            dict(kernel_shape=[1, 2], strides=[1, 1], pads=[0, 1, 0, 0]),
        )
        for x, y in product((-1, Fraction(1, 4)), (Fraction(1, 8), 1)):
            self.contains(result, (0, 0, 0), -x)
            self.contains(result, (0, 0, 1), 2 * x - y)
        arrays = [np.array([x], dtype=np.float32) for x in (-3.0, 0.25, 0.5, 3.0)]
        result = bn(Box(low, high), *arrays, 1.0)
        for i in range(2):
            for end in (low, high):
                value = Fraction(1, 4) - Fraction(3, 2) * (
                    Fraction(int(end[0, 0, i]), UNIT) - Fraction(1, 2)
                )
                self.contains(result, (0, 0, i), value)


if __name__ == "__main__":
    unittest.main()
