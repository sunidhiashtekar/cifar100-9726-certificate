"""Check affine ReLU cuts against hand-computable graphs and box vertices."""

import unittest
import numpy as np

from dual_tree import Domain
from envelope_bounds import Cut, Envelope, pack, unpack
from integer_bounds import Checker, Q, array, load_native


def dense(inputs, outputs, weights):
    meta = array([inputs, 1, 1, outputs, 1, 1, 1, 1, 1, 1, 0, 0])
    zeros = np.zeros(outputs, dtype=np.int64)
    return meta, array(weights), zeros, zeros


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        # s0 = max(0,x+y) - y on [-1,1]^2, with reference score zero.
        ch = Checker.__new__(Checker)
        ch.lib = load_native()
        ch.input = "x"
        ch.output = "scores"
        ch.label = 1
        ch.bounds = {
            "x": (array([-Q, -Q]), array([Q, Q])),
            "z": (array([-2 * Q]), array([2 * Q])),
        }
        ch.mag = {
            "x": array([Q, Q]),
            "z": array([2 * Q]),
            "h": array([2 * Q]),
            "left": array([2 * Q, 0]),
            "right": array([Q, 0]),
            "scores": array([3 * Q, 0]),
        }
        ch.gates = {}
        ch.refresh("z")
        ch.layers = [
            ("Gemm", "x", "z", ("x",), dense(2, 1, [Q, Q])),
            ("Relu", "z", "h", ("z",), None),
            ("Gemm", "h", "left", ("h",), dense(1, 2, [Q, 0])),
            ("Gemm", "x", "right", ("x",), dense(2, 2, [0, -Q, 0, 0])),
            ("Add", "left", "scores", ("left", "right"), None),
        ]
        self.d = Domain(ch, 0)
        self.d.target = array([Q, -Q])
        self.e = Envelope(self.d)
        self.zero = np.zeros((2, 1), dtype=np.int64)

    def test_corner_cut_proves_sharp_score_bound(self):
        cut = Cut(0, array([1]), array([Q]))
        b = self.e.intercept(cut)
        self.assertEqual(b, Q)
        self.assertEqual(self.e.replay(self.zero, [], [cut], [b], array([Q])), Q)
        self.assertEqual(self.d.replay(self.zero, []), 3 * Q)
        for multiplier in (0, Q // 3, Q, 2 * Q):
            bound = self.e.replay(self.zero, [], [cut], [b], array([multiplier])) / Q
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    self.assertGreaterEqual(bound, max(0, x + y) - y)

    def test_captured_hidden_and_raw_coefficients(self):
        ch = self.d.checker
        b, pixels, features = ch.bound(
            "scores", self.d.target, "adaptive", free=self.e.free
        )
        self.assertEqual(b, 0)
        np.testing.assert_array_equal(pixels, [0, -Q])
        np.testing.assert_array_equal(features["z"], [Q])

    def test_rejects_bad_weights_or_sparse_coordinates(self):
        c = Cut(0, array([0]), array([-Q // 3]))
        b = self.e.intercept(c)
        for x in (-1, 1):
            for y in (-1, 1):
                self.assertGreaterEqual(
                    b / Q + c.coefficients[0] / Q * x, max(0, x + y)
                )
        with self.assertRaises(ValueError):
            self.e.replay(self.zero, [], [c], [b], array([-1]))
        with self.assertRaises(ValueError):
            self.e.intercept(Cut(0, array([1, 1]), array([Q, Q])))
        with self.assertRaises(ValueError):
            unpack(dict(pack([c]), starts=np.array([1, 2], dtype=np.int64)))


if __name__ == "__main__":
    unittest.main()
