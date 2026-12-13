"""Exercise the certificate replay with a one-gate graph and exact grid inputs."""

import unittest

import numpy as np

from conditional_bounds import apply_round, coordinates, domain_for, replay_probe
from dual_tree import Domain
from integer_bounds import Checker, Q, array, load_native


class ScalarReLU(unittest.TestCase):
    def setUp(self):
        # A single uncertain gate and two output logits (ReLU(x), 0).
        checker = Checker.__new__(Checker)
        checker.lib = load_native()
        checker.input = "input"
        checker.output = "score"
        checker.label = 1
        checker.bounds = {"input": (array([-2 * Q]), array([Q]))}
        checker.mag = {
            "input": array([2 * Q]),
            "hidden": array([Q]),
            "score": array([Q, 0]),
        }
        checker.gates = {}
        checker.refresh("input")
        shape = array([1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 0, 0])
        params = (shape, array([Q, 0]), array([0, 0]), array([0, 0]))
        checker.layers = [
            ("Relu", "input", "hidden", ("input",), None),
            ("Gemm", "hidden", "score", ("hidden",), params),
        ]
        self.domain = Domain(checker, 0)
        self.domain.target = array([Q, -Q])

    def test_all_branch_types_bound_exact_extrema(self):
        for path, maximum in [([], Q), ([(0, True)], Q), ([(0, False)], 0)]:
            for first in (0, Q // 5, 2 * Q):
                for second in (0, Q // 3, 2 * Q):
                    dual = np.array([[first], [second]], dtype=np.int64)
                    self.assertGreaterEqual(self.domain.replay(dual, path), maximum)
        # On the inactive half the identity coefficient vanishes exactly.
        self.assertEqual(
            self.domain.replay(np.zeros((2, 1), dtype=np.int64), [(0, False)]), 0
        )

    def test_conditional_probe_uses_the_margin_and_isolates_the_rival(self):
        domain = domain_for(self.domain.checker, 0)
        # f = -ReLU(x), so a possible tie forces x <= 0.
        domain.target = array([-Q, Q])
        locations = coordinates(domain)
        dual = np.array([[Q], [0]], dtype=np.int64)
        probe = dict(gate=0, sign=1, margin_multiplier=Q)
        bound = replay_probe(domain, locations, probe, dual)
        self.assertEqual(bound, 0)
        self.assertTrue(apply_round(domain, locations, [dict(probe, upper=bound)]))
        self.assertEqual(domain.checker.bounds["input"][1][0], 0)
        self.assertEqual(self.domain.checker.bounds["input"][1][0], Q)
        self.assertEqual(domain.replay(np.zeros_like(dual), []), 0)
        with self.assertRaises(ValueError):
            replay_probe(domain, locations, dict(probe, margin_multiplier=-1), dual)

    def test_newly_active_gate_retains_the_lower_endpoint_for_negative_weights(self):
        domain = self.domain
        self.assertTrue(
            apply_round(
                domain, coordinates(domain), [dict(gate=0, sign=-1, upper=-Q // 2)]
            )
        )
        dual = np.zeros((2, 1), dtype=np.int64)
        domain.target = array([-Q, Q])
        self.assertEqual(domain.replay(dual, []), -Q // 2)
        domain.target = array([Q, -Q])
        self.assertEqual(domain.replay(dual, []), Q)

    def test_signed_multipliers_require_the_active_equality(self):
        signed = np.array([[-Q], [Q // 2]], dtype=np.int64)
        self.assertGreaterEqual(self.domain.replay(signed, [(0, True)]), Q)
        for path in ([], [(0, False)]):
            with self.assertRaises(ValueError):
                self.domain.replay(signed, path)
        with self.assertRaises(ValueError):
            self.domain.replay(np.array([[0], [-1]], dtype=np.int64), [(0, True)])

    def test_incompatible_thresholds_have_a_zero_objective_certificate(self):
        checker = Checker.__new__(Checker)
        checker.lib = load_native()
        checker.input, checker.output, checker.label = "x", "h", 1
        checker.bounds = {
            "x": (array([-2 * Q]), array([2 * Q])),
            "pre": (array([-3 * Q, -Q]), array([Q, 3 * Q])),
        }
        checker.mag = {
            "x": array([2 * Q]),
            "pre": array([3 * Q, 3 * Q]),
            "h": array([Q, 3 * Q]),
        }
        checker.gates = {}
        checker.refresh("pre")
        shape = array([1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 0, 0])
        params = (shape, array([Q, Q]), array([-Q, Q]), array([0, 0]))
        checker.layers = [
            ("Gemm", "x", "pre", ("x",), params),
            ("Relu", "pre", "h", ("pre",), None),
        ]
        domain = Domain(checker, 0)
        domain.target = array([Q, -Q])
        dual = np.array([[-Q, Q], [0, 0]], dtype=np.int64)
        # The first active gate requires x >= 1 and the second off gate requires x <= -1.
        self.assertEqual(
            domain.replay(dual, [(0, True), (1, False)], zero_objective=True), -2 * Q
        )
        self.assertGreaterEqual(
            domain.replay(dual, [(0, True), (1, True)], zero_objective=True), 0
        )


if __name__ == "__main__":
    unittest.main()
