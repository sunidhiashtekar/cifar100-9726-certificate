import unittest
from types import SimpleNamespace

import numpy as np

from coupled_groups import LeafSlacks, leaves
from envelope_bounds import Cut
from integer_bounds import Q, array


class CoupledSlacks(unittest.TestCase):
    def setUp(self):
        # The network outputs ReLU(x) and ReLU(-x) for x in [-1,1].
        self.env = SimpleNamespace(
            lo=array([-Q, 0, 0]),
            hi=array([Q, Q, Q]),
            ninput=1,
            form=lambda g: (0, array([Q if g == 0 else -Q, 0, 0])),
        )
        self.cuts = [Cut(g, array([]), array([])) for g in (0, 1)]

    def test_incompatible_maxima_gain_a_full_unit(self):
        for weight in (Q, Q // 3):
            s = LeafSlacks(self.env, self.cuts, [Q, Q], array([weight, weight]), [])
            self.assertEqual(s.exact([[0], [1]]), 0)
            self.assertEqual(s.exact([[0, 1]]), weight)
            for x in np.linspace(-1, 1, 65):
                true_slack = weight * ((1 - max(0, x)) + (1 - max(0, -x)))
                self.assertGreaterEqual(true_slack + 1e-4, s.exact([[0, 1]]))
            with self.assertRaises(ValueError):
                s.exact([[0, 1], [0]])

    def test_inherited_bound_uses_its_own_multipliers(self):
        t = {
            "key": "a",
            "upper": 5,
            "gate": 0,
            "on": {"key": "b", "upper": 8},
            "off": {},
        }
        self.assertEqual(leaves(t), [([(0, True)], 5, "a"), ([(0, False)], 5, "a")])


if __name__ == "__main__":
    unittest.main()
