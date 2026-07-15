import unittest

from timelike_foam.eprl import (
    booster_b4,
    compute_eprl_vertex,
    principal_series_generators,
    principal_series_residuals,
)
from timelike_foam.recoupling import (
    K5_EDGES,
    K5_NODES,
    fifteen_j,
    fifteen_j_bruteforce,
)


class EPRLTests(unittest.TestCase):
    def setUp(self):
        self.spins = {edge: 0.5 for edge in K5_EDGES}
        self.intertwiners = {node: 0.0 for node in K5_NODES}

    def test_cycle_space_15j_matches_bruteforce(self):
        self.assertAlmostEqual(
            fifteen_j(self.spins, self.intertwiners),
            fifteen_j_bruteforce(self.spins, self.intertwiners),
            places=13,
        )

    def test_principal_series_invariants(self):
        generators = principal_series_generators(0.5, 0.2, 3.5)
        self.assertLess(max(principal_series_residuals(generators).values()), 1e-11)

    def test_booster_is_finite(self):
        value = booster_b4(
            0.4,
            [0.5] * 4,
            [0.5] * 4,
            0.0,
            0.0,
            j_max=3.5,
            radial_cutoff=0.8,
            points=12,
        )
        self.assertGreater(abs(value), 0.0)

    def test_vertex_has_exactly_four_boosters_after_gauge_fixing(self):
        result = compute_eprl_vertex(
            self.spins,
            self.intertwiners,
            gamma=0.4,
            l_cut=0,
            j_max=3.5,
            radial_cutoff=0.8,
            quadrature_points=12,
        )
        self.assertEqual(result.gauge_fixed_node, 0)
        self.assertEqual(result.boosted_nodes, (1, 2, 3, 4))
        self.assertGreater(abs(result.amplitude), 0.0)


if __name__ == "__main__":
    unittest.main()
