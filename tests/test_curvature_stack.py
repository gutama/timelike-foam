import unittest

import numpy as np

from timelike_foam.backreaction import compare_two_hinge_backreaction
from timelike_foam.conventions import SpacetimeSignature
from timelike_foam.curvature import (
    elliptic_obstruction_formula,
    gamma_residual,
    spin_holonomy,
    spin_holonomy_obstruction,
)
from timelike_foam.stack import (
    ResearchStackConfig,
    calculate_research_stack,
    reference_two_vertex_geometry,
)


class CurvatureStackTests(unittest.TestCase):
    def test_spin_holonomy_obstruction_formula(self):
        deficit = 0.3
        holonomy = spin_holonomy(
            deficit,
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            SpacetimeSignature.EUCLIDEAN,
        )
        self.assertAlmostEqual(
            spin_holonomy_obstruction(holonomy).real,
            elliptic_obstruction_formula(deficit),
            places=13,
        )

    def test_gamma_matrices_obey_lorentzian_clifford_relation(self):
        self.assertLess(
            gamma_residual(SpacetimeSignature.LORENTZIAN_PLUS_MINUS), 1e-12
        )

    def test_disconnected_hinges_factorize(self):
        result = compare_two_hinge_backreaction(0.2, 0.3)
        self.assertLess(result.factorization_residual, 1e-12)
        self.assertGreater(abs(result.shared_interaction), 1e-5)

    def test_end_to_end_stack_uses_one_complex(self):
        geometry = reference_two_vertex_geometry()
        result = calculate_research_stack(
            ResearchStackConfig(cutoff=3), geometry=geometry
        )
        self.assertIs(result.geometry, geometry)
        self.assertTrue(result.same_complex)
        self.assertEqual(result.matter_graph_betti_1, result.fundamental_holonomies)
        self.assertLess(result.lorentz_metric_residual, 1e-12)
        self.assertTrue(result.geometry.shape_matching.matches)
        self.assertEqual(
            result.geometry.shape_matching.triangle_metric_constraints, 12
        )
        self.assertTrue(result.geometry.alignment.opposite_sides)
        self.assertLess(result.geometry.alignment.metric_residual, 1e-12)
        self.assertTrue(np.isfinite(result.gluing.total_amplitude))


if __name__ == "__main__":
    unittest.main()
