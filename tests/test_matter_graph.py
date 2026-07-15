import unittest

import numpy as np

from timelike_foam.complex import SimplicialTwoVertexComplex
from timelike_foam.lorentz import random_sl2c
from timelike_foam.matter_graph import (
    MatterGraph,
    field_residual,
    fundamental_cycle_holonomies,
    gauge_covariance_residual,
    spanning_tree_gauge,
)


class MatterGraphTests(unittest.TestCase):
    def test_two_complex_drives_matter_graph(self):
        carrier = SimplicialTwoVertexComplex()
        graph = MatterGraph.from_two_complex(carrier, mass=0.7)
        self.assertEqual(graph.first_betti_number, carrier.first_betti_number)
        self.assertEqual(graph.first_betti_number, 9)
        self.assertEqual(len(fundamental_cycle_holonomies(graph)), 9)

    def test_dirac_operator_is_gauge_covariant(self):
        rng = np.random.default_rng(22)
        graph = MatterGraph.from_two_complex(SimplicialTwoVertexComplex(), mass=0.7)
        gauge = {vertex: random_sl2c(rng) for vertex in graph.vertices}
        self.assertLess(gauge_covariance_residual(graph, gauge), 1e-11)

    def test_determinant_is_finite(self):
        graph = MatterGraph.from_two_complex(SimplicialTwoVertexComplex(), mass=0.7)
        self.assertTrue(np.isfinite(graph.determinant))
        self.assertGreater(abs(graph.determinant), 0.0)

    def test_flat_links_solve_homogeneous_induced_equation(self):
        graph = MatterGraph.from_two_complex(SimplicialTwoVertexComplex(), mass=0.7)
        _, _, chords = spanning_tree_gauge(graph.vertices, graph.edges, graph.links)
        self.assertLess(np.linalg.norm(field_residual(graph, chords)), 1e-12)


if __name__ == "__main__":
    unittest.main()
