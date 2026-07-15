import unittest

import numpy as np

from timelike_foam.conventions import FaceCausalType
from timelike_foam.reconstruction import (
    LorentzianSimplex,
    compare_shared_triangle_shape,
    flux_to_spinor,
    spinor_to_flux,
)


def glued_simplices():
    points = {
        0: np.array([0.0, 0.0, 0.0, 1.0]),
        1: np.array([0.0, 0.0, 0.0, 0.0]),
        2: np.array([1.0, 0.0, 0.0, 0.0]),
        3: np.array([0.0, 1.0, 0.0, 0.0]),
        4: np.array([0.0, 0.0, 1.0, 0.0]),
        5: np.array([0.0, 0.0, 0.0, -1.0]),
    }
    left_labels = (0, 1, 2, 3, 4)
    right_labels = (1, 2, 3, 4, 5)
    left = LorentzianSimplex(left_labels, np.vstack([points[x] for x in left_labels]))
    right = LorentzianSimplex(right_labels, np.vstack([points[x] for x in right_labels]))
    return left, right


class ReconstructionTests(unittest.TestCase):
    def test_shared_tetrahedron_has_spacelike_normal(self):
        left, _ = glued_simplices()
        normal = left.facet_normal((1, 2, 3, 4))
        square = normal @ np.diag([1.0, -1.0, -1.0, -1.0]) @ normal
        self.assertAlmostEqual(square, -1.0)

    def test_triangle_is_simple_and_shape_matched(self):
        left, right = glued_simplices()
        triangle = left.triangle((1, 3, 4))
        self.assertIs(triangle.causal_type, FaceCausalType.SPACELIKE)
        self.assertLess(triangle.simplicity_residual, 1e-12)
        result = compare_shared_triangle_shape(left, right, (1, 3, 4))
        self.assertTrue(result.matches)
        self.assertLess(result.max_residual, 1e-12)

    def test_spinor_flux_round_trip(self):
        flux = np.array([0.3, -0.2, 0.7])
        recovered = spinor_to_flux(flux_to_spinor(flux))
        self.assertLess(np.linalg.norm(recovered - flux), 1e-12)


if __name__ == "__main__":
    unittest.main()
