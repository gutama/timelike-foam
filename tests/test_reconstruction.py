import unittest
from itertools import combinations

import numpy as np

from timelike_foam.conventions import FaceCausalType
from timelike_foam.reconstruction import (
    LorentzianSimplex,
    ShapeMatchingError,
    compare_shared_tetrahedron_shape,
    compare_shared_triangle_shape,
    edge_squared_data,
    flux_to_spinor,
    reconstruct_glued_lorentzian_simplices,
    reconstruct_lorentzian_simplex,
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


def generic_edge_data():
    points = {
        0: np.array([0.35, -0.25, 0.45, 0.95]),
        1: np.array([0.0, 0.0, 0.0, 0.0]),
        2: np.array([1.25, 0.15, -0.05, 0.0]),
        3: np.array([0.2, 1.15, 0.25, 0.0]),
        4: np.array([-0.15, 0.35, 1.05, 0.0]),
        5: np.array([-0.4, 0.55, -0.3, -1.2]),
    }
    left_labels = (0, 1, 2, 3, 4)
    right_labels = (1, 2, 3, 4, 5)
    left = edge_squared_data(left_labels, np.vstack([points[x] for x in left_labels]))
    right = edge_squared_data(
        right_labels, np.vstack([points[x] for x in right_labels])
    )
    return left_labels, right_labels, (1, 2, 3, 4), left, right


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

    def test_generic_simplex_reconstructs_all_signed_edge_lengths(self):
        left_labels, _, _, left_edges, _ = generic_edge_data()
        result = reconstruct_lorentzian_simplex(left_labels, left_edges)
        self.assertEqual(result.inertia, (1, 3, 0))
        self.assertTrue(result.generic_boundary)
        self.assertGreater(result.simplex.four_volume, 0.0)
        self.assertLess(result.max_edge_square_residual, 1e-12)
        self.assertLess(result.volume_gram_residual, 1e-12)
        for edge, expected in left_edges.items():
            self.assertAlmostEqual(result.simplex.edge_squared(*edge), expected)

    def test_all_four_shared_triangle_metrics_are_imposed(self):
        left_labels, right_labels, shared, left_edges, right_edges = generic_edge_data()
        left = reconstruct_lorentzian_simplex(left_labels, left_edges).simplex
        right = reconstruct_lorentzian_simplex(right_labels, right_edges).simplex
        result = compare_shared_tetrahedron_shape(left, right, shared)
        self.assertTrue(result.matches)
        self.assertEqual(len(result.triangles), 4)
        self.assertEqual(result.triangle_metric_constraints, 12)
        self.assertEqual(result.independent_edge_constraints, 6)
        self.assertTrue(all(triangle.matches for triangle in result.triangles))

    def test_two_generic_simplices_align_across_timelike_tetrahedron(self):
        left_labels, right_labels, shared, left_edges, right_edges = generic_edge_data()
        pair = reconstruct_glued_lorentzian_simplices(
            left_labels,
            right_labels,
            shared,
            left_edges,
            right_edges,
        )
        self.assertTrue(pair.shape_matching.matches)
        self.assertTrue(pair.alignment.opposite_sides)
        self.assertLess(pair.alignment.metric_residual, 1e-12)
        self.assertLess(pair.alignment.shared_vertex_residual, 1e-12)
        self.assertLess(
            pair.alignment.shared_triangle_bivector_residual, 1e-12
        )
        self.assertEqual(pair.right.inertia, (1, 3, 0))
        self.assertEqual(
            pair.left.simplex.facet_causal_character(shared), "timelike"
        )
        for label in shared:
            self.assertLess(
                np.linalg.norm(
                    pair.left.simplex.point(label) - pair.right.simplex.point(label)
                ),
                1e-12,
            )

    def test_one_shared_edge_mismatch_rejects_two_triangle_metrics(self):
        left_labels, right_labels, shared, left_edges, right_edges = generic_edge_data()
        mismatched = dict(right_edges)
        mismatched[(1, 2)] += 0.02
        with self.assertRaises(ShapeMatchingError) as context:
            reconstruct_glued_lorentzian_simplices(
                left_labels,
                right_labels,
                shared,
                left_edges,
                mismatched,
            )
        result = context.exception.result
        self.assertFalse(result.matches)
        self.assertEqual(
            sum(not triangle.matches for triangle in result.triangles), 2
        )

    def test_non_lorentzian_gram_signature_is_rejected(self):
        labels = (0, 1, 2, 3, 4)
        euclidean = np.vstack([np.zeros(4), np.eye(4)])
        edges = {
            edge: float(np.sum((euclidean[edge[1]] - euclidean[edge[0]]) ** 2))
            for edge in combinations(labels, 2)
        }
        with self.assertRaisesRegex(ValueError, "Gram inertia"):
            reconstruct_lorentzian_simplex(labels, edges)

    def test_spinor_flux_round_trip(self):
        flux = np.array([0.3, -0.2, 0.7])
        recovered = spinor_to_flux(flux_to_spinor(flux))
        self.assertLess(np.linalg.norm(recovered - flux), 1e-12)


if __name__ == "__main__":
    unittest.main()
