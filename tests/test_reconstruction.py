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

    def test_timelike_facets_sharing_spacelike_hinge_have_hyperbolic_dihedral(self):
        # Two timelike facets (0,1,2,3) and (0,1,2,4) share spacelike triangle (0,1,2),
        # so their spacelike normals span a (1,1) Lorentzian plane with |g| > 1.
        coords = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.2, 0.0, 0.0],
                [0.0, 0.2, 1.1, 0.0],
                [1.5, 0.1, 0.2, 0.8],
                [-1.3, 0.3, -0.1, 0.9],
            ],
            dtype=float,
        )
        simplex = LorentzianSimplex((0, 1, 2, 3, 4), coords)
        self.assertEqual(simplex.facet_causal_character((0, 1, 2, 3)), "timelike")
        self.assertEqual(simplex.facet_causal_character((0, 1, 2, 4)), "timelike")
        self.assertIs(simplex.triangle((0, 1, 2)).causal_type, FaceCausalType.SPACELIKE)

        angle = simplex.dihedral_angle((0, 1, 2, 3), (0, 1, 2, 4))
        self.assertEqual(angle.kind, "hyperbolic")
        self.assertEqual(angle.hinge, (0, 1, 2))
        self.assertEqual(angle.hinge_causal_type, "spacelike")
        self.assertGreater(abs(angle.invariant_argument), 1.0)
        self.assertAlmostEqual(angle.value, float(np.arccosh(abs(angle.invariant_argument))), places=12)
        self.assertIn(angle.wedge_sign, (-1, 1))
        self.assertAlmostEqual(angle.signed_schlafli_value, angle.wedge_sign * angle.value, places=12)

    def test_spacelike_facets_preserve_wedge_sign_and_signed_schlafli(self):
        coords = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.2, 0.3, 0.3, 0.3],
            ],
            dtype=float,
        )
        simplex = LorentzianSimplex((0, 1, 2, 3, 4), coords)
        self.assertEqual(simplex.facet_causal_character((0, 1, 2, 3)), "spacelike")
        self.assertEqual(simplex.facet_causal_character((0, 1, 2, 4)), "spacelike")
        angle = simplex.dihedral_angle((0, 1, 2, 3), (0, 1, 2, 4))
        self.assertEqual(angle.kind, "hyperbolic")
        self.assertEqual(angle.hinge_causal_type, "spacelike")
        self.assertIn(angle.wedge_sign, (-1, 1))
        self.assertAlmostEqual(angle.signed_schlafli_value, angle.wedge_sign * angle.value, places=12)

    def test_null_facet_normal_and_dihedral_handling(self):
        # Facet (0, 1, 2, 3) lies in the null hyperplane t = z.
        coords = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.2, 1.1, 0.0, 0.2],
                [-0.1, 0.2, 1.2, -0.1],
                [1.3, 0.3, -0.2, -0.7],
            ],
            dtype=float,
        )
        simplex = LorentzianSimplex((0, 1, 2, 3, 4), coords)
        self.assertEqual(simplex.facet_causal_character((0, 1, 2, 3)), "null")
        with self.assertRaisesRegex(ValueError, "null"):
            simplex.facet_normal((0, 1, 2, 3))
        null_n = simplex.facet_normal((0, 1, 2, 3), allow_null=True)
        mink = np.diag([1.0, -1.0, -1.0, -1.0])
        self.assertAlmostEqual(float(null_n @ mink @ null_n), 0.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(null_n)), 1.0, places=12)

        dih = simplex.dihedral_angle((0, 1, 2, 3), (0, 1, 2, 4))
        self.assertEqual(dih.kind, "null")
        self.assertTrue(np.isnan(dih.value))
        self.assertIsNone(dih.signed_schlafli_value)

    def test_trivector_ftgc_lorentz_versor_and_boundary_tetrahedra(self):
        from timelike_foam.lorentz import bivector_exp, bivector_from_vectors
        from timelike_foam.spacetime_tetrahedron import TetrahedronCausalType

        coords = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.2, 1.1, 0.0, 0.2],
                [-0.1, 0.2, 1.2, -0.1],
                [1.3, 0.3, -0.2, -0.7],
            ],
            dtype=float,
        )
        simplex = LorentzianSimplex((0, 1, 2, 3, 4), coords)
        self.assertEqual(len(simplex.facets), 5)
        self.assertLess(simplex.facet_trivector_closure_residual, 1e-13)
        self.assertLess(simplex.ftgc_volume_residual(), 1e-13)
        self.assertLess(simplex.ftgc_volume_residual([1.2, -0.7, 0.5, 2.3]), 1e-13)
        self.assertAlmostEqual(abs(simplex.four_volume_blade[15]), simplex.four_volume, places=12)

        boost_biv = bivector_from_vectors([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        versor = bivector_exp(-0.35 * boost_biv)
        boosted = simplex.apply_lorentz_versor(versor)
        for edge, sq in simplex.edge_squares.items():
            self.assertAlmostEqual(boosted.edge_squared(*edge), sq, places=11)
        self.assertAlmostEqual(boosted.oriented_four_volume, simplex.oriented_four_volume, places=12)
        self.assertLess(boosted.ftgc_volume_residual([0.4, -0.2, 0.9, -1.1]), 1e-13)

        tets = simplex.to_spacetime_tetrahedra()
        self.assertEqual(len(tets), 5)
        self.assertEqual(
            sum(t.causal_type is TetrahedronCausalType.NULL for t in tets),
            1,
        )
        for tet in tets:
            self.assertLess(tet.closure_residual, 1e-12)
        self.assertEqual(simplex.facet_incidence_signs, (1, -1, 1, -1, 1))
        self.assertLess(simplex.boundary_of_boundary_cancellation_residual(), 1e-13)

    def test_triangle_and_dihedral_classification_are_scale_invariant(self):
        coords = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.3, 1.1, 0.1, -0.2],
                [0.2, -0.1, 1.2, 0.3],
                [-0.1, 0.2, -0.2, 1.3],
                [1.4, 0.35, 0.45, 0.25],
            ],
            dtype=float,
        )
        base = LorentzianSimplex((0, 1, 2, 3, 4), coords)
        base_tri_types = [base.triangle(tri).causal_type for tri in combinations(base.labels, 3)]
        base_dihedrals = [
            base.dihedral_angle(base.facets[a], base.facets[b]) for a, b in combinations(range(5), 2)
        ]
        for scale in (1e-6, 1e-4, 1e-3, 1e3):
            scaled = LorentzianSimplex((0, 1, 2, 3, 4), coords * scale)
            scaled_tri_types = [scaled.triangle(tri).causal_type for tri in combinations(scaled.labels, 3)]
            self.assertEqual(scaled_tri_types, base_tri_types)
            for d0, (a, b) in zip(base_dihedrals, combinations(range(5), 2), strict=True):
                ds = scaled.dihedral_angle(scaled.facets[a], scaled.facets[b])
                self.assertEqual(ds.kind, d0.kind)
                self.assertEqual(ds.hinge_causal_type, d0.hinge_causal_type)
                self.assertEqual(ds.wedge_sign, d0.wedge_sign)
                self.assertAlmostEqual(ds.value, d0.value, places=11)

    def test_apply_lorentz_versor_rejects_unnormalized_odd_and_malformed_inputs(self):
        from timelike_foam.lorentz import ONE, vector_multivector

        left, _ = glued_simplices()
        with self.assertRaisesRegex(ValueError, "normalized"):
            left.apply_lorentz_versor(2.0 * ONE)
        with self.assertRaisesRegex(ValueError, "even"):
            left.apply_lorentz_versor(vector_multivector([1.0, 0.0, 0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "16-component"):
            left.apply_lorentz_versor(np.ones(4))
        with self.assertRaisesRegex(ValueError, "16-component"):
            left.apply_lorentz_versor(np.full(16, np.nan))


if __name__ == "__main__":
    unittest.main()
