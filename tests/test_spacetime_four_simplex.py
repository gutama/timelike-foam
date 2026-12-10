import unittest
from math import acos, pi

import numpy as np

import timelike_foam
from timelike_foam.conventions import EvidenceTier, FaceCausalType
from timelike_foam.reconstruction import LorentzianSimplex
from timelike_foam.spacetime_four_simplex import (
    FourSimplexCausalType,
    FourSimplexCWAlgebra,
    FourSimplexFiveFacetCW,
    SpacetimeFourSimplex,
    four_simplex_bipartite_reflection,
    four_simplex_causal_type_from_kappa,
    four_simplex_coherent_boundary,
    four_simplex_matter_probe,
    galilean_mixed_facet_four_simplex,
    null_facet_lorentzian_four_simplex,
    reference_spacetime_four_simplex,
    regular_euclidean_four_simplex,
    scan_four_simplex_contraction,
)
from timelike_foam.spacetime_tetrahedron import TetrahedronCausalType


class SpacetimeFourSimplexGeometryTests(unittest.TestCase):
    def test_causal_classification_and_nonfinite_guard(self):
        self.assertIs(four_simplex_causal_type_from_kappa(1.0), FourSimplexCausalType.EUCLIDEAN)
        self.assertIs(four_simplex_causal_type_from_kappa(0.0), FourSimplexCausalType.GALILEAN_NULL)
        self.assertIs(four_simplex_causal_type_from_kappa(-1.0), FourSimplexCausalType.LORENTZIAN)
        with self.assertRaises(ValueError):
            four_simplex_causal_type_from_kappa(float("nan"))

    def test_regular_euclidean_four_simplex_exact_invariants(self):
        for kappa in (1.0, 0.4):
            reg = regular_euclidean_four_simplex(kappa)
            self.assertIs(reg.causal_type, FourSimplexCausalType.EUCLIDEAN)
            self.assertEqual(reg.edge_gram_inertia, (0, 4, 0))
            self.assertEqual(len(reg.triangles), 10)
            self.assertEqual(len(reg.facets), 5)
            self.assertEqual(len(reg.dihedrals), 10)
            for sq in reg.edge_squares.values():
                self.assertAlmostEqual(sq, -2.0, places=12)
            for d_rec in reg.dihedrals:
                self.assertEqual(d_rec.kind, "elliptic")
                self.assertIsNotNone(d_rec.interior_angle)
                assert d_rec.interior_angle is not None
                self.assertAlmostEqual(d_rec.interior_angle, acos(0.25), places=12)
                self.assertAlmostEqual(d_rec.value, pi - acos(0.25), places=12)
            self.assertLess(reg.facet_trivector_closure_residual, 1e-13)
            self.assertLess(reg.max_facet_triangle_closure_residual, 1e-13)
            self.assertLess(reg.ftgc_volume_residual(), 1e-13)
            self.assertLess(reg.ftgc_volume_residual([1.2, -0.7, 0.4, 2.1]), 1e-13)
            sch = reg.schlafli_variation()
            self.assertLess(sch.analytic_residual, 1e-13)
            self.assertIsNotNone(sch.finite_difference_residual)
            assert sch.finite_difference_residual is not None
            self.assertLess(sch.finite_difference_residual, 1e-7)

    def test_all_four_simple_blade_grades_and_ftgc_across_three_geometries(self):
        expected_inertias = {
            1.0: (0, 4, 0),
            0.4: (0, 4, 0),
            0.0: (0, 3, 1),
            -0.4: (1, 3, 0),
            -1.0: (1, 3, 0),
        }
        for kappa, inertia in expected_inertias.items():
            sim = reference_spacetime_four_simplex(kappa)
            self.assertEqual(sim.edge_gram_inertia, inertia)
            self.assertLess(sim.facet_trivector_closure_residual, 1e-13)
            self.assertLess(sim.max_facet_triangle_closure_residual, 1e-13)
            self.assertLess(sim.ftgc_volume_residual(), 1e-13)
            self.assertLess(sim.ftgc_volume_residual([0.5, -1.1, 0.3, 2.0]), 1e-13)
            for tri in sim.triangles:
                self.assertLess(tri.simplicity_residual, 1e-13)
            for fac in sim.facets:
                self.assertLess(fac.simplicity_residual, 1e-13)
                self.assertLess(fac.triangle_closure_residual, 1e-13)
            if kappa == 0.0:
                self.assertEqual(sim.metric_four_volume, 0.0)
                self.assertGreater(sim.bargmann_four_volume, 0.0)
            else:
                self.assertAlmostEqual(
                    sim.metric_four_volume,
                    abs(sim.oriented_four_volume) * (abs(kappa) ** 0.5),
                    places=12,
                )

    def test_from_edge_squares_reconstruction_across_all_three_inertias(self):
        for kappa in (1.0, 0.4, 0.0, -0.4, -1.0):
            sim = reference_spacetime_four_simplex(kappa)
            orient = 1 if sim.oriented_four_volume > 0.0 else -1
            if kappa == 0.0:
                rec = SpacetimeFourSimplex.from_edge_squares(
                    sim.labels,
                    sim.edge_squares,
                    kappa=0.0,
                    orientation=orient,
                    null_time_coordinates=sim.coordinates[:, 0],
                )
                rec_default = SpacetimeFourSimplex.from_edge_squares(
                    sim.labels,
                    sim.edge_squares,
                    kappa=0.0,
                    orientation=orient,
                )
                self.assertEqual(rec_default.edge_gram_inertia, (0, 3, 1))
                for edge, sq in sim.edge_squares.items():
                    self.assertAlmostEqual(rec_default.edge_squares[edge], sq, places=11)
            else:
                rec = SpacetimeFourSimplex.from_edge_squares(
                    sim.labels,
                    sim.edge_squares,
                    kappa=kappa,
                    orientation=orient,
                )
            self.assertEqual(rec.edge_gram_inertia, sim.edge_gram_inertia)
            for edge, sq in sim.edge_squares.items():
                self.assertAlmostEqual(rec.edge_squares[edge], sq, places=11)
            self.assertAlmostEqual(rec.metric_four_volume, sim.metric_four_volume, places=11)
            self.assertEqual(np.sign(rec.oriented_four_volume), orient)

        # Wrong inertia for declared kappa must raise ValueError
        euc = reference_spacetime_four_simplex(1.0)
        with self.assertRaisesRegex(ValueError, "inertia"):
            SpacetimeFourSimplex.from_edge_squares(euc.labels, euc.edge_squares, kappa=-1.0)

    def test_rotor_action_preserves_metric_across_all_six_planes_and_three_geometries(self):
        for kappa in (1.0, 0.0, -1.0):
            sim = reference_spacetime_four_simplex(kappa)
            for plane in ("01", "02", "03", "12", "13", "23"):
                rotated = sim.apply_rotor(plane, 0.37)
                for edge, sq in sim.edge_squares.items():
                    self.assertAlmostEqual(rotated.edge_squares[edge], sq, places=11)
                self.assertAlmostEqual(rotated.oriented_four_volume, sim.oriented_four_volume, places=12)
                self.assertAlmostEqual(rotated.metric_four_volume, sim.metric_four_volume, places=12)
                self.assertLess(rotated.facet_trivector_closure_residual, 1e-13)
                self.assertLess(rotated.ftgc_volume_residual([0.2, -0.3, 0.4, -0.5]), 1e-12)

    def test_wick_duality_edges_triangles_facets_and_zero_fixed_point(self):
        for kappa in (1.0, 0.4, 0.0, -0.4, -1.0):
            sim = reference_spacetime_four_simplex(kappa)
            partner, report = sim.wick_partner()
            self.assertAlmostEqual(partner.kappa, -kappa, places=14)
            self.assertLess(report.plane_wick_residual, 1e-13)
            self.assertLess(report.edge_wick_residual, 1e-13)
            self.assertLess(report.triangle_wick_residual, 1e-13)
            self.assertLess(report.facet_wick_residual, 1e-13)
            self.assertEqual(report.fixed_point_at_zero, kappa == 0.0)
            if kappa > 0.0:
                self.assertIs(report.partner_causal_type, FourSimplexCausalType.LORENTZIAN)
            elif kappa < 0.0:
                self.assertIs(report.partner_causal_type, FourSimplexCausalType.EUCLIDEAN)
            else:
                self.assertIs(report.partner_causal_type, FourSimplexCausalType.GALILEAN_NULL)

    def test_analytic_and_fd_schlafli_across_euclidean_and_lorentzian_wedge_types(self):
        # 1. Generic Euclidean and Lorentzian reference simplices
        for kappa in (1.0, 0.4, -0.4, -1.0):
            sim = reference_spacetime_four_simplex(kappa)
            sch = sim.schlafli_variation()
            self.assertLess(sch.analytic_residual, 1e-13)
            self.assertIsNotNone(sch.finite_difference_residual)
            assert sch.finite_difference_residual is not None
            self.assertLess(sch.finite_difference_residual, 1e-7)
            self.assertEqual(len(sch.hinge_contributions), 10)

        # 2. Lorentzian simplex containing timelike-timelike facets across BOTH timelike (elliptic)
        #    and spacelike (hyperbolic!) hinges
        coords_tl_sl = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.2, 0.0, 0.0],
                [0.0, 0.2, 1.1, 0.0],
                [1.5, 0.1, 0.2, 0.8],
                [-1.3, 0.3, -0.1, 0.9],
            ],
            dtype=float,
        )
        sim_tl_sl = SpacetimeFourSimplex.from_coordinates(coords_tl_sl, kappa=-1.0)
        kinds = {d.kind for d in sim_tl_sl.dihedrals}
        self.assertIn("elliptic", kinds)
        self.assertIn("hyperbolic", kinds)
        sch_tl_sl = sim_tl_sl.schlafli_variation()
        self.assertLess(sch_tl_sl.analytic_residual, 1e-13)
        assert sch_tl_sl.finite_difference_residual is not None
        self.assertLess(sch_tl_sl.finite_difference_residual, 1e-7)

        # 3. Lorentzian simplex containing spacelike-spacelike hyperbolic AND mixed spacelike-timelike hinges
        coords_mixed = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.2, 0.3, 0.3, 0.3],
            ],
            dtype=float,
        )
        sim_mixed = SpacetimeFourSimplex.from_coordinates(coords_mixed, kappa=-1.0)
        sch_mixed = sim_mixed.schlafli_variation()
        self.assertLess(sch_mixed.analytic_residual, 1e-13)
        assert sch_mixed.finite_difference_residual is not None
        self.assertLess(sch_mixed.finite_difference_residual, 1e-7)

        # 4. Null-kappa and null-facet simplices raise clear ValueError
        with self.assertRaisesRegex(ValueError, "kappa != 0"):
            reference_spacetime_four_simplex(0.0).schlafli_variation()
        with self.assertRaisesRegex(ValueError, "non-null"):
            null_facet_lorentzian_four_simplex().schlafli_variation()

    def test_lorentzian_simplex_round_trip_and_null_and_galilean_factories(self):
        lor = reference_spacetime_four_simplex(-1.0).to_lorentzian_simplex()
        self.assertIsInstance(lor, LorentzianSimplex)
        lifted = SpacetimeFourSimplex.from_lorentzian_simplex(lor)
        self.assertAlmostEqual(lifted.kappa, -1.0)
        for edge, sq in lor.edge_squares.items():
            self.assertAlmostEqual(lifted.edge_squares[edge], sq, places=12)

        # Non-unit kappa < 0 rescales c_0 cleanly into Minkowski (+---)
        lor_scaled = reference_spacetime_four_simplex(-0.4).to_lorentzian_simplex()
        sim_scaled = reference_spacetime_four_simplex(-0.4)
        for edge, sq in sim_scaled.edge_squares.items():
            self.assertAlmostEqual(lor_scaled.edge_squared(*edge), sq, places=12)

        with self.assertRaisesRegex(ValueError, "kappa < 0"):
            reference_spacetime_four_simplex(1.0).to_lorentzian_simplex()

        # Null-facet Lorentzian factory
        nf = null_facet_lorentzian_four_simplex()
        self.assertEqual(sum(f.causal_type is TetrahedronCausalType.NULL for f in nf.facets), 1)
        self.assertEqual(sum(d.kind == "null" for d in nf.dihedrals), 4)
        self.assertLess(nf.ftgc_volume_residual([0.3, -0.4, 0.5, -0.6]), 1e-13)
        self.assertEqual(sum(t.causal_type is None for t in nf.triangles), 2)
        self.assertTrue(all(t.bargmann_null_area > 0.0 for t in nf.triangles if t.causal_type is None))

        # Galilean mixed-facet factory (both spacelike and null facets + spatial-elliptic dihedrals)
        gal = galilean_mixed_facet_four_simplex()
        self.assertIs(gal.causal_type, FourSimplexCausalType.GALILEAN_NULL)
        self.assertEqual(sum(f.causal_type is TetrahedronCausalType.SPACELIKE for f in gal.facets), 2)
        self.assertEqual(sum(f.causal_type is TetrahedronCausalType.NULL for f in gal.facets), 3)
        self.assertEqual(sum(d.kind == "spatial-elliptic" for d in gal.dihedrals), 3)
        for d_rec in gal.dihedrals:
            if d_rec.kind == "spatial-elliptic":
                self.assertIsNotNone(d_rec.interior_angle)

    def test_contraction_scan_scales_as_inverse_c_squared(self):
        for sign in (-1, 1):
            report = scan_four_simplex_contraction(sign=sign)
            self.assertEqual(report.sign, sign)
            self.assertEqual(len(report.points), 4)
            self.assertAlmostEqual(report.fitted_rotor_slope, -2.0, delta=0.05)
            self.assertAlmostEqual(report.fitted_bivector_slope, -2.0, delta=0.05)
            self.assertAlmostEqual(report.fitted_trivector_slope, -2.0, delta=0.05)


class SpacetimeFourSimplexBoundaryAndAlgebraTests(unittest.TestCase):
    def test_coherent_boundary_assembly_across_all_three_geometries_and_null_facet(self):
        for kappa in (1.0, 0.4, 0.0, -0.4, -1.0):
            sim = reference_spacetime_four_simplex(kappa)
            bnd = four_simplex_coherent_boundary(sim)
            self.assertEqual(len(bnd.boundary_tetrahedra), 5)
            self.assertEqual(len(bnd.coherent_reports), 5)
            self.assertEqual(len(bnd.shared_triangle_area_residuals), 10)
            self.assertTrue(bnd.shared_labels_consistent)
            self.assertEqual(bnd.facet_incidence_signs, (1, -1, 1, -1, 1))
            self.assertLess(bnd.boundary_of_boundary_cancellation_residual, 1e-13)
            self.assertLess(bnd.max_area_matching_residual, 1e-11)
            self.assertLess(bnd.max_area_squared_matching_residual, 1e-12)
            self.assertLess(bnd.max_cw_constraint_residual, 1e-12)
            self.assertIs(bnd.cw_harmonic_evidence, EvidenceTier.EXACT)
            if kappa > 0.0:
                self.assertTrue(bnd.unitary_complete)
                self.assertEqual(bnd.available_unitary_facets, (0, 1, 2, 3, 4))
                self.assertEqual(bnd.unavailable_unitary_facets, {})
                self.assertIs(bnd.evidence, EvidenceTier.EXACT)
            elif kappa < 0.0:
                # Reference Lorentzian simplex has 4 timelike facets containing timelike faces
                # whose continuous-series unitary intertwiners are not implemented yet -> OPEN.
                self.assertFalse(bnd.unitary_complete)
                self.assertEqual(len(bnd.unavailable_unitary_facets), 4)
                self.assertIs(bnd.evidence, EvidenceTier.OPEN)

        # Complete controlled-truncation unitary boundary on mixed_causal_reference_simplex
        # (1 spacelike-faced timelike SU(1,1) facet + 4 spacelike SU(2) facets).
        bnd_mixed = four_simplex_coherent_boundary(
            timelike_foam.mixed_causal_reference_simplex(),
            spins=1,
            k_labels=2.0,
        )
        self.assertTrue(bnd_mixed.unitary_complete)
        self.assertEqual(bnd_mixed.available_unitary_facets, (0, 1, 2, 3, 4))
        self.assertEqual(bnd_mixed.unavailable_unitary_facets, {})
        self.assertIs(bnd_mixed.cw_harmonic_evidence, EvidenceTier.EXACT)
        self.assertIs(bnd_mixed.evidence, EvidenceTier.TRUNCATED)

        # Directly accepts LorentzianSimplex too
        lor = reference_spacetime_four_simplex(-1.0).to_lorentzian_simplex()
        bnd_lor = four_simplex_coherent_boundary(lor)
        self.assertLess(bnd_lor.max_area_matching_residual, 1e-11)
        self.assertLess(bnd_lor.boundary_of_boundary_cancellation_residual, 1e-13)

        # Galilean mixed-facet (2 spacelike + 3 null rigid-triangle boundary tetrahedra)
        bnd_gal = four_simplex_coherent_boundary(galilean_mixed_facet_four_simplex())
        self.assertEqual(
            sum(t.causal_type is TetrahedronCausalType.NULL for t in bnd_gal.boundary_tetrahedra),
            3,
        )
        self.assertTrue(bnd_gal.unitary_complete)
        self.assertIs(bnd_gal.evidence, EvidenceTier.EXACT)
        self.assertLess(bnd_gal.max_area_matching_residual, 1e-11)
        self.assertLess(bnd_gal.max_cw_constraint_residual, 1e-12)

        # Null-facet Lorentzian 4-simplex (4 timelike facets lack unitary continuous/null-face
        # intertwiners -> CW harmonic closure is EXACT, overall unitary boundary is OPEN).
        bnd_nf = four_simplex_coherent_boundary(null_facet_lorentzian_four_simplex())
        self.assertEqual(
            sum(t.causal_type is TetrahedronCausalType.NULL for t in bnd_nf.boundary_tetrahedra),
            1,
        )
        self.assertLess(bnd_nf.max_area_squared_matching_residual, 1e-12)
        self.assertLess(bnd_nf.max_cw_constraint_residual, 1e-12)
        self.assertLess(bnd_nf.boundary_of_boundary_cancellation_residual, 1e-13)
        self.assertIs(bnd_nf.cw_harmonic_evidence, EvidenceTier.EXACT)
        self.assertFalse(bnd_nf.unitary_complete)
        self.assertEqual(len(bnd_nf.unavailable_unitary_facets), 4)
        self.assertIs(bnd_nf.evidence, EvidenceTier.OPEN)

    def test_global_triangle_quantum_labels_and_rejection_of_inconsistent_local_tuples(self):
        reg = regular_euclidean_four_simplex(1.0)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            four_simplex_coherent_boundary(reg, spins=(1, 1, 2, 2))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            four_simplex_coherent_boundary(reg, k_labels=(1.5, 1.5, 2.5, 2.5))
        with self.assertRaises(TypeError):
            four_simplex_coherent_boundary(reg, spins=True)  # type: ignore[arg-type]

        # Global inhomogeneous 10-triangle assignment (3 triangles on edge (0,1) get spin 2; rest spin 1)
        global_spins = {
            t.vertices: (2 if (0 in t.vertices and 1 in t.vertices) else 1)
            for t in reg.triangles
        }
        bnd = four_simplex_coherent_boundary(reg, triangle_spins=global_spins)
        self.assertTrue(bnd.shared_labels_consistent)
        self.assertEqual(bnd.shared_triangle_spins, global_spins)
        self.assertIs(bnd.evidence, EvidenceTier.EXACT)
        self.assertLess(bnd.max_cw_constraint_residual, 1e-12)

        # Incomplete 10-triangle map must raise
        incomplete = dict(list(global_spins.items())[:9])
        with self.assertRaisesRegex(ValueError, "10 simplex triangles"):
            four_simplex_coherent_boundary(reg, triangle_spins=incomplete)

    def test_scale_invariance_and_near_null_kappa_consistency(self):
        # P1-2: Scale sweeps must preserve all causal classifications, dihedrals, and Schlafli
        reg = regular_euclidean_four_simplex(1.0)
        base_scale = reg.schlafli_variation().residual_scale
        for scale in (1e-9, 1e-6, 1e-4, 1e-3, 1.0, 1e4, 1e9):
            reg_s = SpacetimeFourSimplex.from_coordinates(reg.coordinates * scale, kappa=1.0)
            self.assertTrue(all(t.causal_type is FaceCausalType.SPACELIKE for t in reg_s.triangles))
            for d_rec in reg_s.dihedrals:
                self.assertEqual(d_rec.kind, "elliptic")
                assert d_rec.interior_angle is not None
                self.assertAlmostEqual(d_rec.interior_angle, acos(0.25), places=12)
            sch_s = reg_s.schlafli_variation()
            self.assertEqual(sch_s.finite_difference_status, "complete")
            # Absolute residuals carry units of area; the relative residual is unit-free.
            self.assertAlmostEqual(sch_s.residual_scale / (base_scale * scale**2), 1.0, places=9)
            self.assertLess(sch_s.relative_analytic_residual, 1e-13)
            assert sch_s.relative_finite_difference_residual is not None
            self.assertLess(sch_s.relative_finite_difference_residual, 1e-7)

        ref_l = reference_spacetime_four_simplex(-1.0)
        base_kinds = [d.kind for d in ref_l.dihedrals]
        base_vals = [d.value for d in ref_l.dihedrals]
        for scale in (1e-9, 1e-6, 1e-4, 1e-3, 1e3, 1e9):
            scaled_l = SpacetimeFourSimplex.from_coordinates(ref_l.coordinates * scale, kappa=-1.0)
            self.assertEqual([d.kind for d in scaled_l.dihedrals], base_kinds)
            for d_rec, v0 in zip(scaled_l.dihedrals, base_vals, strict=True):
                self.assertAlmostEqual(d_rec.value, v0, places=11)
            self.assertLess(scaled_l.schlafli_variation().relative_analytic_residual, 1e-13)
            self.assertAlmostEqual(scaled_l.edge_gram_resolution, ref_l.edge_gram_resolution, places=12)

        # P1-3: Exact-sign near-null kappa consistency and explicit rejection of unresolved Gram matrices
        for kappa in (1e-13, 1e-11):
            r_near = regular_euclidean_four_simplex(kappa)
            self.assertIs(r_near.causal_type, FourSimplexCausalType.EUCLIDEAN)
            self.assertEqual(r_near.edge_gram_inertia, (0, 4, 0))
            g_mat = np.diag([-kappa, -1.0, -1.0, -1.0])
            for facet in r_near.facets:
                assert facet.outward_normal is not None
                self.assertAlmostEqual(float(facet.outward_normal @ g_mat @ facet.outward_normal), -1.0, places=12)
            for d_rec in r_near.dihedrals:
                self.assertEqual(d_rec.kind, "elliptic")
                assert d_rec.interior_angle is not None
                self.assertAlmostEqual(d_rec.interior_angle, acos(0.25), places=12)
            rec = SpacetimeFourSimplex.from_edge_squares(r_near.labels, r_near.edge_squares, kappa=kappa)
            self.assertIs(rec.causal_type, FourSimplexCausalType.EUCLIDEAN)
            self.assertLess(rec.schlafli_variation().analytic_residual, 1e-13)

            ref_near = reference_spacetime_four_simplex(kappa)
            self.assertIs(ref_near.causal_type, FourSimplexCausalType.EUCLIDEAN)
            self.assertEqual(ref_near.edge_gram_inertia, (0, 4, 0))
            # Coordinates represent it exactly; ten edge squares cannot at tolerance 1e-10.
            self.assertLess(ref_near.edge_gram_resolution, 1e-10)
            with self.assertRaisesRegex(ValueError, "unresolved.*resolution"):
                SpacetimeFourSimplex.from_edge_squares(ref_near.labels, ref_near.edge_squares, kappa=kappa)

        ref_neg = reference_spacetime_four_simplex(-1e-11)
        self.assertIs(ref_neg.causal_type, FourSimplexCausalType.LORENTZIAN)
        self.assertEqual(ref_neg.edge_gram_inertia, (1, 3, 0))
        with self.assertRaisesRegex(ValueError, "unresolved"):
            SpacetimeFourSimplex.from_edge_squares(ref_neg.labels, ref_neg.edge_squares, kappa=-1e-11)

    def test_edge_square_round_trip_contract_matches_edge_gram_resolution(self):
        # from_edge_squares(sim.edge_squares, tolerance=t) succeeds exactly when
        # sim.edge_gram_resolution > t, across signs, scales and near-null kappa.
        rng = np.random.default_rng(20261204)
        cases = []
        for kappa in (1.0, -1.0, 0.37, -2.5, 0.0):
            for _ in range(6):
                coords = rng.normal(size=(5, 4))
                for scale in (1e-6, 1.0, 1e6):
                    cases.append((coords * scale, kappa))
        for kappa in (1e-6, -1e-6, 1e-9, -1e-9, 1e-11, -1e-11, 1e-13, -1e-13):
            cases.append((reference_spacetime_four_simplex(-1.0).coordinates, kappa))
        accepted = rejected = 0
        for coords, kappa in cases:
            sim = SpacetimeFourSimplex.from_coordinates(coords, kappa=kappa)
            resolution = sim.edge_gram_resolution
            norm = max(abs(v) for v in sim.edge_squares.values())
            for tol in (1e-10, 1e-13):
                if 0.1 * tol < resolution < 10.0 * tol:
                    continue  # within rounding of the threshold
                if resolution > tol:
                    rec = SpacetimeFourSimplex.from_edge_squares(sim.labels, sim.edge_squares, kappa=kappa, tolerance=tol)
                    for edge, square in sim.edge_squares.items():
                        self.assertAlmostEqual(rec.edge_squares[edge] / norm, square / norm, places=9)
                    accepted += 1
                else:
                    with self.assertRaisesRegex(ValueError, "resolution"):
                        SpacetimeFourSimplex.from_edge_squares(sim.labels, sim.edge_squares, kappa=kappa, tolerance=tol)
                    rejected += 1
        self.assertGreater(accepted, 150)
        self.assertGreaterEqual(rejected, 4)

    def test_carroll_shear_orientation_invariance_and_schlafli_branch_guard(self):
        # P2-1: Carroll shears t -> t + v x must preserve every kappa=0 facet's radical/spatial outward normal
        for sim in (reference_spacetime_four_simplex(0.0), galilean_mixed_facet_four_simplex()):
            for plane in ("01", "02", "03"):
                sheared = sim.apply_rotor(plane, 1.0)
                for f0, fs in zip(sim.facets, sheared.facets, strict=True):
                    assert f0.outward_normal is not None and fs.outward_normal is not None
                    self.assertLess(float(np.linalg.norm(f0.outward_normal - fs.outward_normal)), 1e-12)
                    # Outward affine conormal obeys alpha(x_opp - x_0) < 0
                    opp_idx = sheared.labels.index(fs.opposite_vertex)
                    v0_idx = sheared.labels.index(fs.vertices[0])
                    self.assertLess(
                        float(fs.outward_conormal @ (sheared.coordinates[opp_idx] - sheared.coordinates[v0_idx])),
                        0.0,
                    )

        # P2-4: Schlafli FD must never return a partial sum when an endpoint crosses a null facet/branch
        nf = null_facet_lorentzian_four_simplex()
        shift = np.zeros((5, 4), dtype=float)
        shift[1, 0] = 1e-4
        near_nf = SpacetimeFourSimplex.from_coordinates(nf.coordinates + shift, kappa=-1.0)
        pert_to_null = nf.coordinates - near_nf.coordinates
        sch_cross = near_nf.schlafli_variation(pert_to_null, fd_step=1.0)
        self.assertLess(sch_cross.analytic_residual, 1e-11)
        self.assertIsNone(sch_cross.finite_difference_residual)
        self.assertEqual(sch_cross.finite_difference_status, "branch-crossed")

        sch_disabled = near_nf.schlafli_variation(pert_to_null, fd_step=0.0)
        self.assertIsNone(sch_disabled.finite_difference_residual)
        self.assertEqual(sch_disabled.finite_difference_status, "disabled")

    def test_affine_conormal_source_splits_at_kappa_zero(self):
        # kappa != 0 reads the conormal off the facet 3-blade (no sqrt|kappa| scale mixing);
        # kappa = 0 keeps the SVD null covector so the intrinsic Carroll path is unchanged.
        coords = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.13, 1.0, 0.1, -0.2],
                [-0.07, 0.2, 1.1, 0.3],
                [0.11, -0.1, 0.25, 0.9],
                [0.05, 0.35, 0.4, 0.45],
            ]
        )
        for kappa in (1.0, 1.0 / 256.0, 0.0, -1.0 / 256.0, -1.0):
            sim = SpacetimeFourSimplex.from_coordinates(coords, kappa=kappa)
            for facet in sim.facets:
                idxs = [i for i in range(5) if i != facet.index]
                if kappa == 0.0:
                    expected = np.linalg.svd(coords[idxs[1:]] - coords[idxs[0]])[2][-1]
                else:
                    blade = facet.trivector
                    expected = np.array([blade[14], -blade[13], blade[11], -blade[7]])
                expected = expected / float(np.linalg.norm(expected))
                if float(expected @ (coords[facet.index] - coords[idxs[0]])) > 0.0:
                    expected = -expected
                np.testing.assert_array_equal(facet.outward_conormal, expected)

    def test_4d_cw_algebra_both_casimirs_bargmann_lift_and_five_facet_closure(self):
        for kappa in (1.0, 0.0, -1.0):
            for bargmann in (False, True):
                cw = FourSimplexCWAlgebra.create(kappa, include_bargmann_partner=bargmann)
                residuals = cw.algebra_residuals()
                for name, val in residuals.items():
                    self.assertLess(val, 1e-12, msg=f"kappa={kappa}, bargmann={bargmann}, {name}={val}")
                self.assertGreater(cw.total_casimir_2.norm(), 0.1)
                if bargmann:
                    self.assertIsNotNone(cw.clifford_normal)
                    self.assertIn("normal_stabilized", residuals)
                    self.assertIn("normal_square", residuals)
                else:
                    self.assertIsNone(cw.clifford_normal)

            five = FourSimplexFiveFacetCW.create(kappa)
            closure_res = five.closure_algebra_residuals()
            for name, val in closure_res.items():
                self.assertLess(val, 1e-12, msg=f"5-facet kappa={kappa}, {name}={val}")

    def test_k5_matter_probe_massive_massless_and_bipartite_reflection_positivity(self):
        expected_kinds = {1.0: "elliptic", 0.0: "parabolic", -1.0: "hyperbolic"}
        for kappa, expected_kind in expected_kinds.items():
            sim = reference_spacetime_four_simplex(kappa)
            probe = four_simplex_matter_probe(sim)
            self.assertEqual(probe.holonomy_kind, expected_kind)
            self.assertLess(probe.spin_lift_residual, 1e-12)
            self.assertGreater(probe.metric_defect, 0.0)
            self.assertIsNotNone(probe.graph_determinant_ratio)
            self.assertIsNotNone(probe.focusing)
            self.assertIsNotNone(probe.gaussian_state)
            assert probe.focusing is not None and probe.gaussian_state is not None
            assert probe.graph_determinant_ratio is not None
            self.assertTrue(probe.focusing.admissible)
            self.assertEqual(probe.focusing.morse_index, 0)
            self.assertTrue(probe.gaussian_state.is_positive_state)
            self.assertIs(probe.evidence, EvidenceTier.MODEL)
            if kappa == 0.0:
                self.assertLess(abs(probe.spectral_obstruction), 1e-12)
                self.assertAlmostEqual(abs(probe.graph_determinant_ratio - 1.0), 0.0, places=12)

            # P2-5: Massless K_5 probe must never raise ZeroDivisionError or Cholesky failure
            mp0 = four_simplex_matter_probe(sim, mass=0.0)
            self.assertIsNone(mp0.graph_determinant_ratio)
            self.assertLess(mp0.flat_min_singular_value, 1e-12)
            if kappa == 0.0:
                self.assertLess(mp0.curved_min_singular_value, 1e-12)
                self.assertIsNone(mp0.focusing)
            else:
                self.assertGreater(mp0.curved_min_singular_value, 1e-3)
                self.assertIsNotNone(mp0.focusing)

        rp_pi = four_simplex_bipartite_reflection()
        self.assertTrue(rp_pi.reflection_positive)
        rp_zero_even = four_simplex_bipartite_reflection(t_cross_02=1.0, t_cross_13=1.0, even_only=True)
        self.assertFalse(rp_zero_even.reflection_positive)

    def test_validation_guards_and_top_level_exports(self):
        with self.assertRaises(ValueError):
            SpacetimeFourSimplex.from_coordinates(np.zeros((5, 4)), kappa=-1.0)
        with self.assertRaises(ValueError):
            SpacetimeFourSimplex.from_coordinates(np.eye(4), kappa=-1.0)
        with self.assertRaises(ValueError):
            regular_euclidean_four_simplex(-1.0)
        with self.assertRaises(ValueError):
            reference_spacetime_four_simplex(1.0).apply_rotor("99", 0.1)
        with self.assertRaises(ValueError):
            scan_four_simplex_contraction(sign=0)
        with self.assertRaises(ValueError):
            FourSimplexCWAlgebra.create(float("inf"))

        expected_exports = (
            "DihedralAngle",
            "FourSimplexCWAlgebra",
            "FourSimplexCausalType",
            "FourSimplexCoherentBoundaryReport",
            "FourSimplexContractionPoint",
            "FourSimplexContractionReport",
            "FourSimplexFacet",
            "FourSimplexFiveFacetCW",
            "FourSimplexHingeDihedral",
            "FourSimplexMatterProbe",
            "FourSimplexSchlafliReport",
            "FourSimplexTriangle",
            "FourSimplexWickReport",
            "SpacetimeFourSimplex",
            "TriangleGeometry",
            "four_simplex_bipartite_reflection",
            "four_simplex_causal_type_from_kappa",
            "four_simplex_coherent_boundary",
            "four_simplex_matter_probe",
            "galilean_mixed_facet_four_simplex",
            "null_facet_lorentzian_four_simplex",
            "reference_spacetime_four_simplex",
            "regular_euclidean_four_simplex",
            "scan_four_simplex_contraction",
        )
        for name in expected_exports:
            self.assertIn(name, timelike_foam.__all__)
            self.assertTrue(hasattr(timelike_foam, name))

        # FaceCausalType used via triangles
        euc = regular_euclidean_four_simplex(1.0)
        self.assertTrue(all(t.causal_type is FaceCausalType.SPACELIKE for t in euc.triangles))


if __name__ == "__main__":
    unittest.main()
