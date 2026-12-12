"""Tests for general finite-complex three-geometry Regge and intrinsic Carroll bulk engine."""

from __future__ import annotations

import math
import unittest

import numpy as np

from timelike_foam.bulk_geometry import (
    BulkComplexGeometry,
    BulkDomainError,
    CarrollBulkGeometry,
    CarrollReggeContractionReport,
    _is_lorentzian_time_flipped,
    _prepare_carroll_context,
    _reconstruct_simplex_from_clock_squares,
    _SpatialClockBasis,
    carroll_vacuum_hessian,
    complex_vacuum_hessian,
    evaluate_carroll_bulk_regge,
    evaluate_complex_regge,
    reconstruct_simplex_orthochronous,
    verify_carroll_regge_contraction,
    verify_complex_domain,
)
from timelike_foam.bulk_regge import (
    BulkDomainError as ReggeBulkDomainError,
)
from timelike_foam.bulk_regge import (
    bulk_vacuum_hessian,
    evaluate_bulk_regge,
    flat_radial_squares,
    regular_bulk_boundary,
)
from timelike_foam.conventions import EvidenceTier, FaceCausalType
from timelike_foam.simplicial_complex import (
    SimplicialFourComplex,
    asymmetric_one_to_five_coordinates,
    carroll_connected_coordinates,
    mixed_causal_lorentzian_coordinates,
    nested_subdivision_complex,
    one_to_five_complex,
    pachner_two_to_four_complex,
    refinement_ladder,
    regular_one_to_five_coordinates,
)
from timelike_foam.spacetime_four_simplex import SpacetimeFourSimplex


class BulkGeometryTests(unittest.TestCase):
    def test_pr18_equivalence_and_exception_reuse(self) -> None:
        self.assertIs(BulkDomainError, ReggeBulkDomainError)

        boundary = regular_bulk_boundary()
        s0 = flat_radial_squares(boundary)
        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()

        flat_eval = evaluate_complex_regge(c15, coords, kappa=1.0)
        self.assertIsInstance(flat_eval, BulkComplexGeometry)
        self.assertIs(flat_eval.evidence, EvidenceTier.EXACT)
        self.assertAlmostEqual(flat_eval.action, 0.0, places=13)
        self.assertAlmostEqual(flat_eval.raw_hs_action, 0.0, places=13)
        np.testing.assert_allclose(flat_eval.hinge_deficits, 0.0, atol=1e-13)
        np.testing.assert_allclose(flat_eval.boundary_turning_angles, 0.0, atol=1e-13)
        np.testing.assert_allclose(flat_eval.gradient, 0.0, atol=1e-12)

        for delta in (np.zeros(5), np.array([0.001, -0.002, 0.0015, -0.0005, 0.0002])):
            s_test = s0 + delta
            pr18 = evaluate_bulk_regge(boundary, s_test)
            ours = evaluate_complex_regge(c15, coords, s_test, kappa=1.0)
            self.assertAlmostEqual(ours.unsubtracted_action, pr18.action, places=13)
            np.testing.assert_allclose(ours.hinge_areas, pr18.areas, atol=1e-13)
            np.testing.assert_allclose(ours.hinge_deficits, pr18.deficits, atol=1e-13)
            np.testing.assert_allclose(ours.gradient, pr18.gradient, atol=1e-13)

        h_pr18 = bulk_vacuum_hessian(boundary, s0)
        h_ours = complex_vacuum_hessian(c15, coords, kappa=1.0)
        np.testing.assert_allclose(h_ours, h_pr18, atol=1e-7)

        # Flat interior barycentric gauge family leaves unsubtracted action invariant
        coords_shifted = regular_one_to_five_coordinates(barycentric=[0.18, 0.21, 0.19, 0.23, 0.19])
        ev_shifted = evaluate_complex_regge(c15, coords_shifted, kappa=1.0)
        self.assertAlmostEqual(ev_shifted.unsubtracted_action, flat_eval.unsubtracted_action, places=11)
        self.assertAlmostEqual(ev_shifted.action, 0.0, places=13)

    def test_flat_vacuums_across_three_regimes_and_complexes(self) -> None:
        ladder = refinement_ladder()
        c24 = pachner_two_to_four_complex()
        complexes = (*ladder, c24)

        for cpx in complexes:
            cc = carroll_connected_coordinates(cpx)
            is_nested = len(cpx.simplices) > 5
            for kappa in (1.0, 0.25, 1.0 / 1024.0, -1.0, -0.25, -1.0 / 1024.0):
                with self.subTest(complex=cpx.name, kappa=kappa):
                    ev = evaluate_complex_regge(cpx, cc, kappa=kappa)
                    # Near kappa -> 0, Gram eigenvalues scale as O(|kappa|) so eigh loses
                    # ~1.5-2 digits across BLAS/libm builds (observed up to 7.5e-12 on CI).
                    if abs(kappa) < 1e-2:
                        tol_def = 1e-10 if is_nested else 2e-11
                        tol_grad = 1e-9 if is_nested else 2e-10
                    else:
                        tol_def = 2e-11 if is_nested else 5e-12
                        tol_grad = 2e-10 if is_nested else 5e-11
                    self.assertLess(float(np.max(np.abs(ev.hinge_deficits))), tol_def)
                    self.assertLess(float(np.max(np.abs(ev.boundary_turning_angles))), tol_def)
                    self.assertAlmostEqual(ev.action, 0.0, places=12)
                    self.assertLess(float(np.max(np.abs(ev.gradient))), tol_grad)
                    self.assertTrue(all(t is FaceCausalType.SPACELIKE for t in ev.hinge_causal_types))

            ev0 = evaluate_carroll_bulk_regge(cpx, cc)
            self.assertIsInstance(ev0, CarrollBulkGeometry)
            self.assertIs(ev0.evidence, EvidenceTier.EXACT)
            self.assertLess(float(np.max(np.abs(ev0.hinge_carroll_deficits))), 1e-12)
            self.assertLess(ev0.leading_carroll_schlafli_residual, 1e-12)
            self.assertEqual(ev0.action, 0.0)
            self.assertEqual(ev0.raw_carroll_action, 0.0)
            self.assertLess(float(np.max(np.abs(ev0.gradient))), 1e-12)

        # Explicit zero pi-cancellation check: flat deficits and turning angles stay at the
        # round-off floor even at kappa = +1/1024 across BLAS/libm builds.
        c15 = one_to_five_complex()
        for cpx, pts in (
            (c15, regular_one_to_five_coordinates()),
            (c15, carroll_connected_coordinates(c15, clock_scale=1.0)),
            (c24, carroll_connected_coordinates(c24)),
        ):
            ev_small = evaluate_complex_regge(cpx, pts, kappa=1.0 / 1024.0)
            self.assertLess(float(np.max(np.abs(ev_small.hinge_deficits))), 2e-11)
            self.assertLess(float(np.max(np.abs(ev_small.boundary_turning_angles))), 2e-11)

    def test_off_flat_schlafli_gradients_across_regimes_and_mixed_causal_hinges(self) -> None:
        # 1. Asymmetric Euclidean 1-to-5
        c15 = one_to_five_complex()
        asym = asymmetric_one_to_five_coordinates()
        s_asym = c15.flat_interior_edge_squares(asym, 1.0)
        delta_asym = np.array([0.002, -0.0015, 0.001, -0.0005, 0.0008])
        ev_asym = evaluate_complex_regge(c15, asym, s_asym + delta_asym, kappa=1.0)
        self.assertGreater(float(np.linalg.norm(ev_asym.hinge_deficits)), 1e-3)
        step = 1e-6
        fd_asym = np.array(
            [
                (
                    evaluate_complex_regge(c15, asym, s_asym + delta_asym + step * v, kappa=1.0).action
                    - evaluate_complex_regge(c15, asym, s_asym + delta_asym - step * v, kappa=1.0).action
                )
                / (2.0 * step)
                for v in np.eye(5)
            ]
        )
        np.testing.assert_allclose(ev_asym.gradient, fd_asym, atol=1e-7)

        # 2. Mixed-causal Lorentzian (both timelike AND spacelike hinges!) on 1-to-5 and 2-to-4
        rng = np.random.default_rng(2026)
        for kind, cpx in (("1-to-5", c15), ("2-to-4", pachner_two_to_four_complex())):
            mc = mixed_causal_lorentzian_coordinates(kind)
            flat_ev = evaluate_complex_regge(cpx, mc, kappa=-1.0)
            self.assertLess(float(np.max(np.abs(flat_ev.hinge_deficits))), 1e-13)
            self.assertAlmostEqual(flat_ev.action, 0.0, places=13)
            if kind == "1-to-5":
                self.assertIn(FaceCausalType.SPACELIKE, flat_ev.hinge_causal_types)
                self.assertIn(FaceCausalType.TIMELIKE, flat_ev.hinge_causal_types)

            s_mc = cpx.flat_interior_edge_squares(mc, -1.0)
            delta = rng.uniform(-0.002, 0.002, size=len(s_mc))
            ev_off = evaluate_complex_regge(cpx, mc, s_mc + delta, kappa=-1.0)
            self.assertGreater(float(np.linalg.norm(ev_off.hinge_deficits)), 1e-4)
            fd_mc = np.array(
                [
                    (
                        evaluate_complex_regge(cpx, mc, s_mc + delta + step * v, kappa=-1.0).action
                        - evaluate_complex_regge(cpx, mc, s_mc + delta - step * v, kappa=-1.0).action
                    )
                    / (2.0 * step)
                    for v in np.eye(len(s_mc))
                ]
            )
            np.testing.assert_allclose(ev_off.gradient, fd_mc, atol=1e-7)

        # 3. Off-flat 1-to-9 Euclidean and Lorentzian
        c19 = nested_subdivision_complex((0,))
        cc19 = carroll_connected_coordinates(c19)
        for k_val in (1.0, -1.0):
            s19 = c19.flat_interior_edge_squares(cc19, k_val)
            d19 = np.zeros_like(s19)
            d19[:5] = 5e-5
            d19[5:] = -2e-5
            ev19 = evaluate_complex_regge(c19, cc19, s19 + d19, kappa=k_val)
            fd19 = np.array(
                [
                    (
                        evaluate_complex_regge(c19, cc19, s19 + d19 + step * v, kappa=k_val).action
                        - evaluate_complex_regge(c19, cc19, s19 + d19 - step * v, kappa=k_val).action
                    )
                    / (2.0 * step)
                    for v in np.eye(len(s19))
                ]
            )
            np.testing.assert_allclose(ev19.gradient, fd19, atol=1e-7)

        # 4. Off-flat intrinsic Carroll (kappa = 0) exact path action vs gradient
        for cpx, scale_q in (
            (c15, 0.002),
            (pachner_two_to_four_complex(), 0.005),
            (c19, 5e-5),
            (nested_subdivision_complex((0, 1)), 5e-5),
        ):
            cc = carroll_connected_coordinates(cpx)
            q0 = cpx.flat_clock_squares(cc)
            dq = rng.uniform(-scale_q, scale_q, size=len(q0))
            ev0 = evaluate_carroll_bulk_regge(cpx, cc, q0 + dq)
            self.assertLess(ev0.leading_carroll_schlafli_residual, 1e-11)
            self.assertGreater(float(np.linalg.norm(ev0.hinge_carroll_deficits)), 1e-5)
            fd_step = 1e-6
            fd0 = np.array(
                [
                    (
                        evaluate_carroll_bulk_regge(cpx, cc, q0 + dq + fd_step * v).action
                        - evaluate_carroll_bulk_regge(cpx, cc, q0 + dq - fd_step * v).action
                    )
                    / (2.0 * fd_step)
                    for v in np.eye(len(q0))
                ]
            )
            np.testing.assert_allclose(ev0.gradient, fd0, atol=1e-6, rtol=1e-5)

        # 5. Non-contiguous vertex labels (e.g. Pachner subdivision with vertex 42)
        c_custom = SimplicialFourComplex(((0, 1, 2, 3, 4),), name="1-to-1").pachner_move_one_to_five(
            0, new_vertex=42
        )
        cc_custom = carroll_connected_coordinates(c_custom)
        ev_c = evaluate_complex_regge(c_custom, cc_custom, kappa=-0.25)
        self.assertLess(float(np.max(np.abs(ev_c.hinge_deficits))), 1e-12)
        ev_c0 = evaluate_carroll_bulk_regge(c_custom, cc_custom)
        self.assertLess(ev_c0.leading_carroll_schlafli_residual, 1e-12)

    def test_carroll_action_gradient_near_volume_collapse(self) -> None:
        # Approach the first simplex-collapse hyperplane along a radial ray.
        # A fixed-order quadrature formerly gave percent-level force errors.
        for cpx in (pachner_two_to_four_complex(), one_to_five_complex()):
            with self.subTest(complex=cpx.name):
                coords = carroll_connected_coordinates(cpx)
                _, caches, _, _, q0, *_ = _prepare_carroll_context(cpx, coords)
                direction = -q0 / np.linalg.norm(q0)
                cutoffs = []
                edge_index = {e: i for i, e in enumerate(cpx.interior_edges)}
                for cache in caches:
                    slope = sum(
                        -cache.w[i] * cache.w[j] * direction[edge_index[e]]
                        for i, j, e in cache.edge_pairs if e in edge_index
                    )
                    if slope < 0:
                        cutoffs.append(-cache.v_ref / slope)
                alpha = min(cutoffs)
                for margin in (1e-3, 1e-4, 1e-5):
                    q = q0 + alpha * (1.0 - margin) * direction
                    step = alpha * margin * 1e-3
                    ev = evaluate_carroll_bulk_regge(cpx, coords, q)
                    plus = evaluate_carroll_bulk_regge(cpx, coords, q + step * direction)
                    minus = evaluate_carroll_bulk_regge(cpx, coords, q - step * direction)
                    fd = (plus.action - minus.action) / (2 * step)
                    np.testing.assert_allclose(fd, ev.gradient @ direction, rtol=2e-6, atol=1e-7)

    def test_hessian_null_spaces_and_bulk_mode_sign_flip(self) -> None:
        for cpx, fd_reg, fd_car in (
            (one_to_five_complex(), 1e-6, 1e-5),
            (nested_subdivision_complex((0,)), 1e-7, 1e-7),
            (nested_subdivision_complex((0, 1)), 1e-7, 1e-7),
        ):
            cc = carroll_connected_coordinates(cpx)
            n_int_v = len(cpx.interior_vertices)
            n_gauge = 4 * n_int_v
            n_bulk = len(cpx.interior_edges) - n_gauge
            self.assertEqual(n_bulk, n_int_v)

            h_euc = complex_vacuum_hessian(cpx, cc, kappa=1.0, step=fd_reg)
            j_euc = cpx.vertex_displacement_jacobian(cc, 1.0)
            self.assertEqual(np.linalg.matrix_rank(j_euc), n_gauge)
            self.assertLess(
                float(np.linalg.norm(h_euc @ j_euc) / np.linalg.norm(h_euc)), 1e-6
            )
            eigs_euc = np.linalg.eigvalsh(h_euc)
            self.assertTrue(np.all(eigs_euc[:n_bulk] < -10.0))
            np.testing.assert_allclose(eigs_euc[n_bulk:], 0.0, atol=1e-4)

            h_lor = complex_vacuum_hessian(cpx, cc, kappa=-1.0, step=fd_reg)
            j_lor = cpx.vertex_displacement_jacobian(cc, -1.0)
            self.assertEqual(np.linalg.matrix_rank(j_lor), n_gauge)
            self.assertLess(
                float(np.linalg.norm(h_lor @ j_lor) / np.linalg.norm(h_lor)), 1e-6
            )
            eigs_lor = np.linalg.eigvalsh(h_lor)
            np.testing.assert_allclose(eigs_lor[:n_gauge], 0.0, atol=1e-4)
            self.assertTrue(np.all(eigs_lor[n_gauge:] > 10.0))

            h_car = carroll_vacuum_hessian(cpx, cc, step=fd_car)
            j_car = cpx.carroll_displacement_jacobian(cc)
            self.assertEqual(np.linalg.matrix_rank(j_car), n_gauge)
            self.assertLess(
                float(np.linalg.norm(h_car @ j_car) / np.linalg.norm(h_car)), 1e-6
            )
            eigs_car = np.linalg.eigvalsh(h_car)
            np.testing.assert_allclose(eigs_car[:n_gauge], 0.0, atol=1e-4)
            self.assertTrue(np.all(eigs_car[n_gauge:] > 10.0))

        # 2-to-4 has 0 interior vertices -> 0 gauge null modes, opposite Euclidean vs Lorentzian/Carroll sign
        c24 = pachner_two_to_four_complex()
        cc24 = carroll_connected_coordinates(c24)
        self.assertGreater(float(complex_vacuum_hessian(c24, cc24, kappa=1.0)[0, 0]), 1.0)
        self.assertLess(float(complex_vacuum_hessian(c24, cc24, kappa=-1.0)[0, 0]), -1.0)
        self.assertLess(float(carroll_vacuum_hessian(c24, cc24)[0, 0]), -1.0)

        # Mixed-causal Lorentzian 1-to-5 Hessian: 4 gauge null modes + 1 nonzero bulk mode
        c15 = one_to_five_complex()
        mc15 = mixed_causal_lorentzian_coordinates("1-to-5")
        h_mc = complex_vacuum_hessian(c15, mc15, kappa=-1.0)
        j_mc = c15.vertex_displacement_jacobian(mc15, -1.0)
        self.assertEqual(np.linalg.matrix_rank(j_mc), 4)
        self.assertLess(float(np.linalg.norm(h_mc @ j_mc)), 1e-6)
        eigs_mc = np.linalg.eigvalsh(h_mc)
        np.testing.assert_allclose(eigs_mc[:4], 0.0, atol=1e-6)
        self.assertGreater(float(eigs_mc[4]), 10.0)

    def test_lorentzian_orthochronous_flip_detection_and_reconstruction(self) -> None:
        c15 = one_to_five_complex()
        mc = mixed_causal_lorentzian_coordinates("1-to-5")
        ev = evaluate_complex_regge(c15, mc, kappa=-1.0)
        flip = np.diag([-1.0, -1.0, 1.0, 1.0])
        for rs, sim in zip(ev.reference_simplices, ev.simplices, strict=True):
            self.assertFalse(_is_lorentzian_time_flipped(rs, sim))
            flipped = SpacetimeFourSimplex.from_coordinates(
                sim.coordinates @ flip, kappa=-1.0, labels=sim.labels
            )
            self.assertTrue(_is_lorentzian_time_flipped(rs, flipped))
            rebuilt = reconstruct_simplex_orthochronous(
                sim.labels, sim.edge_squares, rs, kappa=-1.0
            )
            self.assertFalse(_is_lorentzian_time_flipped(rs, rebuilt))
            self.assertEqual(
                math.copysign(1.0, rebuilt.oriented_four_volume),
                math.copysign(1.0, rs.oriented_four_volume),
            )

        # All-5-timelike-facet simplex (boosted vs time-reversed)
        coords_5tl = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.8, 1.0, 0.0, 0.0],
                [-1.7, 0.0, 1.1, 0.0],
                [1.5, 0.0, 0.0, 1.2],
                [-1.4, -0.8, -0.8, -0.8],
            ],
            dtype=float,
        )
        s5 = SpacetimeFourSimplex.from_coordinates(coords_5tl, kappa=-1.0)
        boosted = s5.apply_rotor("01", 1.1)
        boosted_flipped = SpacetimeFourSimplex.from_coordinates(
            boosted.coordinates @ flip, kappa=-1.0, labels=s5.labels
        )
        self.assertFalse(_is_lorentzian_time_flipped(s5, boosted))
        self.assertTrue(_is_lorentzian_time_flipped(s5, boosted_flipped))

    def test_carroll_regge_contraction_order_c_minus_2_from_both_sides(self) -> None:
        c15 = one_to_five_complex()
        cc15 = carroll_connected_coordinates(c15)
        q0_15 = c15.flat_clock_squares(cc15)
        dq_15 = np.array([0.01, -0.008, 0.006, -0.004, 0.005])
        rep15 = verify_carroll_regge_contraction(c15, cc15, q0_15 + dq_15)
        self.assertIsInstance(rep15, CarrollReggeContractionReport)
        self.assertIs(rep15.evidence, EvidenceTier.EXACT)
        self.assertLess(rep15.carroll.leading_carroll_schlafli_residual, 1e-12)
        self.assertAlmostEqual(rep15.euclidean_action_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep15.euclidean_gradient_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep15.lorentzian_action_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep15.lorentzian_gradient_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep15.opposite_sign_action_ratio, -1.0, delta=0.05)
        self.assertLess(rep15.euclidean_points[-1].max_deficit_rescaled_residual, 1e-3)
        self.assertLess(rep15.lorentzian_points[-1].max_deficit_rescaled_residual, 1e-3)

        # 2-to-4 contraction from both sides
        c24 = pachner_two_to_four_complex()
        cc24 = carroll_connected_coordinates(c24)
        q0_24 = c24.flat_clock_squares(cc24)
        rep24 = verify_carroll_regge_contraction(c24, cc24, q0_24 + 0.01)
        self.assertAlmostEqual(rep24.euclidean_action_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep24.euclidean_gradient_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep24.lorentzian_action_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep24.lorentzian_gradient_slope, -2.0, delta=0.05)
        self.assertLess(rep24.opposite_sign_action_ratio, -0.5)

        # 1-to-9 contraction from both sides
        c19 = nested_subdivision_complex((0,))
        cc19 = carroll_connected_coordinates(c19)
        q0_19 = c19.flat_clock_squares(cc19)
        dq_19 = np.zeros_like(q0_19)
        dq_19[:5] = 0.0004
        dq_19[5:] = 0.0001
        rep19 = verify_carroll_regge_contraction(
            c19, cc19, q0_19 + dq_19, speeds=(2.0, 4.0, 8.0, 16.0)
        )
        self.assertAlmostEqual(rep19.euclidean_action_slope, -2.0, delta=0.08)
        self.assertAlmostEqual(rep19.euclidean_gradient_slope, -2.0, delta=0.05)
        self.assertAlmostEqual(rep19.lorentzian_action_slope, -2.0, delta=0.08)
        self.assertAlmostEqual(rep19.lorentzian_gradient_slope, -2.0, delta=0.05)

    def test_domain_and_input_validation_guards(self) -> None:
        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()

        # Non-Euclidean child height collapse raises BulkDomainError
        with self.assertRaises(BulkDomainError):
            evaluate_complex_regge(c15, coords, [-0.25] * 5, kappa=1.0)

        # Wrong Gram inertia for declared kappa raises BulkDomainError
        with self.assertRaises(BulkDomainError):
            evaluate_complex_regge(c15, coords, [+1.0] * 5, kappa=1.0)
        cc15 = carroll_connected_coordinates(c15)
        with self.assertRaises(BulkDomainError):
            evaluate_complex_regge(c15, cc15, [-20.0] * 5, kappa=-1.0)

        # Degenerate reference coordinates raise BulkDomainError
        with self.assertRaises(BulkDomainError):
            evaluate_complex_regge(c15, np.zeros((6, 4)), kappa=1.0)
        with self.assertRaises(BulkDomainError):
            evaluate_carroll_bulk_regge(c15, np.zeros((6, 4)))

        # Time-flipped spacelike facet in verify_complex_domain raises BulkDomainError
        cc15 = carroll_connected_coordinates(c15)
        ev_lor = evaluate_complex_regge(c15, cc15, kappa=-1.0)
        bad_sims = list(ev_lor.simplices)
        flip = np.diag([-1.0, -1.0, 1.0, 1.0])
        bad_sims[0] = SpacetimeFourSimplex.from_coordinates(
            bad_sims[0].coordinates @ flip, kappa=-1.0, labels=bad_sims[0].labels
        )
        with self.assertRaisesRegex(BulkDomainError, "flipped time orientation"):
            verify_complex_domain(
                c15, tuple(bad_sims), ev_lor.reference_simplices, ev_lor.edge_squares, kappa=-1.0
            )

        # Shared tetrahedron edge mismatch raises BulkDomainError
        bad_edge_sims = list(ev_lor.simplices)
        pts_bad = bad_edge_sims[0].coordinates.copy()
        pts_bad[0, 1] += 0.05
        bad_edge_sims[0] = SpacetimeFourSimplex.from_coordinates(
            pts_bad, kappa=-1.0, labels=bad_edge_sims[0].labels
        )
        with self.assertRaises(BulkDomainError):
            verify_complex_domain(
                c15,
                tuple(bad_edge_sims),
                ev_lor.reference_simplices,
                ev_lor.edge_squares,
                kappa=-1.0,
            )

        # Collapsed / inverted Carroll volume raises BulkDomainError
        q0 = c15.flat_clock_squares(cc15)
        with self.assertRaises(BulkDomainError):
            evaluate_carroll_bulk_regge(c15, cc15, q0 - 1.0)

        # Vertical null facet in Carroll reference raises BulkDomainError
        flat_clock_coords = cc15.copy()
        flat_clock_coords[:, 0] = 0.0
        with self.assertRaises(BulkDomainError):
            evaluate_carroll_bulk_regge(c15, flat_clock_coords)

        # Parameter / shape validation errors raise ValueError
        with self.assertRaises(ValueError):
            evaluate_complex_regge(c15, coords, kappa=0.0)
        with self.assertRaises(ValueError):
            evaluate_complex_regge(c15, coords, kappa=1.0, newton_constant=0.0)
        with self.assertRaises(ValueError):
            evaluate_complex_regge(c15, coords, [0.0, 1.0], kappa=1.0)
        with self.assertRaises(ValueError):
            evaluate_complex_regge(c15, np.zeros((5, 4)), kappa=1.0)
        with self.assertRaises(ValueError):
            evaluate_carroll_bulk_regge(c15, cc15, [0.0, 1.0])
        with self.assertRaises(ValueError):
            evaluate_carroll_bulk_regge(c15, cc15, newton_constant=-1.0)
        with self.assertRaises(ValueError):
            complex_vacuum_hessian(c15, coords, kappa=0.0)
        with self.assertRaises(ValueError):
            complex_vacuum_hessian(c15, coords, step=0.0)
        with self.assertRaises(ValueError):
            carroll_vacuum_hessian(c15, cc15, step=-1.0)
        with self.assertRaises(ValueError):
            verify_carroll_regge_contraction(c15, cc15, q0, speeds=(2.0,))

    def test_clock_sector_reconstruction_preserves_small_kappa_precision(self) -> None:
        """Clock-sector Schur reconstruction matches edge-square form and avoids c^2 FD noise."""
        c15 = one_to_five_complex()
        coords = carroll_connected_coordinates(c15)
        q_flat = c15.flat_clock_squares(coords)
        s_sp = c15.flat_interior_edge_squares(coords, 0.0)
        q_curv = q_flat + np.array([0.005, -0.003, 0.002, -0.002, 0.004])

        # Exact equivalence with edge-square reconstruction at moderate |kappa|
        for kappa in (0.25, -0.25, 1.0 / 16.0, -1.0 / 16.0):
            g_q = evaluate_complex_regge(c15, coords, q_curv, kappa=kappa, is_carroll_q=True)
            g_s = evaluate_complex_regge(
                c15, coords, s_sp - kappa * q_curv, kappa=kappa, is_carroll_q=False
            )
            np.testing.assert_allclose(g_q.hinge_areas, g_s.hinge_areas, rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(
                g_q.hinge_deficits, g_s.hinge_deficits, rtol=1e-9, atol=1e-12
            )
            np.testing.assert_allclose(g_q.gradient, g_s.gradient, rtol=1e-9, atol=1e-12)
            self.assertAlmostEqual(g_q.action, g_s.action, places=10)

        # At c = 16 (kappa = +/-1/256), 6th-order FD of eps/sqrt(|kappa|) stays
        # stable to < 1e-8 under halving the step (previously ~1e-7 noise).
        e0 = np.zeros_like(q_curv)
        e0[0] = 1.0
        h0 = 0.04 * float(np.median(np.abs(q_flat)))
        for kappa in (1.0 / 256.0, -1.0 / 256.0):
            sk = np.sqrt(abs(kappa))

            def rescaled_deficits(q_vec: np.ndarray, k_val: float = kappa, s_k: float = sk) -> np.ndarray:
                return (
                    evaluate_complex_regge(c15, coords, q_vec, kappa=k_val, is_carroll_q=True).hinge_deficits
                    / s_k
                )

            def fd6(h: float) -> np.ndarray:
                d1 = rescaled_deficits(q_curv + h * e0) - rescaled_deficits(q_curv - h * e0)
                d2 = rescaled_deficits(q_curv + 2.0 * h * e0) - rescaled_deficits(q_curv - 2.0 * h * e0)
                d3 = rescaled_deficits(q_curv + 3.0 * h * e0) - rescaled_deficits(q_curv - 3.0 * h * e0)
                return (45.0 * d1 - 9.0 * d2 + d3) / (60.0 * h)

            g_full = fd6(h0)
            g_half = fd6(0.5 * h0)
            self.assertLess(float(np.max(np.abs(g_full - g_half))), 1e-8)

        # Collapsed Euclidean clock height raises BulkDomainError explicitly
        with self.assertRaises(BulkDomainError):
            evaluate_complex_regge(c15, coords, q_flat - 1.0, kappa=1.0 / 256.0, is_carroll_q=True)

        # Wrong length with is_carroll_q=True raises ValueError naming the clock squares
        with self.assertRaisesRegex(ValueError, "clock squares q"):
            evaluate_complex_regge(c15, coords, [0.0, 1.0], kappa=1.0 / 256.0, is_carroll_q=True)

    def test_clock_sector_reconstruction_branches(self) -> None:
        """Clock-variable results keep q, and every reachable reconstruction branch is exercised."""
        c15 = one_to_five_complex()
        coords = carroll_connected_coordinates(c15)
        q_flat = c15.flat_clock_squares(coords)
        s_sp = c15.flat_interior_edge_squares(coords, 0.0)
        q_curv = q_flat + np.array([0.005, -0.003, 0.002, -0.002, 0.004])

        # The result keeps the clock squares passed in next to the formed edge squares
        g_q = evaluate_complex_regge(c15, coords, q_curv, kappa=-0.25, is_carroll_q=True)
        assert g_q.interior_clock_squares is not None
        np.testing.assert_array_equal(g_q.interior_clock_squares, q_curv)
        np.testing.assert_allclose(g_q.interior_edge_squares, s_sp + 0.25 * q_curv, rtol=1e-15, atol=0.0)
        self.assertEqual(g_q.clock_fallback_simplices, ())
        g_s = evaluate_complex_regge(c15, coords, g_q.interior_edge_squares, kappa=-0.25)
        self.assertIsNone(g_s.interior_clock_squares)
        self.assertEqual(g_s.clock_fallback_simplices, ())

        # kappa > 0: an indefinite spatial Schur block raises instead of falling back
        q_schur = q_flat + np.array([-0.0665, -0.048, -0.0517, 0.1015, -0.0628])
        with self.assertRaisesRegex(BulkDomainError, "spatial Schur block is not positive definite"):
            evaluate_complex_regge(c15, coords, q_schur, kappa=1.0, is_carroll_q=True)

        # kappa < 0: a simplex with a nonpositive clock height is rebuilt from
        # the formed edge squares, recorded, and matches the edge-square path
        q_fb = q_flat + np.array([0.0544, 0.0266, -0.0411, -0.1053, 0.0916])
        g_fb = evaluate_complex_regge(c15, coords, q_fb, kappa=-1.0, is_carroll_q=True)
        g_fb_s = evaluate_complex_regge(c15, coords, s_sp + q_fb, kappa=-1.0)
        self.assertTrue(g_fb.clock_fallback_simplices)
        self.assertLess(len(g_fb.clock_fallback_simplices), len(c15.simplices))
        for idx in g_fb.clock_fallback_simplices:
            np.testing.assert_allclose(
                g_fb.simplices[idx].coordinates, g_fb_s.simplices[idx].coordinates, rtol=1e-12, atol=1e-14
            )
        np.testing.assert_allclose(g_fb.hinge_deficits, g_fb_s.hinge_deficits, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(g_fb.gradient, g_fb_s.gradient, rtol=1e-9, atol=1e-12)
        self.assertAlmostEqual(g_fb.action, g_fb_s.action, places=10)

        # A rank-deficient reference spatial basis falls back at either sign. It
        # cannot occur for a nondegenerate reference simplex (the spatial
        # projection of its four edges always has rank three), so it is driven
        # directly here.
        degenerate = _SpatialClockBasis(
            e_sp=np.zeros((4, 3)),
            u3=np.zeros((4, 3)),
            u_perp=np.zeros(4),
            r3_inv=np.zeros((3, 3)),
            full_rank=False,
        )
        sigma = c15.simplices[0]
        for kappa in (0.25, -0.25):
            g_k = evaluate_complex_regge(c15, coords, q_curv, kappa=kappa, is_carroll_q=True)
            ref_s = g_k.reference_simplices[0]
            recon, factorized = _reconstruct_simplex_from_clock_squares(
                sigma, {}, g_k.edge_squares, ref_s, degenerate, kappa=kappa, tolerance=1e-10
            )
            self.assertFalse(factorized)
            expected = reconstruct_simplex_orthochronous(
                sigma, g_k.edge_squares, ref_s, kappa=kappa, tolerance=1e-10
            )
            np.testing.assert_array_equal(recon.coordinates, expected.coordinates)

        # The factorized branch fixes the 4-volume sign and the clock direction
        # by construction, so it needs no orientation or time-flip repair
        rng = np.random.default_rng(3)
        med = float(np.median(np.abs(q_flat)))
        checked = 0
        for kappa in (1.0, 0.25, 1.0 / 16.0, -1.0 / 16.0, -0.25, -1.0):
            for _ in range(20):
                q_rand = q_flat + med * rng.standard_normal(len(q_flat))
                try:
                    g_r = evaluate_complex_regge(c15, coords, q_rand, kappa=kappa, is_carroll_q=True)
                except BulkDomainError:
                    continue
                for idx, (ref_s, sim) in enumerate(zip(g_r.reference_simplices, g_r.simplices, strict=True)):
                    if idx in g_r.clock_fallback_simplices:
                        continue
                    self.assertEqual(np.sign(sim.oriented_four_volume), np.sign(ref_s.oriented_four_volume))
                    if kappa < 0.0:
                        self.assertFalse(_is_lorentzian_time_flipped(ref_s, sim))
                    checked += 1
        self.assertGreater(checked, 200)

    def test_clock_variable_vacuum_hessian(self) -> None:
        """The clock-variable Hessian is kappa^2 times the edge-square Hessian and stays stable at small kappa."""
        c15 = one_to_five_complex()
        coords = carroll_connected_coordinates(c15)
        for kappa in (1.0 / 16.0, -1.0 / 16.0):
            h_q = complex_vacuum_hessian(c15, coords, kappa=kappa, is_carroll_q=True)
            h_s = complex_vacuum_hessian(c15, coords, kappa=kappa, step=1e-5 * abs(kappa))
            np.testing.assert_allclose(h_q, kappa * kappa * h_s, rtol=0.0, atol=2e-6 * float(np.max(np.abs(h_q))))
        for kappa in (1.0 / 1024.0, -1.0 / 1024.0):
            h_q = complex_vacuum_hessian(c15, coords, kappa=kappa, is_carroll_q=True)
            h_half = complex_vacuum_hessian(c15, coords, kappa=kappa, step=5e-7, is_carroll_q=True)
            scale = float(np.max(np.abs(h_q)))
            self.assertGreater(scale, 0.0)
            self.assertLess(float(np.max(np.abs(h_q - h_half))), 1e-7 * scale)


if __name__ == "__main__":
    unittest.main()
