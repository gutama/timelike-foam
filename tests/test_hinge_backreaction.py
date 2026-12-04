import math
import unittest
from dataclasses import replace
from itertools import pairwise
from unittest import mock

import numpy as np
from scipy.linalg import expm

import timelike_foam
from timelike_foam.conventions import EvidenceTier, SpacetimeSignature
from timelike_foam.curvature import elliptic_obstruction_formula, spin_plane_generator
from timelike_foam.hinge_backreaction import (
    CARROLL_HINGE_POINTS,
    HingeBackreactionConfig,
    HingeDomainError,
    carroll_connected_hinge_star_edges,
    carroll_schlafli_variation,
    carroll_simplex_dihedrals,
    compare_vacuum_and_matter_hinge_star,
    evaluate_hinge_backreaction_action,
    reconstruct_three_geometry_hinge_star,
    rescaled_boundary_dihedral,
    scan_carroll_backreaction_contraction,
    solve_stationary_hinge_star,
)
from timelike_foam.hinge_star import HingeStarComplex
from timelike_foam.spacetime_four_simplex import (
    FourSimplexCausalType,
    SpacetimeFourSimplex,
    galilean_mixed_facet_four_simplex,
    reference_spacetime_four_simplex,
)


class CarrollSchlafliAndLimitTests(unittest.TestCase):
    def test_exact_analytic_carroll_schlafli_across_all_null_simplex_topologies(self):
        rng = np.random.default_rng(123)

        # 1. Generic all-spacelike (sssss) kappa = 0 simplex: arbitrary 20-component perturbation
        sim_all = reference_spacetime_four_simplex(kappa=0.0)
        diheds_all = carroll_simplex_dihedrals(sim_all)
        self.assertEqual(len(diheds_all), 10)
        self.assertTrue(all(d.kind == "space-space" for d in diheds_all))
        rep_all = carroll_schlafli_variation(sim_all, rng.normal(scale=0.05, size=(5, 4)))
        self.assertIs(rep_all.evidence, EvidenceTier.EXACT)
        self.assertLess(rep_all.relative_analytic_residual, 1e-13)
        self.assertIsNotNone(rep_all.relative_finite_difference_residual)
        assert rep_all.relative_finite_difference_residual is not None
        self.assertLess(rep_all.relative_finite_difference_residual, 1e-7)
        self.assertLess(rep_all.shear_invariance_residual, 1e-13)

        # Exactly one vertical facet is also possible: four distinct spatial
        # points in a plane and a fifth outside it. No vertical edge is
        # required. Exercise this topology in addition to the star fixtures.
        one_null = SpacetimeFourSimplex.from_coordinates(
            [[0.0, 0.0, 0.0, 0.0], [0.2, 1.0, 0.0, 0.0], [0.3, 0.0, 1.0, 0.0],
             [-0.2, 0.3, 0.5, 0.0], [0.4, 0.25, 0.35, 1.0]], kappa=0.0
        )
        self.assertEqual(sum(f.causal_type.value == "null" for f in one_null.facets), 1)
        rep_one = carroll_schlafli_variation(one_null)
        self.assertLess(rep_one.relative_analytic_residual, 1e-13)
        assert rep_one.relative_finite_difference_residual is not None
        self.assertLess(rep_one.relative_finite_difference_residual, 1e-7)
        self.assertLess(rep_one.shear_invariance_residual, 1e-13)

        # 2. Hinge-star (sssnn) kappa = 0 simplex: vertical-preserving perturbation
        cpx = HingeStarComplex(apex_count=4)
        edges, times = carroll_connected_hinge_star_edges(cpx, kappa=0.0, deficit=0.25)
        star0 = reconstruct_three_geometry_hinge_star(cpx, edges, kappa=0.0, null_time_coordinates=times)
        sim_star = star0.simplices[0]
        diheds_star = carroll_simplex_dihedrals(sim_star)
        counts = {kind: sum(1 for d in diheds_star if d.kind == kind) for kind in ("null-null", "space-space", "space-null")}
        self.assertEqual(counts, {"null-null": 1, "space-space": 3, "space-null": 6})
        rep_star = carroll_schlafli_variation(sim_star)
        self.assertLess(rep_star.relative_analytic_residual, 1e-13)
        self.assertIsNotNone(rep_star.relative_finite_difference_residual)
        assert rep_star.relative_finite_difference_residual is not None
        self.assertLess(rep_star.relative_finite_difference_residual, 1e-7)
        self.assertLess(rep_star.shear_invariance_residual, 1e-13)

        # 3. Mixed 3-null + 2-spacelike (ssnnn) kappa = 0 simplex
        sim_mixed = galilean_mixed_facet_four_simplex()
        d_mixed = rng.normal(scale=0.04, size=(5, 4))
        d_mixed[4, 1:] = d_mixed[0, 1:]
        rep_mixed = carroll_schlafli_variation(sim_mixed, d_mixed)
        self.assertLess(rep_mixed.relative_analytic_residual, 1e-13)
        self.assertLess(rep_mixed.shear_invariance_residual, 1e-13)

        # Breaking verticality of a null facet must raise ValueError explicitly
        d_bad = rng.normal(scale=0.1, size=(5, 4))
        with self.assertRaises(ValueError):
            carroll_schlafli_variation(sim_mixed, d_bad)

    def test_carroll_regge_hartle_sorkin_limit_converges_at_order_kappa_from_both_signs(self):
        cpx = HingeStarComplex(apex_count=4)
        cfg = HingeBackreactionConfig(matter_coupling=0.0)
        # Compare curved star (deficit = 0.25) rescaled Hartle-Sorkin action against intrinsic kappa = 0 Carroll limit
        edges0, _ = carroll_connected_hinge_star_edges(cpx, kappa=0.0, deficit=0.25)
        rim0 = [edges0[i][tuple(sorted((lbls[3], lbls[4])))] for i, lbls in enumerate(cpx.simplices)]
        ev0 = evaluate_hinge_backreaction_action(cpx, rim0, kappa=0.0, config=cfg)
        i_car = ev0.hartle_sorkin_rescaled
        self.assertNotAlmostEqual(i_car, 0.0, places=5)

        for sign in (-1, 1):
            errs = []
            kappas = [sign * 1e-1, sign * 1e-2, sign * 1e-3, sign * 1e-4]
            for k_val in kappas:
                ed_k, _ = carroll_connected_hinge_star_edges(cpx, kappa=k_val, deficit=0.25)
                rim_k = [ed_k[i][tuple(sorted((lbls[3], lbls[4])))] for i, lbls in enumerate(cpx.simplices)]
                ev_k = evaluate_hinge_backreaction_action(cpx, rim_k, kappa=k_val, config=cfg)
                errs.append(abs(ev_k.hartle_sorkin_rescaled - i_car))
            # Each 10x drop in |kappa| drops the residual by ~10x (exact O(|kappa|) = O(c^-2))
            for prev_err, next_err in pairwise(errs):
                self.assertGreater(prev_err / next_err, 8.5)
            slope = float(np.polyfit(np.log([abs(k) for k in kappas]), np.log(errs), 1)[0])
            self.assertAlmostEqual(slope, 1.0, delta=0.04)
            self.assertLess(errs[-1], 1e-6)

    def test_euclidean_boundary_dihedral_needs_hinge_and_keeps_a_fixed_branch_continuous(self):
        # Facets 0 and 1 (opposite vertices 0 and 1) are boundary facets for hinge (0, 1, 2)
        # and meet at triangle (2, 3, 4) with interior dihedral phi, so n_0 . n_1 = -cos(phi).
        def simplex(phi: float) -> SpacetimeFourSimplex:
            coords = np.array(
                [
                    [0.0, 1.0, 0.3, 0.3],
                    [0.9 * math.sin(phi), 0.9 * math.cos(phi), 0.25, 0.35],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            return SpacetimeFourSimplex.from_coordinates(coords, kappa=1.0)

        hinge = (0, 1, 2)
        below, above = simplex(math.pi / 2 - 1e-4), simplex(math.pi / 2 + 1e-4)
        for branch in (1, -1):
            jump = rescaled_boundary_dihedral(above, 0, 1, hinge=hinge, branch=branch) - rescaled_boundary_dihedral(
                below, 0, 1, hinge=hinge, branch=branch
            )
            self.assertLess(abs(jump), 1e-3)
        natural_jump = rescaled_boundary_dihedral(above, 0, 1, hinge=hinge) - rescaled_boundary_dihedral(
            below, 0, 1, hinge=hinge
        )
        self.assertAlmostEqual(abs(natural_jump), math.pi, delta=1e-3)
        sx = simplex(1.2)
        self.assertAlmostEqual(
            rescaled_boundary_dihedral(sx, 0, 1, hinge=hinge, branch=1)
            - rescaled_boundary_dihedral(sx, 0, 1, hinge=hinge, branch=-1),
            math.pi,
            places=12,
        )
        with self.assertRaises(ValueError):
            rescaled_boundary_dihedral(sx, 0, 1)
        with self.assertRaises(ValueError):
            rescaled_boundary_dihedral(sx, 0, 1, hinge=hinge, branch=0)
        with self.assertRaises(ValueError):
            rescaled_boundary_dihedral(sx, 0, 3, hinge=hinge, branch=1)
        with self.assertRaises(ValueError):
            rescaled_boundary_dihedral(sx, 3, 4, hinge=hinge)

        # At kappa < 0 the time orientations fix the branch; the opposite one is a domain error.
        cpx = HingeStarComplex(apex_count=3)
        edges, _ = carroll_connected_hinge_star_edges(cpx, kappa=-1.0, deficit=0.1)
        lor = reconstruct_three_geometry_hinge_star(cpx, edges, kappa=-1.0).simplices[0]
        outcomes = []
        for branch in (1, -1):
            try:
                outcomes.append(rescaled_boundary_dihedral(lor, 0, 1, branch=branch))
            except HingeDomainError:
                outcomes.append(None)
        self.assertEqual(sum(o is None for o in outcomes), 1)
        self.assertEqual(next(o for o in outcomes if o is not None), rescaled_boundary_dihedral(lor, 0, 1))

    def test_radical_rescaling_homogeneity_of_bare_carroll_sum(self):
        cpx = HingeStarComplex(apex_count=3)
        edges, times = carroll_connected_hinge_star_edges(cpx, kappa=0.0, deficit=0.2)
        star = reconstruct_three_geometry_hinge_star(cpx, edges, kappa=0.0, null_time_coordinates=times)
        sim = star.simplices[0]
        base = carroll_schlafli_variation(sim, fd_step=0.0).bare_carroll_sum
        coords_scaled = sim.coordinates.copy()
        coords_scaled[:, 0] *= 2.5
        sim_scaled = SpacetimeFourSimplex.from_coordinates(coords_scaled, kappa=0.0, labels=sim.labels)
        scaled = carroll_schlafli_variation(sim_scaled, fd_step=0.0).bare_carroll_sum
        self.assertAlmostEqual(scaled, 2.5 * base, places=12)


class ThreeGeometryHingeStarTests(unittest.TestCase):
    def test_reconstructed_deficit_holonomy_and_spin_lift_across_all_three_geometries(self):
        expected_types = {
            -1.0: FourSimplexCausalType.LORENTZIAN,
            -0.0625: FourSimplexCausalType.LORENTZIAN,
            0.0: FourSimplexCausalType.GALILEAN_NULL,
            0.0625: FourSimplexCausalType.EUCLIDEAN,
            1.0: FourSimplexCausalType.EUCLIDEAN,
        }
        for n_apex in (3, 4):
            cpx = HingeStarComplex(apex_count=n_apex)
            for k_val, causal_type in expected_types.items():
                for target_deficit in (-0.2, 0.0, 0.35):
                    edges, times = carroll_connected_hinge_star_edges(cpx, kappa=k_val, deficit=target_deficit)
                    star = reconstruct_three_geometry_hinge_star(
                        cpx,
                        edges,
                        kappa=k_val,
                        null_time_coordinates=times if k_val == 0.0 else None,
                    )
                    self.assertIs(star.evidence, EvidenceTier.EXACT)
                    self.assertIs(star.causal_type, causal_type)
                    self.assertAlmostEqual(star.deficit, target_deficit, places=10)
                    self.assertAlmostEqual(star.holonomy_angle, -target_deficit, places=10)
                    self.assertAlmostEqual(star.hinge_rescaled_area, 0.275, places=11)
                    if k_val == 0.0:
                        self.assertAlmostEqual(star.hinge_bargmann_area, 0.275, places=11)
                        self.assertLess(star.hinge_metric_area, 1e-12)
                    else:
                        self.assertAlmostEqual(star.hinge_metric_area, 0.275 * math.sqrt(abs(k_val)), places=11)
                    self.assertLess(star.shape_matching_residual, 1e-11)
                    self.assertLess(star.hinge_fixed_residual, 1e-11)
                    self.assertLess(star.holonomy_metric_residual, 1e-11)
                    self.assertLess(star.radical_preservation_residual, 1e-12)
                    self.assertLess(star.spin_lift_residual, 1e-11)
                    self.assertLess(star.fiber_isometry_residual, 1e-12)
                    self.assertAlmostEqual(
                        abs(star.spin_obstruction),
                        elliptic_obstruction_formula(target_deficit),
                        places=11,
                    )
                    self.assertAlmostEqual(float(np.linalg.det(star.fiber_metric).real), 1.0, places=12)

    def test_mismatched_shared_tetrahedron_is_rejected(self):
        cpx = HingeStarComplex(apex_count=3)
        edges, _times = carroll_connected_hinge_star_edges(cpx, kappa=-1.0, deficit=0.2)
        bad = [dict(ed) for ed in edges]
        bad[0][(0, 3)] += 0.05
        with self.assertRaises(ValueError):
            reconstruct_three_geometry_hinge_star(cpx, bad, kappa=-1.0)

        edges0, times0 = carroll_connected_hinge_star_edges(cpx, kappa=0.0, deficit=0.2)
        bad_times = [list(t) for t in times0]
        bad_times[0][3] += 0.1
        with self.assertRaises(ValueError):
            reconstruct_three_geometry_hinge_star(cpx, edges0, kappa=0.0, null_time_coordinates=bad_times)

    def test_shape_matching_is_scale_relative(self):
        cpx = HingeStarComplex(apex_count=3)
        for kappa in (-1.0, 1.0):
            edges, _ = carroll_connected_hinge_star_edges(cpx, kappa=kappa, deficit=0.25)
            small = [{e: 1e-10 * s for e, s in data.items()} for data in edges]
            matched = reconstruct_three_geometry_hinge_star(cpx, small, kappa=kappa)
            self.assertLess(matched.holonomy_metric_residual, 1e-10)
            small[0][(0, 3)] *= 1.02
            with self.assertRaisesRegex(ValueError, "shared tetrahedron.*mismatch"):
                reconstruct_three_geometry_hinge_star(cpx, small, kappa=kappa)

        edges, clocks = carroll_connected_hinge_star_edges(cpx, kappa=0.0, deficit=0.25)
        small = [{e: 1e-10 * s for e, s in data.items()} for data in edges]
        small_clocks = [[1e-5 * t for t in row] for row in clocks]
        reconstruct_three_geometry_hinge_star(cpx, small, kappa=0.0, null_time_coordinates=small_clocks)
        small_clocks[0][3] += 1e-9
        with self.assertRaisesRegex(ValueError, "Carroll clock mismatch"):
            reconstruct_three_geometry_hinge_star(cpx, small, kappa=0.0, null_time_coordinates=small_clocks)

    def test_spin_lift_uses_continuous_oriented_branch_at_pi(self):
        cpx = HingeStarComplex(apex_count=5)
        for kappa in (-1.0, 0.0, 1.0):
            signature = (SpacetimeSignature.EUCLIDEAN if kappa > 0.0
                         else SpacetimeSignature.LORENTZIAN_PLUS_MINUS)
            sign = 1.0 if kappa > 0.0 else -1.0
            for epsilon in (math.pi - 1e-6, math.pi, math.pi + 1e-6):
                edges, clocks = carroll_connected_hinge_star_edges(cpx, kappa=kappa, deficit=epsilon)
                star = reconstruct_three_geometry_hinge_star(
                    cpx, edges, kappa=kappa, null_time_coordinates=clocks if kappa == 0.0 else None
                )
                g = spin_plane_generator(*[v.tolist() for v in star.normal_frame], signature)
                self.assertLess(np.linalg.norm(star.spin_holonomy - expm(sign * star.deficit * g)), 1e-11)
                self.assertLess(star.spin_lift_residual, 1e-11)


class CoupledActionAndBackreactionTests(unittest.TestCase):
    def test_spectral_margin_for_large_negative_deficits(self):
        cpx = HingeStarComplex(apex_count=5)
        cfg = HingeBackreactionConfig(boundary_reference_deficit=-7.0, matter_coupling=0.0)
        for kappa in (-1.0, 0.0, 1.0):
            edges, _ = carroll_connected_hinge_star_edges(cpx, kappa=kappa, deficit=-7.0)
            rim = [ed[tuple(sorted(labels[3:]))] for ed, labels in zip(edges, cpx.simplices, strict=True)]
            ev = evaluate_hinge_backreaction_action(cpx, rim, kappa=kappa, config=cfg)
            self.assertAlmostEqual(ev.focusing_lowest_eigenvalue, ev.focusing_margin, places=11)

    def test_vacuum_ignores_inactive_matter_domain(self):
        cpx = HingeStarComplex(apex_count=3)
        cfg = HingeBackreactionConfig(
            boundary_reference_deficit=1.0, matter_coupling=0.0, focusing_coupling_carroll=100.0
        )
        sol = solve_stationary_hinge_star(cpx, kappa=0.0, config=cfg)
        self.assertFalse(sol.evaluation.focusing.admissible)
        self.assertTrue(sol.converged)
        self.assertTrue(np.isfinite(sol.evaluation.total_action))
        self.assertEqual(sol.evaluation.matter_action, 0.0)
        self.assertLess(sol.evaluation.gradient_norm, 1e-11)

        # A singular inactive bosonic operator leaves the graded determinant
        # weight undefined but must not contaminate the gravitational action.
        at_pole = replace(cfg, focusing_coupling_carroll=(cfg.mass**2 + 4.0 * math.sin(1.0 / 12.0)**2) * 3.0 / 0.275)
        pole = solve_stationary_hinge_star(cpx, kappa=0.0, config=at_pole)
        self.assertTrue(pole.converged)
        self.assertGreater(pole.evaluation.focusing.nullity, 0)
        self.assertIsNone(pole.evaluation.graded_weight)

    def test_active_fermion_zero_modes_are_explicit_domain_errors(self):
        cpx = HingeStarComplex(apex_count=4)
        cfg = HingeBackreactionConfig(mass=1.0, include_boson=False)
        edges, _ = carroll_connected_hinge_star_edges(cpx, kappa=0.0)
        rim = [ed[tuple(sorted(labels[3:]))] for ed, labels in zip(edges, cpx.simplices, strict=True)]
        with self.assertRaisesRegex(ValueError, "fermionic ring determinant.*singular"):
            evaluate_hinge_backreaction_action(cpx, rim, kappa=0.0, config=cfg)
        with self.assertRaisesRegex(ValueError, "fermionic ring determinant.*singular"):
            solve_stationary_hinge_star(cpx, kappa=0.0, config=cfg)
        vacuum = solve_stationary_hinge_star(cpx, kappa=0.0, config=replace(cfg, matter_coupling=0.0))
        self.assertTrue(vacuum.converged)

    def test_exact_analytic_gradient_matches_central_fd_across_three_geometries(self):
        cpx = HingeStarComplex(apex_count=4)
        cfg = HingeBackreactionConfig()
        step = 1e-6
        delta = np.array([0.04, -0.02, 0.05, 0.01], dtype=float)
        for k_val in (-1.0, -0.0625, 0.0, 0.0625, 1.0):
            edges, _ = carroll_connected_hinge_star_edges(cpx, kappa=k_val, deficit=0.0)
            rim0 = np.array(
                [edges[i][tuple(sorted((lbls[3], lbls[4])))] for i, lbls in enumerate(cpx.simplices)],
                dtype=float,
            )
            rim_test = rim0 + delta
            ev = evaluate_hinge_backreaction_action(cpx, rim_test, kappa=k_val, config=cfg)
            self.assertIs(ev.evidence, EvidenceTier.MODEL)
            self.assertTrue(ev.focusing.admissible)
            self.assertIsNotNone(ev.gaussian_state)
            assert ev.gaussian_state is not None
            self.assertTrue(ev.gaussian_state.is_positive_state)
            self.assertAlmostEqual(ev.focusing_lowest_eigenvalue, ev.focusing_margin, places=11)

            fd_grad = np.zeros(4, dtype=float)
            for j in range(4):
                rp, rm = rim_test.copy(), rim_test.copy()
                rp[j] += step
                rm[j] -= step
                vp = evaluate_hinge_backreaction_action(cpx, rp, kappa=k_val, config=cfg).total_action
                vm = evaluate_hinge_backreaction_action(cpx, rm, kappa=k_val, config=cfg).total_action
                fd_grad[j] = (vp - vm) / (2.0 * step)
            self.assertLess(float(np.linalg.norm(ev.gradient - fd_grad)), 1e-7)

    def test_stationary_hessian_matches_full_gradient_differences(self):
        cpx = HingeStarComplex(apex_count=3)
        step = 2e-5
        for kappa in (-1.0, 0.0, 1.0):
            sol = solve_stationary_hinge_star(cpx, kappa=kappa)
            self.assertTrue(sol.converged)
            rim = np.asarray(sol.evaluation.star.rim_edge_squares)
            direct = np.column_stack([
                (evaluate_hinge_backreaction_action(cpx, rim + step * v, kappa=kappa).gradient
                 - evaluate_hinge_backreaction_action(cpx, rim - step * v, kappa=kappa).gradient) / (2.0 * step)
                for v in np.eye(cpx.apex_count)
            ])
            np.testing.assert_allclose(sol.hessian, direct, atol=1e-7, rtol=1e-6)

    def test_vacuum_and_matter_stationary_solutions_and_shifts(self):
        cpx = HingeStarComplex(apex_count=4)
        for k_val in (-1.0, 0.0, 1.0):
            cmp = compare_vacuum_and_matter_hinge_star(cpx, kappa=k_val)
            self.assertIs(cmp.evidence, EvidenceTier.MODEL)
            self.assertTrue(cmp.vacuum.converged)
            self.assertTrue(cmp.coupled.converged)
            # Vacuum stationary point on flat boundary is exact flat star
            self.assertAlmostEqual(cmp.vacuum.evaluation.star.deficit, 0.0, places=10)
            self.assertLess(cmp.vacuum.evaluation.gradient_norm, 1e-11)
            self.assertGreater(float(cmp.vacuum.hessian_eigenvalues[0]), 0.0)
            # Coupled matter induces positive curvature, asymmetric rim shortening,
            # shifted boundary areas, nontrivial spin holonomy, and narrower focusing margin
            self.assertLess(cmp.coupled.evaluation.gradient_norm, 1e-11)
            self.assertGreater(float(cmp.coupled.hessian_eigenvalues[0]), 0.0)
            self.assertGreater(cmp.deficit_shift_coupled, 0.5)
            self.assertGreater(cmp.rim_edge_shift_norm_coupled, 0.5)
            self.assertGreater(cmp.max_interior_angle_shift_coupled, 0.1)
            self.assertGreater(cmp.max_boundary_area_shift_coupled, 0.05)
            self.assertGreater(cmp.spin_obstruction_shift_coupled, 0.0)
            self.assertLess(cmp.focusing_margin_shift_coupled, 0.0)
            self.assertEqual(cmp.morse_index_vacuum, 0)
            self.assertEqual(cmp.morse_index_coupled, 0)
            self.assertTrue(cmp.coupled.evaluation.focusing.admissible)
            assert cmp.coupled.evaluation.gaussian_state is not None
            self.assertTrue(cmp.coupled.evaluation.gaussian_state.is_positive_state)

    def test_curved_boundary_pure_fermion_screening_vs_bosonic_enhancement(self):
        # On n=3, pure fermions screen positive curvature (S_F''(0) > 0), while
        # full coupled fermion + focusing bosons anti-screen / enhance curvature.
        cpx3 = HingeStarComplex(apex_count=3)
        cfg = HingeBackreactionConfig(boundary_reference_deficit=0.25)
        cmp = compare_vacuum_and_matter_hinge_star(cpx3, kappa=-1.0, config=cfg)
        self.assertAlmostEqual(cmp.vacuum.evaluation.star.deficit, 0.25, places=10)
        # The rim edges are boundary edges: at the reference rim every Psi_b equals
        # Psi_bar_b, so the vacuum gradient vanishes there identically and the vacuum
        # deficit is the boundary reference deficit by construction, not a prediction.
        self.assertEqual(cmp.vacuum.iterations, 0)
        self.assertEqual(max(abs(x) for x in cmp.vacuum.rim_edge_shifts), 0.0)
        self.assertLess(cmp.deficit_shift_fermion, -0.01)
        self.assertGreater(cmp.deficit_shift_coupled, 0.1)
        self.assertTrue(cmp.pure_fermion.converged and cmp.coupled.converged)

    def test_multi_apex_counts_converge_at_kappa_zero(self):
        for n_apex in (3, 4, 5):
            sol = solve_stationary_hinge_star(HingeStarComplex(apex_count=n_apex), kappa=0.0)
            self.assertTrue(sol.converged)
            self.assertLess(sol.evaluation.gradient_norm, 1e-11)
            self.assertGreater(float(sol.hessian_eigenvalues[0]), 0.0)
            self.assertGreater(sol.evaluation.star.deficit, 0.2)
            self.assertTrue(sol.evaluation.focusing.admissible)


class CarrollContractionStudyTests(unittest.TestCase):
    def test_contraction_fit_requires_converged_solutions_and_uses_edge_squares(self):
        import timelike_foam.hinge_backreaction as hb

        real_solve = hb.solve_stationary_hinge_star

        def _fake_solve(complex_data, *, kappa=-1.0, config=None, **kwargs):
            sol = real_solve(complex_data, kappa=kappa, config=config, **kwargs)
            if kappa == -0.25 and config is not None and config.scaling_mode == "carroll":
                return replace(sol, converged=False)
            return sol

        with mock.patch.object(hb, "solve_stationary_hinge_star", side_effect=_fake_solve):
            study = scan_carroll_backreaction_contraction(HingeStarComplex(apex_count=3), speeds=(2.0, 4.0))
        self.assertFalse(study.controlled_points[0].converged)
        self.assertTrue(math.isnan(study.fitted_deficit_slope))
        self.assertTrue(math.isnan(study.fitted_rim_slope))
        self.assertTrue(math.isnan(study.fitted_action_slope))
        self.assertTrue(math.isnan(study.fitted_focusing_margin_slope))

        sol = real_solve(HingeStarComplex(apex_count=3), kappa=-0.0625, config=study.config)
        expected = np.linalg.norm(np.asarray(sol.evaluation.star.rim_edge_squares)
                                  - np.asarray(study.carroll_limit.evaluation.star.rim_edge_squares))
        self.assertAlmostEqual(study.controlled_points[1].rim_edge_residual, expected, places=11)

    def test_controlled_order_c_minus_2_contraction_from_both_signs_vs_naive_collapse(self):
        cpx3 = HingeStarComplex(apex_count=3)
        for sign in (-1, 1):
            study = scan_carroll_backreaction_contraction(
                cpx3, speeds=(2.0, 4.0, 8.0, 16.0, 32.0), sign=sign
            )
            self.assertIs(study.evidence, EvidenceTier.MODEL)
            self.assertTrue(study.carroll_limit.converged)
            self.assertLess(study.carroll_schlafli_residual, 1e-13)
            # Controlled O(c^-2) convergence on all four observables
            self.assertAlmostEqual(study.fitted_deficit_slope, -2.0, delta=0.08)
            self.assertAlmostEqual(study.fitted_rim_slope, -2.0, delta=0.08)
            self.assertAlmostEqual(study.fitted_action_slope, -2.0, delta=0.08)
            self.assertAlmostEqual(study.fitted_focusing_margin_slope, -2.0, delta=0.08)
            self.assertTrue(all(p.converged and p.admissible for p in study.controlled_points))
            # Naive unrescaled limit collapses both curvature and Hessian stiffness
            self.assertEqual(study.naive_failed_count, 0)
            self.assertLess(study.fitted_naive_deficit_slope, -0.7)
            self.assertLess(study.fitted_naive_hessian_slope, -0.9)
            self.assertLess(study.naive_points[-1].deficit, 0.2 * study.carroll_limit.evaluation.star.deficit)

        # Verify opposite-sign linear-in-kappa approach to the same Carroll limit
        lor = scan_carroll_backreaction_contraction(cpx3, speeds=(4.0, 8.0), sign=-1)
        euc = scan_carroll_backreaction_contraction(cpx3, speeds=(4.0, 8.0), sign=1)
        eps0 = lor.carroll_limit.evaluation.star.deficit
        d_lor = lor.controlled_points[-1].deficit - eps0
        d_euc = euc.controlled_points[-1].deficit - eps0
        self.assertLess(d_lor * d_euc, 0.0)
        self.assertAlmostEqual(abs(d_lor) / abs(d_euc), 1.0, delta=0.05)

    def test_four_apex_naive_unrescaled_limit_destabilizes_while_controlled_limit_converges(self):
        cpx4 = HingeStarComplex(apex_count=4)
        study = scan_carroll_backreaction_contraction(cpx4, speeds=(2.0, 4.0, 8.0, 16.0), sign=-1)
        self.assertAlmostEqual(study.fitted_deficit_slope, -2.0, delta=0.08)
        self.assertAlmostEqual(study.fitted_action_slope, -2.0, delta=0.08)
        self.assertTrue(all(p.converged and p.admissible for p in study.controlled_points))
        self.assertGreater(study.naive_failed_count, 0)
        self.assertTrue(math.isnan(study.fitted_naive_deficit_slope))
        self.assertEqual(study.naive_points[-1].status, "unstable-naive-limit")
        # The naive solve leaves the controlled branch before it leaves the causal
        # domain: at c = 2 and c = 4 it converges on a different stationary point.
        for ctrl, naive in zip(study.controlled_points[:2], study.naive_points[:2], strict=True):
            self.assertTrue(naive.converged)
            self.assertIsNone(naive.failure_reason)
            self.assertGreater(naive.deficit, 1.5 * ctrl.deficit)
        # From c = 8 Newton drives a boundary facet out of the spacelike domain.
        for naive in study.naive_points[2:]:
            self.assertEqual(naive.status, "unstable-naive-limit")
            self.assertEqual(naive.failure_reason, "boundary facet is not spacelike")
        self.assertTrue(all(p.failure_reason is None for p in study.controlled_points))

    def test_naive_solver_errors_outside_the_causal_domain_are_not_labelled_unstable(self):
        import timelike_foam.hinge_backreaction as hb

        real_solve = hb.solve_stationary_hinge_star

        def _fake_solve(complex_data, *, kappa=-1.0, config=None, **kwargs):
            if config is not None and config.scaling_mode == "naive":
                if kappa < -0.1:
                    raise ValueError("synthetic solver failure")
                raise HingeDomainError("synthetic domain exit")
            return real_solve(complex_data, kappa=kappa, config=config, **kwargs)

        with mock.patch.object(hb, "solve_stationary_hinge_star", side_effect=_fake_solve):
            study = scan_carroll_backreaction_contraction(HingeStarComplex(apex_count=3), speeds=(2.0, 4.0), sign=-1)
        self.assertEqual(study.naive_failed_count, 2)
        self.assertEqual(
            [(p.status, p.failure_reason) for p in study.naive_points],
            [("solver-error", "synthetic solver failure"), ("unstable-naive-limit", "synthetic domain exit")],
        )

    def test_validation_guards_and_public_exports(self):
        cpx = HingeStarComplex(apex_count=3)
        # Naive unrescaled action vanishes identically at kappa = 0 -> singular Hessian rejected by solver
        naive_cfg = HingeBackreactionConfig(scaling_mode="naive")
        edges0, _ = carroll_connected_hinge_star_edges(cpx, kappa=0.0, deficit=0.2)
        rim0 = [edges0[i][tuple(sorted((lbls[3], lbls[4])))] for i, lbls in enumerate(cpx.simplices)]
        ev_naive0 = evaluate_hinge_backreaction_action(cpx, rim0, kappa=0.0, config=naive_cfg)
        self.assertEqual(ev_naive0.gravitational_action, 0.0)
        with self.assertRaises(ValueError):
            solve_stationary_hinge_star(cpx, kappa=0.0, config=naive_cfg)
        with self.assertRaises(ValueError):
            HingeBackreactionConfig(scaling_mode="invalid")
        with self.assertRaises(ValueError):
            HingeBackreactionConfig(newton_constant_carroll=0.0)
        with self.assertRaises(ValueError):
            scan_carroll_backreaction_contraction(sign=0)
        with self.assertRaises(ValueError):
            rescaled_boundary_dihedral(reference_spacetime_four_simplex(-1.0), 0, 0)
        self.assertTrue(issubclass(HingeDomainError, ValueError))

        # Verify top-level package exports
        self.assertEqual(len(CARROLL_HINGE_POINTS), 3)
        for name in (
            "CARROLL_HINGE_POINTS",
            "CarrollContractionPoint",
            "CarrollContractionStudy",
            "CarrollDihedral",
            "CarrollSchlafliReport",
            "HingeActionEvaluation",
            "HingeBackreactionConfig",
            "HingeDomainError",
            "MatterBackreactionComparison",
            "StationaryHingeSolution",
            "ThreeGeometryAlignment",
            "ThreeGeometryHingeStar",
            "carroll_connected_hinge_star_edges",
            "carroll_schlafli_variation",
            "carroll_simplex_dihedrals",
            "compare_vacuum_and_matter_hinge_star",
            "evaluate_hinge_backreaction_action",
            "reconstruct_three_geometry_hinge_star",
            "rescaled_boundary_dihedral",
            "scan_carroll_backreaction_contraction",
            "solve_stationary_hinge_star",
        ):
            self.assertTrue(hasattr(timelike_foam, name), f"missing export {name}")


if __name__ == "__main__":
    unittest.main()
