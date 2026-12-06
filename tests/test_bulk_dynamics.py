"""Tests for coupled complex bulk dynamics, lifted modes, Carroll contraction, and refinement."""

from __future__ import annotations

import math
import unittest

import numpy as np

from timelike_foam.bulk_dynamics import (
    CarrollBulkContractionPoint,
    CarrollBulkContractionReport,
    ComplexBulkSolution,
    DiscretizationComparisonReport,
    LiftedModeSpectrum,
    RefinementLadderReport,
    RefinementLevelResult,
    analyze_lifted_modes,
    compare_matter_discretizations,
    run_refinement_ladder,
    scan_carroll_bulk_contraction,
    solve_complex_bulk,
)
from timelike_foam.bulk_geometry import (
    BulkComplexGeometry,
    BulkDomainError,
    CarrollBulkGeometry,
)
from timelike_foam.bulk_matter import ComplexMatterConfig, ComplexMatterEvaluation
from timelike_foam.bulk_regge import (
    BulkMatterConfig,
    evaluate_bulk_regge,
    flat_radial_squares,
    regular_bulk_boundary,
    solve_regular_bulk,
)
from timelike_foam.conventions import EvidenceTier, FaceCausalType
from timelike_foam.simplicial_complex import (
    SimplicialFourComplex,
    asymmetric_one_to_five_coordinates,
    carroll_connected_coordinates,
    mixed_causal_lorentzian_coordinates,
    one_to_five_complex,
    pachner_two_to_four_complex,
    regular_one_to_five_coordinates,
)


class BulkDynamicsTests(unittest.TestCase):
    def test_euclidean_one_to_five_regular_pr18_match_and_asymmetric_lifted_modes(self) -> None:
        c15 = one_to_five_complex()
        reg_coords = regular_one_to_five_coordinates()
        cfg = ComplexMatterConfig()

        sol_reg = solve_complex_bulk(c15, reg_coords, cfg, kappa=1.0)
        self.assertIsInstance(sol_reg, ComplexBulkSolution)
        self.assertIsInstance(sol_reg.evaluation, ComplexMatterEvaluation)
        self.assertIs(sol_reg.evidence, EvidenceTier.MODEL)
        self.assertTrue(sol_reg.converged)
        self.assertFalse(sol_reg.use_carroll_q)
        self.assertFalse(sol_reg.gauge_slice)
        self.assertLess(sol_reg.gradient_norm, 1e-8)
        self.assertLess(sol_reg.certified_gradient_norm, 1e-8)
        self.assertLess(sol_reg.slice_gradient_norm, 1e-8)

        # Exact PR #18 equivalence on regular 1-to-5
        pr18_cfg = BulkMatterConfig()
        pr18 = solve_regular_bulk(pr18_cfg)
        pr18_flat = evaluate_bulk_regge(
            regular_bulk_boundary(),
            flat_radial_squares(regular_bulk_boundary()),
            newton_constant=pr18_cfg.newton_constant,
        )
        np.testing.assert_allclose(
            sol_reg.variables, pr18.evaluation.geometry.radial_squares, atol=1e-11
        )
        reg_geom = sol_reg.evaluation.geometry
        assert isinstance(reg_geom, BulkComplexGeometry)
        np.testing.assert_allclose(
            reg_geom.hinge_deficits, pr18.evaluation.geometry.deficits, atol=1e-11
        )
        self.assertAlmostEqual(
            sol_reg.evaluation.fermion_action, pr18.evaluation.fermion_action, places=10
        )
        self.assertAlmostEqual(
            sol_reg.evaluation.boson_action, pr18.evaluation.boson_action, places=10
        )
        np.testing.assert_allclose(sol_reg.gradient, pr18.gradient, atol=1e-7)
        self.assertAlmostEqual(
            sol_reg.evaluation.total_action,
            pr18.evaluation.total_action - pr18_flat.action,
            places=11,
        )

        # Lifted modes on regular S5-symmetric 1-to-5: zero mixing, 4 positive lifted modes, 1 negative bulk mode
        spec_reg = sol_reg.lifted_modes
        self.assertIsInstance(spec_reg, LiftedModeSpectrum)
        self.assertIs(spec_reg.evidence, EvidenceTier.EXACT)
        self.assertEqual(spec_reg.displacement_rank, 4)
        self.assertEqual(spec_reg.bulk_count, 1)
        self.assertEqual(spec_reg.morse_inertia, (1, 0, 4))
        self.assertLess(spec_reg.mixing_norm, 1e-9)
        self.assertTrue(np.all(spec_reg.displacement_eigenvalues > 1e-6))
        self.assertLess(float(spec_reg.bulk_eigenvalues[0]), -1.0)
        self.assertAlmostEqual(float(np.sum(spec_reg.displacement_weights)), 4.0, places=10)

        # Asymmetric 1-to-5: breaks S5 symmetry with non-zero displacement-bulk mixing
        asym_coords = asymmetric_one_to_five_coordinates()
        sol_asym = solve_complex_bulk(c15, asym_coords, cfg, kappa=1.0)
        self.assertTrue(sol_asym.converged)
        self.assertLess(sol_asym.certified_gradient_norm, 1e-8)
        asym_geom = sol_asym.evaluation.geometry
        assert isinstance(asym_geom, BulkComplexGeometry)
        self.assertGreater(float(np.max(np.abs(asym_geom.hinge_deficits))), 1e-4)
        self.assertGreater(sol_asym.evaluation.focusing_min_eigenvalue, 0.0)
        self.assertGreater(sol_asym.evaluation.connection.max_holonomy_commutator, 1e-5)

        spec_asym = sol_asym.lifted_modes
        self.assertEqual(spec_asym.displacement_rank, 4)
        self.assertEqual(spec_asym.bulk_count, 1)
        self.assertEqual(spec_asym.morse_inertia, (1, 0, 4))
        self.assertTrue(np.all(spec_asym.displacement_eigenvalues > 1e-6))
        self.assertGreater(spec_asym.mixing_norm, 1e-4)
        self.assertLess(float(spec_asym.bulk_eigenvalues[0]), -1.0)
        self.assertAlmostEqual(float(np.sum(spec_asym.displacement_weights)), 4.0, places=10)

    def test_lorentzian_mixed_causal_one_to_five_and_two_to_four(self) -> None:
        c15 = one_to_five_complex()
        mc15 = mixed_causal_lorentzian_coordinates("1-to-5")
        cfg = ComplexMatterConfig()

        sol15 = solve_complex_bulk(c15, mc15, cfg, kappa=-1.0)
        self.assertTrue(sol15.converged)
        self.assertLess(sol15.certified_gradient_norm, 1e-8)
        geom15 = sol15.evaluation.geometry
        assert isinstance(geom15, BulkComplexGeometry)
        self.assertIn(FaceCausalType.SPACELIKE, geom15.hinge_causal_types)
        self.assertIn(FaceCausalType.TIMELIKE, geom15.hinge_causal_types)
        tl_defs = [
            abs(float(d))
            for d, ct in zip(geom15.hinge_deficits, geom15.hinge_causal_types, strict=True)
            if ct is FaceCausalType.TIMELIKE
        ]
        sp_defs = [
            abs(float(d))
            for d, ct in zip(geom15.hinge_deficits, geom15.hinge_causal_types, strict=True)
            if ct is FaceCausalType.SPACELIKE
        ]
        self.assertGreater(max(tl_defs), 1e-5)
        self.assertGreater(max(sp_defs), 1e-5)
        self.assertGreater(sol15.evaluation.focusing_min_eigenvalue, 0.0)
        self.assertGreater(sol15.evaluation.connection.max_holonomy_commutator, 1e-5)
        self.assertEqual(sol15.lifted_modes.displacement_rank, 4)
        self.assertEqual(sol15.lifted_modes.bulk_count, 1)
        self.assertEqual(sol15.lifted_modes.morse_inertia[1], 0)
        self.assertGreater(float(sol15.lifted_modes.bulk_eigenvalues[0]), 1.0)

        c24 = pachner_two_to_four_complex()
        mc24 = mixed_causal_lorentzian_coordinates("2-to-4")
        sol24 = solve_complex_bulk(c24, mc24, cfg, kappa=-1.0)
        self.assertTrue(sol24.converged)
        self.assertLess(sol24.certified_gradient_norm, 1e-8)
        self.assertEqual(sol24.lifted_modes.displacement_rank, 0)
        self.assertEqual(sol24.lifted_modes.bulk_count, 1)
        self.assertEqual(len(sol24.lifted_modes.displacement_eigenvalues), 0)
        self.assertEqual(len(sol24.lifted_modes.bulk_eigenvalues), 1)
        self.assertEqual(sol24.lifted_modes.mixing_norm, 0.0)
        self.assertGreater(sol24.evaluation.focusing_min_eigenvalue, 0.0)
        self.assertGreater(sol24.evaluation.connection.max_holonomy_commutator, 1e-5)

        # Continuation matches direct solve
        sol24_cont = solve_complex_bulk(c24, mc24, cfg, kappa=-1.0, continuation_steps=2)
        self.assertTrue(sol24_cont.converged)
        np.testing.assert_allclose(sol24_cont.variables, sol24.variables, atol=1e-10)

    def test_carroll_intrinsic_and_two_sided_contraction_vs_naive(self) -> None:
        c15 = one_to_five_complex()
        cc15 = carroll_connected_coordinates(c15)
        cfg_car = ComplexMatterConfig(scaling_mode="carroll")

        sol0 = solve_complex_bulk(c15, cc15, cfg_car, kappa=0.0)
        self.assertTrue(sol0.converged)
        self.assertTrue(sol0.use_carroll_q)
        self.assertTrue(sol0.gauge_slice)
        self.assertLess(sol0.certified_gradient_norm, 1e-8)
        self.assertLess(sol0.slice_gradient_norm, 1e-8)
        geom0 = sol0.evaluation.geometry
        assert isinstance(geom0, CarrollBulkGeometry)
        self.assertLess(geom0.leading_carroll_schlafli_residual, 1e-11)
        self.assertGreater(float(np.max(np.abs(geom0.hinge_carroll_deficits))), 1e-4)

        # 3 exact spatial zero modes, 1 lifted mode, 1 positive bulk mode
        spec0 = sol0.lifted_modes
        self.assertEqual(spec0.displacement_rank, 4)
        self.assertEqual(spec0.bulk_count, 1)
        self.assertEqual(spec0.morse_inertia, (1, 3, 1))
        self.assertGreater(float(spec0.bulk_eigenvalues[0]), 10.0)
        self.assertGreater(float(np.max(np.abs(spec0.displacement_eigenvalues))), 0.1)

        # Controlled O(c^-2) contraction vs naive scaling on 2-to-4
        c24 = pachner_two_to_four_complex()
        cc24 = carroll_connected_coordinates(c24)
        rep24 = scan_carroll_bulk_contraction(c24, cc24, cfg_car)
        self.assertIsInstance(rep24, CarrollBulkContractionReport)
        self.assertIs(rep24.evidence, EvidenceTier.MODEL)
        self.assertTrue(rep24.carroll_reference.converged)
        self.assertTrue(
            all(isinstance(p, CarrollBulkContractionPoint) for p in rep24.euclidean_controlled_points)
        )
        self.assertTrue(all(p.status == "converged" for p in rep24.euclidean_controlled_points))
        self.assertTrue(all(p.status == "converged" for p in rep24.lorentzian_controlled_points))

        for slope in (
            rep24.euclidean_var_slope,
            rep24.euclidean_deficit_slope,
            rep24.euclidean_action_slope,
            rep24.euclidean_focusing_slope,
            rep24.lorentzian_var_slope,
            rep24.lorentzian_deficit_slope,
            rep24.lorentzian_action_slope,
        ):
            self.assertTrue(math.isfinite(slope))
            self.assertGreaterEqual(slope, -2.15)
            self.assertLessEqual(slope, -1.85)
        # Raw eigenvalues of F = Delta - K include H(N_i) = I_4 + O(1/c) boost splitting
        # on the Lorentzian side (whereas ln det F cancels the traceless split at O(c^-2)).
        self.assertTrue(math.isfinite(rep24.lorentzian_focusing_slope))
        self.assertGreaterEqual(rep24.lorentzian_focusing_slope, -1.15)
        self.assertLessEqual(rep24.lorentzian_focusing_slope, -0.85)

        # Naive scaling either fails to converge or fails to contract to carroll_reference
        self.assertTrue(any(p.status != "converged" for p in rep24.euclidean_naive_points))
        self.assertGreater(rep24.lorentzian_naive_points[-1].var_residual, 1e-2)

        # Controlled O(c^-2) contraction vs naive scaling on 1-to-5
        cc15_1 = carroll_connected_coordinates(c15, clock_scale=1.0)
        rep15 = scan_carroll_bulk_contraction(c15, cc15_1, cfg_car, speeds=(2.0, 4.0, 8.0, 16.0))
        self.assertTrue(rep15.carroll_reference.converged)
        self.assertTrue(all(p.status == "converged" for p in rep15.euclidean_controlled_points))
        self.assertTrue(all(p.status == "converged" for p in rep15.lorentzian_controlled_points))
        for slope in (
            rep15.euclidean_var_slope,
            rep15.euclidean_deficit_slope,
            rep15.euclidean_action_slope,
            rep15.euclidean_focusing_slope,
            rep15.lorentzian_var_slope,
            rep15.lorentzian_deficit_slope,
            rep15.lorentzian_action_slope,
        ):
            self.assertTrue(math.isfinite(slope))
            self.assertGreaterEqual(slope, -2.15)
            self.assertLessEqual(slope, -1.85)
        self.assertTrue(math.isfinite(rep15.lorentzian_focusing_slope))
        self.assertGreaterEqual(rep15.lorentzian_focusing_slope, -1.15)
        self.assertLessEqual(rep15.lorentzian_focusing_slope, -0.85)

        naive15_euc_bad = any(p.status != "converged" for p in rep15.euclidean_naive_points)
        naive15_lor_bad = (
            any(p.status != "converged" for p in rep15.lorentzian_naive_points)
            or rep15.lorentzian_naive_points[-1].var_residual > 1e-2
        )
        self.assertTrue(naive15_euc_bad or naive15_lor_bad)

    def test_discretization_comparison_symmetric_hopping_vs_simplicial_dirac(self) -> None:
        c15 = one_to_five_complex()
        asym = asymmetric_one_to_five_coordinates()
        rep = compare_matter_discretizations(c15, asym, ComplexMatterConfig(), kappa=1.0)
        self.assertIsInstance(rep, DiscretizationComparisonReport)
        self.assertIs(rep.evidence, EvidenceTier.MODEL)
        self.assertEqual(rep.kappa, 1.0)
        self.assertTrue(rep.symmetric_hopping.converged)
        self.assertTrue(rep.simplicial_dirac.converged)
        self.assertLess(rep.symmetric_hopping.certified_gradient_norm, 1e-8)
        self.assertLess(rep.simplicial_dirac.certified_gradient_norm, 1e-8)
        self.assertGreater(rep.variable_difference_norm, 1e-5)
        self.assertGreater(rep.max_deficit_difference, 1e-5)
        self.assertGreater(rep.action_difference, 1e-3)
        self.assertGreater(rep.focusing_margin_difference, 1e-5)
        self.assertGreater(rep.fermion_action_difference, 1e-2)
        self.assertGreater(rep.lifted_displacement_eigenvalue_difference, 1e-5)

        # Also compare on 2-to-4 mixed-causal Lorentzian
        c24 = pachner_two_to_four_complex()
        mc24 = mixed_causal_lorentzian_coordinates("2-to-4")
        rep24 = compare_matter_discretizations(c24, mc24, ComplexMatterConfig(), kappa=-1.0)
        self.assertTrue(rep24.symmetric_hopping.converged)
        self.assertTrue(rep24.simplicial_dirac.converged)
        self.assertEqual(rep24.lifted_displacement_eigenvalue_difference, 0.0)

    def test_fixed_boundary_refinement_ladder(self) -> None:
        rep = run_refinement_ladder(ComplexMatterConfig(matter_weight=0.005), kappa=1.0, clock_scale=0.25)
        self.assertIsInstance(rep, RefinementLadderReport)
        self.assertIs(rep.evidence, EvidenceTier.MODEL)
        self.assertEqual(rep.kappa, 1.0)
        self.assertEqual(len(rep.levels), 3)

        expected_counts = (
            ("1-to-5", 5, 1, 5, 10, 4, 1),
            ("1-to-9", 9, 2, 10, 20, 8, 2),
            ("1-to-13", 13, 3, 15, 30, 12, 3),
        )
        for lvl, (name, n_sim, n_v, n_e, n_h, d_rank, b_cnt) in zip(
            rep.levels, expected_counts, strict=True
        ):
            self.assertIsInstance(lvl, RefinementLevelResult)
            self.assertEqual(lvl.name, name)
            self.assertEqual(lvl.n_simplices, n_sim)
            self.assertEqual(lvl.n_interior_vertices, n_v)
            self.assertEqual(lvl.n_interior_edges, n_e)
            self.assertEqual(lvl.n_interior_hinges, n_h)
            self.assertEqual(lvl.displacement_rank, d_rank)
            self.assertEqual(lvl.bulk_count, b_cnt)
            self.assertTrue(lvl.solution.converged)
            self.assertLess(lvl.solution.certified_gradient_norm, 1e-8)
            self.assertGreater(lvl.max_abs_deficit, 1e-5)
            self.assertGreater(lvl.min_focusing_eigenvalue, 0.0)
            self.assertGreater(lvl.mean_hinge_area, 0.0)
            self.assertTrue(np.all(lvl.solution.lifted_modes.displacement_eigenvalues > 0.0))
            self.assertTrue(np.all(lvl.solution.lifted_modes.bulk_eigenvalues < -1.0))

        ctrl = rep.control_two_to_four
        self.assertEqual(ctrl.n_simplices, 4)
        self.assertEqual(ctrl.n_interior_vertices, 0)
        self.assertEqual(ctrl.n_interior_edges, 1)
        self.assertEqual(ctrl.n_interior_hinges, 4)
        self.assertEqual(ctrl.displacement_rank, 0)
        self.assertEqual(ctrl.bulk_count, 1)
        self.assertTrue(ctrl.solution.converged)
        self.assertLess(ctrl.solution.certified_gradient_norm, 1e-8)
        self.assertGreater(ctrl.max_abs_deficit, 1e-5)
        self.assertGreater(ctrl.min_focusing_eigenvalue, 0.0)

    def test_lifted_mode_helpers_and_validation_guards(self) -> None:
        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()

        # Vacuum fast-path (matter_weight=0.0)
        sol_vac = solve_complex_bulk(c15, coords, ComplexMatterConfig(matter_weight=0.0), kappa=1.0)
        self.assertTrue(sol_vac.converged)
        self.assertEqual(sol_vac.iterations, 0)
        np.testing.assert_allclose(sol_vac.variables, c15.flat_interior_edge_squares(coords, 1.0), atol=1e-14)
        self.assertEqual(sol_vac.lifted_modes.morse_inertia, (1, 4, 0))

        # Single simplex (n_int == 0) edge case
        single = SimplicialFourComplex(((0, 1, 2, 3, 4),), name="single")
        sol_single = solve_complex_bulk(single, regular_bulk_boundary(), ComplexMatterConfig(), kappa=1.0)
        self.assertTrue(sol_single.converged)
        self.assertEqual(sol_single.variables.shape, (0,))
        self.assertEqual(sol_single.hessian.shape, (0, 0))
        self.assertEqual(sol_single.lifted_modes.morse_inertia, (0, 0, 0))

        # Validation guards
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, kappa=0.0, use_carroll_q=False)
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, tol=0.0)
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, max_iter=0)
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, continuation_steps=0)
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, fd_step=-1e-6)
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, initial_vars=[0.0, 1.0])
        with self.assertRaises(TypeError):
            solve_complex_bulk(c15, coords, kappa=True)  # type: ignore[arg-type]
        with self.assertRaises(BulkDomainError):
            solve_complex_bulk(c15, np.zeros((6, 4)), kappa=1.0)

        with self.assertRaises(ValueError):
            analyze_lifted_modes(c15, coords, np.eye(3))
        with self.assertRaises(ValueError):
            analyze_lifted_modes(c15, coords, np.full((5, 5), float("nan")))
        with self.assertRaises(TypeError):
            analyze_lifted_modes(c15, coords, np.eye(5), kappa=False)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            scan_carroll_bulk_contraction(c15, coords, speeds=(2.0,))
        with self.assertRaises(ValueError):
            scan_carroll_bulk_contraction(c15, coords, speeds=(2.0, 2.0))
        with self.assertRaises(ValueError):
            scan_carroll_bulk_contraction(c15, coords, speeds=(0.0, 4.0))
        with self.assertRaises(ValueError):
            run_refinement_ladder(clock_scale=0.0)


if __name__ == "__main__":
    unittest.main()
