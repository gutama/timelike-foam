"""Tests for coupled complex bulk dynamics, lifted modes, Carroll contraction, and refinement."""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import replace
from functools import cache
from typing import Any
from unittest.mock import patch

import numpy as np

from examples import bulk_dynamics_benchmark as ledger_benchmark
from timelike_foam import bulk_dynamics as bulk_dynamics_module
from timelike_foam.bulk_dynamics import (
    CarrollBulkContractionPoint,
    CarrollBulkContractionReport,
    ComplexBulkSolution,
    DiscretizationComparisonReport,
    LiftedModeSpectrum,
    RefinementLadderReport,
    RefinementLevelResult,
    _FlatChart,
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
    evaluate_complex_regge,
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
    euclidean_nested_coordinates,
    mixed_causal_lorentzian_coordinates,
    one_to_five_complex,
    pachner_two_to_four_complex,
    refinement_ladder,
    regular_one_to_five_coordinates,
)

_CARROLL_CFG = ComplexMatterConfig(scaling_mode="carroll")


@cache
def _contraction_report(which: str) -> CarrollBulkContractionReport:
    """Two-sided contraction scans (cached: shared by the slope and naive-limit tests)."""
    if which == "2-to-4":
        c24 = pachner_two_to_four_complex()
        return scan_carroll_bulk_contraction(
            c24, carroll_connected_coordinates(c24, clock_scale=0.25), _CARROLL_CFG
        )
    c15 = one_to_five_complex()
    return scan_carroll_bulk_contraction(
        c15,
        carroll_connected_coordinates(c15, clock_scale=0.25),
        _CARROLL_CFG,
        speeds=(2.0, 4.0, 8.0, 16.0),
        gauge_slice=True,
    )


def _max_deficit(sol: ComplexBulkSolution) -> float:
    geom = sol.evaluation.geometry
    assert isinstance(geom, BulkComplexGeometry)
    return float(np.max(np.abs(geom.hinge_deficits)))


class BulkDynamicsTests(unittest.TestCase):
    def assert_epsilon_squared_holonomy(self, sol: ComplexBulkSolution) -> None:
        # Holonomy commutators of a nearly flat complex scale as eps^2, with
        # eps the largest deficit angle.
        eps = _max_deficit(sol)
        commutator = sol.evaluation.connection.max_holonomy_commutator
        self.assertGreater(commutator, 0.25 * eps * eps)
        self.assertLess(commutator, 4.0 * eps * eps)

    def test_euclidean_one_to_five_regular_pr18_match_and_asymmetric_lifted_modes(self) -> None:
        c15 = one_to_five_complex()
        cfg = ComplexMatterConfig()

        sol_reg = solve_complex_bulk(c15, regular_one_to_five_coordinates(), cfg, kappa=1.0)
        self.assertIsInstance(sol_reg, ComplexBulkSolution)
        self.assertIsInstance(sol_reg.evaluation, ComplexMatterEvaluation)
        self.assertIs(sol_reg.evidence, EvidenceTier.MODEL)
        self.assertTrue(sol_reg.converged)
        self.assertFalse(sol_reg.use_carroll_q)
        self.assertFalse(sol_reg.gauge_slice)
        self.assertFalse(sol_reg.pinned_vertices)
        self.assertEqual(sol_reg.held_gradient_norm, 0.0)
        self.assertLess(sol_reg.gradient_norm, 1e-8)
        self.assertLess(sol_reg.certified_gradient_norm, 1e-8)
        self.assertLess(sol_reg.slice_gradient_norm, 1e-8)

        # PR #18 equivalence on the regular 1-to-5 (acceptance threshold 1e-7).
        pr18_cfg = BulkMatterConfig()
        pr18 = solve_regular_bulk(pr18_cfg)
        pr18_flat = evaluate_bulk_regge(
            regular_bulk_boundary(),
            flat_radial_squares(regular_bulk_boundary()),
            newton_constant=pr18_cfg.newton_constant,
        )
        np.testing.assert_allclose(
            sol_reg.variables, pr18.evaluation.geometry.radial_squares, atol=1e-10
        )
        reg_geom = sol_reg.evaluation.geometry
        assert isinstance(reg_geom, BulkComplexGeometry)
        np.testing.assert_allclose(
            reg_geom.hinge_deficits, pr18.evaluation.geometry.deficits, atol=1e-10
        )
        self.assertAlmostEqual(
            sol_reg.evaluation.fermion_action, pr18.evaluation.fermion_action, places=9
        )
        self.assertAlmostEqual(
            sol_reg.evaluation.boson_action, pr18.evaluation.boson_action, places=9
        )
        np.testing.assert_allclose(sol_reg.gradient, pr18.gradient, atol=1e-7)
        self.assertAlmostEqual(
            sol_reg.evaluation.total_action,
            pr18.evaluation.total_action - pr18_flat.action,
            places=10,
        )
        self.assert_epsilon_squared_holonomy(sol_reg)

        # Regular S5-symmetric 1-to-5: mixing vanishes up to finite-difference
        # error, four positive lifted modes and one negative bulk mode.
        spec_reg = sol_reg.lifted_modes
        self.assertIsInstance(spec_reg, LiftedModeSpectrum)
        self.assertIs(spec_reg.evidence, EvidenceTier.EXACT)
        self.assertEqual(spec_reg.displacement_rank, 4)
        self.assertEqual(spec_reg.bulk_count, 1)
        self.assertEqual(spec_reg.morse_inertia, (1, 0, 4))
        self.assertLess(spec_reg.mixing_norm, 1e-4)
        self.assertTrue(np.all(spec_reg.displacement_eigenvalues > 1e-5))
        self.assertLess(
            float(np.ptp(spec_reg.displacement_eigenvalues)),
            1e-2 * float(np.min(spec_reg.displacement_eigenvalues)),
        )
        self.assertLess(float(spec_reg.bulk_eigenvalues[0]), -1.0)
        self.assertAlmostEqual(float(np.sum(spec_reg.displacement_weights)), 4.0, places=10)
        np.testing.assert_allclose(sol_reg.hessian, sol_reg.hessian.T, atol=0.0)

        # Asymmetric 1-to-5 breaks the S5 symmetry: the lifted spectrum splits
        # and the displacement/bulk mixing is nonzero.
        sol_asym = solve_complex_bulk(c15, asymmetric_one_to_five_coordinates(), cfg, kappa=1.0)
        self.assertTrue(sol_asym.converged)
        self.assertLess(sol_asym.certified_gradient_norm, 1e-8)
        self.assertGreater(_max_deficit(sol_asym), 1e-4)
        self.assertGreater(sol_asym.evaluation.focusing_min_eigenvalue, 0.0)
        self.assert_epsilon_squared_holonomy(sol_asym)

        spec_asym = sol_asym.lifted_modes
        self.assertEqual(spec_asym.displacement_rank, 4)
        self.assertEqual(spec_asym.bulk_count, 1)
        self.assertEqual(spec_asym.morse_inertia, (1, 0, 4))
        self.assertTrue(np.all(spec_asym.displacement_eigenvalues > 1e-5))
        self.assertGreater(
            float(np.max(spec_asym.displacement_eigenvalues)),
            2.0 * float(np.min(spec_asym.displacement_eigenvalues)),
        )
        self.assertGreater(spec_asym.mixing_norm, 1e-2)
        self.assertLess(float(spec_asym.bulk_eigenvalues[0]), -1.0)
        self.assertAlmostEqual(float(np.sum(spec_asym.displacement_weights)), 4.0, places=10)

        # The interior vertex moves off its reference position along the flat family.
        shift = sol_asym.base_coordinates - asymmetric_one_to_five_coordinates()
        self.assertGreater(float(np.linalg.norm(shift[5])), 1e-2)
        np.testing.assert_array_equal(shift[:5], np.zeros((5, 4)))

    def test_lorentzian_mixed_causal_one_to_five_pinned_and_two_to_four(self) -> None:
        cfg = ComplexMatterConfig()

        # Mixed-causal 1-to-5: the free interior vertex runs away, so it is
        # pinned and only the bulk equation is solved; the displacement force
        # is reported as the held gradient.
        c15 = one_to_five_complex()
        mc15 = mixed_causal_lorentzian_coordinates("1-to-5")
        sol15 = solve_complex_bulk(c15, mc15, cfg, kappa=-1.0, pin_interior_vertices=True)
        self.assertTrue(sol15.converged)
        self.assertTrue(sol15.pinned_vertices)
        self.assertLess(sol15.slice_gradient_norm, 1e-8)
        self.assertGreater(sol15.held_gradient_norm, 1e-2)
        np.testing.assert_array_equal(sol15.base_coordinates, c15.coords_array(mc15))
        geom15 = sol15.evaluation.geometry
        assert isinstance(geom15, BulkComplexGeometry)
        by_type: dict[FaceCausalType, list[float]] = {}
        for d, ct in zip(geom15.hinge_deficits, geom15.hinge_causal_types, strict=True):
            by_type.setdefault(ct, []).append(abs(float(d)))
        self.assertGreater(max(by_type[FaceCausalType.SPACELIKE]), 1e-4)
        self.assertGreater(max(by_type[FaceCausalType.TIMELIKE]), 1e-4)
        self.assertGreater(sol15.evaluation.focusing_min_eigenvalue, 0.0)
        self.assert_epsilon_squared_holonomy(sol15)
        spec15 = sol15.lifted_modes
        self.assertEqual(spec15.displacement_rank, 4)
        self.assertEqual(spec15.bulk_count, 1)
        self.assertEqual(spec15.morse_inertia, (0, 0, 5))
        self.assertGreater(float(spec15.bulk_eigenvalues[0]), 1.0)

        # Mixed-causal 2-to-4: no interior vertices, full certification.
        c24 = pachner_two_to_four_complex()
        mc24 = mixed_causal_lorentzian_coordinates("2-to-4")
        sol24 = solve_complex_bulk(c24, mc24, cfg, kappa=-1.0)
        self.assertTrue(sol24.converged)
        self.assertFalse(sol24.pinned_vertices)
        self.assertLess(sol24.certified_gradient_norm, 1e-8)
        self.assertEqual(sol24.lifted_modes.displacement_rank, 0)
        self.assertEqual(sol24.lifted_modes.bulk_count, 1)
        self.assertEqual(len(sol24.lifted_modes.displacement_eigenvalues), 0)
        self.assertEqual(len(sol24.lifted_modes.bulk_eigenvalues), 1)
        self.assertEqual(sol24.lifted_modes.mixing_norm, 0.0)
        self.assertGreater(_max_deficit(sol24), 1e-5)
        self.assertGreater(sol24.evaluation.focusing_min_eigenvalue, 0.0)
        self.assert_epsilon_squared_holonomy(sol24)

        # Matter-weight continuation reaches the same solution.
        sol24_cont = solve_complex_bulk(c24, mc24, cfg, kappa=-1.0, continuation_steps=2)
        self.assertTrue(sol24_cont.converged)
        np.testing.assert_allclose(sol24_cont.variables, sol24.variables, atol=1e-9)

    def test_carroll_intrinsic_one_to_five(self) -> None:
        c15 = one_to_five_complex()
        sol0 = solve_complex_bulk(c15, carroll_connected_coordinates(c15), _CARROLL_CFG, kappa=0.0)
        self.assertTrue(sol0.converged)
        self.assertTrue(sol0.use_carroll_q)
        self.assertTrue(sol0.gauge_slice)
        self.assertLess(sol0.certified_gradient_norm, 1e-8)
        self.assertLess(sol0.slice_gradient_norm, 1e-8)
        # Carroll spatial shifts are exact symmetries: no force along them.
        self.assertLess(sol0.held_gradient_norm, 1e-8)
        geom0 = sol0.evaluation.geometry
        assert isinstance(geom0, CarrollBulkGeometry)
        self.assertLess(geom0.leading_carroll_schlafli_residual, 1e-11)
        self.assertGreater(float(np.max(np.abs(geom0.hinge_carroll_deficits))), 1e-4)

        # Three exact spatial zero modes, one lifted clock mode, one positive bulk mode.
        spec0 = sol0.lifted_modes
        self.assertEqual(spec0.displacement_rank, 4)
        self.assertEqual(spec0.bulk_count, 1)
        self.assertEqual(spec0.morse_inertia, (1, 3, 1))
        self.assertGreater(float(spec0.bulk_eigenvalues[0]), 10.0)
        self.assertLess(float(np.min(spec0.full_eigenvalues)), -0.1)

    def _assert_contraction(self, rep: CarrollBulkContractionReport) -> None:
        self.assertIsInstance(rep, CarrollBulkContractionReport)
        self.assertIs(rep.evidence, EvidenceTier.MODEL)
        self.assertTrue(rep.carroll_reference.fully_converged)
        for pts in (rep.euclidean_controlled_points, rep.lorentzian_controlled_points):
            for p in pts:
                self.assertIsInstance(p, CarrollBulkContractionPoint)
                self.assertIn(p.status, ("converged", "constrained-converged") if rep.gauge_slice else ("converged",))
                self.assertLess(p.gradient_norm, 2e-8)
                if p.status == "converged":
                    self.assertLess(p.full_gradient_norm, 2e-8)
                else:
                    self.assertGreaterEqual(p.full_gradient_norm, 2e-8)
                self.assertTrue(math.isfinite(p.var_residual))
                # Every evaluation of a controlled solve stayed on the
                # cancellation-free clock-sector reconstruction.
                assert p.solution is not None
                self.assertEqual(p.solution.clock_fallback_evaluations, 0)
        for slope in (
            rep.euclidean_var_slope,
            rep.euclidean_deficit_slope,
            rep.euclidean_action_slope,
            rep.euclidean_focusing_slope,
            rep.lorentzian_var_slope,
            rep.lorentzian_deficit_slope,
            rep.lorentzian_action_slope,
            # ln |det F| is gauge invariant, so both sides contract at O(c^-2);
            # the raw Lorentzian minimum eigenvalue of F is frame dependent.
            rep.lorentzian_focusing_slope,
        ):
            self.assertTrue(math.isfinite(slope))
            self.assertGreaterEqual(slope, -2.15)
            self.assertLessEqual(slope, -1.85)

    def _assert_naive_diagnostics(self, rep: CarrollBulkContractionReport) -> None:
        naive = (*rep.euclidean_naive_points, *rep.lorentzian_naive_points)
        accepted = ("converged", "constrained-converged") if rep.gauge_slice else ("converged",)
        failed = [p for p in naive if p.status not in accepted]
        for p in failed:
            # Failures are recorded, never fitted: NaN residuals plus a reason.
            self.assertIn(p.status, ("not-converged", "domain-failure", "solver-error"))
            self.assertTrue(p.failure_reason)
            self.assertTrue(math.isnan(p.var_residual))
            self.assertTrue(math.isnan(p.deficit_residual))
            self.assertTrue(math.isnan(p.action_residual))
        # Accepted naive points have finite residuals; no failure is a
        # mathematical claim of instability or absence of stationary points.
        for p in naive:
            if p.status in accepted:
                self.assertTrue(math.isfinite(p.var_residual))
                self.assertEqual(p.status == "converged", p.full_gradient_norm < 2e-8)

    def test_two_sided_contraction_two_to_four(self) -> None:
        rep = _contraction_report("2-to-4")
        self.assertEqual(
            tuple(p.speed for p in rep.euclidean_controlled_points), (2.0, 4.0, 8.0, 16.0, 32.0)
        )
        self._assert_contraction(rep)
        self._assert_naive_diagnostics(rep)

    def test_two_sided_contraction_one_to_five(self) -> None:
        rep = _contraction_report("1-to-5")
        self.assertEqual(
            tuple(p.speed for p in rep.lorentzian_controlled_points), (2.0, 4.0, 8.0, 16.0)
        )
        self._assert_contraction(rep)
        self._assert_naive_diagnostics(rep)
        self.assertTrue(rep.gauge_slice)
        for point in (rep.euclidean_controlled_points[0], rep.lorentzian_controlled_points[0]):
            self.assertEqual(point.status, "constrained-converged")
            self.assertGreater(point.full_gradient_norm, 2e-8)
            self.assertGreater(point.held_gradient_norm, 0.0)
            assert point.solution is not None
            self.assertEqual(point.solution.stationarity, "constrained")

    def test_constrained_clock_contraction_is_stable_under_step_change(self) -> None:
        """Independent 25% step change on the sensitive Euclidean clock fit."""
        cpx = one_to_five_complex()
        coords = carroll_connected_coordinates(cpx)
        nominal = 0.04 * float(np.median(np.abs(cpx.flat_clock_squares(coords))))
        speeds = (4.0, 8.0, 16.0)
        fits = []
        residuals = []
        for factor in (1.0, 0.75):
            h = factor * nominal
            ref = solve_complex_bulk(cpx, coords, _CARROLL_CFG, kappa=0.0, tol=2e-9, fd_step=h)
            self.assertTrue(ref.fully_converged)
            values = []
            for speed in speeds:
                sol = solve_complex_bulk(
                    cpx, coords, _CARROLL_CFG, kappa=1.0 / speed**2,
                    use_carroll_q=True, gauge_slice=True, initial_vars=ref.variables,
                    tol=2e-9, max_iter=12, fd_step=h,
                )
                self.assertEqual(sol.stationarity, "constrained")
                self.assertLess(sol.slice_gradient_norm, 2e-8)
                values.append(float(np.linalg.norm(sol.variables - ref.variables)))
            self.assertTrue(all(v > 0.0 for v in values))
            fits.append(float(np.polyfit(np.log(speeds), np.log(values), 1)[0]))
            residuals.append(np.asarray(values))
        self.assertLess(abs(fits[0] - fits[1]), 5e-3)
        np.testing.assert_allclose(residuals[0], residuals[1], rtol=1e-3, atol=1e-12)

    def test_euclidean_high_speed_action_matches_schlafli_integral(self) -> None:
        """Check the c^3-amplified raw action against its radial gradient primitive."""
        report = _contraction_report("2-to-4")
        point = report.euclidean_controlled_points[-1]
        self.assertEqual(point.speed, 32.0)
        self.assertEqual(point.status, "converged")
        sol = point.solution
        assert sol is not None
        geom = sol.evaluation.geometry
        assert isinstance(geom, BulkComplexGeometry)
        cpx, coords, kappa = geom.complex, geom.reference_coords, geom.kappa
        s_flat = cpx.flat_interior_edge_squares(coords, kappa)
        delta = geom.interior_edge_squares - s_flat
        integrals = []
        for order in (8, 16):
            nodes, weights = np.polynomial.legendre.leggauss(order)
            integral = 0.0
            for node, weight in zip(nodes, weights, strict=True):
                s = s_flat + 0.5 * (1.0 + node) * delta
                gradient = evaluate_complex_regge(
                    cpx, coords, s, kappa=kappa, newton_constant=_CARROLL_CFG.newton_constant,
                ).gradient
                integral += 0.5 * float(weight) * float(gradient @ delta)
            integrals.append(-integral / (kappa * math.sqrt(kappa)))
        bound = ledger_benchmark.action_roundoff_unit(32.0)
        self.assertLess(abs(integrals[0] - integrals[1]), bound / 4)
        for integral in integrals:
            self.assertLess(abs(integral - sol.evaluation.gravitational_action), bound)
            total = integral + _CARROLL_CFG.matter_weight * (
                sol.evaluation.fermion_action + sol.evaluation.boson_action
            )
            residual = abs(total - report.carroll_reference.evaluation.total_action)
            self.assertLess(abs(residual - point.action_residual), bound)

    def test_sensitive_carroll_ledger_matches_current_backend(self) -> None:
        """CI replays the formerly omitted cases using the shared scan cache."""
        section = json.loads(ledger_benchmark.LEDGER_PATH.read_text(encoding="utf-8"))["3_carroll_and_contraction"]
        errors = []
        for label, fixture in (("contraction_one_to_five_constrained", "1-to-5"), ("contraction_two_to_four", "2-to-4")):
            actual = ledger_benchmark._contraction(_contraction_report(fixture))
            ledger_benchmark._validate_contraction(actual, required=True)
            ledger_benchmark._compare(section[label], actual, f"ledger.3_carroll_and_contraction.{label}", errors)
        cpx = one_to_five_complex()
        sol = solve_complex_bulk(cpx, carroll_connected_coordinates(cpx), _CARROLL_CFG, kappa=0.0)
        intrinsic = ledger_benchmark._solution(sol)
        intrinsic["gauge_null_check"] = ledger_benchmark._carroll_gauge_probe(sol, _CARROLL_CFG)
        expected = section["intrinsic_one_to_five"]
        ledger_benchmark._validate_and_normalize_gauge(expected)
        ledger_benchmark._validate_and_normalize_gauge(intrinsic)
        ledger_benchmark._compare(expected, intrinsic, "ledger.3_carroll_and_contraction.intrinsic_one_to_five", errors)
        self.assertEqual(errors, [])

    def test_solver_counts_clock_sector_fallbacks(self) -> None:
        c24 = pachner_two_to_four_complex()
        coords = carroll_connected_coordinates(c24, clock_scale=0.25)
        clean = solve_complex_bulk(
            c24, coords, _CARROLL_CFG, kappa=-0.25, use_carroll_q=True, max_iter=3
        )
        self.assertEqual(clean.clock_fallback_evaluations, 0)

        real_regge = bulk_dynamics_module.evaluate_complex_regge
        real_matter = bulk_dynamics_module.evaluate_complex_matter

        def flagged_regge(*args: Any, **kw: Any) -> BulkComplexGeometry:
            return replace(real_regge(*args, **kw), clock_fallback_simplices=(0,))

        def flagged_matter(*args: Any, **kw: Any) -> ComplexMatterEvaluation:
            ev = real_matter(*args, **kw)
            assert isinstance(ev.geometry, BulkComplexGeometry)
            return replace(ev, geometry=replace(ev.geometry, clock_fallback_simplices=(0,)))

        with (
            patch.object(bulk_dynamics_module, "evaluate_complex_regge", flagged_regge),
            patch.object(bulk_dynamics_module, "evaluate_complex_matter", flagged_matter),
        ):
            flagged = solve_complex_bulk(
                c24, coords, _CARROLL_CFG, kappa=-0.25, use_carroll_q=True, max_iter=3
            )
        self.assertGreater(flagged.clock_fallback_evaluations, 0)
        np.testing.assert_array_equal(flagged.variables, clean.variables)

    def test_contraction_rejects_uncertified_reference(self) -> None:
        ref = _contraction_report("2-to-4").carroll_reference
        c24 = pachner_two_to_four_complex()
        bad_ref = replace(ref, converged=False, fully_converged=False)
        with patch("timelike_foam.bulk_dynamics.solve_complex_bulk", return_value=bad_ref) as solve:
            with self.assertRaisesRegex(BulkDomainError, "reference did not certify"):
                scan_carroll_bulk_contraction(c24, carroll_connected_coordinates(c24))
            self.assertEqual(solve.call_count, 1)

    def test_contraction_matches_initialization_and_budget(self) -> None:
        fixture = _contraction_report("2-to-4")
        ref = fixture.carroll_reference
        good = fixture.euclidean_controlled_points[0].solution
        assert good is not None
        stalled = replace(good, converged=False, fully_converged=False)
        c24 = pachner_two_to_four_complex()
        outcomes = [ref, good, good, good, good, stalled,
                    BulkDomainError("domain exit"), ValueError("numerical failure"), stalled]
        with patch("timelike_foam.bulk_dynamics.solve_complex_bulk", side_effect=outcomes) as solve:
            rep = scan_carroll_bulk_contraction(
                c24, carroll_connected_coordinates(c24), speeds=(2.0, 4.0), max_iter=7,
            )
        for call in solve.call_args_list[1:]:
            self.assertEqual(call.kwargs["max_iter"], 7)
            self.assertFalse(call.kwargs["gauge_slice"])
            np.testing.assert_array_equal(call.kwargs["initial_vars"], ref.variables)
        self.assertEqual(
            [p.status for p in (*rep.euclidean_naive_points, *rep.lorentzian_naive_points)],
            ["not-converged", "domain-failure", "solver-error", "not-converged"],
        )
        self.assertTrue(all(math.isnan(p.var_residual) for p in (
            *rep.euclidean_naive_points, *rep.lorentzian_naive_points,
        )))

    def test_discretization_comparison_symmetric_hopping_vs_simplicial_dirac(self) -> None:
        c15 = one_to_five_complex()
        rep = compare_matter_discretizations(
            c15, asymmetric_one_to_five_coordinates(), ComplexMatterConfig(), kappa=1.0
        )
        self.assertIsInstance(rep, DiscretizationComparisonReport)
        self.assertIs(rep.evidence, EvidenceTier.MODEL)
        self.assertEqual(rep.kappa, 1.0)
        self.assertTrue(rep.symmetric_hopping.converged)
        self.assertTrue(rep.simplicial_dirac.converged)
        self.assertLess(rep.symmetric_hopping.certified_gradient_norm, 1e-8)
        self.assertLess(rep.simplicial_dirac.certified_gradient_norm, 1e-8)
        self.assertGreater(rep.variable_difference_norm, 1e-4)
        self.assertGreater(rep.max_deficit_difference, 1e-6)
        self.assertGreater(rep.action_difference, 1e-3)
        self.assertGreater(rep.fermion_action_difference, 1e-1)
        self.assertGreater(rep.lifted_displacement_eigenvalue_difference, 1e-6)

        c24 = pachner_two_to_four_complex()
        rep24 = compare_matter_discretizations(
            c24, mixed_causal_lorentzian_coordinates("2-to-4"), ComplexMatterConfig(), kappa=-1.0
        )
        self.assertTrue(rep24.symmetric_hopping.converged)
        self.assertTrue(rep24.simplicial_dirac.converged)
        self.assertGreater(rep24.fermion_action_difference, 1e-3)
        self.assertGreater(rep24.action_difference, 1e-5)
        self.assertEqual(rep24.lifted_displacement_eigenvalue_difference, 0.0)

    def test_fixed_boundary_refinement_ladder(self) -> None:
        rep = run_refinement_ladder()
        self.assertIsInstance(rep, RefinementLadderReport)
        self.assertIs(rep.evidence, EvidenceTier.MODEL)
        self.assertEqual(rep.kappa, 1.0)
        self.assertEqual(len(rep.levels), 3)
        self.assertEqual(
            tuple(lvl.bulk_count for lvl in (*rep.levels, rep.control_two_to_four)), (1, 2, 3, 1)
        )
        self.assertEqual(
            tuple(lvl.displacement_rank for lvl in (*rep.levels, rep.control_two_to_four)),
            (4, 8, 12, 0),
        )

        expected_counts = (
            ("1-to-5", 5, 1, 5, 10),
            ("1-to-9", 9, 2, 10, 20),
            ("1-to-13", 13, 3, 15, 30),
        )
        for lvl, (name, n_sim, n_v, n_e, n_h) in zip(rep.levels, expected_counts, strict=True):
            self.assertIsInstance(lvl, RefinementLevelResult)
            self.assertEqual(lvl.name, name)
            self.assertEqual(lvl.n_simplices, n_sim)
            self.assertEqual(lvl.n_interior_vertices, n_v)
            self.assertEqual(lvl.n_interior_edges, n_e)
            self.assertEqual(lvl.n_interior_hinges, n_h)
            sol = lvl.solution
            # Interior vertices are pinned: the bulk equations are certified and
            # the displacement force is reported separately.
            self.assertTrue(sol.pinned_vertices)
            self.assertTrue(sol.converged)
            self.assertLess(sol.slice_gradient_norm, 1e-8)
            self.assertGreater(sol.held_gradient_norm, 0.0)
            self.assertLess(sol.held_gradient_norm, 1e-3)
            self.assertGreater(lvl.max_abs_deficit, 1e-4)
            self.assertGreater(lvl.min_focusing_eigenvalue, 0.0)
            self.assertGreater(lvl.mean_hinge_area, 0.0)
            self.assertTrue(np.all(sol.lifted_modes.bulk_eigenvalues < -1.0))

        ctrl = rep.control_two_to_four
        self.assertEqual(ctrl.n_simplices, 4)
        self.assertEqual(ctrl.n_interior_vertices, 0)
        self.assertEqual(ctrl.n_interior_edges, 1)
        self.assertEqual(ctrl.n_interior_hinges, 4)
        self.assertTrue(ctrl.solution.converged)
        self.assertFalse(ctrl.solution.pinned_vertices)
        self.assertLess(ctrl.solution.certified_gradient_norm, 1e-8)
        self.assertGreater(ctrl.max_abs_deficit, 1e-5)
        self.assertGreater(ctrl.min_focusing_eigenvalue, 0.0)

    def test_nested_coordinates_are_volume_balanced(self) -> None:
        np.testing.assert_array_equal(
            euclidean_nested_coordinates(one_to_five_complex()),
            asymmetric_one_to_five_coordinates(),
        )
        for cpx in refinement_ladder():
            coords = euclidean_nested_coordinates(cpx)
            vols = [
                abs(
                    float(
                        np.linalg.det(
                            np.array(
                                [
                                    coords[cpx.vertex_index[v]] - coords[cpx.vertex_index[sig[0]]]
                                    for v in sig[1:]
                                ]
                            )
                        )
                    )
                )
                for sig in cpx.simplices
            ]
            self.assertLess(max(vols) / min(vols), 3.0)
            squares = np.abs(cpx.flat_interior_edge_squares(coords, 1.0))
            self.assertGreater(float(np.min(squares)), 0.03)
        with self.assertRaises(ValueError):
            euclidean_nested_coordinates(pachner_two_to_four_complex())

    def test_flat_chart_is_exactly_quadratic_and_tangent_consistent(self) -> None:
        c15 = one_to_five_complex()
        coords = asymmetric_one_to_five_coordinates()
        rng = np.random.default_rng(7)
        for mode, kappa in (("s", 1.0), ("s", -1.0), ("q", 0.25), ("clock", 0.0)):
            chart = _FlatChart(c15, coords, mode=mode, kappa=kappa)
            self.assertEqual(chart.n_w, len(c15.interior_edges))
            ref = (
                c15.flat_clock_squares(coords)
                if mode in ("q", "clock")
                else c15.flat_interior_edge_squares(coords, kappa)
            )
            np.testing.assert_allclose(chart.x_of(np.zeros(chart.n_w)), ref, atol=1e-14)
            w = 1e-2 * rng.normal(size=chart.n_w)
            tan = chart.tangent(w)
            self.assertGreater(float(np.linalg.svd(tan, compute_uv=False)[-1]), 1e-6)
            h = 1e-3
            for j in range(chart.n_w):
                e_j = np.zeros(chart.n_w)
                e_j[j] = h
                # Exactly quadratic: the centered difference is exact.
                np.testing.assert_allclose(
                    (chart.x_of(w + e_j) - chart.x_of(w - e_j)) / (2.0 * h), tan[:, j], atol=1e-10
                )
                # Constant second derivative matches the analytic curvature tensor.
                second = (chart.x_of(w + e_j) - 2.0 * chart.x_of(w) + chart.x_of(w - e_j)) / h**2
                if j < chart.n_y:
                    np.testing.assert_allclose(second, chart.curv_tensor[:, j, j], atol=1e-6)
                else:
                    np.testing.assert_allclose(second, 0.0, atol=1e-6)
            grad = rng.normal(size=chart.n_w)
            curv = chart.curvature_term(grad)
            np.testing.assert_allclose(curv, curv.T, atol=0.0)
            np.testing.assert_allclose(curv[chart.n_y :, :], 0.0, atol=0.0)
            base = chart.base_coords(coords, w, [c15.vertex_index[v] for v in c15.interior_vertices])
            np.testing.assert_array_equal(base[:5], coords[:5])

    def test_lifted_mode_helpers_and_validation_guards(self) -> None:
        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()

        # Vacuum: the flat reference is already stationary; flat family is exactly soft.
        sol_vac = solve_complex_bulk(c15, coords, ComplexMatterConfig(matter_weight=0.0), kappa=1.0)
        self.assertTrue(sol_vac.converged)
        self.assertEqual(sol_vac.iterations, 0)
        np.testing.assert_allclose(
            sol_vac.variables, c15.flat_interior_edge_squares(coords, 1.0), atol=1e-14
        )
        self.assertEqual(sol_vac.lifted_modes.morse_inertia, (1, 4, 0))

        # An explicit zero tolerance overrides the relative default.
        spec = analyze_lifted_modes(c15, coords, sol_vac.hessian, kappa=1.0, zero_tol=1e6)
        self.assertEqual(spec.morse_inertia, (0, 5, 0))
        with self.assertRaises(ValueError):
            analyze_lifted_modes(c15, coords, sol_vac.hessian, zero_tol=0.0)

        # Single simplex (no interior edges).
        single = SimplicialFourComplex(((0, 1, 2, 3, 4),), name="single")
        sol_single = solve_complex_bulk(
            single, regular_bulk_boundary(), ComplexMatterConfig(), kappa=1.0
        )
        self.assertTrue(sol_single.converged)
        self.assertEqual(sol_single.variables.shape, (0,))
        self.assertEqual(sol_single.hessian.shape, (0, 0))
        self.assertEqual(sol_single.lifted_modes.morse_inertia, (0, 0, 0))

        # Validation guards.
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, kappa=0.0, use_carroll_q=False)
        with self.assertRaises(ValueError):
            solve_complex_bulk(c15, coords, kappa=1.0, gauge_slice=True)
        with self.assertRaises(ValueError):
            solve_complex_bulk(
                c15, carroll_connected_coordinates(c15), _CARROLL_CFG, kappa=0.0, gauge_slice=False
            )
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
        with self.assertRaises(ValueError):
            run_refinement_ladder(kappa=-1.0)


if __name__ == "__main__":
    unittest.main()
