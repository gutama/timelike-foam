"""Bulk gravitational dynamics benchmark and evidence ledger.

Run after installation:

    OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py            # print JSON
    OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --write    # refresh ledger
    OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --verify   # check ledger

``--verify`` recomputes every number (or a subset via ``--sections 1 2 4 5``),
checks the requested schema and scientific invariants on both ledgers, and
exits nonzero on failure. Primary physical quantities use ``rtol=1e-4,
atol=1e-8``. Positive contraction residuals use relative comparison (0.1%,
absolute floor 1e-12), not the general absolute certification floor; so do
full and held gradient norms of contraction points above the certification
threshold (the forces a constrained solve leaves). Action
residuals additionally allow four raw Regge-sum rounding units
``eps c^3 / (8 pi G)``, the Carroll normalization's amplification of
machine epsilon; an independent Schlaefli quadrature regression tests one
unit at c=32. A fitted slope is compared within the deviation that its
tail residuals' allowances imply. Exact symmetry-null eigenvalues are compared
as a cluster only after an independent finite-displacement probe and a raw
Hessian null test at the existing Morse classification threshold. Raw
values are always stored. Slopes must use the complete certified tail and
match their recomputed values. See the bulk dynamics documentation for the
cross-backend spread motivating these bounds.

Uncertified solves retain their failure status and NaN residuals. Their
``unverified_`` diagnostic gradients are checked for schema, nonnegativity
and consistency, but are not numerical reference targets. The full replay
takes several minutes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from timelike_foam.bulk_dynamics import (
    CarrollBulkContractionPoint,
    CarrollBulkContractionReport,
    ComplexBulkSolution,
    LiftedModeSpectrum,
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
from timelike_foam.bulk_matter import ComplexMatterConfig, evaluate_carroll_bulk_matter
from timelike_foam.bulk_regge import (
    BulkMatterConfig,
    evaluate_bulk_regge,
    flat_radial_squares,
    regular_bulk_boundary,
    solve_regular_bulk,
)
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

LEDGER_PATH = Path(__file__).with_name("bulk_dynamics_ledger.json")
FLOOR = 1e-8
RTOL = 1e-4
ATOL = 1e-8
DIFF_RTOL = 5e-3
DIFF_ATOL = 1e-7
# Detector and action residuals are small *differences*, not zero modes.
# Do not apply the general absolute certification floor to them. Across the
# OpenBLAS Prescott, Sandybridge, Haswell and SkylakeX kernels their largest
# relative spread is 1.6e-5 (constrained 1-to-5 variables at c=16); that of
# the constrained full and held gradient norms is 3.5e-6.
CONTRACTION_RTOL = 1e-3
CONTRACTION_ATOL = 1e-12
# Raw Regge-sum rounding enters the Carroll-normalized action as an absolute
# error of order one unit eps * c^3 / (8 pi G) (see action_roundoff_unit).
# The largest cross-kernel spread at c >= 16 is 1.5 units.
ACTION_ROUNDOFF_UNITS = 4.0
# Floor on a slope comparison, for the arithmetic of the fit itself.
SLOPE_FIT_ATOL = 1e-9
CERTIFICATION_THRESHOLD = 2e-8
_RESIDUALS = ("var_residual", "deficit_residual", "action_residual", "focusing_residual")
_GRADIENTS = ("slice_gradient_norm", "full_gradient_norm", "held_gradient_norm")
_CERTIFIED = ("converged", "constrained-converged")
_FAILED = ("not-converged", "domain-failure", "solver-error")
SYMMETRIC_MIXING_FLOOR = 1e-4
SYMMETRIC_MIXING_ATOL = 1e-5
# Values of uncertified (non-converged) solves depend on the iteration path,
# so ``--verify`` checks that these keys are present but not their values.
UNVERIFIED = "unverified_"


def _f(value: float) -> float | str:
    """JSON-safe float: NaN is stored as the string ``"nan"``."""
    val = float(value)
    return "nan" if math.isnan(val) else val


def _arr(values: np.ndarray) -> list[float | str]:
    return [_f(v) for v in np.asarray(values, dtype=float).ravel()]


def _spectrum(spec: LiftedModeSpectrum) -> dict[str, Any]:
    return {
        "morse_inertia": list(spec.morse_inertia),
        "displacement_rank": spec.displacement_rank,
        "bulk_count": spec.bulk_count,
        "full_eigenvalues": _arr(spec.full_eigenvalues),
        "displacement_eigenvalues": _arr(spec.displacement_eigenvalues),
        "bulk_eigenvalues": _arr(spec.bulk_eigenvalues),
        "mixing_norm": _f(spec.mixing_norm),
    }


def _solution(sol: ComplexBulkSolution) -> dict[str, Any]:
    ev = sol.evaluation
    geom = ev.geometry
    out: dict[str, Any] = {
        "converged": sol.converged,
        "stationarity": sol.stationarity,
        "pinned_vertices": sol.pinned_vertices,
        "gauge_slice": sol.gauge_slice,
        "use_carroll_q": sol.use_carroll_q,
        "gradient_norm": _f(sol.gradient_norm),
        "certified_gradient_norm": _f(sol.certified_gradient_norm),
        "slice_gradient_norm": _f(sol.slice_gradient_norm),
        "held_gradient_norm": _f(sol.held_gradient_norm),
        "variables": _arr(sol.variables),
        "total_action": _f(ev.total_action),
        "fermion_action": _f(ev.fermion_action),
        "boson_action": _f(ev.boson_action),
        "focusing_min_eigenvalue": _f(ev.focusing_min_eigenvalue),
        "max_holonomy_commutator": _f(ev.connection.max_holonomy_commutator),
        "lifted_modes": _spectrum(sol.lifted_modes),
    }
    if isinstance(geom, CarrollBulkGeometry):
        deficits = np.asarray(geom.hinge_carroll_deficits, dtype=float)
        out["carroll_deficits"] = _arr(deficits)
        out["leading_carroll_schlafli_residual"] = _f(geom.leading_carroll_schlafli_residual)
    else:
        assert isinstance(geom, BulkComplexGeometry)
        deficits = np.asarray(geom.hinge_deficits, dtype=float)
        out["deficits"] = _arr(deficits)
        by_type: dict[str, list[float]] = {}
        for d, ct in zip(deficits, geom.hinge_causal_types, strict=True):
            by_type.setdefault(ct.name.lower(), []).append(abs(float(d)))
        out["hinge_causal_counts"] = {k: len(v) for k, v in sorted(by_type.items())}
        out["max_abs_deficit_by_type"] = {k: max(v) for k, v in sorted(by_type.items())}
        eps = float(np.max(np.abs(deficits))) if deficits.size > 0 else 0.0
        out["holonomy_over_eps_squared"] = (
            _f(ev.connection.max_holonomy_commutator / eps**2) if eps > 0.0 else 0.0
        )
    out["max_abs_deficit"] = _f(float(np.max(np.abs(deficits)))) if deficits.size > 0 else 0.0
    return out


def _point(p: CarrollBulkContractionPoint) -> dict[str, Any]:
    out: dict[str, Any] = {
        "speed": p.speed,
        "kappa": p.kappa,
        "status": p.status,
        # The reason without the path-dependent final gradient it quotes.
        "failure_reason": (p.failure_reason or "").split(" (")[0],
        "var_residual": _f(p.var_residual),
        "deficit_residual": _f(p.deficit_residual),
        "action_residual": _f(p.action_residual),
        "focusing_residual": _f(p.focusing_residual),
    }
    prefix = "" if p.status in ("converged", "constrained-converged") else UNVERIFIED
    out[f"{prefix}slice_gradient_norm"] = _f(p.gradient_norm)
    out[f"{prefix}full_gradient_norm"] = _f(p.full_gradient_norm)
    out[f"{prefix}held_gradient_norm"] = _f(p.held_gradient_norm)
    # Geometry evaluations in the solve that fell back from the cancellation-free
    # clock-sector reconstruction to formed edge squares.
    out[f"{prefix}clock_fallback_evaluations"] = (
        p.solution.clock_fallback_evaluations if p.solution is not None else "nan"
    )
    return out


def _contraction(rep: CarrollBulkContractionReport) -> dict[str, Any]:
    out: dict[str, Any] = {
        "speeds": list(rep.speeds),
        "gauge_slice": rep.gauge_slice,
        "max_iter_per_point": rep.max_iter,
        "certification_threshold": rep.certification_threshold,
        "initialization": "common-intrinsic-carroll-reference",
    }
    for name in (
        "euclidean_controlled_points",
        "lorentzian_controlled_points",
        "euclidean_naive_points",
        "lorentzian_naive_points",
    ):
        out[name] = [_point(p) for p in getattr(rep, name)]
    out["slopes"] = {
        name: _f(getattr(rep, name))
        for name in (
            "euclidean_var_slope",
            "euclidean_deficit_slope",
            "euclidean_action_slope",
            "euclidean_focusing_slope",
            "lorentzian_var_slope",
            "lorentzian_deficit_slope",
            "lorentzian_action_slope",
            "lorentzian_focusing_slope",
        )
    }
    return out


def _carroll_gauge_probe(sol: ComplexBulkSolution, cfg: ComplexMatterConfig) -> dict[str, Any]:
    """Check the raw Hessian and independent finite displacements along exact gauge directions.

    The existing Morse threshold bounds the raw null residual. Do not round
    eigenvalues before recording them; the verifier checks the entire gauge
    cluster only after this independent symmetry probe has passed.
    """
    geom = sol.evaluation.geometry
    assert isinstance(geom, CarrollBulkGeometry)
    cpx = geom.complex
    jac = cpx.carroll_displacement_jacobian(sol.base_coordinates)
    spatial = jac[:, [i for i in range(jac.shape[1]) if i % 4 != 0]]
    basis, sv, _ = np.linalg.svd(spatial, full_matrices=False)
    rank = int(np.sum(sv > 1e-10 * sv[0])) if sv.size else 0
    if rank != 3:
        raise ValueError(f"intrinsic 1-to-5 expected 3 spatial gauge directions, found {rank}")
    basis = basis[:, :rank]
    hessian_scale = max(1.0, float(np.linalg.norm(sol.hessian, ord=2)))
    bound = 1e-9 * hessian_scale  # same scale as analyze_lifted_modes
    hessian_residual = float(np.linalg.norm(sol.hessian @ basis, ord=2))

    def components(ev: Any) -> np.ndarray:
        return np.asarray([ev.total_action, ev.gravitational_action, ev.fermion_action, ev.boson_action])

    base = components(sol.evaluation)
    action_scale = max(1.0, float(np.max(np.abs(base))))
    action_bound = 1e-12 * action_scale
    # Much larger than the solver's finite differences; sample two amplitudes
    # on each of the three independent symmetry directions.
    probe_step = 0.1 * float(np.median(np.abs(sol.variables)))
    action_defect = second_defect = 0.0
    for direction in basis.T:
        for h in (probe_step, 2.0 * probe_step):
            plus = components(evaluate_carroll_bulk_matter(cpx, geom.reference_coords, sol.variables + h * direction, cfg))
            minus = components(evaluate_carroll_bulk_matter(cpx, geom.reference_coords, sol.variables - h * direction, cfg))
            action_defect = max(action_defect, float(np.max(np.abs(plus - base))), float(np.max(np.abs(minus - base))))
            second_defect = max(second_defect, float(np.max(np.abs(plus + minus - 2.0 * base))) / h**2)
    return {
        "rank": rank,
        "hessian_scale": hessian_scale,
        "spectral_zero_bound": bound,
        "raw_hessian_residual": hessian_residual,
        "probe_step": probe_step,
        "probe_action_scale": action_scale,
        "probe_action_bound": action_bound,
        "probe_action_defect": action_defect,
        "probe_second_defect": second_defect,
    }


def _runaway_ray(
    cpx: SimplicialFourComplex,
    coords: np.ndarray,
    cfg: ComplexMatterConfig,
    kappa: float,
    steps: tuple[float, ...],
) -> dict[str, Any]:
    """Pinned reduced action along the steepest-descent ray of the interior vertices."""
    rows = [cpx.vertex_index[v] for v in cpx.interior_vertices]
    ref = solve_complex_bulk(cpx, coords, cfg, kappa=kappa, pin_interior_vertices=True)
    force = cpx.vertex_displacement_jacobian(coords, kappa).T @ ref.gradient
    direction = -force / float(np.linalg.norm(force))
    points: list[dict[str, Any]] = []
    for t in steps:
        moved = coords.copy()
        for i, row in enumerate(rows):
            moved[row] += t * direction[4 * i : 4 * i + 4]
        entry: dict[str, Any] = {
            "t": t,
            "min_abs_edge_square": _f(
                float(np.min(np.abs(cpx.flat_interior_edge_squares(moved, kappa))))
            ),
        }
        try:
            sol = solve_complex_bulk(cpx, moved, cfg, kappa=kappa, pin_interior_vertices=True)
        except BulkDomainError:
            entry["status"] = "domain-failure"
            points.append(entry)
            break
        entry["status"] = "converged" if sol.converged else "not-converged"
        prefix = "" if sol.converged else UNVERIFIED
        entry[f"{prefix}reduced_action_change"] = _f(
            sol.evaluation.total_action - ref.evaluation.total_action
        )
        entry[f"{prefix}held_gradient_norm"] = _f(sol.held_gradient_norm)
        points.append(entry)
    return {"reference_held_gradient_norm": _f(ref.held_gradient_norm), "points": points}


def section_euclidean() -> dict[str, Any]:
    c15 = one_to_five_complex()
    cfg = ComplexMatterConfig()
    sol_reg = solve_complex_bulk(c15, regular_one_to_five_coordinates(), cfg, kappa=1.0)
    pr18_cfg = BulkMatterConfig()
    pr18 = solve_regular_bulk(pr18_cfg)
    pr18_flat = evaluate_bulk_regge(
        regular_bulk_boundary(),
        flat_radial_squares(regular_bulk_boundary()),
        newton_constant=pr18_cfg.newton_constant,
    )
    geom = sol_reg.evaluation.geometry
    assert isinstance(geom, BulkComplexGeometry)
    pr18_diff = {
        "variables": _f(
            np.max(np.abs(sol_reg.variables - pr18.evaluation.geometry.radial_squares))
        ),
        "deficits": _f(np.max(np.abs(geom.hinge_deficits - pr18.evaluation.geometry.deficits))),
        "fermion_action": _f(
            abs(sol_reg.evaluation.fermion_action - pr18.evaluation.fermion_action)
        ),
        "boson_action": _f(abs(sol_reg.evaluation.boson_action - pr18.evaluation.boson_action)),
        "gradient": _f(np.max(np.abs(sol_reg.gradient - pr18.gradient))),
        "total_action": _f(
            abs(
                sol_reg.evaluation.total_action
                - (pr18.evaluation.total_action - pr18_flat.action)
            )
        ),
    }
    asym_coords = asymmetric_one_to_five_coordinates()
    sol_asym = solve_complex_bulk(c15, asym_coords, cfg, kappa=1.0)
    asym = _solution(sol_asym)
    asym["interior_vertex_shift"] = _arr(sol_asym.base_coordinates[5] - asym_coords[5])
    return {
        "config": {"kappa": 1.0, "matter_weight": cfg.matter_weight},
        "regular": {**_solution(sol_reg), "pr18_max_abs_difference": pr18_diff},
        "asymmetric": asym,
    }


def section_lorentzian() -> dict[str, Any]:
    cfg = ComplexMatterConfig()
    c15 = one_to_five_complex()
    mc15 = mixed_causal_lorentzian_coordinates("1-to-5")
    sol15 = solve_complex_bulk(c15, mc15, cfg, kappa=-1.0, pin_interior_vertices=True)
    c24 = pachner_two_to_four_complex()
    sol24 = solve_complex_bulk(
        c24, mixed_causal_lorentzian_coordinates("2-to-4"), cfg, kappa=-1.0
    )
    return {
        "config": {"kappa": -1.0, "matter_weight": cfg.matter_weight},
        "one_to_five_pinned": {
            **_solution(sol15),
            "steepest_descent_ray": _runaway_ray(
                c15, c15.coords_array(mc15), cfg, -1.0, (0.0, 0.05, 0.1, 0.2, 0.3)
            ),
        },
        "two_to_four": _solution(sol24),
    }


def section_carroll() -> dict[str, Any]:
    cfg = ComplexMatterConfig(scaling_mode="carroll")
    c15 = one_to_five_complex()
    sol0 = solve_complex_bulk(c15, carroll_connected_coordinates(c15), cfg, kappa=0.0)
    c24 = pachner_two_to_four_complex()
    rep24 = scan_carroll_bulk_contraction(
        c24, carroll_connected_coordinates(c24, clock_scale=0.25), cfg
    )
    rep15 = scan_carroll_bulk_contraction(
        c15,
        carroll_connected_coordinates(c15, clock_scale=0.25),
        cfg,
        speeds=(2.0, 4.0, 8.0, 16.0),
        gauge_slice=True,
    )
    # Independent unrestricted continuation attempt. Both scalings use the
    # same reference and iteration budget; failures are not a no-root theorem.
    rep15_full = scan_carroll_bulk_contraction(
        c15, carroll_connected_coordinates(c15, clock_scale=0.25), cfg,
        speeds=(2.0, 4.0), max_iter=8,
    )
    intrinsic = _solution(sol0)
    intrinsic["gauge_null_check"] = _carroll_gauge_probe(sol0, cfg)
    return {
        "config": {"clock_scale": 0.25, "scaling_mode": "carroll"},
        "intrinsic_one_to_five": intrinsic,
        "contraction_two_to_four": _contraction(rep24),
        "contraction_one_to_five_constrained": _contraction(rep15),
        "contraction_one_to_five_unrestricted": _contraction(rep15_full),
    }


def section_discretization() -> dict[str, Any]:
    out: dict[str, Any] = {}
    cases = (
        ("euclidean_asymmetric_one_to_five", one_to_five_complex(),
         asymmetric_one_to_five_coordinates(), 1.0, False),
        ("lorentzian_two_to_four", pachner_two_to_four_complex(),
         mixed_causal_lorentzian_coordinates("2-to-4"), -1.0, False),
        ("lorentzian_one_to_five_pinned", one_to_five_complex(),
         mixed_causal_lorentzian_coordinates("1-to-5"), -1.0, True),
    )
    for name, cpx, coords, kappa, pin in cases:
        rep = compare_matter_discretizations(
            cpx, coords, ComplexMatterConfig(), kappa=kappa, pin_interior_vertices=pin
        )
        out[name] = {
            "symmetric_hopping_converged": rep.symmetric_hopping.converged,
            "simplicial_dirac_converged": rep.simplicial_dirac.converged,
            "symmetric_hopping_slice_gradient_norm": _f(
                rep.symmetric_hopping.slice_gradient_norm
            ),
            "simplicial_dirac_slice_gradient_norm": _f(rep.simplicial_dirac.slice_gradient_norm),
            "variable_difference_norm": _f(rep.variable_difference_norm),
            "max_deficit_difference": _f(rep.max_deficit_difference),
            "action_difference": _f(rep.action_difference),
            "fermion_action_difference": _f(rep.fermion_action_difference),
            "focusing_margin_difference": _f(rep.focusing_margin_difference),
            "lifted_displacement_eigenvalue_difference": _f(
                rep.lifted_displacement_eigenvalue_difference
            ),
        }
    return out


def section_ladder() -> dict[str, Any]:
    rep = run_refinement_ladder()
    levels: list[dict[str, Any]] = []
    for lvl in (*rep.levels, rep.control_two_to_four):
        sol = lvl.solution
        levels.append(
            {
                "name": lvl.name,
                "n_simplices": lvl.n_simplices,
                "n_interior_vertices": lvl.n_interior_vertices,
                "n_interior_edges": lvl.n_interior_edges,
                "n_interior_hinges": lvl.n_interior_hinges,
                "bulk_count": lvl.bulk_count,
                "displacement_rank": lvl.displacement_rank,
                "max_abs_deficit": _f(lvl.max_abs_deficit),
                "min_focusing_eigenvalue": _f(lvl.min_focusing_eigenvalue),
                "mean_hinge_area": _f(lvl.mean_hinge_area),
                "converged": sol.converged,
                "pinned_vertices": sol.pinned_vertices,
                "slice_gradient_norm": _f(sol.slice_gradient_norm),
                "certified_gradient_norm": _f(sol.certified_gradient_norm),
                "held_gradient_norm": _f(sol.held_gradient_norm),
                "bulk_eigenvalues": _arr(sol.lifted_modes.bulk_eigenvalues),
                "morse_inertia": list(sol.lifted_modes.morse_inertia),
            }
        )
    nine = refinement_ladder()[1]
    edge_squares = {
        cpx.name: [
            _f(float(np.min(np.abs(cpx.flat_interior_edge_squares(co, 1.0))))),
            _f(float(np.max(np.abs(cpx.flat_interior_edge_squares(co, 1.0))))),
        ]
        for cpx in refinement_ladder()
        for co in (euclidean_nested_coordinates(cpx),)
    }
    return {
        "config": {"kappa": 1.0, "matter_weight": 0.005, "control_clock_scale": 0.25},
        "bulk_count": [lvl["bulk_count"] for lvl in levels],
        "displacement_rank": [lvl["displacement_rank"] for lvl in levels],
        "levels": levels,
        "interior_edge_square_range": edge_squares,
        "free_vertex_one_to_nine_steepest_descent_ray": _runaway_ray(
            nine,
            euclidean_nested_coordinates(nine),
            ComplexMatterConfig(matter_weight=0.005),
            1.0,
            (0.0, 0.02, 0.05, 0.1, 0.2),
        ),
    }


_SECTIONS = (
    ("1", "1_euclidean_one_to_five", section_euclidean),
    ("2", "2_lorentzian_mixed_causal", section_lorentzian),
    ("3", "3_carroll_and_contraction", section_carroll),
    ("4", "4_discretization_comparison", section_discretization),
    ("5", "5_refinement_ladder", section_ladder),
)


def build_ledger(sections: set[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "scope": (
            "Finite-complex coupled Regge + matter stationary points (Tier C model "
            "evidence); not a continuum or path-integral claim"
        ),
    }
    for num, key, fn in _SECTIONS:
        if sections is None or num in sections or key in sections:
            out[key] = fn()
    return out


def action_roundoff_unit(speed: float) -> float:
    """Machine epsilon amplified by the Carroll action normalization ``c^3 / (8 pi G)``."""
    newton_constant = ComplexMatterConfig().newton_constant
    return float(np.finfo(float).eps) * float(speed) ** 3 / (8.0 * math.pi * newton_constant)


def _residual_allowance(path: str, r_val: float, speed: float | None) -> float:
    """Allowed deviation of a positive contraction residual from its reference value."""
    atol = CONTRACTION_ATOL
    if path.endswith(".action_residual") and speed is not None:
        atol += ACTION_ROUNDOFF_UNITS * action_roundoff_unit(speed)
    return atol + CONTRACTION_RTOL * abs(r_val)


def _float_match(path: str, r_val: float, n_val: float, *, speed: float | None = None) -> bool:
    if not math.isfinite(r_val) or not math.isfinite(n_val):
        return False
    if path.endswith(tuple(f".{key}" for key in _RESIDUALS)):
        # Never erase one of the positive residuals merely because it is
        # close to the absolute solver certification floor.
        if min(r_val, n_val) < 0.0 or (r_val == 0.0) != (n_val == 0.0):
            return False
        return abs(r_val - n_val) <= _residual_allowance(path, r_val, speed)
    if (
        "_points[" in path
        and path.endswith((".full_gradient_norm", ".held_gradient_norm"))
        and min(r_val, n_val) >= CERTIFICATION_THRESHOLD
    ):
        # A force above the certification threshold (the full or held gradient
        # of a constrained solve) is a reproducible diagnostic, not solver noise.
        return abs(r_val - n_val) <= CONTRACTION_ATOL + CONTRACTION_RTOL * abs(r_val)
    if abs(r_val) < FLOOR and abs(n_val) < FLOOR:
        return True
    if path.endswith(".regular.lifted_modes.mixing_norm"):
        return (
            abs(r_val) < SYMMETRIC_MIXING_FLOOR
            and abs(n_val) < SYMMETRIC_MIXING_FLOOR
            and abs(r_val - n_val) <= SYMMETRIC_MIXING_ATOL
        )
    if ".4_discretization_comparison." in path and "_difference" in path:
        return abs(r_val - n_val) <= DIFF_ATOL + DIFF_RTOL * abs(r_val)
    return abs(r_val - n_val) <= ATOL + RTOL * abs(r_val)


def _slope_tolerances(report: dict[str, Any], path: str) -> dict[str, float]:
    """Slope deviations implied by the allowed deviations of the fitted tail residuals.

    A least-squares slope over ``ln c`` is ``sum_i w_i ln r_i``, so residuals
    within their allowances ``a_i`` move it by at most
    ``sum_i |w_i| |ln(1 - a_i / r_i)|``.
    """
    speeds = [float(c) for c in report["speeds"]]
    tols: dict[str, float] = {}
    for side in ("euclidean", "lorentzian"):
        points = report[f"{side}_controlled_points"]
        tail = list(range(len(points) - 3, len(points))) if len(points) >= 4 else list(range(len(points)))
        x_vals = np.log([speeds[i] for i in tail])
        weights = (x_vals - x_vals.mean()) / float(np.sum((x_vals - x_vals.mean()) ** 2))
        for key in _RESIDUALS:
            bound = SLOPE_FIT_ATOL
            for weight, idx in zip(weights, tail, strict=True):
                value = points[idx][key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
                    bound = math.inf
                    break
                point_path = f"{path}.{side}_controlled_points[{idx}].{key}"
                rel = _residual_allowance(point_path, float(value), speeds[idx]) / float(value)
                bound += abs(float(weight)) * (-math.log1p(-rel) if rel < 1.0 else math.inf)
            tols[f"{side}_{key.removesuffix('_residual')}_slope"] = bound
    return tols


def _compare_slopes(ref: Any, new: Any, path: str, tols: dict[str, float], errors: list[str]) -> None:
    if not isinstance(new, dict) or set(ref) != set(new):
        errors.append(f"{path}: keys differ")
        return
    for name, r_val in ref.items():
        n_val = new[name]
        if isinstance(r_val, str) or isinstance(n_val, str):
            if r_val != n_val:
                errors.append(f"{path}.{name}: {r_val!r} != {n_val!r}")
        elif not (
            isinstance(n_val, (int, float))
            and not isinstance(n_val, bool)
            and math.isfinite(float(n_val))
            and abs(float(r_val) - float(n_val)) <= tols[name]
        ):
            errors.append(f"{path}.{name}: {r_val!r} != {n_val!r} (allowed {tols[name]:.3g})")


def _compare(ref: Any, new: Any, path: str, errors: list[str], *, speed: float | None = None) -> None:
    if isinstance(ref, dict):
        if not isinstance(new, dict) or set(ref) != set(new):
            errors.append(f"{path}: keys differ")
            return
        if "speed" in ref and "status" in ref:
            speed = float(ref["speed"])
        slope_tols = (
            _slope_tolerances(ref, path)
            if "slopes" in ref and "euclidean_controlled_points" in ref
            else None
        )
        for key in ref:
            if key.startswith(UNVERIFIED):
                continue
            if key == "slopes" and slope_tols is not None:
                _compare_slopes(ref[key], new[key], f"{path}.{key}", slope_tols, errors)
            else:
                _compare(ref[key], new[key], f"{path}.{key}", errors, speed=speed)
    elif isinstance(ref, list):
        if not isinstance(new, list) or len(ref) != len(new):
            errors.append(f"{path}: length differs")
            return
        for i, (r_val, n_val) in enumerate(zip(ref, new, strict=True)):
            _compare(r_val, n_val, f"{path}[{i}]", errors, speed=speed)
    elif isinstance(ref, (bool, str, int)) or ref is None:
        if type(ref) is not type(new) or ref != new:
            errors.append(f"{path}: {ref!r} != {new!r}")
    elif isinstance(ref, (int, float)):
        if not isinstance(new, (int, float)) or isinstance(new, bool):
            errors.append(f"{path}: {ref!r} != {new!r}")
            return
        r_val, n_val = float(ref), float(new)
        if not _float_match(path, r_val, n_val, speed=speed):
            errors.append(f"{path}: {r_val!r} != {n_val!r}")
    else:  # pragma: no cover - JSON produces no other types
        errors.append(f"{path}: unsupported type {type(ref).__name__}")


def _number(value: Any, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected finite number, got {value!r}")
    if nonnegative and value < 0.0:
        raise ValueError(f"expected nonnegative number, got {value!r}")
    return float(value)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_contraction(report: dict[str, Any], *, required: bool) -> None:
    """Validate status, norms, residuals and the actual samples behind each fit."""
    speeds = [_number(c) for c in report["speeds"]]
    _require(len(speeds) >= 2 and all(0 < a < b for a, b in pairwise(speeds)), "invalid speed sequence")
    threshold = _number(report["certification_threshold"])
    _require(threshold == CERTIFICATION_THRESHOLD, "unexpected certification threshold")
    _require(isinstance(report["gauge_slice"], bool), "invalid constraint flag")
    sliced = report["gauge_slice"]
    for side, sign in (("euclidean", 1), ("lorentzian", -1)):
        for mode in ("controlled", "naive"):
            points = report[f"{side}_{mode}_points"]
            _require(len(points) == len(speeds), "missing contraction points")
            for point, speed in zip(points, speeds, strict=True):
                context = f"{side} {mode} c={speed}"
                _require(_number(point["speed"]) == speed, f"{context}: speed mismatch")
                _require(math.isclose(_number(point["kappa"]), sign / speed**2, rel_tol=1e-13), f"{context}: kappa mismatch")
                status = point["status"]
                _require(status in (*_CERTIFIED, *_FAILED), f"{context}: invalid status")
                _require(not (required and mode == "controlled" and status not in _CERTIFIED), f"{context}: controlled point not certified")
                if status in _CERTIFIED:
                    _require(point["failure_reason"] == "", f"{context}: certified point has failure reason")
                    for key in (*_RESIDUALS, *_GRADIENTS):
                        _number(point[key], nonnegative=True)
                    sl, full, held = (float(point[key]) for key in _GRADIENTS)
                    _require(sl <= full + 1e-15, f"{context}: slice gradient exceeds full gradient")
                    _require(sl < threshold, f"{context}: slice gradient uncertified")
                    _require((status == "converged") == (full < threshold), f"{context}: full gradient contradicts status")
                    _require(status != "constrained-converged" or sliced, f"{context}: constrained status without gauge slice")
                    _require(sliced or held == 0.0, f"{context}: held force in unrestricted solve")
                    fallbacks = point["clock_fallback_evaluations"]
                    _require(isinstance(fallbacks, int) and not isinstance(fallbacks, bool) and fallbacks >= 0, f"{context}: invalid fallback count")
                    _require(mode != "controlled" or fallbacks == 0, f"{context}: controlled solve left the clock-sector reconstruction")
                else:
                    _require(isinstance(point["failure_reason"], str) and bool(point["failure_reason"]), f"{context}: missing failure reason")
                    _require(all(point[key] == "nan" for key in _RESIDUALS), f"{context}: failed point has contraction residual")
                    for key in (*_GRADIENTS, "clock_fallback_evaluations"):
                        value = point[UNVERIFIED + key]
                        if value != "nan":
                            _number(value, nonnegative=True)
                    if status == "not-converged":
                        sl, full = (_number(point[UNVERIFIED + key], nonnegative=True) for key in _GRADIENTS[:2])
                        _require((sl if sliced else max(sl, full)) >= threshold, f"{context}: failed status contradicts gradients")

            if mode != "controlled":
                continue
            tail = points[-3:] if len(points) >= 4 else points
            for key in _RESIDUALS:
                name = f"{side}_{key.removesuffix('_residual')}_slope"
                reported = report["slopes"][name]
                complete = all(p["status"] in _CERTIFIED and isinstance(p[key], (int, float)) and p[key] > 0 for p in tail)
                if not complete:
                    _require(reported == "nan", f"{name}: fit omitted a required tail sample")
                    _require(not required, f"{name}: missing required fit")
                    continue
                fit = float(np.polyfit(np.log([p["speed"] for p in tail]), np.log([p[key] for p in tail]), 1)[0])
                _require(math.isclose(_number(reported), fit, rel_tol=1e-12, abs_tol=1e-12), f"{name}: inconsistent fit")
                if required:
                    _require(abs(fit + 2.0) <= 0.15, f"{name}: outside the O(c^-2) contraction acceptance band")


def _validate_and_normalize_gauge(intrinsic: dict[str, Any]) -> None:
    """Normalize only independently certified exact null noise for comparison.

    This function receives a copy, leaving all raw eigenvalues in the ledger.
    """
    probe = intrinsic["gauge_null_check"]
    _require(probe["rank"] == 3, "intrinsic spatial gauge rank changed")
    spec = intrinsic["lifted_modes"]
    full = [_number(x) for x in spec["full_eigenvalues"]]
    scale = max(1.0, max(abs(x) for x in full))
    bound = 1e-9 * scale
    _require(math.isclose(_number(probe["hessian_scale"]), scale, rel_tol=1e-12), "gauge Hessian scale mismatch")
    _require(math.isclose(_number(probe["spectral_zero_bound"]), bound, rel_tol=1e-12), "gauge bound mismatch")
    action_scale = max(1.0, *(abs(_number(intrinsic[k])) for k in ("total_action", "fermion_action", "boson_action")))
    _require(math.isclose(_number(probe["probe_action_scale"]), action_scale, rel_tol=1e-12), "gauge action scale mismatch")
    action_bound = 1e-12 * action_scale
    _require(math.isclose(_number(probe["probe_action_bound"]), action_bound, rel_tol=1e-12), "gauge action bound mismatch")
    step = 0.1 * float(np.median(np.abs([_number(v) for v in intrinsic["variables"]])))
    _require(step > 0.0 and math.isclose(_number(probe["probe_step"]), step, rel_tol=1e-12), "wrong gauge probe step")
    for name, limit in (("raw_hessian_residual", bound), ("probe_action_defect", action_bound), ("probe_second_defect", bound)):
        _require(_number(probe[name], nonnegative=True) <= limit, f"{name} exceeds its independently specified gauge bound")
        probe[name] = "within-bound"
    _require(spec["morse_inertia"] == [1, 3, 1], "intrinsic gauge Morse inertia changed")
    for key in ("full_eigenvalues", "displacement_eigenvalues"):
        vals = [_number(x) for x in spec[key]]
        _require(sum(abs(x) <= bound for x in vals) == 3, f"{key}: gauge-null eigenvalue count changed")
        spec[key] = ["gauge-null" if abs(x) <= bound else x for x in vals]


def _expected_keys(sections: set[str] | None) -> set[str]:
    return {"scope", *(key for num, key, _ in _SECTIONS if sections is None or num in sections or key in sections)}


def _validated_ledger(ledger: dict[str, Any], expected: set[str], *, allow_extra: bool = False) -> dict[str, Any]:
    _require(expected <= ledger.keys(), f"missing required ledger sections: {sorted(expected - ledger.keys())}")
    _require(allow_extra or set(ledger) == expected, "unexpected generated ledger sections")
    out = deepcopy({key: ledger[key] for key in expected})
    if "3_carroll_and_contraction" in out:
        sec = out["3_carroll_and_contraction"]
        _validate_and_normalize_gauge(sec["intrinsic_one_to_five"])
        for key in ("contraction_two_to_four", "contraction_one_to_five_constrained", "contraction_one_to_five_unrestricted"):
            _validate_contraction(sec[key], required=not key.endswith("_unrestricted"))
    return out


def _verify_ledgers(reference: dict[str, Any], ledger: dict[str, Any], sections: set[str] | None) -> list[str]:
    expected = _expected_keys(sections)
    errors: list[str] = []
    try:
        ref = _validated_ledger(reference, expected, allow_extra=sections is not None)
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"reference: {exc}")
        return errors
    try:
        actual = _validated_ledger(ledger, expected)
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"generated: {exc}")
        return errors
    _compare(ref, actual, "ledger", errors)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write the ledger JSON")
    mode.add_argument("--verify", action="store_true", help="verify against the ledger JSON")
    valid_sections = tuple(num for num, _, _ in _SECTIONS)
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=valid_sections,
        help="optional subset of ledger sections (1-5) to run or verify",
    )
    args = parser.parse_args(argv)
    if args.write and args.sections:
        parser.error("--write always refreshes the full ledger and cannot be combined with --sections")

    selected = set(args.sections) if args.sections else None
    ledger = json.loads(json.dumps(build_ledger(selected)))
    text = json.dumps(ledger, indent=2, sort_keys=True) + "\n"
    if args.write:
        # Do not overwrite the reference with a semantically invalid result.
        try:
            _validated_ledger(ledger, _expected_keys(None))
        except (KeyError, TypeError, ValueError) as exc:
            print(f"refusing invalid ledger: {exc}", file=sys.stderr)
            return 1
        LEDGER_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {LEDGER_PATH}")
        return 0
    if args.verify:
        reference = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        errors = _verify_ledgers(reference, ledger, selected)
        if errors:
            print(f"{len(errors)} ledger mismatches:", file=sys.stderr)
            for err in errors:
                print(f"  {err}", file=sys.stderr)
            return 1
        print(f"ledger verified: {LEDGER_PATH}")
        return 0
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
