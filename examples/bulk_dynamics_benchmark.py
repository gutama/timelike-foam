"""Bulk gravitational dynamics benchmark and evidence ledger.

Run after installation:

    OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py            # print JSON
    OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --write    # refresh ledger
    OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --verify   # check ledger

``--verify`` recomputes every number (or a subset via ``--sections 1 2 4 5``)
and exits nonzero if any differs from ``examples/bulk_dynamics_ledger.json``.
Primary physical quantities match when both lie below ``1e-8`` (the
certification floor) or agree to ``rtol=1e-4, atol=1e-8``. Four derived /
noise-limited categories use explicit bounds reflecting their numerical floors
across BLAS/libm builds:

- ``.slopes.*``: log-log fits over ``O(1e-10..1e-7)`` residuals (``atol=0.05``);
- ``regular.lifted_modes.mixing_norm``: identically zero by S5 symmetry
  (chart-Hessian FD floor, both ``< 1e-4`` and ``atol=1e-5``);
- discretization differences and contraction residuals sensitive to the
  ``tol / lambda_min`` valley floor (``rtol=5e-3, atol=1e-7``);
- ``contraction_one_to_five_constrained`` high-``c`` full/held gradient norms
  near the ``q``-sector 4th-order FD round-off floor (``rtol=0.25, atol=2e-7``).

Strings, booleans, integers, and NaN markers must match exactly. Keys starting
with ``unverified_`` hold values of uncertified solves, which depend on the
iteration path; only their presence is checked. The full run takes several
minutes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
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
from timelike_foam.bulk_matter import ComplexMatterConfig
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
SLOPE_ATOL = 0.05
DIFF_RTOL = 5e-3
DIFF_ATOL = 1e-7
CONSTRAINED_GRAD_RTOL = 0.25
CONSTRAINED_GRAD_ATOL = 2e-7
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
    return out


def _contraction(rep: CarrollBulkContractionReport) -> dict[str, Any]:
    out: dict[str, Any] = {
        "speeds": list(rep.speeds),
        "gauge_slice": rep.gauge_slice,
        "max_iter_per_point": rep.max_iter,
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
    return {
        "config": {"clock_scale": 0.25, "scaling_mode": "carroll"},
        "intrinsic_one_to_five": _solution(sol0),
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


def _float_match(path: str, r_val: float, n_val: float) -> bool:
    if abs(r_val) < FLOOR and abs(n_val) < FLOOR:
        return True
    if path.endswith(".regular.lifted_modes.mixing_norm"):
        return (
            abs(r_val) < SYMMETRIC_MIXING_FLOOR
            and abs(n_val) < SYMMETRIC_MIXING_FLOOR
            and abs(r_val - n_val) <= SYMMETRIC_MIXING_ATOL
        )
    if ".slopes." in path:
        return abs(r_val - n_val) <= SLOPE_ATOL
    if ".contraction_one_to_five_constrained." in path and path.endswith(
        (".full_gradient_norm", ".held_gradient_norm")
    ):
        return abs(r_val - n_val) <= CONSTRAINED_GRAD_ATOL + CONSTRAINED_GRAD_RTOL * abs(r_val)
    if (
        ".4_discretization_comparison." in path and "_difference" in path
    ) or path.endswith(
        (".var_residual", ".deficit_residual", ".action_residual", ".focusing_residual")
    ):
        return abs(r_val - n_val) <= DIFF_ATOL + DIFF_RTOL * abs(r_val)
    return abs(r_val - n_val) <= ATOL + RTOL * abs(r_val)


def _compare(ref: Any, new: Any, path: str, errors: list[str]) -> None:
    if isinstance(ref, dict):
        if not isinstance(new, dict) or set(ref) != set(new):
            errors.append(f"{path}: keys differ")
            return
        for key in ref:
            if not key.startswith(UNVERIFIED):
                _compare(ref[key], new[key], f"{path}.{key}", errors)
    elif isinstance(ref, list):
        if not isinstance(new, list) or len(ref) != len(new):
            errors.append(f"{path}: length differs")
            return
        for i, (r_val, n_val) in enumerate(zip(ref, new, strict=True)):
            _compare(r_val, n_val, f"{path}[{i}]", errors)
    elif isinstance(ref, (bool, str)) or ref is None or (
        isinstance(ref, int) and not isinstance(new, float)
    ):
        if ref != new:
            errors.append(f"{path}: {ref!r} != {new!r}")
    elif isinstance(ref, (int, float)):
        if not isinstance(new, (int, float)) or isinstance(new, bool):
            errors.append(f"{path}: {ref!r} != {new!r}")
            return
        r_val, n_val = float(ref), float(new)
        if not _float_match(path, r_val, n_val):
            errors.append(f"{path}: {r_val!r} != {n_val!r}")
    else:  # pragma: no cover - JSON produces no other types
        errors.append(f"{path}: unsupported type {type(ref).__name__}")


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
        LEDGER_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {LEDGER_PATH}")
        return 0
    if args.verify:
        reference = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        if selected is not None:
            reference = {key: reference[key] for key in ledger if key in reference}
        errors: list[str] = []
        _compare(reference, ledger, "ledger", errors)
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
