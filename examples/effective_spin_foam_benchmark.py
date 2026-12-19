"""Effective spin foam benchmark on Delta3 and the 1-to-5 refinement ladder.

See docs/EFFECTIVE_SPIN_FOAMS.md. Run from the repository root:

    python examples/effective_spin_foam_benchmark.py            # write the JSON ledger
    python examples/effective_spin_foam_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from timelike_foam.bulk_geometry import evaluate_complex_regge
from timelike_foam.effective_spin_foam import (
    EffectiveSpinFoam,
    mode_analysis,
    one_hinge_gaussian,
    one_hinge_sum,
)
from timelike_foam.simplicial_complex import (
    SimplicialFourComplex,
    euclidean_nested_coordinates,
    mixed_causal_lorentzian_coordinates,
    one_to_five_complex,
    refinement_ladder,
    regular_one_to_five_coordinates,
)
from timelike_foam.spacetime_tetrahedron import FaceCausalType

LEDGER = Path(__file__).with_name("effective_spin_foam_benchmark.json")
CELLS = ((0, 1, 2, 3, 4), (0, 1, 2, 4, 5), (0, 1, 2, 5, 3))
DELTA3 = SimplicialFourComplex(CELLS, name="Delta3")
GAMMAS = (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
LABELS = (30, 100, 300, 1000)


# Generic embeddings found by a seeded search for Delta3 shapes whose single-hinge
# area can move by several percent in every simplex without leaving the image
# of the area-length map. The repository's symmetric Delta3 shapes sit next to a
# fold of that map: their bulk area cannot increase at fixed boundary areas.
EUCLIDEAN_EMBEDDING = (
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.84464, 0.33415, 0.0, 0.0),
    (0.38279, 0.53195, 0.08454, 1.08738),
    (0.25466, 0.35964, -0.70456, -0.83255),
    (0.11021, 0.30398, 0.72429, -0.81544),
)
# Spacelike hinge 012 in the (y, z) plane; the rim points 3, 4, 5 surround it in
# the Lorentzian (t, x) normal plane, so the deficit is a boost angle. Found by
# a seeded search that follows the reference sheet of the area-length map; the
# hinge area can move by at least 30% either way at the shapes used here.
LORENTZIAN_SPACELIKE_EMBEDDING = (
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.25914, 0.68377),
    (0.45527, 0.54628, 0.18547, 0.79061),
    (-0.0719, -0.8302, -0.24893, 0.84109),
    (-0.75251, -0.23675, -0.18091, -0.13881),
)
LORENTZIAN_EMBEDDING = (
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.52805, 0.85915, 0.0, 0.0),
    (0.18396, 0.51276, -0.20293, 0.66282),
    (0.36788, 0.28588, -0.40089, -0.5655),
    (0.43882, 0.66468, 0.66631, -0.19113),
)


def _delta3_edges(points, kappa: float, rim_factor: float) -> dict:
    es = {}
    for a, b in combinations(range(6), 2):
        d = np.subtract(points[a], points[b])
        es[(a, b)] = float(d[0] ** 2 - d[1:] @ d[1:]) if kappa < 0 else -float(d @ d)
    for e in ((3, 4), (4, 5), (3, 5)):
        es[e] *= rim_factor
    return es


def euclidean_delta3(rim_factor: float) -> dict:
    """Flat for ``rim_factor = 1``; scaling the three rim edge squares curves the hinge 012."""

    return _delta3_edges(EUCLIDEAN_EMBEDDING, 1.0, rim_factor)


def lorentzian_delta3(rim_factor: float) -> dict:
    """Timelike hinge 012 in the (t, x) plane; rim points circle it in the Euclidean normal plane."""

    return _delta3_edges(LORENTZIAN_EMBEDDING, -1.0, rim_factor)


def lorentzian_spacelike_delta3(rim_factor: float) -> dict:
    """Spacelike hinge 012; flat for ``rim_factor = 1``, boost deficit otherwise."""

    return _delta3_edges(LORENTZIAN_SPACELIKE_EMBEDDING, -1.0, rim_factor)


def deficit(model: EffectiveSpinFoam) -> float:
    return float(model.evaluate(model.reference_bulk_areas()).hinge_deficits[0])


def solve_shape(builder, kappa: float, target: float, lo: float, hi: float) -> float:
    return brentq(lambda x: deficit(EffectiveSpinFoam(DELTA3, builder(x), kappa=kappa)) - target, lo, hi, xtol=1e-14)


def summary(result) -> dict:
    """``deficit_spread`` is ``|<(eps - <eps>)^2>|^(1/2)`` with the complex weights of the sum."""

    w = np.abs(result.weights)
    mean = result.mean_deficit
    return {
        "terms": len(result.areas),
        "excluded": int(result.excluded),
        "mean_deficit": [mean.real, mean.imag],
        "deficit_spread": abs(result.deficit_spread),
        "relative_error": abs(mean - result.classical_deficit) / abs(result.classical_deficit),
        "coherence": float(abs(np.sum(result.weights)) / np.sum(w)),
    }


def gaussian_summary(model: EffectiveSpinFoam) -> dict:
    """Closed-form quadratic prediction for the same sum, and how many spectral steps sigma spans."""

    g = one_hinge_gaussian(model)
    causal = model.bulk_causal_types()[0]
    step = 1.0 if causal is FaceCausalType.TIMELIKE else 0.5 * model.gamma
    mean = g.mean_deficit
    return {
        "u": g.u,
        "sigma_over_step": sqrt(g.sigma2) / step,
        "gauss_coherence": g.coherence,
        "gauss_mean_deficit": [mean.real, mean.imag],
        "gauss_deficit_spread": g.deficit_spread,
    }


def delta3_scan(builder, shape: float, kappa: float, spacelike: bool, alpha: float = 1.0) -> dict:
    base = EffectiveSpinFoam(DELTA3, builder(shape), kappa=kappa, alpha=alpha)
    a_unit = float(base.reference_bulk_areas()[0])
    eps_c = deficit(base)
    rows = []
    for gamma in GAMMAS:
        for label in LABELS:
            area = gamma * label if spacelike else float(label)
            model = base.scaled(area / a_unit).with_parameters(gamma=gamma)
            row = {"gamma": gamma, "label": label, "x": gamma * abs(eps_c) * sqrt(label) if spacelike else sqrt(gamma * label) * abs(eps_c)}
            row.update(summary(one_hinge_sum(model)))
            row.update(gaussian_summary(model))
            rows.append(row)
    g = one_hinge_gaussian(base)
    return {
        "shape": shape,
        "classical_deficit": eps_c,
        "alpha": alpha,
        "width_constant": g.width_constant,
        "slope_constant": g.slope_constant,
        "rows": rows,
    }


def schlafli_check(model: EffectiveSpinFoam) -> float:
    a = float(model.reference_bulk_areas()[0])
    h = 1e-6 * a
    ds = (model.evaluate([a + h]).action - model.evaluate([a - h]).action) / (2 * h)
    return abs(ds - deficit(model))


def regge_crosscheck() -> dict:
    """Metric area configurations reproduce the repository's length Regge deficits and action."""

    out = {}
    cplx = one_to_five_complex()
    for name, kappa, coords in (
        ("euclidean", 1.0, regular_one_to_five_coordinates()),
        ("lorentzian_mixed", -1.0, mixed_causal_lorentzian_coordinates()),
    ):
        flat = evaluate_complex_regge(cplx, coords, kappa=kappa)
        rng = np.random.default_rng(7)
        bent = evaluate_complex_regge(
            cplx, coords, flat.interior_edge_squares * (1 + 0.02 * rng.standard_normal(5)), kappa=kappa
        )
        model = EffectiveSpinFoam(cplx, flat.edge_squares, kappa=kappa, gamma=0.1)
        cfg = model.evaluate(bent.hinge_areas)
        out[name] = {
            "max_deficit": float(np.max(np.abs(bent.hinge_deficits))),
            "deficit_error": float(np.max(np.abs(cfg.hinge_deficits - bent.hinge_deficits))),
            "action_error": abs(cfg.action - bent.unsubtracted_action * (-8 * np.pi * 0.005)),
            "gluing_exponent": cfg.gluing_exponent,
        }
    return out


def _min_simplex_quality(cplx: SimplicialFourComplex, coords: np.ndarray) -> float:
    """Smallest Euclidean 4-volume over longest-edge^4, normalised to 1 for the regular simplex."""

    idx = cplx.vertex_index
    worst = float("inf")
    for sigma in cplx.simplices:
        pts = np.array([coords[idx[v]] for v in sigma])
        vol = abs(float(np.linalg.det(pts[1:] - pts[0]))) / 24.0
        lmax = max(float(np.linalg.norm(pts[a] - pts[b])) for a, b in combinations(range(5), 2))
        worst = min(worst, vol / (sqrt(5.0) / 96.0 * lmax**4))
    return worst


def refinement_modes() -> dict:
    """Quadratic mode structure on the flat 1-to-5, 1-to-9 and 1-to-13 complexes, and Lorentzian 1-to-5.

    The 1-to-9 complex applies a second 1-to-5 move to one child of the first,
    and the 1-to-13 complex to a second child; the ``uniform`` cases place each
    new vertex at the volume-balanced barycentre without the asymmetric weights.
    """

    out = {}
    cases = []
    for cplx in refinement_ladder():
        cases.append((cplx.name, cplx, 1.0, euclidean_nested_coordinates(cplx)))
    cases.append(("1-to-5 lorentzian", one_to_five_complex(), -1.0, mixed_causal_lorentzian_coordinates()))
    for cplx in refinement_ladder():
        cases.append((f"{cplx.name} uniform", cplx, 1.0, euclidean_nested_coordinates(cplx, asymmetric=False)))
    for name, cplx, kappa, coords in cases:
        flat = evaluate_complex_regge(cplx, coords, kappa=kappa)
        rows = []
        for gamma in (0.01, 0.1, 1.0):
            model = EffectiveSpinFoam(cplx, flat.edge_squares, kappa=kappa, gamma=gamma)
            ma = mode_analysis(model)
            rows.append(
                {
                    "gamma": gamma,
                    "bulk_areas": len(model.bulk_triangles),
                    "interior_edges": len(cplx.interior_edges),
                    "interior_vertices": len(cplx.interior_vertices),
                    "metric_dimension": ma.metric_dimension,
                    "metric_regge_eigenvalues": [float(x) for x in ma.metric_regge_eigenvalues],
                    "min_nonmetric_suppression": float(np.min(ma.nonmetric_suppression)),
                    "median_nonmetric_suppression": float(np.median(ma.nonmetric_suppression)),
                    "min_pencil_suppression": float(np.min(ma.pencil_suppression)),
                    "median_pencil_suppression": float(np.median(ma.pencil_suppression)),
                }
            )
        entry = {"rows": rows}
        if kappa > 0:
            entry["min_simplex_quality"] = _min_simplex_quality(cplx, np.asarray(coords))
        out[name] = entry
    return out


def spread_check(model: EffectiveSpinFoam) -> dict:
    """Use 12 widths for the observable and independently check its tails."""
    a = float(model.reference_bulk_areas()[0])
    by_width = {}
    for width in (8, 10, 12, 14):
        row = summary(one_hinge_sum(model, widths=width))
        row["spread_coefficient"] = row["deficit_spread"] * sqrt(a / model.gamma)
        by_width[width] = row
    primary = by_width[12]
    return {
        **primary,
        "widths": 12,
        "coefficient_by_width": {str(w): r["spread_coefficient"] for w, r in by_width.items()},
        "relative_change_12_to_14": abs(by_width[14]["spread_coefficient"] / primary["spread_coefficient"] - 1),
    }


def spectral_step_check(rim_factor: float) -> dict:
    """Compare the timelike spectra on exactly the same physical interval."""
    base = EffectiveSpinFoam(DELTA3, lorentzian_delta3(rim_factor), kappa=-1.0, gamma=20.0)
    model = base.scaled(30 / float(base.reference_bulk_areas()[0]))
    unit = one_hinge_sum(model)
    half = one_hinge_sum(model, timelike_step=0.5, half_width=len(unit.areas) - 1)
    if unit.excluded or half.excluded or not np.array_equal(unit.areas, half.areas[::2]):
        raise ValueError("timelike step check needs matched endpoints and no excluded labels")
    first, second = summary(unit), summary(half)
    return {
        "classical_deficit": unit.classical_deficit,
        "label": 30,
        "gamma": model.gamma,
        "alpha": model.alpha,
        "interval": unit.areas[[0, -1]].tolist(),
        "unit_step": first,
        "half_step": second,
        "relative_mean_change": abs(half.mean_deficit / unit.mean_deficit - 1),
        "relative_coherence_change": abs(second["coherence"] / first["coherence"] - 1),
    }


def observable(rim_factor: float, gamma: float = 0.1, alpha: float = 1.0, labels=(1000, 3000, 10000, 30000)) -> dict:
    """Lorentzian Delta3, timelike hinge: curvature expectation and quantum spread versus hinge area."""

    base = EffectiveSpinFoam(DELTA3, lorentzian_delta3(rim_factor), kappa=-1.0, gamma=gamma, alpha=alpha)
    a_unit = float(base.reference_bulk_areas()[0])
    rows = []
    for label in labels:
        rows.append({"label": label, **spread_check(base.scaled(label / a_unit))})
    slope = float(np.polyfit(np.log([r["label"] for r in rows]), np.log([r["deficit_spread"] for r in rows]), 1)[0])
    g = one_hinge_gaussian(base)
    return {
        "rim_factor": rim_factor,
        "classical_deficit": deficit(base),
        "gamma": gamma,
        "alpha": alpha,
        "closed_form_coefficient": abs(g.slope_constant) * sqrt(2.0 * g.width_constant * alpha),
        "rows": rows,
        "spread_slope": slope,
    }


def observable_gamma_scan(rim_factor: float, label: int = 10000) -> list:
    """Spread coefficient Delta eps sqrt(a / gamma) at fixed area for several gamma (alpha = 1)."""

    base = EffectiveSpinFoam(DELTA3, lorentzian_delta3(rim_factor), kappa=-1.0)
    a_unit = float(base.reference_bulk_areas()[0])
    out = []
    for gamma in (0.025, 0.05, 0.1, 0.2, 0.4):
        model = base.scaled(label / a_unit).with_parameters(gamma=gamma)
        res = spread_check(model)
        g = one_hinge_gaussian(model)
        out.append(
            {
                "gamma": gamma,
                "label": label,
                "u": g.u,
                **res,
                "gauss_spread_coefficient": g.deficit_spread * sqrt(label / gamma),
            }
        )
    return out


def measure_check(rim_factor: float, label: int = 1000, gamma: float = 0.1) -> list:
    """Effect of a power-law measure (a / a_c)^p on the one-hinge sum (alpha = 1)."""

    base = EffectiveSpinFoam(DELTA3, lorentzian_delta3(rim_factor), kappa=-1.0, gamma=gamma)
    model = base.scaled(label / float(base.reference_bulk_areas()[0]))
    out = []
    for p in (-2.0, -1.0, 0.0, 1.0, 2.0):
        row = {"measure_power": p}
        row.update(summary(one_hinge_sum(model, measure_power=p)))
        out.append(row)
    return out


def clean_row(row: dict, u_max: float = 0.1) -> bool:
    """No excluded labels, sigma spans at least one spectral step, |u| small and coherence measurable."""

    return row["excluded"] == 0 and row["sigma_over_step"] >= 1.0 and abs(row["u"]) <= u_max and row["coherence"] > 0.05


def crossover(scan: dict) -> dict:
    """Closed-form window constants, a Gaussian fit on clean rows, and exact-vs-closed-form deviations.

    The closed form gives coherence ``(1 + u^2)^(-1/4) exp(-ln 2 (x / x_half)^2 / (1 + u^2))`` with
    ``x_half = (ln 2 / (alpha s))^(1/2)`` and ``u = 2 alpha gamma s k``, and
    ``<eps> = eps_c / (1 - i u)``, so ``Im <eps> / (gamma |eps_c|) -> 2 alpha s k sign(eps_c)`` as ``gamma -> 0``.
    """

    alpha, s, k = scan["alpha"], scan["width_constant"], scan["slope_constant"]
    eps = scan["classical_deficit"]
    rows = [r for r in scan["rows"] if clean_row(r)]
    xs = np.array([r["x"] for r in rows])
    coh = np.array([r["coherence"] for r in rows])
    mask = coh < 0.999
    x0 = float(np.sqrt(np.sum(xs[mask] ** 4) / np.sum(-np.log(coh[mask]) * xs[mask] ** 2))) if mask.any() else float("inf")
    g = np.array([r["gamma"] for r in rows])
    im = np.array([r["mean_deficit"][1] / abs(eps) for r in rows])
    resolved = [r for r in scan["rows"] if r["excluded"] == 0 and r["sigma_over_step"] >= 1.0 and r["coherence"] > 0.05]

    def dev(rr, key, gkey, scale):
        vals = [abs(complex(*r[key]) - complex(*r[gkey])) if isinstance(r[key], list) else abs(r[key] - r[gkey]) for r in rr]
        return float(max(vals) / scale) if vals else 0.0

    return {
        "x_half": x0 * sqrt(np.log(2.0)) if np.isfinite(x0) else None,
        "x_half_closed_form": sqrt(np.log(2.0) / (alpha * s)),
        "imaginary_per_gamma": float(np.sum(g * im) / np.sum(g * g)) if rows else 0.0,
        "imaginary_per_gamma_closed_form": 2.0 * alpha * s * k * float(np.sign(eps)),
        "clean_rows": len(rows),
        "resolved_rows": len(resolved),
        "rows_with_exclusions": int(sum(r["excluded"] > 0 for r in scan["rows"])),
        "max_u_resolved": float(max(abs(r["u"]) for r in resolved)) if resolved else 0.0,
        "max_coherence_deviation_resolved": dev(resolved, "coherence", "gauss_coherence", 1.0),
        "max_mean_deviation_resolved": dev(resolved, "mean_deficit", "gauss_mean_deficit", abs(eps)),
        "max_coherence_deviation_clean": dev(rows, "coherence", "gauss_coherence", 1.0),
        "max_mean_deviation_clean": dev(rows, "mean_deficit", "gauss_mean_deficit", abs(eps)),
    }


def run() -> dict:
    eu_small = solve_shape(euclidean_delta3, 1.0, 0.2, 0.95, 0.99)
    eu_large = solve_shape(euclidean_delta3, 1.0, -0.4, 1.03, 1.07)
    lo_small = solve_shape(lorentzian_delta3, -1.0, -0.25, 1.02, 1.08)
    lo_large = solve_shape(lorentzian_delta3, -1.0, -0.6, 1.08, 1.14)
    sp_pos = solve_shape(lorentzian_spacelike_delta3, -1.0, 0.2, 1.04, 1.08)
    sp_neg = solve_shape(lorentzian_spacelike_delta3, -1.0, -0.2, 0.93, 0.97)
    ref = EffectiveSpinFoam(DELTA3, lorentzian_delta3(lo_large), kappa=-1.0)
    result = {
        "regge_crosscheck": regge_crosscheck(),
        "schlafli_error": {
            "euclidean": schlafli_check(EffectiveSpinFoam(DELTA3, euclidean_delta3(eu_large), kappa=1.0)),
            "lorentzian": schlafli_check(ref),
            "lorentzian_spacelike": schlafli_check(
                EffectiveSpinFoam(DELTA3, lorentzian_spacelike_delta3(sp_neg), kappa=-1.0)
            ),
        },
        "delta3_euclidean": [
            delta3_scan(euclidean_delta3, eu_small, 1.0, True),
            delta3_scan(euclidean_delta3, eu_large, 1.0, True),
        ],
        "delta3_euclidean_alpha": [
            delta3_scan(euclidean_delta3, eu_large, 1.0, True, alpha=a) for a in (0.25, 4.0, 25.0)
        ],
        "delta3_lorentzian_timelike": [
            delta3_scan(lorentzian_delta3, lo_small, -1.0, False),
            delta3_scan(lorentzian_delta3, lo_large, -1.0, False),
        ],
        "delta3_lorentzian_spacelike": [
            delta3_scan(lorentzian_spacelike_delta3, sp_pos, -1.0, True),
            delta3_scan(lorentzian_spacelike_delta3, sp_neg, -1.0, True),
        ],
        "refinement_modes": refinement_modes(),
        "observable": observable(lo_large),
        "observable_gamma_scan": observable_gamma_scan(lo_large),
        "measure_check": measure_check(lo_large),
        "spectral_step_check": spectral_step_check(lo_small),
    }
    result["crossover"] = {
        key: [crossover(sc) for sc in result[key]]
        for key in (
            "delta3_euclidean",
            "delta3_euclidean_alpha",
            "delta3_lorentzian_timelike",
            "delta3_lorentzian_spacelike",
        )
    }
    return result


# Ratios of cancelling sums amplify perturbations in the weights by 1/coherence.
# Keep an absolute ceiling even for the least coherent rows. All counts,
# coherence itself, Gaussian predictions and window fits retain their own checks.
_RATIO_KEYS = {
    "mean_deficit", "relative_error", "deficit_spread", "spread_coefficient",
    "coefficient_by_width", "relative_change_12_to_14",
}


def compare(ref, new, path="root", rtol=1e-6, atol=1e-9):
    """Compare ledgers, conditioning only complex-weight ratios at low coherence."""
    if isinstance(ref, dict):
        if not isinstance(new, dict) or ref.keys() != new.keys():
            raise AssertionError(f"{path}: mismatched fields")
        ratio_tol = atol
        if "coherence" in ref:
            c = max(ref["coherence"], new["coherence"])
            if c < 1e-3:
                ratio_tol = max(atol, min(1e-3, 5e-11 / max(c, 1e-15)))
        for k in ref:
            local = ratio_tol if k in _RATIO_KEYS else atol
            compare(ref[k], new[k], f"{path}.{k}", rtol, local)
    elif isinstance(ref, list):
        if not isinstance(new, list) or len(ref) != len(new):
            raise AssertionError(f"{path}: mismatched lengths")
        for i, (a, b) in enumerate(zip(ref, new)):
            compare(a, b, f"{path}[{i}]", rtol, atol)
    elif isinstance(ref, float):
        if not np.isfinite(new) or abs(ref - new) > atol + rtol * abs(ref):
            raise AssertionError(f"{path}: {ref} vs {new}")
    elif ref != new:
        raise AssertionError(f"{path}: {ref} vs {new}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute and compare with the stored ledger")
    args = parser.parse_args()
    result = run()
    if args.verify:
        compare(json.loads(LEDGER.read_text()), json.loads(json.dumps(result)))
        print("effective spin foam ledger verified")
        return
    LEDGER.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {LEDGER}")


if __name__ == "__main__":
    main()
