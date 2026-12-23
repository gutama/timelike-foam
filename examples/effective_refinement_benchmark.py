"""Does the deficit spread of the effective spin foam survive refinement?

See docs/EFFECTIVE_REFINEMENT.md. Run from the repository root:

    python examples/effective_refinement_benchmark.py            # write the JSON ledger
    python examples/effective_refinement_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from math import sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import effective_spin_foam_benchmark as bench

from timelike_foam.effective_refinement import (
    area_gaussian,
    bisect_edge,
    regulated_area_sum,
    relax_interior_edges,
    subdivide_simplex,
)
from timelike_foam.effective_spin_foam import EffectiveSpinFoam

LEDGER = Path(__file__).with_name("effective_refinement_benchmark.json")
HINGE = (0, 1, 2)
REFERENCE = 0.1  # alpha * gamma at which the Delta3 observable is quoted
SCAN = np.logspace(-4, 2, 121)
SHAPES = {
    "timelike -0.6": (bench.lorentzian_delta3, -1.0, -0.6, 1.08, 1.14),
    "timelike -0.25": (bench.lorentzian_delta3, -1.0, -0.25, 1.02, 1.08),
    "spacelike 0.2": (bench.lorentzian_spacelike_delta3, -1.0, 0.2, 1.04, 1.08),
    "spacelike -0.2": (bench.lorentzian_spacelike_delta3, -1.0, -0.2, 0.93, 0.97),
    "euclidean 0.2": (bench.euclidean_delta3, 1.0, 0.2, 0.95, 0.99),
    "euclidean -0.4": (bench.euclidean_delta3, 1.0, -0.4, 1.03, 1.07),
}
FAN_EDGES = ((0, 1), (0, 2), (1, 2))
# (shape, area, gamma, regulator width): all bulk triangles are timelike on these complexes.
DIRECT_SUMS = (
    ("timelike -0.6", 10000.0, 0.01, 0.016),
    ("timelike -0.6", 3000.0, 0.03, 0.03),
    ("timelike -0.6", 1000.0, 0.1, 0.05),
    ("timelike -0.6", 1000.0, 0.2, 0.05),
    ("timelike -0.25", 3000.0, 0.05, 0.03),
)


def delta3(name: str):
    builder, kappa, target, lo, hi = SHAPES[name]
    return bench.DELTA3, builder(bench.solve_shape(builder, kappa, target, lo, hi)), kappa


def split_hinge(cplx, edge_squares, edge, pieces: int, kappa: float):
    """Cut the hinge into ``pieces`` equal fan triangles from one corner, then solve the Regge equations."""

    apex = next(v for v in HINGE if v not in edge)
    points = [edge[0]]
    for i in range(pieces - 1):
        cplx, edge_squares = bisect_edge(cplx, edge_squares, (points[-1], edge[1]), 1.0 / (pieces - i))
        points.append(max(cplx.vertices))
    points.append(edge[1])
    hinges = [tuple(sorted((a, b, apex))) for a, b in pairwise(points)]
    return cplx, relax_interior_edges(cplx, edge_squares, kappa=kappa), hinges


def row(cplx, edge_squares, kappa: float, hinges) -> dict:
    g = area_gaussian(EffectiveSpinFoam(cplx, edge_squares, kappa=kappa), hinges)
    var = g.scaled_variance(REFERENCE)
    mean = g.mean_coarse_deficit(REFERENCE)
    s_coarse, k_coarse = g.coarse_hinge(REFERENCE)
    return {
        "simplices": len(cplx.simplices),
        "bulk_areas": len(g.areas),
        "interior_vertices": len(cplx.interior_vertices),
        "gauge_modes": g.gauge_dimension,
        "physical_metric_modes": g.physical_metric_modes,
        "coarse_deficit": g.coarse_deficit,
        "mean_deficit": [mean.real, mean.imag],
        "metric_variance": g.metric_variance(),
        "scaled_variance": [var.real, var.imag],
        "spread_coefficient": g.spread_coefficient(REFERENCE),
        "min_abs_scaled_variance": g.scan(SCAN).minimum,
        "window_constant": g.window_constant(REFERENCE),
        "coarse_hinge": [s_coarse, k_coarse],
        "worst_condition": g.worst_condition,
        "regge_asymmetry_below_1e-9": g.regge_asymmetry < 1e-9,
        "stationarity_below_1e-8": g.stationarity < 1e-8,
    }


def shape_job(name: str) -> tuple[str, dict]:
    cplx, es, kappa = delta3(name)
    out = {"delta3": row(cplx, es, kappa, [HINGE]), "stellar": [], "fan": {}}
    fine, fine_es = cplx, es
    for cell in bench.CELLS:
        fine, fine_es = subdivide_simplex(fine, fine_es, cell, [0.2] * 5)
        out["stellar"].append(row(fine, fine_es, kappa, [HINGE]))
    rng = np.random.default_rng(3)
    floors = []
    for _ in range(20):
        moved, moved_es = subdivide_simplex(cplx, es, bench.CELLS[0], rng.dirichlet([4.0] * 5))
        g = area_gaussian(EffectiveSpinFoam(moved, moved_es, kappa=kappa), [HINGE], gauge_tol=1e-5)
        floors.append(g.metric_variance())
    out["stellar_vertex_scan"] = floors
    for edge in FAN_EDGES:
        rows = []
        for pieces in (2, 3, 4):
            c, e, hinges = split_hinge(cplx, es, edge, pieces, kappa)
            rows.append({"pieces": pieces, **row(c, e, kappa, hinges)})
        out["fan"][f"{edge[0]}{edge[1]}"] = rows
    return name, out


def direct_job(case) -> dict:
    name, area, gamma, width = case
    cplx, es, kappa = delta3(name)
    c, e, hinges = split_hinge(cplx, es, (0, 1), 2, kappa)
    base = EffectiveSpinFoam(c, e, kappa=kappa)
    model = base.scaled(area / area_gaussian(base, hinges).coarse_area).with_parameters(gamma=gamma)
    r = regulated_area_sum(model, hinges, regulator_width=width, widths=4.5)
    one = area_gaussian(EffectiveSpinFoam(cplx, es, kappa=kappa), [HINGE]).scaled_variance(gamma)
    return {
        "shape": name,
        "area": area,
        "gamma": gamma,
        "regulator_width": width,
        "terms": r.terms,
        "excluded": r.excluded,
        "coherence": r.coherence,
        "mean_deficit": [r.mean_deficit.real, r.mean_deficit.imag],
        "gaussian_mean_deficit": [r.gaussian_mean_deficit.real, r.gaussian_mean_deficit.imag],
        "scaled_variance": [r.scaled_variance.real, r.scaled_variance.imag],
        "gaussian_scaled_variance": [r.gaussian_scaled_variance.real, r.gaussian_scaled_variance.imag],
        "relative_difference": abs(r.scaled_variance / r.gaussian_scaled_variance - 1.0),
        "one_hinge_scaled_variance": abs(one),
    }


def verdict(shapes: dict) -> dict:
    """Can one ``alpha gamma`` per complex reproduce each Delta3 observable?"""

    out = {}
    for name, data in shapes.items():
        target = abs(complex(*data["delta3"]["scaled_variance"]))
        s0 = data["delta3"]["window_constant"]
        fine = data["stellar"] + [r for rows in data["fan"].values() for r in rows]
        lowest = min(r["min_abs_scaled_variance"] for r in fine)
        out[name] = {
            "target_scaled_variance": target,
            "smallest_reachable": lowest,
            "spread_can_be_held": bool(lowest <= target),
            "min_ratio_of_spreads": sqrt(lowest / target),
            "alpha_gamma_factor_holding_window": [s0 / r["window_constant"] for r in fine],
        }
    return out


def run() -> dict:
    with ProcessPoolExecutor(4) as pool:
        direct = pool.map(direct_job, DIRECT_SUMS)
        shapes = dict(pool.map(shape_job, SHAPES))
        direct = list(direct)
    return {"alpha_gamma": REFERENCE, "shapes": shapes, "direct_sums": direct, "verdict": verdict(shapes)}


def compare(old, new, path: str = "") -> None:
    if isinstance(old, dict):
        assert old.keys() == new.keys(), path
        for k in old:
            compare(old[k], new[k], f"{path}/{k}")
    elif isinstance(old, list):
        assert len(old) == len(new), path
        for i, (a, b) in enumerate(zip(old, new)):
            compare(a, b, f"{path}/{i}")
    elif isinstance(old, float):
        assert abs(old - new) <= 1e-7 + 1e-5 * abs(old), f"{path}: {old} != {new}"
    else:
        assert old == new, f"{path}: {old} != {new}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute without rewriting the ledger")
    args = parser.parse_args()
    data = run()
    if args.verify:
        compare(json.loads(LEDGER.read_text()), json.loads(json.dumps(data)))
        print("ledger verified")
        return
    LEDGER.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {LEDGER}")


if __name__ == "__main__":
    main()
