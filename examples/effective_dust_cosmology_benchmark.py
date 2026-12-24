"""Dust-filled closed universe from the effective spin foam, near its big bang.

See docs/EFFECTIVE_DUST_COSMOLOGY.md. Run from the repository root:

    python examples/effective_dust_cosmology_benchmark.py            # write the JSON ledger
    python examples/effective_dust_cosmology_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import isclose, pi, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from effective_cosmology_benchmark import mismatches as compare

from timelike_foam.effective_cosmology import CELL_5, CELL_16, CELL_600, shell, step_sum
from timelike_foam.effective_dust_cosmology import (
    alias_size,
    alias_speed,
    continuum_radius,
    dust_mass,
    edge_contribution,
    expansion_speed,
    lifetime,
    one_loop_dust,
    solve_dust,
)

LEDGER = Path(__file__).with_name("effective_dust_cosmology_benchmark.json")
STEPS = (1, 2, 4, 8, 16, 32)
# Mean size of the step over the onset. The 4-times-finer reference sum has its
# own false solution below 0.254, so smaller sizes are not compared.
SIZES = (0.3, 0.4, 0.6, 0.8, 0.9, 0.97, 1.03, 1.1, 1.5, 2.0)
EPSILONS = (1e-5, 1e-4, 1e-3)
FINE = 4
POWERS = (0.0, 1.0, 2.0)  # weight l^p of the middle slice
EDGE_GRID = {3.0: (400, 4000), 1.0: (500, 8000), 0.3: (1000, 24000), 0.15: (2000, 48000)}
# Change one regulator at a time. The final pair is the edge/saddle plateau.
CONTROLS = {
    "ratio": (1, 1, 1, 0.4, 0.5),
    "ratio_more_points": (1.5, 1, 1, 0.4, 0.5),
    "ratio_longer_cutoff": (1, 1.5, 1, 0.4, 0.5),
    "ratio_refined_areas": (1, 1, FINE, 0.4, 0.5),
    "ratio_edge_taper": (1, 1, 1, 0.2, 0.5),
    "ratio_saddle_taper": (1, 1, 1, 0.4, 0.35),
}


def continuum_speed(size: float) -> float:
    """dl/dtau in general relativity with the same mass and equal three-volume."""
    nu = sqrt(CELL_600.scale_ratio_square)
    return nu * sqrt(continuum_radius(CELL_600) * nu / size - 1)


def spheres() -> list[dict]:
    return [
        {
            "triangulation": s.name,
            "lifetime_over_gr": lifetime(s) / (pi * continuum_radius(s)),
            "radius_over_gr": 1 / sqrt(s.scale_ratio_square) / continuum_radius(s),
            "onset_size": alias_size(s),
            "onset_speed": alias_speed(s),
        }
        for s in (CELL_5, CELL_16, CELL_600)
    ]


def collapse() -> list[dict]:
    rows = []
    for size in (0.5, 0.2, 0.1, 0.05, alias_size(CELL_600), 0.01, 0.003, 0.001):
        v = expansion_speed(CELL_600, size)
        magnitude = one_loop_dust(CELL_600, size, 0.6, 64).magnitude
        rows.append(
            {
                "size": size,
                "speed": v,
                "speed_over_gr": v / continuum_speed(size),
                "one_loop_magnitude": magnitude,
                "magnitude_times_root_speed": magnitude * sqrt(v),
            }
        )
    return rows


def refinement() -> list[dict]:
    rows = []
    for steps in STEPS:
        loop = one_loop_dust(CELL_600, 0.1, 0.5, steps)
        rows.append(
            {
                "steps": steps,
                "time_from_big_bang": solve_dust(CELL_600, 0.0, 0.5, steps).time,
                "time": loop.time,
                "correction": loop.correction,
                "time_recollapse": solve_dust(CELL_600, 0.5, 0.5, steps, recollapse=True).time if steps > 1 else None,
            }
        )
    return rows


def onset_row(args: tuple[float, float, float]) -> dict:
    growth, size, eps = args
    mean = size * alias_size(CELL_600)
    l2 = 2 * mean / (1 + growth)
    l1 = growth * l2
    height = (l2 - l1) / expansion_speed(CELL_600, mean)
    quanta = CELL_600.edges * float(shell(CELL_600, l1, l2, height, 0.0).timelike_area) / eps
    cutoff = max((30 if size < 1 else 8) * quanta, 16000.0)
    row = {"l1_over_l2": growth, "mean_over_onset": size, "eps": eps, "quanta": quanta}
    mass = dust_mass(CELL_600)
    for measure in ("published", "height"):
        foam, longer, regge, finer = (
            step_sum(CELL_600, l1, l2, eps, cutoff=c, refine=r, measure=measure, lam=0.0, mass=mass).amplitude
            for c, r in ((cutoff, 1), (1.5 * cutoff, 1), (cutoff, FINE), (cutoff, 2 * FINE))
        )
        row[f"ratio_{measure}"] = abs(foam / regge)
        row[f"cutoff_change_{measure}"] = abs(longer / foam - 1)
        row[f"reference_change_{measure}"] = abs(finer / regge - 1)
    return row


def edge_run(args: tuple[float, str, str]) -> list[float]:
    eps, measure, key = args
    points, cutoff = EDGE_GRID[eps]
    scale, length, refine, edge, saddle = CONTROLS[key]
    z = edge_contribution(
        CELL_600,
        0.5,
        eps,
        points=int(points * scale),
        cutoff=cutoff * length,
        refine=refine,
        powers=POWERS,
        measure=measure,
        edge_plateau=edge,
        saddle_plateau=saddle,
    )
    return np.abs(z[:, 0] / z[:, 1]).tolist()


def build() -> dict:
    jobs = [(g, x, e) for e in EPSILONS for g in (0.0, 0.8) for x in SIZES]
    pairs = [(e, m) for e in sorted(EDGE_GRID) for m in ("published", "height")]
    tasks = [(e, m, k) for e, m in pairs for k in CONTROLS]
    # Run the most expensive refined-area comparisons first.
    tasks.sort(key=lambda t: -CONTROLS[t[2]][2] * np.prod(EDGE_GRID[t[0]]))
    with ProcessPoolExecutor(6) as pool:
        edges = pool.map(edge_run, tasks)
        onset = pool.map(onset_row, jobs)
        data = dict(zip(tasks, edges))
        return {
            "units": "l_max = 1; eps = l_P^2 / l_max^2, l_P^2 = 8 pi G hbar",
            "spheres": spheres(),
            "collapse": collapse(),
            "refinement": refinement(),
            "zero_boundary": [
                {
                    "steps": n,
                    "magnitude": one_loop_dust(CELL_600, 0, 0.6, n).magnitude,
                    "nearby": one_loop_dust(CELL_600, 1e-5, 0.6, n).magnitude,
                }
                for n in (16, 32, 64, 128, 256)
            ],
            "onset_scan": list(onset),
            "recollapse_peak": float(solve_dust(CELL_600, 0.5, 0.5, 2, recollapse=True).lengths[1]),
            "zero_size_edge": [
                {
                    "eps": e,
                    "measure": m,
                    "power": p,
                    "points": EDGE_GRID[e][0],
                    "cutoff": EDGE_GRID[e][1],
                    **{k: data[e, m, k][i] for k in CONTROLS},
                }
                for e, m in pairs
                for i, p in enumerate(POWERS)
            ],
        }


def mismatches(new: dict | list, old: dict | list) -> list[str]:
    bad = compare(new, old)
    if not isinstance(new, dict) or not isinstance(old, dict):
        return bad
    # A generic absolute tolerance of 1e-5 would miss the p=2 endpoint entirely.
    for i, (a, b) in enumerate(zip(new.get("zero_size_edge", []), old.get("zero_size_edge", []))):
        for key in CONTROLS:
            if key in a and key in b and not isclose(a[key], b[key], rel_tol=5e-4, abs_tol=1e-14):
                bad.append(f"zero_size_edge[{i}]/{key}: {a[key]} != {b[key]}")
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="compare with the committed ledger")
    args = parser.parse_args()
    ledger = json.loads(json.dumps(build()))
    if args.verify:
        bad = mismatches(ledger, json.loads(LEDGER.read_text()))
        if bad:
            raise SystemExit("\n".join(bad))
        print("ledger verified")
    else:
        LEDGER.write_text(json.dumps(ledger, indent=1) + "\n")
        print(f"wrote {LEDGER}")


if __name__ == "__main__":
    main()
