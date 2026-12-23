"""Closed universe whose spatial triangulation is refined as it evolves.

See docs/ADAPTIVE_COSMOLOGY.md. Run from the repository root:

    python examples/adaptive_cosmology_benchmark.py            # write the JSON ledger
    python examples/adaptive_cosmology_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import ceil, pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from effective_cosmology_benchmark import mismatches

from timelike_foam.adaptive_cosmology import (
    alias_onset,
    deficit_shift,
    dust_step_sum,
    energy,
    evolve,
    momentum,
    q_from_energy,
    q_from_speed,
    refined_sphere,
    rest_energy,
    solution_speed,
    speed,
    time_ratio,
    timelike_area,
    top_speed,
)

LEDGER = Path(__file__).with_name("adaptive_cosmology_benchmark.json")
FLAT = 6 * pi**2  # E of a static round universe
LEVELS = (0, 1, 2, 3)
SPACINGS = ("total", "trapezoid")
LIMIT = 0.5  # largest speed of the mean edge length before refining
GROWTH = 0.8  # a1 / a2 in the discrete step
# level, spacing, eps, cutoff over the area of the true solution
SUMS = ((1, "total", 1e-6, 25), (2, "total", 1e-7, 25), (1, "trapezoid", 1e-4, 25), (2, "trapezoid", 5e-4, 15))


def meshes() -> list[dict]:
    rows = []
    for level in LEVELS:
        s = refined_sphere(level)
        row = {
            "level": level,
            "tetrahedra": s.cells,
            "edges": s.edges,
            "shapes": len(s.share),
            "mean_edge": s.mean_edge,
            "radius_error": 1 - FLAT / rest_energy(s),
            "top_edge_speed": top_speed(s) * s.mean_edge,
        }
        for spacing in SPACINGS:
            fastest, onset = alias_onset(s, spacing)
            row[f"onset_size_{spacing}"] = FLAT / onset
            row[f"onset_edge_speed_{spacing}"] = fastest * s.mean_edge
        rows.append(row)
    return rows


def error_scaling() -> list[dict]:
    """E over general relativity at equal speed of the mean edge."""
    rows = []
    for level in LEVELS:
        s = refined_sphere(level)
        for edge_speed in (0.25, 0.5, 1.0, 1.4):
            v = edge_speed / s.mean_edge
            excess = float(energy(s, q_from_speed(s, v))[0]) / (FLAT * (1 + v * v)) - 1
            rows.append({"level": level, "edge_speed": edge_speed, "energy_excess": excess})
    return rows


def histories() -> list[dict]:
    rows = []
    for matter, sizes in (("dust", (0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03)), ("lambda", (2.0, 3.0, 5.0, 7.0, 10.0))):
        fixed = evolve(sizes, matter=matter)
        for limit in (LIMIT, 1.0):
            for a, b in zip(fixed, evolve(sizes, matter=matter, limit=limit), strict=True):
                rows.append(
                    {
                        "matter": matter,
                        "limit": limit,
                        "size": a.size,
                        "fixed_ratio": a.ratio,
                        "adaptive_ratio": b.ratio,
                        "level": b.level,
                    }
                )
    return rows


def switches() -> list[dict]:
    rows = []
    for limit in (LIMIT, 1.0):
        for level in LEVELS[:-1]:
            coarse, fine = refined_sphere(level), refined_sphere(level + 1)
            q = q_from_speed(coarse, limit / coarse.mean_edge)
            value = float(energy(coarse, q)[0])
            p = q_from_energy(fine, value)
            rows.append(
                {
                    "limit": limit,
                    "from_level": level,
                    "dust_size": FLAT / value,
                    "lambda_size": sqrt(value / (2 * pi**2)),
                    "speed_jump": float(speed(fine, p) / speed(coarse, q)) - 1,
                    "momentum_jump": momentum(fine, p) / momentum(coarse, q) - 1,
                }
            )
    return rows


def false_speeds() -> list[dict]:
    """Edge speed of the true solution and of the first false ones, for dust."""
    rows = []
    for spacing in SPACINGS:
        for level in LEVELS:
            s = refined_sphere(level)
            for size in (0.8, 0.3, 0.1):
                row = {"spacing": spacing, "level": level, "size": size}
                for name, winding in (("slow", -1), ("true", 0), ("fast", 1)):
                    v = solution_speed(s, FLAT / size, spacing, winding)
                    row[name] = None if v is None else v * s.mean_edge
                rows.append(row)
    return rows


def sum_row(args: tuple[int, str, float, int, float]) -> dict:
    level, spacing, eps, cut, over = args
    s = refined_sphere(level)
    mean = over * FLAT / alias_onset(s, spacing)[1]
    a2 = 2 * mean / (1 + GROWTH)
    a1 = GROWTH * a2
    steps = 2 * pi / deficit_shift(s, spacing)  # area step in units of l_P^2
    q = q_from_energy(s, FLAT / mean)
    quanta = float(timelike_area(s, a1, a2, q)) / eps / steps
    cutoff, fine = max(cut * quanta, 600.0), ceil(4 * steps)
    true = float(speed(s, q))
    fast = solution_speed(s, FLAT / mean, spacing, 1) or top_speed(s)
    window = (true + 0.3 * (fast - true), true + 0.8 * (fast - true))
    row = {"level": level, "spacing": spacing, "eps": eps, "mean_over_onset": over, "quanta": quanta}
    for name, keep in (("all", None), ("slow_steps", window)):
        foam, longer, regge, finer = (
            dust_step_sum(s, a1, a2, eps, spacing, cutoff=c, refine=r, window=keep)
            for c, r in ((cutoff, 1), (1.5 * cutoff, 1), (cutoff, fine), (cutoff, 2 * fine))
        )
        row[f"ratio_{name}"] = abs(foam / regge)
        row[f"cutoff_change_{name}"] = abs(longer / foam - 1)
        row[f"reference_change_{name}"] = abs(finer / regge - 1)
    return row


def build() -> dict:
    jobs = [(*case, over) for over in (1.5, 1.03, 0.97, 0.8) for case in reversed(SUMS)]
    with ProcessPoolExecutor(3) as pool:
        sums = pool.map(sum_row, jobs)
        return {
            "units": "a = radius of the round sphere of equal volume; dust sizes over 8 pi G M / (6 pi^2)",
            "meshes": meshes(),
            "error_scaling": error_scaling(),
            "histories": histories(),
            "time_ratio": [
                {"start": 0.03, "end": 0.5, "limit": limit, "ratio": time_ratio(0.03, 0.5, limit=limit, points=100)}
                for limit in (None, 1.0, LIMIT)
            ],
            "switches": switches(),
            "false_solutions": false_speeds(),
            "step_sums": list(sums),
        }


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
