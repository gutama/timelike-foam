"""Damping of the false solution when dust moves freely through the 4-simplices. See docs/DUST_COUPLING.md.

Run from the repository root:

    python examples/dust_coupling_benchmark.py            # write the JSON ledger
    python examples/dust_coupling_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from math import exp, sqrt
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # the cases below already run in parallel

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

from effective_cosmology_benchmark import mismatches

from timelike_foam.gluing_spread import (
    CENTRE_DUST,
    GluedSlab,
    area_needed,
    even_dust,
    false_speed,
    ordered_600_cell,
    true_speed,
)

LEDGER = Path(__file__).with_name("dust_coupling_benchmark.json")
ALPHA_GAMMA = 0.1
# growth l2 / l1 - 1, mean size over the onset, seed of the vertex order
PAIRS = (
    *((0.25, size, None) for size in (0.97, 0.9, 0.8, 0.6, 0.49, 0.4, 0.25)),
    *((growth, 0.97, None) for growth in (0.02, 0.05, 0.1, 0.5)),
    *((growth, 0.9, None) for growth in (0.05, 0.1)),
    *((0.25, 0.97, seed) for seed in (1, 2)),
)
SPREADS = (
    (0.05, 0.408),
    (0.1, 0.408),
    (0.25, 0.408),
    (0.25, 0.9),
)  # growth, speed: rows of docs/GLUING_SPREAD.md
PLACES = ((0.25, 0.97), (0.25, 0.9), (0.25, 0.8), (0.05, 0.97))  # growth, size
GRID = np.array(
    [(a, b, c, 12 - a - b - c) for a in range(1, 12) for b in range(1, a + 1) for c in range(1, b + 1)],
    dtype=float,
)
GRID = GRID[(GRID[:, 3] >= 1) & (GRID[:, 3] <= GRID[:, 2])] / 12  # one point of each set of 24 images


def pair(growth: float, size: float, seed: int | None) -> dict:
    """False and ordinary solution between the same slices with the same mass. Costs are per alpha gamma l1^2."""
    cells = ordered_600_cell(seed)
    row: dict = {"growth": growth, "size_over_onset": size, "seed": seed}
    for name, speed, winding in (
        ("false", false_speed(size), -1),
        ("ordinary", true_speed(size), 0),
    ):
        slab = GluedSlab(cells, 1.0, 1 + growth, growth / speed, winding=winding, dust=CENTRE_DUST)
        row[name] = {
            "speed": speed,
            "damping": slab.damping(),
            "cost": slab.damping() * slab.mean_area,
            "cost_corrected": slab.corrected_damping(ALPHA_GAMMA) * slab.mean_area,
        }
        if winding == 0:
            row["edge_for_spread"] = sqrt(area_needed(slab.held_winding()) / slab.mean_area / ALPHA_GAMMA)
    gap = row["false"]["cost"] - row["ordinary"]["cost"]
    row["edge_for_e3"] = sqrt(3 / gap / ALPHA_GAMMA)
    row["ratio_at_spread"] = exp(-gap * ALPHA_GAMMA * row["edge_for_spread"] ** 2)
    return row


def spread(growth: float, speed: float) -> dict:
    """The faces needed to spread enough, for three places of the dust."""
    row: dict = {"growth": growth, "speed": speed}
    for name, dust in (
        ("vertices", None),
        ("centres", CENTRE_DUST),
        ("even", even_dust()),
    ):
        slab = GluedSlab(ordered_600_cell(), 1.0, 1 + growth, growth / speed, dust=dust)
        row[name] = [area_needed(slab.free_winding()), area_needed(slab.held_winding())]
    return row


def place(growth: float, size: float) -> dict:
    """D of the false solution at one geometry for dust in different places of the cell."""
    speed = false_speed(size)
    slab = GluedSlab(
        ordered_600_cell(),
        1.0,
        1 + growth,
        growth / speed,
        winding=-1,
        dust=CENTRE_DUST,
    )
    form = slab.damping_form(GRID)
    count = len(GRID)
    # A convex problem: the smallest D over all symmetric distributions on the grid.
    found = minimize(
        lambda x: x @ form @ x,
        np.ones(count) / count,
        jac=lambda x: 2 * form @ x,
        bounds=[(0, 1)] * count,
        constraints={
            "type": "eq",
            "fun": lambda x: x.sum() - 1,
            "jac": lambda x: np.ones(count),
        },
        method="SLSQP",
        options={"ftol": 1e-13, "maxiter": 500},
    )
    if not found.success:
        raise ArithmeticError(found.message)
    points, shares = even_dust()
    even = GluedSlab(
        ordered_600_cell(),
        1.0,
        1 + growth,
        growth / speed,
        winding=-1,
        dust=(points, shares),
    )
    near = np.full((4, 4), 1e-3 / 4) + (1 - 1e-3) * np.eye(4)
    corner = GluedSlab(
        ordered_600_cell(),
        1.0,
        1 + growth,
        growth / speed,
        winding=-1,
        dust=(near, np.full(4, 0.25)),
    )
    return {
        "growth": growth,
        "speed": speed,
        "centre": slab.damping(),
        "even": even.damping(),
        "near_vertices": corner.damping(),
        "vertices_equal_weights": GluedSlab(ordered_600_cell(), 1.0, 1 + growth, growth / speed, winding=-1).damping(),
        "smallest": float(found.fun),
    }


def build() -> dict:
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        pairs = [pool.submit(pair, *case) for case in PAIRS]
        spreads = [pool.submit(spread, *case) for case in SPREADS]
        places = [pool.submit(place, *case) for case in PLACES]
        return {
            "units": "cost is per alpha gamma l1^2 with l1 in l_P; edges are l1 in l_P at alpha gamma = 0.1",
            "pairs": [x.result() for x in pairs],
            "places": [x.result() for x in places],
            "spreads": [x.result() for x in spreads],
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
