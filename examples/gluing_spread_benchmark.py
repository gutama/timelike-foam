"""Spread of single face areas from the gluing term on the 600-cell. See docs/GLUING_SPREAD.md.

Run from the repository root:

    python examples/gluing_spread_benchmark.py            # write the JSON ledger
    python examples/gluing_spread_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from effective_cosmology_benchmark import mismatches

from timelike_foam.effective_spin_foam import EffectiveSpinFoam
from timelike_foam.gluing_spread import (
    GluedSlab,
    area_needed,
    false_speed,
    frustum_edge_squares,
    ordered_600_cell,
    slab_simplices,
    vertex_dust_size,
)
from timelike_foam.simplicial_complex import SimplicialFourComplex

LEDGER = Path(__file__).with_name("gluing_spread_benchmark.json")
SPEED = 0.408  # edge speed of the level 0 step in docs/AREA_STEP.md
# growth l2 / l1, speed dl/dh, seed of the vertex order
STEPS = (
    (1.05, SPEED, None),
    (1.1, SPEED, None),
    (1.25, SPEED, None),
    (1.25, SPEED, 1),
    (1.25, SPEED, 2),
    (1.5, SPEED, None),
    (1.25, 0.2, None),
    (1.25, 0.6, None),
    (1.25, 0.9, None),
)
FALSE = ((0.97, None), (0.97, 1), (0.97, 2), (0.9, None), (0.8, None), (0.75, None))  # size over onset, seed


def summary(growth: float, speed: float, seed: int | None, winding: int) -> dict:
    slab = GluedSlab(ordered_600_cell(seed), 1.0, growth, (growth - 1) / speed, winding=winding)
    row = {
        "growth": growth,
        "speed": speed,
        "seed": seed,
        "residual": float(np.abs(slab.metric.T @ slab.source).max()),
        "damping": slab.damping(),
    }
    if winding == 0:
        free, held = slab.free_spread(), slab.held_spread()
        row |= {
            "trapezoid_faces": int(slab.trapezoid.sum()),
            "timelike_faces": len(free),
            "free_spread": [float(free.min()), float(np.median(free)), float(free.max())],
            "held_spread": [float(held.min()), float(np.median(held)), float(held.max())],
            "area_needed_free": area_needed(slab.free_winding()),
            "area_needed_held": area_needed(slab.held_winding()),
        }
    else:
        row["smallest_damping"] = slab.smallest_damping()
    return row


def five_cell_model(area: float, alpha_gamma: float, *, mass: bool = False) -> tuple[GluedSlab, EffectiveSpinFoam]:
    """The same step on the boundary of a 4-simplex, small enough for direct sums."""
    cells = np.array(list(combinations(range(5), 4)))
    scale = sqrt(area / GluedSlab(cells, 1.0, 1.25, 0.6, mass=False).mean_area)
    slab = GluedSlab(cells, scale, 1.25 * scale, 0.6 * scale, mass=mass)
    cplx = SimplicialFourComplex(tuple(slab_simplices(cells, 5)))
    corner = frustum_edge_squares(scale, 1.25 * scale, 0.6 * scale)

    def square(a: int, b: int) -> float:
        if b < 5 or a >= 5:
            return float(corner[0, 1] if b < 5 else corner[4, 5])
        return float(corner[0, 4 if b - a == 5 else 5])

    return slab, EffectiveSpinFoam(cplx, {e: square(*e) for e in cplx.edges}, gamma=alpha_gamma)


def direct_sum(area: float, *, mass: bool, alpha_gamma: float = 0.1, fine: int = 8) -> dict:
    """Sum the exact amplitude over one timelike label at fixed other areas, and compare with the integral."""
    slab, model = five_cell_model(area, alpha_gamma, mass=mass)
    row = int(np.flatnonzero(slab.timelike)[np.argmin(slab.held_spread())])
    slot = model.bulk_triangles.index(slab.triangles[row])
    centre = model.reference_bulk_areas()
    spread = sqrt(alpha_gamma / slab.gluing[row, row])
    grid = np.arange(np.ceil((centre[slot] - 7 * spread) * fine), np.floor((centre[slot] + 7 * spread) * fine) + 1)
    logs = []
    for label in grid / fine:
        areas = centre.copy()
        areas[slot] = label
        found = model.evaluate(areas)
        # Four simplices share each strut of the 5-cell, one from each tetrahedron at the vertex.
        struts = sum(sqrt(s) for local in found.simplex_edge_squares for (a, b), s in local.items() if b - a == 5)
        logs.append(found.log_amplitude - 1j * slab.mass / 4 * struts)
    terms = np.exp(np.array(logs) - logs[len(logs) // 2])
    # Every offset of the integer grid, so the result does not depend on where the centre falls.
    shifts = [abs(terms[(grid - m) % fine == 0].sum() * fine / terms.sum() - 1) for m in range(fine)]
    # Winding k changes the phase per label from the source e to e - 2 pi k.
    windings = np.array([k for k in range(-4, 5) if k])
    excess = (slab.source[row] - 2 * np.pi * windings) ** 2 - slab.source[row] ** 2
    return {
        "mean_area": area,
        "dust": mass,
        "alpha_gamma": alpha_gamma,
        "spread": spread,
        "largest_difference": float(max(shifts)),
        "predicted": float(np.exp(-excess * spread**2 / 2).sum()),
    }


def build() -> dict:
    return {
        "units": "s^2 and D are per alpha gamma a; area_needed is alpha gamma a itself; a = mean trapezoid triangle area in l_P^2",
        "steps": [summary(*case, 0) for case in STEPS],
        "false_solutions": [
            {
                "size_over_onset": size,
                "size_over_onset_vertex_dust": vertex_dust_size(false_speed(size)),
                **summary(1.25, false_speed(size), seed, -1),
            }
            for size, seed in FALSE
        ],
        "direct_sums": [direct_sum(area, mass=mass) for mass in (False, True) for area in (600.0, 1200.0, 2400.0)],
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
