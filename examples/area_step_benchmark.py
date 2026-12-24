"""Total area step when every face carries its own quantum. See docs/AREA_STEP.md.

Run from the repository root:

    python examples/area_step_benchmark.py            # write the JSON ledger
    python examples/area_step_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from effective_cosmology_benchmark import mismatches

from timelike_foam.adaptive_cosmology import (
    dust_step_sum,
    q_from_energy,
    refined_sphere,
    rest_energy,
    speed,
    timelike_area,
)
from timelike_foam.area_step import (
    label_weight,
    sector_weight,
    spread_needed,
    uniform_winding_misfit,
)

LEDGER = Path(__file__).with_name("area_step_benchmark.json")
FLAT = 6 * pi**2
GROWTH = 0.8  # a1 / a2
SPREADS = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
ONSET = FLAT / rest_energy(refined_sphere(0), 2 * pi)  # slow false solution on the 600-cell, total step
# level, mean size over the largest dust radius, mean label per face, cutoff over the true area, spreads.
# The first three sit where the refinement rule selects that level.
CASES = (
    (2, 0.2, 3, 4, SPREADS),
    (1, 0.4, 10, 8, SPREADS),
    (0, 0.7, 10, 8, SPREADS),
    (0, 0.97 * ONSET, 10, 30, (0.7, 1.0)),
    (0, 1.03 * ONSET, 10, 30, (0.7, 1.0)),
)
# Smallest and largest curvature-window constants s for the deficit -0.6 hinge in docs/EFFECTIVE_REFINEMENT.md.
WINDOW = (0.0086, 0.0457)


def faces(level: int) -> dict:
    s = refined_sphere(level)
    spread = spread_needed(s.edges)
    return {
        "level": level,
        "faces": s.edges,
        "old_mean_step": s.edges / 720,  # step of the total under the fixed-mean rule, in l_P^2
        "spread_needed": spread,
        "first_sector": {str(x): sector_weight(s.edges, x, 1) for x in (0.6, 0.7, 0.8, 0.9, 1.0)},
        "misfit_at_rest": abs(round(uniform_winding_misfit(s, 1e6), 6)),
        "face_area_needed": [spread**2 / (2 * w * 0.1) for w in reversed(WINDOW)],  # alpha gamma = 0.1
    }


def sum_case(case: tuple) -> dict:
    level, size, label, cut, spreads = case
    s = refined_sphere(level)
    a1, a2 = 2 * GROWTH * size / (1 + GROWTH), 2 * size / (1 + GROWTH)
    q = q_from_energy(s, FLAT / size)
    area = float(timelike_area(s, a1, a2, q))
    eps = area / (s.edges * label)
    regge = dust_step_sum(s, a1, a2, eps, "total", cutoff=cut * area / eps, refine=4)

    def ratio(weight=None) -> float:
        return abs(dust_step_sum(s, a1, a2, eps, "total", cutoff=cut * area / eps, weight=weight) / regge)

    return {
        "level": level,
        "size": size,
        "eps": eps,
        "mean_label": label,
        "edge_speed": float(speed(s, q)) * s.mean_edge,
        "shortest_edge_in_planck": a1 * float(s.edge_length.min()) / sqrt(eps),
        "independent": [{"spread": x, "ratio": ratio(label_weight(s.edges, x))} for x in spreads],
        "single_step": ratio(),
    }


def build() -> dict:
    with ProcessPoolExecutor(3) as pool:
        sums = pool.map(sum_case, CASES)
        return {
            "units": "dust sizes over 8 pi G M / (6 pi^2); spreads and labels in steps of l_P^2",
            "faces": [faces(level) for level in range(4)],
            "sums": list(sums),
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
