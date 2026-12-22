"""Closed de Sitter universe from the effective spin foam, with many time steps.

See docs/EFFECTIVE_COSMOLOGY.md. Run from the repository root:

    python examples/effective_cosmology_benchmark.py            # write the JSON ledger
    python examples/effective_cosmology_benchmark.py --verify   # recompute and compare
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import isclose, sqrt
from pathlib import Path

from timelike_foam.effective_cosmology import (
    CELL_5,
    CELL_16,
    CELL_600,
    Measure,
    alias_threshold,
    compose_steps,
    continuum_volume,
    expansion_rate_ratio,
    one_loop_volume,
    slice_shift_action,
    solve_evolution,
    static_length_square,
    step_sum,
    uniform_two_step_volume,
)

LEDGER = Path(__file__).with_name("effective_cosmology_benchmark.json")
# Boundary triangles of area 1/Lambda and 1.6/Lambda, as in arXiv:2306.06012.
ENDS = (sqrt(4 / sqrt(3)), sqrt(6.4 / sqrt(3)))
STEPS = (1, 2, 3, 4, 8, 16, 32)
GROWTH = 1.15  # l2^2 / l1^2 in the size scan
SIZES = (3, 5, 10, 20, 30, 40, 50, 55, 58, 60, 62, 64, 66, 68, 70, 75, 80, 90, 100, 120, 150)
EPSILONS = (0.2, 2.0, 20.0)
FINE = 8  # check the Regge integral against half this resolution
MEASURES: tuple[Measure, ...] = ("published", "height")


def thresholds() -> list[dict]:
    rows = []
    for sphere in (CELL_5, CELL_16, CELL_600):
        nu2 = sphere.scale_ratio_square
        neck = static_length_square(sphere)
        rows.append(
            {
                "triangulation": sphere.name,
                "rest_deficit": sphere.rest_deficit,
                "neck_l2": neck,
                "neck_a2": neck / nu2,
                "alias_l2": alias_threshold(sphere),
                "scan_onset_l1_squared": 2 * alias_threshold(sphere) / (1 + GROWTH),
                "alias_a2": alias_threshold(sphere) / nu2,
                "alias_a2_half_gap": alias_threshold(sphere, 0.5) / nu2,
                "alias_a2_unreduced_gap": alias_threshold(sphere, float(sphere.edges)) / nu2,
            }
        )
    return rows


def refinement(bounce: bool) -> list[dict]:
    rows = []
    for steps in STEPS:
        if bounce and steps == 1:
            continue
        free = solve_evolution(CELL_600, *ENDS, steps, bounce=bounce)
        rows.append(
            {
                "steps": steps,
                "volume": free.volume,
                "action": free.action,
                "quanta_times_eps": free.timelike_area,
                "smallest_a2": float(free.lengths.min()) ** 2 / CELL_600.scale_ratio_square,
                "slice_shift_action": slice_shift_action(CELL_600, free) if steps > 1 else None,
                "volume_uniform": one_loop_volume(CELL_600, *ENDS, steps, uniform=True, bounce=bounce).classical,
                "correction_free": one_loop_volume(CELL_600, *ENDS, steps, uniform=False, bounce=bounce).correction,
                "correction_uniform": one_loop_volume(CELL_600, *ENDS, steps, uniform=True, bounce=bounce).correction,
            }
        )
    return rows


def direct_uniform() -> list[dict]:
    rows = []
    for bounce, eps, widths, points in (
        (False, 0.02, (0.05, 0.05), (600, 600)),
        (False, 0.2, (0.15, 0.15), (600, 600)),
        (True, 0.02, (0.6, 0.15), (900, 900)),
        (True, 0.2, (1.0, 0.2), (900, 900)),
    ):
        v = uniform_two_step_volume(CELL_600, *ENDS, eps, bounce=bounce, half_widths=widths, points=points)
        base = one_loop_volume(CELL_600, *ENDS, 2, uniform=True, bounce=bounce)
        rows.append(
            {
                "bounce": bounce,
                "eps": eps,
                "real_shift_over_eps": (v.real - base.classical) / eps,
                "imag_over_eps": v.imag / eps,
                "one_loop": base.correction,
            }
        )
    return rows


def size_row(args: tuple[float, float, Measure]) -> dict:
    size, eps, measure = args
    l1, l2 = sqrt(size), sqrt(GROWTH * size)
    classical = solve_evolution(CELL_600, l1, l2, 1)
    mean_square = (l1**2 + l2**2) / 2
    other = None
    if mean_square > alias_threshold(CELL_600):
        other = solve_evolution(CELL_600, l1, l2, 1, winding=-1)
    # Allow a long tail near the second alias threshold at the largest eps.
    cutoff = max(30 * classical.timelike_area / eps, 16000.0)
    foam = step_sum(CELL_600, l1, l2, eps, cutoff=cutoff, measure=measure)
    longer = step_sum(CELL_600, l1, l2, eps, cutoff=1.5 * cutoff, measure=measure)
    coarse = step_sum(CELL_600, l1, l2, eps, cutoff=cutoff, refine=FINE // 2, measure=measure)
    regge = step_sum(CELL_600, l1, l2, eps, cutoff=cutoff, refine=FINE, measure=measure)
    return {
        "measure": measure,
        "l1_squared": size,
        "mean_l_squared": mean_square,
        "second_height": float(other.heights[0]) if other is not None else None,
        "a2_over_neck": size / static_length_square(CELL_600),
        "eps": eps,
        "quanta": classical.timelike_area / eps,
        "ratio": abs(foam.amplitude / regge.amplitude),
        "difference": abs(foam.amplitude / regge.amplitude - 1),
        "cutoff_change": abs(longer.amplitude / foam.amplitude - 1),
        "integral_change": abs(coarse.amplitude / regge.amplitude - 1),
        "volume_classical": classical.volume,
        "volume_foam_real": foam.volume.real,
        "volume_regge_real": regge.volume.real,
    }


def second_solution() -> list[dict]:
    rows = []
    for steps in STEPS:
        usual = solve_evolution(CELL_600, sqrt(70), sqrt(80), steps)
        other = solve_evolution(CELL_600, sqrt(70), sqrt(80), steps, winding=-1)
        rows.append({"steps": steps, "volume": usual.volume, "volume_second": other.volume})
    return rows


def chain(args: tuple[int, float, Measure]) -> list[dict]:
    refine, taper, measure = args
    ends, sums = compose_steps(
        CELL_600,
        *ENDS,
        2.0,
        5,
        window=(1.22, 2.4),
        taper=taper,
        points=300,
        cutoff=4000.0,
        refine=refine,
        measure=measure,
    )
    return [
        {
            "measure": measure,
            "refine": refine,
            "taper": taper,
            "steps": k,
            "abs_amplitude": abs(s.amplitude),
            "volume_real": s.volume.real,
            "volume_imag": s.volume.imag,
            "volume_classical": solve_evolution(CELL_600, *ends, k).volume,
        }
        for k, s in enumerate(sums, 1)
    ]


def build() -> dict:
    with ProcessPoolExecutor() as pool:
        chains = pool.map(chain, [(r, t, m) for m in MEASURES for r, t in ((1, 0.12), (1, 0.22), (4, 0.22))])
        sizes = pool.map(size_row, [(s, e, m) for m in MEASURES for e in EPSILONS for s in SIZES])
        return {
            "units": "Lambda = 1; eps = l_P^2 Lambda, l_P^2 = 8 pi G hbar",
            "ends_squared": [end**2 for end in ENDS],
            "growth": GROWTH,
            "integral_refine": FINE,
            "thresholds": thresholds(),
            "expansion_rate_over_gr": [
                {"size": size, "ratio": expansion_rate_ratio(CELL_600, size)}
                for size in (
                    1.2,
                    1.5,
                    2.0,
                    2.5,
                    3.0,
                    5.0,
                    sqrt(alias_threshold(CELL_600) / static_length_square(CELL_600)),
                )
            ],
            "refinement_direct": refinement(False),
            "refinement_bounce": refinement(True),
            "continuum_volume_direct": continuum_volume(CELL_600, *ENDS),
            "continuum_volume_bounce": continuum_volume(CELL_600, *ENDS, bounce=True),
            "uniform_two_step_integral": direct_uniform(),
            "size_scan": list(sizes),
            "second_solution": second_solution(),
            "independent_steps_eps_2": [row for rows in chains for row in rows],
        }


def mismatches(new, old, path: str = "") -> list[str]:
    if isinstance(new, dict) and isinstance(old, dict):
        if new.keys() != old.keys():
            return [f"{path}: keys differ"]
        return [m for k in new for m in mismatches(new[k], old[k], f"{path}/{k}")]
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [f"{path}: lengths differ"]
        return [m for i, (a, b) in enumerate(zip(new, old)) for m in mismatches(a, b, f"{path}[{i}]")]
    if isinstance(new, float) and isinstance(old, float):
        return [] if isclose(new, old, rel_tol=1e-5, abs_tol=1e-5) else [f"{path}: {new} != {old}"]
    return [] if new == old else [f"{path}: {new!r} != {old!r}"]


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
