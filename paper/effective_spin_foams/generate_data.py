"""Supplementary ledger for the effective spin foam manuscript.

The main ledger is ``examples/effective_spin_foam_benchmark.json`` (width
constant alpha = 1). This script reruns the four Delta3 scans and the
Lorentzian observable at alpha = 6, the value at which the repository's gluing
exponent equals the one of Asante, Dittrich and Padua-Argüelles (2021), and
writes ``data/paper_normalisation.json``. Run from the repository root::

    PYTHONPATH=src python paper/effective_spin_foams/generate_data.py
"""

from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))

import effective_spin_foam_benchmark as bench

from timelike_foam.effective_spin_foam import EffectiveSpinFoam, one_hinge_sum

ALPHA_PAPER = 6.0
OUT = Path(__file__).resolve().parent / "data" / "paper_normalisation.json"


def main() -> None:
    shapes = {
        "euclidean_0.2": (bench.euclidean_delta3, 1.0, True, bench.solve_shape(bench.euclidean_delta3, 1.0, 0.2, 0.95, 0.99)),
        "euclidean_-0.4": (bench.euclidean_delta3, 1.0, True, bench.solve_shape(bench.euclidean_delta3, 1.0, -0.4, 1.03, 1.07)),
        "lorentzian_-0.25": (bench.lorentzian_delta3, -1.0, False, bench.solve_shape(bench.lorentzian_delta3, -1.0, -0.25, 1.02, 1.08)),
        "lorentzian_-0.6": (bench.lorentzian_delta3, -1.0, False, bench.solve_shape(bench.lorentzian_delta3, -1.0, -0.6, 1.08, 1.14)),
    }
    scans, crossovers = {}, {}
    for key, (builder, kappa, spacelike, shape) in shapes.items():
        scan = bench.delta3_scan(builder, shape, kappa, spacelike, alpha=ALPHA_PAPER)
        scans[key] = scan
        crossovers[key] = bench.crossover(scan)
        print(key, crossovers[key], flush=True)
    builder, kappa, _, shape = shapes["lorentzian_-0.6"]
    base = EffectiveSpinFoam(bench.DELTA3, builder(shape), kappa=kappa, gamma=0.1, alpha=ALPHA_PAPER)
    a_unit = float(base.reference_bulk_areas()[0])
    rows = []
    for label in (1000, 3000):
        row = {"label": label}
        row.update(bench.summary(one_hinge_sum(base.scaled(label / a_unit))))
        row["spread_coefficient"] = row["deficit_spread"] * sqrt(label / 0.1)
        rows.append(row)
    result = {
        "alpha": ALPHA_PAPER,
        "note": "alpha = 6 makes sum_e C_e^2/(4 Sigma^2) equal (C1^2+C2^2+C1C2)/(3 Sigma_ADP^2) with Sigma_ADP^2 = gamma (9/4)(V^2+V'^2)",
        "scans": scans,
        "crossover": crossovers,
        "observable_rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else o) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
