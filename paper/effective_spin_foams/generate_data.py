"""Supplementary ledger for the effective spin foam manuscript.

The main ledger is ``examples/effective_spin_foam_benchmark.json`` (width
constant alpha = 1). This script reruns the six Delta3 scans (Euclidean,
Lorentzian timelike and Lorentzian spacelike hinges) and the Lorentzian
observable at alpha = 6, the value at which the repository's gluing
exponent equals the one of Asante, Dittrich and Padua-Argüelles (2021), and
writes ``data/paper_normalisation.json``. Run from the repository root::

    PYTHONPATH=src python paper/effective_spin_foams/generate_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))

import effective_spin_foam_benchmark as bench

ALPHA_PAPER = 6.0
OUT = Path(__file__).resolve().parent / "data" / "paper_normalisation.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute without rewriting the ledger")
    args = parser.parse_args()
    shapes = {
        "euclidean_0.2": (bench.euclidean_delta3, 1.0, True, bench.solve_shape(bench.euclidean_delta3, 1.0, 0.2, 0.95, 0.99)),
        "euclidean_-0.4": (bench.euclidean_delta3, 1.0, True, bench.solve_shape(bench.euclidean_delta3, 1.0, -0.4, 1.03, 1.07)),
        "lorentzian_-0.25": (bench.lorentzian_delta3, -1.0, False, bench.solve_shape(bench.lorentzian_delta3, -1.0, -0.25, 1.02, 1.08)),
        "lorentzian_-0.6": (bench.lorentzian_delta3, -1.0, False, bench.solve_shape(bench.lorentzian_delta3, -1.0, -0.6, 1.08, 1.14)),
        "lorentzian_spacelike_0.2": (
            bench.lorentzian_spacelike_delta3, -1.0, True,
            bench.solve_shape(bench.lorentzian_spacelike_delta3, -1.0, 0.2, 1.04, 1.08),
        ),
        "lorentzian_spacelike_-0.2": (
            bench.lorentzian_spacelike_delta3, -1.0, True,
            bench.solve_shape(bench.lorentzian_spacelike_delta3, -1.0, -0.2, 0.93, 0.97),
        ),
    }
    scans, crossovers = {}, {}
    for key, (builder, kappa, spacelike, shape) in shapes.items():
        scan = bench.delta3_scan(builder, shape, kappa, spacelike, alpha=ALPHA_PAPER)
        scans[key] = scan
        crossovers[key] = bench.crossover(scan)
        print(key, crossovers[key], flush=True)
    obs = bench.observable(shapes["lorentzian_-0.6"][3], gamma=0.1, alpha=ALPHA_PAPER, labels=(1000, 3000))
    result = {
        "alpha": ALPHA_PAPER,
        "note": "alpha = 6 makes sum_e C_e^2/(4 Sigma^2) equal (C1^2+C2^2+C1C2)/(3 Sigma_ADP^2) with Sigma_ADP^2 = gamma (9/4)(|V^2|+|V'^2|)",
        "scans": scans,
        "crossover": crossovers,
        "observable": obs,
    }
    payload = json.dumps(result, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else o)
    if args.verify:
        bench.compare(json.loads(OUT.read_text()), json.loads(payload))
        print("supplementary ledger verified")
        return
    OUT.write_text(payload + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
