"""Turaev-Viro spin foam on Sigma(2,3,5), its flat sectors, and coupled matter.

1. Exact Turaev-Viro state sums on the 5-tetrahedron triangulation of
   Sigma(2,3,5) and on the boundary of the 4-simplex (S^3), compared with
   |tau_r|^2 from the E8 and Seifert-star surgery presentations.
2. Large-r sector fit of tau_r: which phases m/120 carry weight, the fitted
   amplitudes, and the product-of-sines comparison.
3. Matter-coupled sector sums (Tier C) on the 120-cell quotient.

Run ``python examples/poincare_spin_foam.py --output examples/poincare_spin_foam.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from timelike_foam.poincare_sphere import (
    one_hundred_twenty_cell_quotient,
    poincare_flat_sectors,
)
from timelike_foam.poincare_spin_foam import (
    boundary_four_simplex,
    coupled_sector_sum,
    e8_plumbing,
    fit_sector_phases,
    match_sector_phases,
    poincare_triangulation,
    quantum_six_j,
    reshetikhin_turaev,
    seifert_star_plumbing,
    sine_product_amplitude,
    turaev_viro,
    turaev_viro_weight,
)

STATE_SUM_LEVELS = tuple(range(3, 15))
S3_LEVELS = tuple(range(3, 9))
FIT_LEVELS = tuple(range(300, 901))
COUPLING_LEVELS = (300, 301, 302, 303)
MASSES = (0.5, 1.0, 2.0)


def _complex(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def run() -> dict[str, object]:
    poincare = poincare_triangulation()
    sphere = boundary_four_simplex()
    state_sums = []
    for r in STATE_SUM_LEVELS:
        table = quantum_six_j(r)
        w2 = turaev_viro_weight(r)
        e8 = reshetikhin_turaev(e8_plumbing(), r)
        star = reshetikhin_turaev(seifert_star_plumbing(), r)
        row = {
            "r": r,
            "tv_poincare_times_w2": turaev_viro(poincare, r, table) * w2,
            "abs_tau_e8_squared": abs(e8) ** 2,
            "abs_tau_star_squared": abs(star) ** 2,
            "tau_e8": _complex(e8),
            "tau_star": _complex(star),
        }
        if r in S3_LEVELS:
            row["tv_s3_times_w2"] = turaev_viro(sphere, r, table) * w2
        state_sums.append(row)

    sectors = poincare_flat_sectors()
    fits = {}
    matched_by_plumbing = {}
    for plumbing in (e8_plumbing(), seifert_star_plumbing()):
        fit = fit_sector_phases(plumbing, FIT_LEVELS)
        matched = match_sector_phases(fit, sectors)
        matched_by_plumbing[plumbing.name] = fit
        fits[plumbing.name] = {
            "levels": [FIT_LEVELS[0], FIT_LEVELS[-1]],
            "first_pass_residual": fit.relative_residual,
            "refined_residual": fit.refined_residual,
            "dominant_phases": [str(c) for c in fit.dominant_phases()],
            "sectors": {
                label: {
                    "phase": str(phase),
                    "abs_amplitude": abs(amplitude),
                    "arg_amplitude_over_pi": float(np.angle(amplitude) / np.pi),
                    "sine_product": sine_product_amplitude(
                        next(s for s in sectors if s.label == label).rotation_numbers
                    ),
                }
                for label, (phase, amplitude) in matched.items()
            },
            "trivial_amplitude": _complex(fit.trivial_amplitude),
            "evidence": fit.evidence.value,
        }

    graph = one_hundred_twenty_cell_quotient()
    fit = matched_by_plumbing[e8_plumbing().name]
    coupled = []
    for mass in MASSES:
        for r in COUPLING_LEVELS:
            result = coupled_sector_sum(fit, sectors, graph, r=r, mass=mass)
            coupled.append(
                {
                    "mass": mass,
                    "r": r,
                    "terms": {k: _complex(v) for k, v in result.terms.items()},
                    "total": _complex(result.total),
                    "pure_spin_foam": _complex(result.pure_spin_foam),
                    "evidence": result.evidence.value,
                }
            )
    return {
        "triangulation": {
            "name": poincare.name,
            "vertices": poincare.vertex_count,
            "edges": poincare.edge_count,
            "triangles": len(poincare.triangles),
            "tetrahedra": [list(t) for t in poincare.tetrahedra],
        },
        "state_sums": state_sums,
        "sector_fits": fits,
        "matter_coupling_120_cell": coupled,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    text = json.dumps(run(), indent=2, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
