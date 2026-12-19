"""Experiments 1-3 on the Poincare sphere Sigma(2,3,5) = S^3 / 2I.

1. Binary polyhedral holonomy benchmark for 2T, 2O, 2I and the three flat
   SU(2) sectors of Sigma(2,3,5) with their Chern-Simons invariants.
2. Twisted boson determinants det(Delta_rho + m^2) on the 600-cell and
   120-cell quotients, with the cover factorization and Galois checks.
3. Twisted naive-Dirac determinants and the Chern-Simons weighted sector sum.

The output is strict JSON. A log determinant is ``[log|det|, arg det]``, or
``null`` when the operator is singular, with ``boson_singular`` and
``fermion_singular`` flags per sector.

Run ``python examples/poincare_sphere_sectors.py --output examples/poincare_sphere_sectors.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from timelike_foam.poincare_sphere import (
    BinaryPolyhedralGroup,
    binary_icosahedral_irreps,
    binary_polyhedral_benchmark,
    cover_factorization,
    galois_split,
    one_hundred_twenty_cell_quotient,
    poincare_flat_sectors,
    sector_determinants,
    sector_sum,
    six_hundred_cell_quotient,
)

MASSES = (0.0, 0.25, 0.5, 1.0, 2.0)
LEVELS = (0, 1, 2, 3, 5)


def _complex(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def _log_det(value: complex | None) -> list[float] | None:
    """``[log|det|, arg det]``, or ``null`` for a singular operator (zero mode)."""

    return None if value is None else _complex(value)


def run() -> dict[str, object]:
    benchmarks = {}
    for name in ("2T", "2O", "2I"):
        bench = binary_polyhedral_benchmark(name)
        benchmarks[name] = {
            "order": bench.order,
            "classes": bench.class_count,
            "irrep_dimensions": list(bench.dimensions),
            "character_orthonormality_residual": bench.character_residual,
            "presentation_residual": bench.presentation_residual,
            "flat_su2_sectors": list(bench.sector_labels),
            "evidence": bench.evidence.value,
        }

    group = BinaryPolyhedralGroup.build("2I")
    sectors = poincare_flat_sectors(group)
    sector_rows = {
        sector.label: {
            "rotation_numbers": list(sector.rotation_numbers),
            "irreducible": sector.irreducible,
            "commutant_dimension": sector.commutant_dimension,
            "chern_simons": str(sector.chern_simons),
            "generator_traces": [float(np.trace(h).real) for h in sector.generator_holonomies],
        }
        for sector in sectors
    }

    irreps = binary_icosahedral_irreps(group)
    graphs = (six_hundred_cell_quotient(group), one_hundred_twenty_cell_quotient(group))
    matter = {}
    for graph in graphs:
        factorization = {
            op: cover_factorization(graph, irreps, 0.7, op).residual for op in ("boson", "dirac")
        }
        rows = []
        for mass in MASSES:
            dets = sector_determinants(graph, sectors, mass)
            by_label = {d.label: d for d in dets}
            rho_log = by_label["rho"].boson_log_det
            galois_log = by_label["rho_galois"].boson_log_det
            assert rho_log is not None and galois_log is not None
            rho = float(np.exp(rho_log.real))
            galois = float(np.exp(galois_log.real))
            p, q = galois_split(rho, galois)
            rows.append(
                {
                    "mass": mass,
                    "boson_log_det": {d.label: _log_det(d.boson_log_det) for d in dets},
                    "fermion_log_det": {d.label: _log_det(d.fermion_log_det) for d in dets},
                    "boson_singular": {d.label: d.boson_singular for d in dets},
                    "fermion_singular": {d.label: d.fermion_singular for d in dets},
                    "boson_gap": {d.label: d.boson_lowest_eigenvalue for d in dets},
                    "boson_det_irreducible_as_p_plus_q_sqrt5": [p, q],
                }
            )
        sums = [
            {
                "level": level,
                "mass": 1.0,
                "terms": [_complex(term) for term in s.terms],
                "total": _complex(s.total),
            }
            for level in LEVELS
            for s in [sector_sum(graph, sectors, level=level, mass=1.0)]
        ]
        matter[graph.name] = {
            "quotient_vertices": graph.vertex_count,
            "quotient_edges": len(graph.edges),
            "voltages": [list(edge) for edge in graph.edges],
            "holonomy_group_order": graph.holonomy_group_order(),
            "cover_factorization_residual_m0.7": factorization,
            "mass_scan": rows,
            "sector_sum": sums,
        }
    return {"experiment_1": {"groups": benchmarks, "sigma_235_sectors": sector_rows}, "experiments_2_3": matter}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    data = run()
    text = json.dumps(data, indent=2, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
