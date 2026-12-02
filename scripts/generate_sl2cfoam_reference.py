#!/usr/bin/env python3
"""Generate pinned low-spin references from a convention-matched build."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from timelike_foam.recoupling import K5_EDGES
from timelike_foam.sl2cfoam import (
    SL2CFOAM_NEXT_COMMIT,
    SL2CFOAM_NEXT_REPOSITORY,
    SL2CfoamBuildManifest,
    SL2CfoamNextBackend,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gamma", default=1.2, type=float)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    build_flags = ("-DRHO_GJ", "OMP=0", "IO=0", "BLAS=system")
    manifest = SL2CfoamBuildManifest(
        commit=SL2CFOAM_NEXT_COMMIT,
        rho_map="gamma*j",
        build_flags=build_flags,
    )
    booster_inputs = (
        ((1.0,) * 4, (1.0,) * 4),
        ((0.5,) * 4, (0.5,) * 4),
        ((0.5,) * 4, (0.5, 0.5, 1.5, 1.5)),
        ((0.5,) * 4, (0.5, 1.5, 1.5, 1.5)),
        ((0.5,) * 4, (1.5,) * 4),
    )
    vertex_inputs = (
        ((0.5,) * 10, 0),
        ((0.5,) * 10, 1),
        ((1.0,) * 10, 1),
    )

    boosters: list[dict[str, object]] = []
    vertices: list[dict[str, object]] = []
    with SL2CfoamNextBackend(
        arguments.library,
        arguments.data_root,
        arguments.gamma,
        manifest,
        accuracy=2,
        max_two_spin=20,
    ) as backend:
        for boundary, bulk in booster_inputs:
            values, boundary_channels, bulk_channels = backend.booster(boundary, bulk)
            boosters.append(
                {
                    "boundary_spins": boundary,
                    "bulk_spins": bulk,
                    "boundary_channels": boundary_channels,
                    "bulk_channels": bulk_channels,
                    "values": values.tolist(),
                }
            )
        for spins, shell_cutoff in vertex_inputs:
            spin_map = dict(zip(K5_EDGES, spins, strict=True))
            values, channels = backend.vertex_tensor(spin_map, shell_cutoff)
            vertices.append(
                {
                    "boundary_spins": spins,
                    "shell_cutoff": shell_cutoff,
                    "channels": channels,
                    "shape": values.shape,
                    "values": values.ravel(order="C").tolist(),
                }
            )

    payload: dict[str, object] = {
        "schema_version": 1,
        "producer": {
            "name": "sl2cfoam-next",
            "repository": SL2CFOAM_NEXT_REPOSITORY,
            "commit": SL2CFOAM_NEXT_COMMIT,
            "rho_map": "gamma*j",
            "build_flags": build_flags,
            "accuracy": "very-high",
            "spin_encoding": "two_j",
            "booster_measure": "sinh(r)^2 dr/(4*pi)",
            "booster_phase": "Speziale",
            "gauge_fixed_tetrahedron": 1,
        },
        "gamma": arguments.gamma,
        "boosters": boosters,
        "vertices": vertices,
    }
    payload["payload_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
