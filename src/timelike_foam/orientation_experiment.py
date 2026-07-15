"""Paper-facing experiment covering the four essential orientation controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import ReferenceCoefficientTable, benchmark_reduced_source
from .branches import calculate_branch_gluing_matrix
from .experiment import reference_orientations, reference_sources
from .geometry import SharedTimelikeTetrahedron
from .intertwiners import TimelikeIntertwinerBasis
from .null_controls import coordinate_inversion_null_control
from .orientation import TimelikeBoundaryAntipode
from .vertex import BranchResolvedCHVertexSource


LEFT_CHANNEL_ACTIONS = (0.73, 1.11)
RIGHT_CHANNEL_ACTIONS = (0.69, 1.05)


def _complex_payload(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag), "absolute": float(abs(value))}


def _matrix_payload(matrix: np.ndarray) -> list[list[dict[str, float]]]:
    return [[_complex_payload(complex(value)) for value in row] for row in matrix]


def calculate_orientation_controls(
    cutoff: int = 16,
    external_reference: str | Path | None = None,
) -> dict[str, object]:
    tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5, gamma=1.2)
    basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, cutoff)
    left_orientation, right_orientation = reference_orientations()
    left_base, right_base = reference_sources(mismatch=0.025)
    left = BranchResolvedCHVertexSource(left_base, LEFT_CHANNEL_ACTIONS)
    right = BranchResolvedCHVertexSource(right_base, RIGHT_CHANNEL_ACTIONS)

    branches = calculate_branch_gluing_matrix(
        tetrahedron,
        basis,
        left,
        right,
        left_orientation,
        right_orientation,
    )

    antipode = TimelikeBoundaryAntipode()
    antipoded_right = antipode.apply(tetrahedron, right_base, right_orientation)
    antipode_basis = TimelikeIntertwinerBasis.paired_discrete_series(
        antipoded_right.tetrahedron, cutoff
    )
    right_antipode = right.boundary_antipode(antipode.permutation)
    antipode_branches = calculate_branch_gluing_matrix(
        antipoded_right.tetrahedron,
        antipode_basis,
        left,
        right_antipode,
        left_orientation,
        antipoded_right.orientation,
    )

    null = coordinate_inversion_null_control(base_samples=256, radial_cutoff=3.0)
    reference = (
        ReferenceCoefficientTable.from_json(external_reference)
        if external_reference is not None
        else None
    )
    benchmark = benchmark_reduced_source(
        tetrahedron, basis, left_base, left_orientation, reference
    )
    boundary_change = float(
        np.max(np.abs(branches.amplitudes - antipode_branches.amplitudes))
    )
    compatible = np.asarray(branches.compatible)
    incompatible = np.asarray(branches.incompatible)
    branch_contrast = float(
        abs(np.mean(np.abs(compatible)) - np.mean(np.abs(incompatible)))
    )

    return {
        "model": {
            "cutoff": cutoff,
            "k": 1.5,
            "gamma": 1.2,
            "shared_tetrahedron": "timelike",
            "face_sectors": ["D+", "D-", "D+", "D-"],
            "branch_order": [1, -1],
            "vertex_backend": "branch-resolved-reduced-ch-source",
        },
        "boundary_antipode": {
            "map_category": antipoded_right.map_category,
            "permutation": list(antipode.permutation),
            "sheet_exchange": "D+ <-> D-",
            "antiunitary_branch_action": "S_alpha -> -S_alpha",
            "maximum_branch_amplitude_change": boundary_change,
            "amplitudes": _matrix_payload(antipode_branches.amplitudes),
        },
        "branch_gluing": {
            "compatibility_convention": branches.compatibility_convention,
            "amplitudes": _matrix_payload(branches.amplitudes),
            "normalized_overlaps": branches.normalized_overlaps.tolist(),
            "compatible_incompatible_magnitude_contrast": branch_contrast,
        },
        "coordinate_inversion_null": {
            "map_category": null.map_category,
            "algebraic_max_residual": null.algebraic_max_residual,
            "integral_difference": null.integral_difference,
            "forward_integral": _complex_payload(null.forward_integral),
            "inverted_integral": _complex_payload(null.inverted_integral),
            "inversion_closed_base_samples": null.base_samples,
        },
        "coefficient_benchmark": {
            "dense_vs_factorized_max_residual": benchmark.factorized_max_residual,
            "external_reference_used": benchmark.external_backend,
            "external_max_residual": benchmark.external_max_residual,
        },
        "scope": {
            "full_CH_vertex": False,
            "continuous_series": False,
            "internal_face_sums": False,
            "claim": "orientation controls for a reduced CH shared-boundary source",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run branch, antipode, Haar-null, and coefficient controls"
    )
    parser.add_argument("--cutoff", type=int, default=16)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--external-reference",
        type=Path,
        help="independent coefficients using timelike-foam-reference-v1 schema",
    )
    args = parser.parse_args(argv)
    payload = calculate_orientation_controls(args.cutoff, args.external_reference)
    branch = payload["branch_gluing"]
    antipode = payload["boundary_antipode"]
    null = payload["coordinate_inversion_null"]
    benchmark = payload["coefficient_benchmark"]

    print("Orientation controls for two vertices sharing a timelike tetrahedron")
    print("branch order: rows/columns = (+1,-1)")
    for row in branch["amplitudes"]:  # type: ignore[index]
        print("  " + "  ".join(
            f"{item['real']:+.7e}{item['imag']:+.7e}j" for item in row
        ))
    print(
        "boundary-antipode maximum amplitude change: "
        f"{antipode['maximum_branch_amplitude_change']:.7e}"  # type: ignore[index]
    )
    print(
        "coordinate-inversion null difference: "
        f"{null['integral_difference']:.3e}"  # type: ignore[index]
    )
    print(
        "dense/factorized coefficient residual: "
        f"{benchmark['dense_vs_factorized_max_residual']:.3e}"  # type: ignore[index]
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
