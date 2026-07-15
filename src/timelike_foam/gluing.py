"""Two-vertex gluing through the shared timelike-tetrahedron identity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conventions import BoundaryRole, EvidenceTier
from .intertwiners import TimelikeIntertwinerBasis
from .matter import MatterWeightBackend, MatterWeightResult, UnitMatterWeight
from .vertex import VertexBoundaryAmplitude


@dataclass(frozen=True)
class GluingResult:
    gravitational_amplitude: complex
    total_amplitude: complex
    cutoff_volume_factor: float
    renormalized_gravitational_amplitude: complex
    renormalized_total_amplitude: complex
    normalized_overlap: float
    left_norm: float
    right_norm: float
    matter: MatterWeightResult
    cutoff: int
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def _inner(
    left: np.ndarray,
    right: np.ndarray,
    gram_inverse: np.ndarray,
) -> complex:
    return complex(left.conj() @ gram_inverse @ right)


def glue_two_vertices(
    left: VertexBoundaryAmplitude,
    right: VertexBoundaryAmplitude,
    basis: TimelikeIntertwinerBasis,
    matter_backend: MatterWeightBackend | None = None,
) -> GluingResult:
    """Contract two vertices with the inverse shared-boundary Gram matrix.

    The left and right roles must be opposite. No inversion of an integrated
    group coordinate is used to manufacture this orientation reversal.
    """

    if left.orientation.boundary_role is right.orientation.boundary_role:
        raise ValueError("gluing requires one incoming and one outgoing boundary role")
    if {
        left.orientation.boundary_role,
        right.orientation.boundary_role,
    } != {BoundaryRole.INCOMING, BoundaryRole.OUTGOING}:
        raise ValueError("invalid boundary-role pairing")
    if left.cutoff != basis.cutoff or right.cutoff != basis.cutoff:
        raise ValueError("vertex and intertwiner cutoffs must match")
    if left.coefficients.shape != (basis.dimension,):
        raise ValueError("left vertex coefficient dimension does not match the basis")
    if right.coefficients.shape != (basis.dimension,):
        raise ValueError("right vertex coefficient dimension does not match the basis")

    amplitude = _inner(left.coefficients, right.coefficients, basis.gram_inverse)
    left_norm2 = _inner(left.coefficients, left.coefficients, basis.gram_inverse).real
    right_norm2 = _inner(right.coefficients, right.coefficients, basis.gram_inverse).real
    left_norm = float(np.sqrt(max(0.0, left_norm2)))
    right_norm = float(np.sqrt(max(0.0, right_norm2)))
    denominator = left_norm * right_norm
    normalized = 0.0 if denominator == 0.0 else float(abs(amplitude) / denominator)
    # Numerical roundoff may exceed the Cauchy--Schwarz bound at ~1e-16.
    if normalized > 1.0 and normalized < 1.0 + 1e-12:
        normalized = 1.0

    matter = (matter_backend or UnitMatterWeight()).evaluate()
    volume_factor = basis.cutoff_volume_factor
    return GluingResult(
        gravitational_amplitude=amplitude,
        total_amplitude=amplitude * matter.weight,
        cutoff_volume_factor=volume_factor,
        renormalized_gravitational_amplitude=volume_factor * amplitude,
        renormalized_total_amplitude=volume_factor * amplitude * matter.weight,
        normalized_overlap=normalized,
        left_norm=left_norm,
        right_norm=right_norm,
        matter=matter,
        cutoff=basis.cutoff,
    )
