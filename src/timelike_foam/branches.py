"""Four branch-resolved amplitudes for two glued vertices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conventions import EvidenceTier, OrientationData
from .geometry import SharedTimelikeTetrahedron
from .gluing import GluingResult, glue_two_vertices
from .intertwiners import TimelikeIntertwinerBasis
from .matter import MatterWeightBackend
from .vertex import BranchResolvedCHVertexSource


BRANCH_ORDER = (1, -1)


@dataclass(frozen=True)
class BranchGluingMatrix:
    """Matrix A[sigma_left, sigma_right] in branch order (+1,-1)."""

    amplitudes: np.ndarray
    normalized_overlaps: np.ndarray
    branch_order: tuple[int, int] = BRANCH_ORDER
    compatibility_convention: str = "same global simplex branch"
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def __post_init__(self) -> None:
        if self.amplitudes.shape != (2, 2):
            raise ValueError("branch amplitude matrix must have shape (2,2)")
        if self.normalized_overlaps.shape != (2, 2):
            raise ValueError("branch overlap matrix must have shape (2,2)")

    @property
    def compatible(self) -> tuple[complex, complex]:
        return complex(self.amplitudes[0, 0]), complex(self.amplitudes[1, 1])

    @property
    def incompatible(self) -> tuple[complex, complex]:
        return complex(self.amplitudes[0, 1]), complex(self.amplitudes[1, 0])


def calculate_branch_gluing_matrix(
    tetrahedron: SharedTimelikeTetrahedron,
    basis: TimelikeIntertwinerBasis,
    left_source: BranchResolvedCHVertexSource,
    right_source: BranchResolvedCHVertexSource,
    left_orientation: OrientationData,
    right_orientation: OrientationData,
    matter_backend: MatterWeightBackend | None = None,
) -> BranchGluingMatrix:
    amplitudes = np.zeros((2, 2), dtype=complex)
    overlaps = np.zeros((2, 2), dtype=float)
    for left_index, left_branch in enumerate(BRANCH_ORDER):
        left = left_source.evaluate(
            tetrahedron,
            basis,
            left_orientation.with_simplex_branch(left_branch),
        )
        for right_index, right_branch in enumerate(BRANCH_ORDER):
            right = right_source.evaluate(
                tetrahedron,
                basis,
                right_orientation.with_simplex_branch(right_branch),
            )
            result: GluingResult = glue_two_vertices(
                left, right, basis, matter_backend
            )
            amplitudes[left_index, right_index] = (
                result.renormalized_total_amplitude
            )
            overlaps[left_index, right_index] = result.normalized_overlap
    return BranchGluingMatrix(amplitudes=amplitudes, normalized_overlaps=overlaps)

