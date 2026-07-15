"""Optional matter weights coupled to the gluing amplitude."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .conventions import EvidenceTier


@dataclass(frozen=True)
class MatterWeightResult:
    weight: complex
    log_abs_determinant: float
    phase: float
    backend_name: str
    evidence: EvidenceTier


class MatterWeightBackend(Protocol):
    def evaluate(self) -> MatterWeightResult: ...


@dataclass(frozen=True)
class UnitMatterWeight:
    """No matter insertion; useful for isolating the gluing calculation."""

    def evaluate(self) -> MatterWeightResult:
        return MatterWeightResult(
            weight=1.0 + 0.0j,
            log_abs_determinant=0.0,
            phase=0.0,
            backend_name="unit-matter-weight",
            evidence=EvidenceTier.EXACT,
        )


@dataclass(frozen=True)
class MatrixDeterminantMatterWeight:
    """Exact determinant of a caller-supplied finite Dirac matrix.

    Geometry construction is intentionally outside this class: a future
    simplicial-Dirac backend must supply a matrix built from the same two-complex
    and transport data as the gravitational vertex sources.
    """

    dirac_matrix: np.ndarray
    mass: float = 0.0
    flavors: int = 1

    def evaluate(self) -> MatterWeightResult:
        matrix = np.asarray(self.dirac_matrix, dtype=complex)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("dirac_matrix must be square")
        if self.flavors < 1:
            raise ValueError("flavors must be positive")
        massive = matrix + self.mass * np.eye(matrix.shape[0], dtype=complex)
        sign, log_abs = np.linalg.slogdet(massive)
        weight = complex(sign * np.exp(log_abs)) ** self.flavors
        return MatterWeightResult(
            weight=weight,
            log_abs_determinant=float(self.flavors * log_abs),
            phase=float(np.angle(weight)),
            backend_name="finite-matrix-determinant",
            evidence=EvidenceTier.EXACT,
        )

