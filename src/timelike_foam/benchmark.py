"""Independent reduced-source coefficient checks and external-table adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .conventions import CHSeries, EvidenceTier, OrientationData
from .geometry import SharedTimelikeTetrahedron
from .intertwiners import TimelikeIntertwinerBasis
from .representations import discrete_series_generators, perelomov_coherent_state
from .vertex import CoherentCHVertexSource, VertexBoundaryAmplitude


def factorized_reduced_coefficients(
    tetrahedron: SharedTimelikeTetrahedron,
    basis: TimelikeIntertwinerBasis,
    source: CoherentCHVertexSource,
) -> np.ndarray:
    """Analytic pair contraction independent of the dense ambient projection."""

    packets: list[np.ndarray] = []
    for face, zeta, rapidity in zip(
        tetrahedron.faces, source.zetas, source.rapidities, strict=True
    ):
        state = perelomov_coherent_state(face.k, zeta, basis.cutoff, face.series)
        state = discrete_series_generators(
            face.k, basis.cutoff, face.series
        ).boost(rapidity) @ state
        packets.append(state / np.linalg.norm(state))

    plus_axes = tuple(
        i for i, face in enumerate(tetrahedron.faces) if face.series is CHSeries.DISCRETE_PLUS
    )
    minus_axes = tuple(
        i for i, face in enumerate(tetrahedron.faces) if face.series is CHSeries.DISCRETE_MINUS
    )

    def pair(left: int, right: int) -> complex:
        # The paired intertwiner has real delta coefficients, so this is a
        # bilinear rather than Hermitian pair contraction.
        return complex(np.dot(packets[left], packets[right]))

    direct = pair(plus_axes[0], minus_axes[0]) * pair(
        plus_axes[1], minus_axes[1]
    ) / basis.cutoff
    crossed = pair(plus_axes[0], minus_axes[1]) * pair(
        plus_axes[1], minus_axes[0]
    ) / basis.cutoff
    return np.asarray(source.channel_source, dtype=complex) * np.array(
        [direct, crossed], dtype=complex
    )


@dataclass(frozen=True)
class CoefficientBenchmarkResult:
    dense_coefficients: np.ndarray
    factorized_coefficients: np.ndarray
    factorized_max_residual: float
    external_max_residual: float | None
    external_backend: str | None
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class ReferenceCoefficientTable:
    backend: str
    records: dict[int, np.ndarray]
    schema: str = "timelike-foam-reference-v1"

    @classmethod
    def from_json(cls, path: str | Path) -> "ReferenceCoefficientTable":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != "timelike-foam-reference-v1":
            raise ValueError("unsupported reference coefficient schema")
        records: dict[int, np.ndarray] = {}
        for record in payload.get("records", []):
            real = np.asarray(record["real"], dtype=float)
            imag = np.asarray(record["imag"], dtype=float)
            if real.shape != imag.shape:
                raise ValueError("reference real/imag arrays must have equal shape")
            records[int(record["cutoff"])] = real + 1j * imag
        return cls(backend=str(payload["backend"]), records=records)

    def coefficients(self, cutoff: int) -> np.ndarray:
        try:
            return self.records[cutoff]
        except KeyError as error:
            raise KeyError(f"no external reference at cutoff {cutoff}") from error


def benchmark_reduced_source(
    tetrahedron: SharedTimelikeTetrahedron,
    basis: TimelikeIntertwinerBasis,
    source: CoherentCHVertexSource,
    orientation: OrientationData,
    reference: ReferenceCoefficientTable | None = None,
) -> CoefficientBenchmarkResult:
    dense: VertexBoundaryAmplitude = source.evaluate(
        tetrahedron, basis, orientation
    )
    factorized = factorized_reduced_coefficients(tetrahedron, basis, source)
    external_residual: float | None = None
    external_backend: str | None = None
    if reference is not None:
        external = reference.coefficients(basis.cutoff)
        if external.shape != dense.coefficients.shape:
            raise ValueError("external reference coefficient dimension mismatch")
        external_residual = float(np.max(np.abs(dense.coefficients - external)))
        external_backend = reference.backend
    return CoefficientBenchmarkResult(
        dense_coefficients=dense.coefficients,
        factorized_coefficients=factorized,
        factorized_max_residual=float(
            np.max(np.abs(dense.coefficients - factorized))
        ),
        external_max_residual=external_residual,
        external_backend=external_backend,
    )

