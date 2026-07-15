"""Conrady-Hnybida representation sectors and finite K5 tensor vertices.

Discrete ``D+``/``D-`` and principal continuous ``C_s^epsilon`` face sections
are native. A complete K5 contraction is native as well. The node tensors may
come from this package's finite-section experiments or from independently
validated external CH coefficients; their provenance is carried explicitly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .conventions import CHSeries, EvidenceTier, OrientationData
from .geometry import CHFaceLabel, SharedTimelikeTetrahedron
from .intertwiners import TimelikeIntertwinerBasis
from .recoupling import K5_EDGES, K5_NODE_EDGES, K5_NODES, contract_k5_tensors
from .representations import (
    SU11Generators,
    algebra_residuals,
    continuous_algebra_residuals,
    continuous_quadrature,
    continuous_series_generators,
    discrete_series_generators,
)
from .vertex import VertexBoundaryAmplitude


@dataclass(frozen=True)
class CHFiniteSection:
    face: CHFaceLabel
    generators: SU11Generators
    measure_weight: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    @property
    def dimension(self) -> int:
        return self.generators.dimension

    def invariant_residuals(self) -> dict[str, float]:
        if self.face.series is CHSeries.CONTINUOUS:
            return continuous_algebra_residuals(self.generators)
        return algebra_residuals(self.generators)


def finite_ch_section(face: CHFaceLabel, cutoff: int) -> CHFiniteSection:
    """Build a cutoff-explicit section of any supported CH face sector."""

    if face.series is CHSeries.CONTINUOUS:
        generators = continuous_series_generators(
            face.continuous_s,
            cutoff,
            face.continuous_parity,
        )
        # The actual integral weight belongs to a quadrature rule. A pointwise
        # section therefore carries unit weight until inserted into one.
        weight = 1.0
    else:
        generators = discrete_series_generators(face.k, cutoff, face.series)
        weight = 1.0
    return CHFiniteSection(face=face, generators=generators, measure_weight=weight)


@dataclass(frozen=True)
class CHContinuousQuadrature:
    nodes: np.ndarray
    weights: np.ndarray
    parity: float
    s_max: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    @classmethod
    def gauss_legendre(
        cls,
        *,
        s_max: float,
        points: int,
        parity: float = 0.0,
    ) -> "CHContinuousQuadrature":
        nodes, weights = continuous_quadrature(s_max, points, parity)
        return cls(nodes=nodes, weights=weights, parity=parity, s_max=s_max)


@dataclass(frozen=True)
class CHNodeTensor:
    node: int
    values: np.ndarray
    edge_order: tuple[tuple[int, int], ...]
    backend_name: str
    evidence: EvidenceTier

    def __post_init__(self) -> None:
        if self.node not in K5_NODES:
            raise ValueError("node must be one of the five K5 nodes")
        values = np.asarray(self.values, dtype=complex)
        if values.ndim != 4:
            raise ValueError("a CH node tensor must have rank four")
        if self.edge_order != K5_NODE_EDGES[self.node]:
            raise ValueError("edge_order must use the canonical K5 node ordering")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class CHVertexTensorNetwork:
    """Five finite node tensors whose scalar contraction is a CH vertex value."""

    nodes: tuple[CHNodeTensor, CHNodeTensor, CHNodeTensor, CHNodeTensor, CHNodeTensor]
    regulator: Mapping[str, float | int | str]
    name: str = "finite-ch-k5-tensor-network"

    def __post_init__(self) -> None:
        if tuple(node.node for node in self.nodes) != K5_NODES:
            raise ValueError("CH node tensors must be ordered by nodes 0,1,2,3,4")
        dimensions: dict[tuple[int, int], int] = {}
        for node in self.nodes:
            for axis, edge in enumerate(node.edge_order):
                dimension = node.values.shape[axis]
                if edge in dimensions and dimensions[edge] != dimension:
                    raise ValueError(f"bond dimension mismatch on edge {edge}")
                dimensions[edge] = dimension
        if set(dimensions) != set(K5_EDGES):
            raise ValueError("the CH network must cover every K5 bond")

    @property
    def evidence(self) -> EvidenceTier:
        if all(node.evidence is EvidenceTier.EXACT for node in self.nodes):
            return EvidenceTier.EXACT
        return EvidenceTier.TRUNCATED

    def contract(self) -> complex:
        return contract_k5_tensors(*(node.values for node in self.nodes))

    def contraction_residual(self) -> float:
        """Compare manual node elimination with an independent einsum path."""

        values = tuple(node.values for node in self.nodes)
        independent = np.einsum(
            "abcd,aefg,behi,cfhj,dgij->",
            *values,
            optimize=True,
        )
        return float(abs(self.contract() - independent))


@dataclass(frozen=True)
class OpenCHTensorVertexSource:
    """One complete K5 tensor network per shared-tetrahedron channel."""

    channel_networks: tuple[CHVertexTensorNetwork, ...]
    cutoff: int
    name: str = "open-channel-ch-tensor-vertex"

    def evaluate(
        self,
        tetrahedron: SharedTimelikeTetrahedron,
        basis: TimelikeIntertwinerBasis,
        orientation: OrientationData,
    ) -> VertexBoundaryAmplitude:
        if basis.cutoff != self.cutoff:
            raise ValueError("CH tensor-source and intertwiner cutoffs differ")
        if len(self.channel_networks) != basis.dimension:
            raise ValueError("one CH tensor network is required per shared channel")
        tetrahedron.validate_paired_discrete_backend()
        coefficients = np.array(
            [network.contract() for network in self.channel_networks], dtype=complex
        )
        residual = max(network.contraction_residual() for network in self.channel_networks)
        return VertexBoundaryAmplitude(
            coefficients=coefficients,
            orientation=orientation,
            cutoff=basis.cutoff,
            backend_name=self.name,
            evidence=EvidenceTier.TRUNCATED,
            diagnostics={
                "k5_contraction_residual": float(residual),
                "channel_networks": float(len(self.channel_networks)),
            },
        )


@dataclass(frozen=True)
class CHCoefficientRecord:
    cutoff: int
    coefficients: np.ndarray
    regulator: Mapping[str, float | int | str]


@dataclass(frozen=True)
class CHCoefficientArchive:
    """Versioned adapter for externally generated full CH vertex coefficients."""

    backend: str
    convention: str
    records: Mapping[int, CHCoefficientRecord]
    schema: str = "timelike-foam-ch-v2"

    @classmethod
    def from_json(cls, path: str | Path) -> "CHCoefficientArchive":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != "timelike-foam-ch-v2":
            raise ValueError("unsupported CH coefficient archive schema")
        records: dict[int, CHCoefficientRecord] = {}
        for raw in payload.get("records", []):
            real = np.asarray(raw["real"], dtype=float)
            imaginary = np.asarray(raw["imag"], dtype=float)
            if real.shape != imaginary.shape or real.ndim != 1:
                raise ValueError("CH coefficient real/imag arrays must be equal vectors")
            cutoff = int(raw["cutoff"])
            records[cutoff] = CHCoefficientRecord(
                cutoff=cutoff,
                coefficients=real + 1j * imaginary,
                regulator=dict(raw.get("regulator", {})),
            )
        if not records:
            raise ValueError("a CH coefficient archive must contain records")
        return cls(
            backend=str(payload["backend"]),
            convention=str(payload["convention"]),
            records=records,
        )

    def coefficient_vector(self, cutoff: int, channels: int) -> np.ndarray:
        try:
            vector = self.records[cutoff].coefficients
        except KeyError as error:
            raise KeyError(f"no CH record at cutoff {cutoff}") from error
        if vector.shape != (channels,):
            raise ValueError("CH archive channel dimension does not match the basis")
        return vector.copy()


@dataclass(frozen=True)
class ArchivedCHVertexSource:
    archive: CHCoefficientArchive
    name: str = "archived-full-ch-coefficients"

    def evaluate(
        self,
        tetrahedron: SharedTimelikeTetrahedron,
        basis: TimelikeIntertwinerBasis,
        orientation: OrientationData,
    ) -> VertexBoundaryAmplitude:
        tetrahedron.validate_paired_discrete_backend()
        record = self.archive.records[basis.cutoff]
        return VertexBoundaryAmplitude(
            coefficients=self.archive.coefficient_vector(basis.cutoff, basis.dimension),
            orientation=orientation,
            cutoff=basis.cutoff,
            backend_name=f"{self.name}:{self.archive.backend}",
            evidence=EvidenceTier.TRUNCATED,
            diagnostics={
                "external_regulator_fields": float(len(record.regulator)),
            },
        )

