"""Replaceable vertex-source interface and a controlled CH boundary backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .conventions import BoundaryRole, EvidenceTier, OrientationData
from .geometry import SharedTimelikeTetrahedron
from .intertwiners import TimelikeIntertwinerBasis
from .representations import (
    coherent_tail_bound,
    discrete_series_generators,
    perelomov_coherent_state,
)


@dataclass(frozen=True)
class VertexBoundaryAmplitude:
    """Covariant shared-boundary coefficients emitted by one vertex."""

    coefficients: np.ndarray
    orientation: OrientationData
    cutoff: int
    backend_name: str
    evidence: EvidenceTier
    diagnostics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        coefficients = np.asarray(self.coefficients, dtype=complex)
        if coefficients.ndim != 1:
            raise ValueError("vertex boundary coefficients must be a vector")
        object.__setattr__(self, "coefficients", coefficients)


class VertexSourceBackend(Protocol):
    @property
    def comparison_key(self) -> object: ...

    def evaluate(
        self,
        tetrahedron: SharedTimelikeTetrahedron,
        basis: TimelikeIntertwinerBasis,
        orientation: OrientationData,
    ) -> VertexBoundaryAmplitude: ...


def _tensor_product(vectors: tuple[np.ndarray, ...]) -> np.ndarray:
    state = vectors[0]
    for vector in vectors[1:]:
        state = np.kron(state, vector)
    return state


@dataclass(frozen=True)
class CoherentCHVertexSource:
    """Reduced CH coherent source for the shared tetrahedron.

    This backend contracts four truncated SU(1,1) coherent packets with the
    shared intertwiner basis. It is a boundary-source model, not a full
    Lorentzian Conrady--Hnybida four-simplex amplitude. The interface is kept
    deliberately narrow so a genuine vertex evaluator can replace it without
    changing the gluing engine.
    """

    zetas: tuple[complex, complex, complex, complex]
    rapidities: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    channel_source: tuple[complex, complex] = (1.0 + 0.0j, 1.0 + 0.0j)
    name: str = "reduced-ch-coherent-source"

    @property
    def comparison_key(self) -> tuple[object, ...]:
        """Value identity used when numerical regulator cutoffs are varied."""

        return (
            self.name,
            self.zetas,
            self.rapidities,
            self.channel_source,
        )

    def boundary_antipode(
        self,
        permutation: tuple[int, int, int, int] = (1, 0, 3, 2),
    ) -> "CoherentCHVertexSource":
        """Antiunitary sheet exchange followed by canonical face relabeling."""

        if sorted(permutation) != [0, 1, 2, 3]:
            raise ValueError("face permutation must contain 0,1,2,3 exactly once")
        return CoherentCHVertexSource(
            zetas=tuple(self.zetas[i] for i in permutation),  # type: ignore[arg-type]
            rapidities=tuple(self.rapidities[i] for i in permutation),  # type: ignore[arg-type]
            channel_source=tuple(value.conjugate() for value in self.channel_source),  # type: ignore[arg-type]
            name=f"{self.name}-antipode",
        )

    def evaluate(
        self,
        tetrahedron: SharedTimelikeTetrahedron,
        basis: TimelikeIntertwinerBasis,
        orientation: OrientationData,
    ) -> VertexBoundaryAmplitude:
        tetrahedron.validate_paired_discrete_backend()
        if basis.cutoff < 2:
            raise ValueError("invalid intertwiner cutoff")
        packets: list[np.ndarray] = []
        diagnostics: dict[str, float] = {}
        for face_index, (face, zeta, rapidity) in enumerate(
            zip(tetrahedron.faces, self.zetas, self.rapidities, strict=True)
        ):
            packet = perelomov_coherent_state(
                face.k, zeta, basis.cutoff, face.series
            )
            generators = discrete_series_generators(
                face.k, basis.cutoff, face.series
            )
            packet = generators.boost(rapidity) @ packet
            packet /= np.linalg.norm(packet)
            packets.append(packet)
            diagnostics[f"face_{face_index}_tail_probability"] = coherent_tail_bound(
                face.k, zeta, basis.cutoff
            )
        ambient_state = _tensor_product(tuple(packets))
        coefficients = basis.covariant_coefficients(ambient_state)
        source = np.asarray(self.channel_source, dtype=complex)
        if source.shape != coefficients.shape:
            raise ValueError(
                f"channel_source must have shape {coefficients.shape}, got {source.shape}"
            )
        coefficients = source * coefficients
        diagnostics["ambient_state_norm"] = float(np.linalg.norm(ambient_state))
        diagnostics["max_tail_probability"] = max(
            value for key, value in diagnostics.items() if key.endswith("tail_probability")
        )
        diagnostics["boundary_role_sign"] = (
            1.0 if orientation.boundary_role is BoundaryRole.OUTGOING else -1.0
        )
        return VertexBoundaryAmplitude(
            coefficients=coefficients,
            orientation=orientation,
            cutoff=basis.cutoff,
            backend_name=self.name,
            evidence=EvidenceTier.TRUNCATED,
            diagnostics=diagnostics,
        )


@dataclass(frozen=True)
class BranchResolvedCHVertexSource:
    """Proper/causal branch resolution for a reduced shared-boundary source.

    ``channel_actions`` are supplied by the external four-simplex geometry. The
    bundled model does not claim to derive them from a full CH stationary point.
    A branch sigma multiplies channel alpha by exp(i sigma S_alpha).
    """

    base: CoherentCHVertexSource
    channel_actions: tuple[float, float]
    name: str = "branch-resolved-reduced-ch-source"

    @property
    def comparison_key(self) -> tuple[object, ...]:
        """Value identity used when numerical regulator cutoffs are varied."""

        return (
            self.name,
            self.base.comparison_key,
            self.channel_actions,
        )

    def boundary_antipode(
        self,
        permutation: tuple[int, int, int, int] = (1, 0, 3, 2),
    ) -> "BranchResolvedCHVertexSource":
        """Conjugate both the base packet and its branch phase."""

        return BranchResolvedCHVertexSource(
            base=self.base.boundary_antipode(permutation),
            channel_actions=tuple(-action for action in self.channel_actions),  # type: ignore[arg-type]
            name=f"{self.name}-antipode",
        )

    def evaluate(
        self,
        tetrahedron: SharedTimelikeTetrahedron,
        basis: TimelikeIntertwinerBasis,
        orientation: OrientationData,
    ) -> VertexBoundaryAmplitude:
        branch = orientation.simplex_branch
        if branch not in (-1, 1):
            raise ValueError("branch-resolved evaluation requires simplex_branch +/-1")
        amplitude = self.base.evaluate(tetrahedron, basis, orientation)
        actions = np.asarray(self.channel_actions, dtype=float)
        if actions.shape != amplitude.coefficients.shape:
            raise ValueError(
                f"channel_actions must have shape {amplitude.coefficients.shape}"
            )
        phases = np.exp(1j * branch * actions)
        diagnostics = dict(amplitude.diagnostics)
        diagnostics["simplex_branch"] = float(branch)
        diagnostics["max_channel_action"] = float(np.max(np.abs(actions)))
        return VertexBoundaryAmplitude(
            coefficients=phases * amplitude.coefficients,
            orientation=orientation,
            cutoff=amplitude.cutoff,
            backend_name=self.name,
            evidence=EvidenceTier.TRUNCATED,
            diagnostics=diagnostics,
        )


@dataclass(frozen=True)
class CallableVertexSource:
    """Adapter for future full EPRL/CH evaluators.

    The callable receives the tetrahedron, basis, and typed orientation data and
    must return covariant coefficients in the supplied basis.
    """

    evaluator: object
    name: str = "external-vertex-source"
    evidence: EvidenceTier = EvidenceTier.OPEN
    comparison_key: object | None = None

    def evaluate(
        self,
        tetrahedron: SharedTimelikeTetrahedron,
        basis: TimelikeIntertwinerBasis,
        orientation: OrientationData,
    ) -> VertexBoundaryAmplitude:
        coefficients = np.asarray(
            self.evaluator(tetrahedron, basis, orientation),  # type: ignore[operator]
            dtype=np.complex128,
        )
        if coefficients.shape != (basis.dimension,):
            raise ValueError(
                f"external evaluator must return shape ({basis.dimension},)"
            )
        return VertexBoundaryAmplitude(
            coefficients=coefficients,
            orientation=orientation,
            cutoff=basis.cutoff,
            backend_name=self.name,
            evidence=self.evidence,
        )
