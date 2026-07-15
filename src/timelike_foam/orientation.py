"""Physical boundary maps kept separate from integration-coordinate changes."""

from __future__ import annotations

from dataclasses import dataclass

from .conventions import OrientationData
from .geometry import SharedTimelikeTetrahedron
from .vertex import CoherentCHVertexSource


@dataclass(frozen=True)
class AntipodedBoundary:
    tetrahedron: SharedTimelikeTetrahedron
    source: CoherentCHVertexSource
    orientation: OrientationData
    map_category: str = "antiunitary-boundary-antipode"


@dataclass(frozen=True)
class TimelikeBoundaryAntipode:
    """D+ <-> D- antiunitary map for a timelike tetrahedron boundary state."""

    permutation: tuple[int, int, int, int] = (1, 0, 3, 2)

    def __post_init__(self) -> None:
        if sorted(self.permutation) != [0, 1, 2, 3]:
            raise ValueError("face permutation must contain 0,1,2,3 exactly once")

    def apply(
        self,
        tetrahedron: SharedTimelikeTetrahedron,
        source: CoherentCHVertexSource,
        orientation: OrientationData,
    ) -> AntipodedBoundary:
        return AntipodedBoundary(
            tetrahedron=tetrahedron.boundary_antipode(self.permutation),
            source=source.boundary_antipode(self.permutation),
            orientation=orientation.boundary_antipode(self.permutation),
        )
