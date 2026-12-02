"""Minimal two-complex data model for a pair of glued four-simplex vertices."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, cast

from .conventions import BoundaryRole, OrientationData
from .geometry import SharedTimelikeTetrahedron

if TYPE_CHECKING:
    from .reconstruction import GluedLorentzianSimplexPair


@dataclass(frozen=True)
class TwoVertexComplex:
    """Two vertices joined by one internal timelike tetrahedron.

    The four other tetrahedra at each simplicial vertex are external and are
    compressed by the current vertex-source backend. A full backend may attach
    their face representations and coherent data without changing the gluing API.
    """

    left_vertex: str
    right_vertex: str
    shared_tetrahedron: SharedTimelikeTetrahedron
    left_orientation: OrientationData
    right_orientation: OrientationData
    external_tetrahedra_per_vertex: int = 4

    def __post_init__(self) -> None:
        if self.left_vertex == self.right_vertex:
            raise ValueError("the two vertices must have distinct names")
        if self.external_tetrahedra_per_vertex != 4:
            raise ValueError("a simplicial four-simplex vertex has four external tetrahedra after gluing")
        roles = {
            self.left_orientation.boundary_role,
            self.right_orientation.boundary_role,
        }
        if roles != {BoundaryRole.INCOMING, BoundaryRole.OUTGOING}:
            raise ValueError("the shared tetrahedron must be incoming at one vertex and outgoing at the other")


@dataclass(frozen=True)
class SimplicialTwoVertexComplex:
    """Combinatorial carrier shared by geometry, matter, and curvature layers.

    The left simplex is ``(0,1,2,3,4)``, the right simplex is
    ``(1,2,3,4,5)``, and their common tetrahedron is ``(1,2,3,4)``. The
    simplicial 1-skeleton is the matter graph; the dual pair of four-simplex
    vertices and common tetrahedron is the spin-foam gluing graph.
    """

    left_simplex: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4)
    right_simplex: tuple[int, int, int, int, int] = (1, 2, 3, 4, 5)
    shared_tetrahedron: tuple[int, int, int, int] = (1, 2, 3, 4)

    def __post_init__(self) -> None:
        if len(set(self.left_simplex)) != 5 or len(set(self.right_simplex)) != 5:
            raise ValueError("each four-simplex must contain five distinct vertices")
        common = tuple(sorted(set(self.left_simplex) & set(self.right_simplex)))
        if common != tuple(sorted(self.shared_tetrahedron)):
            raise ValueError("the simplices must intersect exactly in the shared tetrahedron")

    @property
    def vertices(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.left_simplex) | set(self.right_simplex)))

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        values = {
            tuple(sorted(edge))
            for simplex in (self.left_simplex, self.right_simplex)
            for edge in combinations(simplex, 2)
        }
        return cast(tuple[tuple[int, int], ...], tuple(sorted(values)))

    @property
    def triangles(self) -> tuple[tuple[int, int, int], ...]:
        values = {
            tuple(sorted(face))
            for simplex in (self.left_simplex, self.right_simplex)
            for face in combinations(simplex, 3)
        }
        return cast(tuple[tuple[int, int, int], ...], tuple(sorted(values)))

    @property
    def tetrahedra(self) -> tuple[tuple[int, int, int, int], ...]:
        values = {
            tuple(sorted(cell))
            for simplex in (self.left_simplex, self.right_simplex)
            for cell in combinations(simplex, 4)
        }
        return cast(tuple[tuple[int, int, int, int], ...], tuple(sorted(values)))

    @property
    def boundary_tetrahedra(self) -> tuple[tuple[int, int, int, int], ...]:
        shared = tuple(sorted(self.shared_tetrahedron))
        return tuple(cell for cell in self.tetrahedra if cell != shared)

    @property
    def first_betti_number(self) -> int:
        """Cycle rank of the connected matter 1-skeleton."""

        return len(self.edges) - len(self.vertices) + 1

    def reconstruct_geometry(
        self,
        left_edge_squares: Mapping[tuple[int, int], float],
        right_edge_squares: Mapping[tuple[int, int], float],
        *,
        left_orientation: int = 1,
        right_orientation: int = -1,
        tolerance: float = 1e-9,
        relative_tolerance: float = 1e-9,
        require_generic_boundary: bool = True,
    ) -> GluedLorentzianSimplexPair:
        """Reconstruct this carrier and impose its full internal-face metric."""

        from .reconstruction import reconstruct_glued_lorentzian_simplices

        return reconstruct_glued_lorentzian_simplices(
            self.left_simplex,
            self.right_simplex,
            self.shared_tetrahedron,
            left_edge_squares,
            right_edge_squares,
            left_orientation=left_orientation,
            right_orientation=right_orientation,
            tolerance=tolerance,
            relative_tolerance=relative_tolerance,
            require_generic_boundary=require_generic_boundary,
        )
