"""Typed conventions used across geometry, representations, and amplitudes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EvidenceTier(str, Enum):
    """Meaning of a reported result.

    EXACT means a finite algebraic identity, TRUNCATED means a controlled cutoff
    calculation, and OPEN marks a target that the present package does not derive.
    """

    EXACT = "exact-finite"
    TRUNCATED = "controlled-truncation"
    MODEL = "model-dependent"
    CONJECTURAL = "conjectural"
    OPEN = "open-research"


class SpacetimeSignature(str, Enum):
    """Metric convention carried by geometry and curvature objects."""

    LORENTZIAN_PLUS_MINUS = "+---"
    EUCLIDEAN = "++++"


class BoundaryRole(str, Enum):
    INCOMING = "incoming"
    OUTGOING = "outgoing"


class FaceCausalType(str, Enum):
    SPACELIKE = "spacelike"
    TIMELIKE = "timelike"


class CHSeries(str, Enum):
    DISCRETE_PLUS = "D+"
    DISCRETE_MINUS = "D-"
    CONTINUOUS = "C"


def _sign(value: int | None, name: str) -> None:
    if value is not None and value not in (-1, 1):
        raise ValueError(f"{name} must be -1, +1, or None")


@dataclass(frozen=True)
class OrientationData:
    """Orientation carriers kept distinct rather than collapsed into one flag.

    ``normal_time_orientation`` is normally ``None`` for a timelike tetrahedron,
    whose four-normal is spacelike. It is retained because the same type is used
    by future spacelike-tetrahedron backends.
    """

    boundary_role: BoundaryRole
    face_coorientations: tuple[int, int, int, int]
    tetrahedron_handedness: int
    normal_time_orientation: int | None = None
    simplex_branch: int | None = None
    wedge_orientations: tuple[int, ...] = ()
    globally_time_orientable: bool | None = None

    def __post_init__(self) -> None:
        if any(value not in (-1, 1) for value in self.face_coorientations):
            raise ValueError("face coorientations must each be -1 or +1")
        _sign(self.tetrahedron_handedness, "tetrahedron_handedness")
        _sign(self.normal_time_orientation, "normal_time_orientation")
        _sign(self.simplex_branch, "simplex_branch")
        if any(value not in (-1, 1) for value in self.wedge_orientations):
            raise ValueError("wedge orientations must each be -1 or +1")

    def dual_role(self) -> "OrientationData":
        """Reverse only the boundary carrier used by the gluing contraction.

        This is deliberately not an inversion of an integrated SL(2,C) variable
        and not a Clifford antipode.
        """

        role = (
            BoundaryRole.INCOMING
            if self.boundary_role is BoundaryRole.OUTGOING
            else BoundaryRole.OUTGOING
        )
        first, second, third, fourth = self.face_coorientations
        return OrientationData(
            boundary_role=role,
            face_coorientations=(-first, -second, -third, -fourth),
            tetrahedron_handedness=-self.tetrahedron_handedness,
            normal_time_orientation=self.normal_time_orientation,
            simplex_branch=self.simplex_branch,
            wedge_orientations=tuple(-x for x in self.wedge_orientations),
            globally_time_orientable=self.globally_time_orientable,
        )

    def boundary_antipode(
        self,
        permutation: tuple[int, int, int, int] = (1, 0, 3, 2),
    ) -> "OrientationData":
        """Antipode all face fluxes while preserving independent carriers.

        The boundary role, four-simplex branch, normal time orientation, and
        wedge orientation are not silently changed. The default relabeling
        restores the canonical (+,-,+,-) sheet order after D+ <-> D-.
        """

        if sorted(permutation) != [0, 1, 2, 3]:
            raise ValueError("face permutation must contain 0,1,2,3 exactly once")
        flipped = tuple(-x for x in self.face_coorientations)
        first, second, third, fourth = permutation
        return OrientationData(
            boundary_role=self.boundary_role,
            face_coorientations=(
                flipped[first],
                flipped[second],
                flipped[third],
                flipped[fourth],
            ),
            tetrahedron_handedness=-self.tetrahedron_handedness,
            normal_time_orientation=self.normal_time_orientation,
            simplex_branch=self.simplex_branch,
            wedge_orientations=self.wedge_orientations,
            globally_time_orientable=self.globally_time_orientable,
        )

    def with_simplex_branch(self, branch: int) -> "OrientationData":
        _sign(branch, "simplex_branch")
        return OrientationData(
            boundary_role=self.boundary_role,
            face_coorientations=self.face_coorientations,
            tetrahedron_handedness=self.tetrahedron_handedness,
            normal_time_orientation=self.normal_time_orientation,
            simplex_branch=branch,
            wedge_orientations=self.wedge_orientations,
            globally_time_orientable=self.globally_time_orientable,
        )
