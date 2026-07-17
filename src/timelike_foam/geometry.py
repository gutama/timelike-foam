"""Causal and representation labels for the shared tetrahedron.

Signature conventions:

* spacetime uses (+---);
* the intrinsic timelike-tetrahedron algebra has signature (+--);
* a timelike tetrahedron therefore has a spacelike four-normal;
* spacelike faces use SU(1,1) discrete series D_k^+ or D_k^-;
* timelike faces use principal continuous sectors implemented as symmetric
  finite sections with separate Plancherel quadrature metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .conventions import CHSeries, FaceCausalType


MINKOWSKI_4 = np.diag([1.0, -1.0, -1.0, -1.0])


def dual_discrete_series(series: CHSeries) -> CHSeries:
    if series is CHSeries.DISCRETE_PLUS:
        return CHSeries.DISCRETE_MINUS
    if series is CHSeries.DISCRETE_MINUS:
        return CHSeries.DISCRETE_PLUS
    raise NotImplementedError("continuous-series antipodes need a separate backend")


def minkowski_square(vector: np.ndarray) -> float:
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (4,):
        raise ValueError("a spacetime vector must have shape (4,)")
    return float(vector @ MINKOWSKI_4 @ vector)


@dataclass(frozen=True)
class CHFaceLabel:
    causal_type: FaceCausalType
    series: CHSeries
    k: float
    area: float
    continuous_parity: float = 0.0

    def __post_init__(self) -> None:
        if self.k < 0:
            raise ValueError("the representation label must be nonnegative")
        if self.area <= 0:
            raise ValueError("face area must be positive")
        if self.causal_type is FaceCausalType.SPACELIKE:
            if self.series not in (CHSeries.DISCRETE_PLUS, CHSeries.DISCRETE_MINUS):
                raise ValueError("spacelike CH faces require a discrete D+ or D- series")
            if self.k < 1.0 or abs(2.0 * self.k - round(2.0 * self.k)) > 1e-12:
                raise ValueError("CH discrete-series k must be a half-integer >= 1")
        elif self.series is not CHSeries.CONTINUOUS:
            raise ValueError("timelike CH faces require the continuous series")
        elif self.continuous_parity not in (0.0, 0.5):
            raise ValueError("continuous-series parity must be 0 or 1/2")

    @property
    def continuous_s(self) -> float:
        """Principal continuous-series label ``s`` (stored in ``k`` for compatibility)."""

        if self.series is not CHSeries.CONTINUOUS:
            raise AttributeError("continuous_s is defined only for continuous faces")
        return self.k

    @classmethod
    def continuous(
        cls,
        *,
        s: float,
        gamma: float,
        parity: float = 0.0,
        area: float | None = None,
    ) -> "CHFaceLabel":
        """Timelike CH face in a principal continuous series.

        This package uses ``A = gamma*sqrt(s^2+1/4)`` as its explicit area
        normalization. Other CH conventions can be represented by passing
        ``area`` directly.
        """

        if s < 0 or gamma <= 0:
            raise ValueError("s must be nonnegative and gamma must be positive")
        physical_area = gamma * sqrt(s * s + 0.25) if area is None else area
        return cls(
            causal_type=FaceCausalType.TIMELIKE,
            series=CHSeries.CONTINUOUS,
            k=s,
            area=float(physical_area),
            continuous_parity=parity,
        )


@dataclass(frozen=True)
class SharedTimelikeTetrahedron:
    """A shared timelike tetrahedron with typed CH face sectors."""

    normal: tuple[float, float, float, float]
    faces: tuple[CHFaceLabel, CHFaceLabel, CHFaceLabel, CHFaceLabel]
    gamma: float
    name: str = "tau"

    def __post_init__(self) -> None:
        norm2 = minkowski_square(np.asarray(self.normal, dtype=float))
        if norm2 >= -1e-12:
            raise ValueError(
                "a timelike tetrahedron must have a spacelike four-normal in (+---)"
            )
        if self.gamma <= 0:
            raise ValueError("the Barbero-Immirzi parameter gamma must be positive")

    @classmethod
    def paired_discrete(
        cls,
        *,
        k: float = 1.5,
        gamma: float = 1.2,
        area: float | None = None,
        normal: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        name: str = "tau",
    ) -> "SharedTimelikeTetrahedron":
        """Four spacelike faces in the dual sheet pattern (+,-,+,-)."""

        if k <= 1.0 and area is None:
            raise ValueError("k must exceed 1 for a nonzero CH discrete-series area")
        physical_area = float(
            gamma * sqrt(k * (k - 1.0)) if area is None else area
        )
        sheets = (
            CHSeries.DISCRETE_PLUS,
            CHSeries.DISCRETE_MINUS,
            CHSeries.DISCRETE_PLUS,
            CHSeries.DISCRETE_MINUS,
        )
        face_a, face_b, face_c, face_d = (
            CHFaceLabel(FaceCausalType.SPACELIKE, sheet, k, physical_area)
            for sheet in sheets
        )
        return cls(
            normal=normal, faces=(face_a, face_b, face_c, face_d), gamma=gamma, name=name
        )

    def area_formula_residuals(self) -> tuple[float, float, float, float]:
        """Residuals from A=gamma*sqrt(k(k-1)) for discrete faces."""

        values: list[float] = []
        for face in self.faces:
            if face.series in (CHSeries.DISCRETE_PLUS, CHSeries.DISCRETE_MINUS):
                expected = self.gamma * sqrt(face.k * (face.k - 1.0))
                values.append(float(face.area - expected))
            else:
                values.append(float("nan"))
        return tuple(values)  # type: ignore[return-value]

    def boundary_antipode(
        self,
        permutation: tuple[int, int, int, int] = (1, 0, 3, 2),
    ) -> "SharedTimelikeTetrahedron":
        """Exchange D+ and D- sheets and canonically relabel the faces."""

        if sorted(permutation) != [0, 1, 2, 3]:
            raise ValueError("face permutation must contain 0,1,2,3 exactly once")
        dual_faces = tuple(
            CHFaceLabel(
                causal_type=face.causal_type,
                series=dual_discrete_series(face.series),
                k=face.k,
                area=face.area,
                continuous_parity=face.continuous_parity,
            )
            for face in self.faces
        )
        return SharedTimelikeTetrahedron(
            normal=self.normal,
            faces=tuple(dual_faces[i] for i in permutation),  # type: ignore[arg-type]
            gamma=self.gamma,
            name=f"{self.name}_antipode",
        )

    def validate_paired_discrete_backend(self) -> None:
        order = tuple(face.series for face in self.faces)
        if order.count(CHSeries.DISCRETE_PLUS) != 2 or order.count(
            CHSeries.DISCRETE_MINUS
        ) != 2:
            raise NotImplementedError(
                "the bundled backend requires two D+ and two D- discrete faces"
            )
        ks = {face.k for face in self.faces}
        if len(ks) != 1:
            raise NotImplementedError(
                "the bundled paired-intertwiner backend currently requires equal k"
            )
