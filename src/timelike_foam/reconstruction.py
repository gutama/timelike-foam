"""Lorentzian simplex reconstruction, closure, and twistor boundary data."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np

from .conventions import EvidenceTier, FaceCausalType
from .lorentz import MINKOWSKI_METRIC, bivector_from_vectors, simplicity_invariant_ray


def minkowski_dot(left: Sequence[float], right: Sequence[float]) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != (4,) or right.shape != (4,):
        raise ValueError("Minkowski vectors must have shape (4,)")
    return float(left @ MINKOWSKI_METRIC @ right)


def causal_character(vector: Sequence[float], tolerance: float = 1e-12) -> str:
    square = minkowski_dot(vector, vector)
    if square > tolerance:
        return "timelike"
    if square < -tolerance:
        return "spacelike"
    return "null"


@dataclass(frozen=True)
class TriangleGeometry:
    vertices: tuple[int, int, int]
    area: float
    gram_determinant: float
    causal_type: FaceCausalType | None
    bivector: np.ndarray
    simplicity_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class DihedralAngle:
    left_facet: tuple[int, int, int, int]
    right_facet: tuple[int, int, int, int]
    kind: str
    value: float
    invariant_argument: float
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class LorentzianSimplex:
    """Nondegenerate four-simplex embedded in Minkowski coordinates."""

    labels: tuple[int, int, int, int, int]
    coordinates: np.ndarray

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates, dtype=float)
        if coordinates.shape != (5, 4):
            raise ValueError("a four-simplex requires coordinates with shape (5,4)")
        if len(set(self.labels)) != 5:
            raise ValueError("simplex labels must be distinct")
        edge_matrix = coordinates[1:] - coordinates[0]
        if abs(np.linalg.det(edge_matrix)) < 1e-12:
            raise ValueError("the four-simplex coordinates are degenerate")
        object.__setattr__(self, "coordinates", coordinates)

    @property
    def coordinate_map(self) -> dict[int, np.ndarray]:
        return {label: self.coordinates[index] for index, label in enumerate(self.labels)}

    @property
    def oriented_four_volume(self) -> float:
        return float(np.linalg.det(self.coordinates[1:] - self.coordinates[0]) / 24.0)

    @property
    def four_volume(self) -> float:
        return abs(self.oriented_four_volume)

    @property
    def edge_gram(self) -> np.ndarray:
        edges = self.coordinates[1:] - self.coordinates[0]
        return edges @ MINKOWSKI_METRIC @ edges.T

    def point(self, label: int) -> np.ndarray:
        try:
            return self.coordinate_map[label]
        except KeyError as error:
            raise KeyError(f"vertex {label} is not in this simplex") from error

    def edge_squared(self, left: int, right: int) -> float:
        edge = self.point(right) - self.point(left)
        return minkowski_dot(edge, edge)

    def triangle(self, labels: Sequence[int]) -> TriangleGeometry:
        triangle = tuple(labels)
        if len(triangle) != 3 or len(set(triangle)) != 3:
            raise ValueError("a triangle requires three distinct vertex labels")
        origin, second, third = (self.point(label) for label in triangle)
        left, right = second - origin, third - origin
        gram_determinant = (
            minkowski_dot(left, left) * minkowski_dot(right, right)
            - minkowski_dot(left, right) ** 2
        )
        area = 0.5 * np.sqrt(abs(gram_determinant))
        if gram_determinant > 1e-12:
            causal_type: FaceCausalType | None = FaceCausalType.SPACELIKE
        elif gram_determinant < -1e-12:
            causal_type = FaceCausalType.TIMELIKE
        else:
            causal_type = None
        bivector = 0.5 * bivector_from_vectors(left, right)
        # For a simple blade B, B wedge B is its grade-four square component.
        from .lorentz import geometric_product, grade

        simplicity_residual = float(np.linalg.norm(grade(geometric_product(bivector, bivector), 4)))
        return TriangleGeometry(
            vertices=triangle,
            area=float(area),
            gram_determinant=float(gram_determinant),
            causal_type=causal_type,
            bivector=bivector,
            simplicity_residual=simplicity_residual,
        )

    def facet_normal(self, facet: Sequence[int], outward: bool = True) -> np.ndarray:
        facet = tuple(facet)
        if len(facet) != 4 or len(set(facet)) != 4:
            raise ValueError("a tetrahedral facet needs four distinct labels")
        if not set(facet).issubset(self.labels):
            raise ValueError("facet labels must belong to the simplex")
        points = np.vstack([self.point(label) for label in facet])
        edges = points[1:] - points[0]
        _, _, vh = np.linalg.svd(edges @ MINKOWSKI_METRIC)
        normal = vh[-1]
        square = minkowski_dot(normal, normal)
        if abs(square) < 1e-12:
            raise ValueError("null tetrahedral normals are not supported")
        normal = normal / np.sqrt(abs(square))
        if outward:
            opposite = next(label for label in self.labels if label not in facet)
            inward = self.point(opposite) - points.mean(axis=0)
            if minkowski_dot(normal, inward) > 0:
                normal = -normal
        return normal

    def dihedral_angle(
        self,
        left_facet: Sequence[int],
        right_facet: Sequence[int],
    ) -> DihedralAngle:
        left_tuple, right_tuple = tuple(left_facet), tuple(right_facet)
        left = self.facet_normal(left_tuple)
        right = self.facet_normal(right_tuple)
        left_square = minkowski_dot(left, left)
        right_square = minkowski_dot(right, right)
        normalized = minkowski_dot(left, right) / np.sqrt(abs(left_square * right_square))
        if left_square > 0 and right_square > 0:
            value = float(np.arccosh(max(1.0, abs(normalized))))
            kind = "hyperbolic"
        elif left_square < 0 and right_square < 0:
            argument = float(np.clip(-normalized, -1.0, 1.0))
            value = float(np.arccos(argument))
            kind = "elliptic"
        else:
            value = float(np.arcsinh(normalized))
            kind = "mixed"
        return DihedralAngle(
            left_facet=left_tuple,
            right_facet=right_tuple,
            kind=kind,
            value=value,
            invariant_argument=float(normalized),
        )


@dataclass(frozen=True)
class ShapeMatchingResult:
    triangle: tuple[int, int, int]
    left_edge_squares: tuple[float, float, float]
    right_edge_squares: tuple[float, float, float]
    max_residual: float
    matches: bool
    evidence: EvidenceTier = EvidenceTier.EXACT


def compare_shared_triangle_shape(
    left: LorentzianSimplex,
    right: LorentzianSimplex,
    triangle: Sequence[int],
    tolerance: float = 1e-9,
) -> ShapeMatchingResult:
    triangle = tuple(triangle)
    edge_labels = tuple(combinations(triangle, 2))
    left_squares = tuple(left.edge_squared(*edge) for edge in edge_labels)
    right_squares = tuple(right.edge_squared(*edge) for edge in edge_labels)
    residual = max(abs(a - b) for a, b in zip(left_squares, right_squares, strict=True))
    return ShapeMatchingResult(
        triangle=triangle,
        left_edge_squares=left_squares,
        right_edge_squares=right_squares,
        max_residual=float(residual),
        matches=bool(residual <= tolerance),
    )


def spinor_to_flux(spinor: Sequence[complex]) -> np.ndarray:
    """SU(2) spinor flux ``X_i = 1/2 <z|sigma_i|z>``."""

    spinor = np.asarray(spinor, dtype=complex)
    if spinor.shape != (2,):
        raise ValueError("an SU(2) spinor must have shape (2,)")
    from .lorentz import PAULI

    return np.array(
        [0.5 * np.vdot(spinor, sigma @ spinor).real for sigma in PAULI],
        dtype=float,
    )


def flux_to_spinor(flux: Sequence[float]) -> np.ndarray:
    """Canonical normalized spinor representative of a nonzero SU(2) flux."""

    flux = np.asarray(flux, dtype=float)
    if flux.shape != (3,):
        raise ValueError("an SU(2) flux must have shape (3,)")
    norm = np.linalg.norm(flux)
    if norm == 0:
        raise ValueError("the zero flux has no unique spinor representative")
    unit = flux / norm
    theta = np.arccos(np.clip(unit[2], -1.0, 1.0))
    phi = np.arctan2(unit[1], unit[0])
    # ||z||^2/2 = |X|.
    return np.sqrt(2.0 * norm) * np.array(
        [np.cos(theta / 2.0), np.exp(1j * phi) * np.sin(theta / 2.0)],
        dtype=complex,
    )


def closure_residual(fluxes: Sequence[Sequence[float]]) -> float:
    values = np.asarray(fluxes, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("fluxes must have shape (faces,3)")
    return float(np.linalg.norm(np.sum(values, axis=0)))


def minkowski_polygon_admissible(areas: Sequence[float], tolerance: float = 1e-12) -> bool:
    """Four-face closure inequality and its four-valent intertwiner analogue."""

    values = np.asarray(areas, dtype=float)
    if values.shape != (4,) or np.any(values <= 0):
        raise ValueError("exactly four positive areas are required")
    total = float(np.sum(values))
    return bool(np.all(values <= total - values + tolerance))


@dataclass(frozen=True)
class EPRLSimplicityData:
    flux: np.ndarray
    boost: np.ndarray
    scalar_invariant: float
    pseudoscalar_invariant: float
    ray_residual: float
    evidence: EvidenceTier = EvidenceTier.MODEL


def eprl_bivector_from_spinor(spinor: Sequence[complex], gamma: float) -> EPRLSimplicityData:
    """Classical ``K=gamma L`` representative associated with an SU(2) spinor.

    This object validates the invariant-ray bridge. It does not replace the
    weak matrix-element condition defining the quantum ``Y_gamma`` map.
    """

    flux = spinor_to_flux(spinor)
    norm_squared = float(flux @ flux)
    scalar, pseudoscalar = simplicity_invariant_ray(gamma, norm_squared)
    expected_ratio = 2.0 * gamma / (gamma**2 - 1.0) if gamma**2 != 1.0 else np.inf
    ratio = pseudoscalar / scalar if scalar != 0 else np.inf
    residual = 0.0 if np.isinf(ratio) and np.isinf(expected_ratio) else abs(ratio - expected_ratio)
    return EPRLSimplicityData(
        flux=flux,
        boost=gamma * flux,
        scalar_invariant=scalar,
        pseudoscalar_invariant=pseudoscalar,
        ray_residual=float(residual),
    )


def shared_coordinate_map(
    left: LorentzianSimplex,
    right: LorentzianSimplex,
    tolerance: float = 1e-9,
) -> Mapping[int, np.ndarray]:
    """Merge simplex coordinates only when common labelled vertices agree."""

    merged = left.coordinate_map
    for label, point in right.coordinate_map.items():
        if label in merged and np.linalg.norm(merged[label] - point) > tolerance:
            raise ValueError(f"shape mismatch at shared vertex {label}")
        merged[label] = point
    return merged

