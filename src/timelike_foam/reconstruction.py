"""Lorentzian simplex reconstruction, closure, and twistor boundary data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from .conventions import EvidenceTier, FaceCausalType
from .lorentz import (
    MINKOWSKI_METRIC,
    ONE,
    bivector_from_vectors,
    geometric_product,
    grade,
    lorentz_from_versor,
    outer_product,
    reverse,
    simplicity_invariant_ray,
    vector_multivector,
)

if TYPE_CHECKING:
    from .spacetime_tetrahedron import SpacetimeTetrahedron

Edge = tuple[int, int]


def _canonical_edge(left: int, right: int) -> Edge:
    if left == right:
        raise ValueError("an edge requires two distinct vertex labels")
    return (left, right) if left < right else (right, left)


def edge_squared_data(
    labels: Sequence[int], coordinates: Sequence[Sequence[float]] | np.ndarray
) -> dict[Edge, float]:
    """Return all labelled squared edge lengths of an embedded simplex.

    Signed squared lengths are retained: positive values are timelike, negative
    values are spacelike, and no Euclidean absolute-value convention is used.
    """

    labels = tuple(labels)
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.shape != (len(labels), 4):
        raise ValueError("coordinates must have shape (number of labels,4)")
    if len(set(labels)) != len(labels):
        raise ValueError("vertex labels must be distinct")
    points = dict(zip(labels, coordinates, strict=True))
    return {
        _canonical_edge(left, right): minkowski_dot(
            points[right] - points[left], points[right] - points[left]
        )
        for left, right in combinations(labels, 2)
    }


def _normalized_edge_data(
    labels: Sequence[int], edge_squares: Mapping[Edge, float]
) -> dict[Edge, float]:
    labels = tuple(labels)
    expected = {_canonical_edge(*edge) for edge in combinations(labels, 2)}
    normalized: dict[Edge, float] = {}
    for raw_edge, raw_value in edge_squares.items():
        if len(raw_edge) != 2:
            raise ValueError("edge keys must contain exactly two vertex labels")
        edge = _canonical_edge(*raw_edge)
        if edge in normalized:
            raise ValueError(f"duplicate squared length supplied for edge {edge}")
        value = float(raw_value)
        if not np.isfinite(value):
            raise ValueError(f"edge {edge} has a non-finite squared length")
        normalized[edge] = value
    missing = expected - set(normalized)
    extra = set(normalized) - expected
    if missing or extra:
        raise ValueError(
            f"edge data must contain exactly the simplex edges; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )
    return normalized


def _edge_gram(labels: Sequence[int], edge_squares: Mapping[Edge, float]) -> np.ndarray:
    labels = tuple(labels)
    base = labels[0]
    others = labels[1:]

    def squared(left: int, right: int) -> float:
        return 0.0 if left == right else edge_squares[_canonical_edge(left, right)]

    return np.array(
        [
            [
                0.5
                * (
                    squared(base, left)
                    + squared(base, right)
                    - squared(left, right)
                )
                for right in others
            ]
            for left in others
        ],
        dtype=float,
    )


def _matrix_inertia(
    matrix: np.ndarray, tolerance: float
) -> tuple[int, int, int, tuple[float, ...]]:
    eigenvalues = np.linalg.eigvalsh(np.asarray(matrix, dtype=float))
    scale = float(np.max(np.abs(eigenvalues)))
    if scale == 0.0:
        scale = 1.0
    threshold = tolerance * scale
    positive = int(np.count_nonzero(eigenvalues > threshold))
    negative = int(np.count_nonzero(eigenvalues < -threshold))
    zero = len(eigenvalues) - positive - negative
    return positive, negative, zero, tuple(float(value) for value in eigenvalues)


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
    hinge: tuple[int, int, int] | None = None
    hinge_causal_type: str | None = None
    signed_schlafli_value: float | None = None
    wedge_sign: int | None = None


@dataclass(frozen=True)
class LorentzianSimplex:
    """Nondegenerate four-simplex embedded in Minkowski coordinates ``Cl(1,3)`` (``+---``)."""

    labels: tuple[int, int, int, int, int]
    coordinates: np.ndarray

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates, dtype=float)
        if coordinates.shape != (5, 4):
            raise ValueError("a four-simplex requires coordinates with shape (5,4)")
        if len(self.labels) != 5 or len(set(self.labels)) != 5:
            raise ValueError("a four-simplex requires five distinct labels")
        edge_matrix = coordinates[1:] - coordinates[0]
        singular_values = np.linalg.svd(edge_matrix, compute_uv=False)
        if singular_values[-1] <= 1e-12 * singular_values[0]:
            raise ValueError("the four-simplex coordinates are degenerate")
        object.__setattr__(self, "coordinates", coordinates)

    @property
    def coordinate_map(self) -> dict[int, np.ndarray]:
        return {label: self.coordinates[index] for index, label in enumerate(self.labels)}

    @property
    def facets(self) -> tuple[tuple[int, int, int, int], ...]:
        """Five canonical tetrahedral facets in order opposite ``self.labels[0..4]``."""

        out: list[tuple[int, int, int, int]] = []
        for opp in range(5):
            keep = [self.labels[idx] for idx in range(5) if idx != opp]
            out.append((keep[0], keep[1], keep[2], keep[3]))
        return tuple(out)

    @property
    def oriented_four_volume(self) -> float:
        return float(np.linalg.det(self.coordinates[1:] - self.coordinates[0]) / 24.0)

    @property
    def four_volume(self) -> float:
        return abs(self.oriented_four_volume)

    @property
    def four_volume_blade(self) -> np.ndarray:
        """Oriented ``Cl(1,3)`` simple 4-blade ``W = (1/24) e_01 ^ e_02 ^ e_03 ^ e_04``."""

        edges = self.coordinates[1:] - self.coordinates[0]
        blade = vector_multivector(edges[0])
        for row in edges[1:]:
            blade = outer_product(blade, vector_multivector(row))
        return blade / 24.0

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

    @property
    def edge_squares(self) -> dict[Edge, float]:
        return {
            _canonical_edge(*edge): self.edge_squared(*edge)
            for edge in combinations(self.labels, 2)
        }

    def facet_gram(self, facet: Sequence[int]) -> np.ndarray:
        facet = tuple(facet)
        if len(facet) != 4 or len(set(facet)) != 4:
            raise ValueError("a tetrahedral facet needs four distinct labels")
        if not set(facet).issubset(self.labels):
            raise ValueError("facet labels must belong to the simplex")
        points = np.vstack([self.point(label) for label in facet])
        edges = points[1:] - points[0]
        return edges @ MINKOWSKI_METRIC @ edges.T

    def facet_causal_character(
        self, facet: Sequence[int], tolerance: float = 1e-12
    ) -> str:
        positive, negative, zero, _ = _matrix_inertia(
            self.facet_gram(facet), tolerance
        )
        if zero:
            return "null"
        if (positive, negative) == (1, 2):
            return "timelike"
        if (positive, negative) == (0, 3):
            return "spacelike"
        raise ValueError("facet Gram matrix has an invalid Lorentzian inertia")

    def facet_trivector(self, facet: Sequence[int], *, oriented: bool = True) -> np.ndarray:
        """Oriented ``Cl(1,3)`` simple 3-vector ``V_a in Lambda^3 R^{1,3}`` of a tetrahedral facet.

        When ``oriented=True`` (default), sorts vertices into simplex label order
        and applies the boundary sign ``(-1)^a`` (for the facet opposite
        ``self.labels[a]``) so ``sum_a V_a == 0`` and ``sum_a x_a ^ V_a == 4 W``.
        """

        facet_tuple = tuple(facet)
        if len(facet_tuple) != 4 or len(set(facet_tuple)) != 4:
            raise ValueError("a tetrahedral facet needs four distinct labels")
        if not set(facet_tuple).issubset(self.labels):
            raise ValueError("facet labels must belong to the simplex")
        if oriented:
            opp_idx = next(idx for idx, lbl in enumerate(self.labels) if lbl not in facet_tuple)
            ordered = tuple(lbl for lbl in self.labels if lbl in facet_tuple)
            sign = -1.0 if opp_idx % 2 == 1 else 1.0
        else:
            ordered = facet_tuple
            sign = 1.0
        pts = np.vstack([self.point(lbl) for lbl in ordered])
        e1, e2, e3 = pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]
        blade = outer_product(outer_product(vector_multivector(e1), vector_multivector(e2)), vector_multivector(e3))
        return (sign / 6.0) * blade

    @property
    def facet_trivector_closure_residual(self) -> float:
        """FTGC ``f = 1`` boundary closure residual ``||sum_a V_a||_2`` of the five simple 3-blades."""

        total = np.zeros(16, dtype=float)
        for facet in self.facets:
            total += self.facet_trivector(facet, oriented=True)
        return float(np.linalg.norm(total))

    def ftgc_volume_residual(self, origin_shift: Sequence[float] | None = None) -> float:
        """FTGC ``f = x`` located-carrier residual ``||sum_a (x_a + t) ^ V_a - 4 W||_2``."""

        shift = np.zeros(4, dtype=float) if origin_shift is None else np.asarray(origin_shift, dtype=float)
        if shift.shape != (4,) or not np.all(np.isfinite(shift)):
            raise ValueError("origin_shift must be a finite length-4 vector")
        total = np.zeros(16, dtype=float)
        for facet in self.facets:
            x_mv = vector_multivector(self.point(facet[0]) + shift)
            total += outer_product(x_mv, self.facet_trivector(facet, oriented=True))
        return float(np.linalg.norm(total - 4.0 * self.four_volume_blade))

    def triangle(self, labels: Sequence[int], *, tolerance: float = 1e-12) -> TriangleGeometry:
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
        bivector = 0.5 * bivector_from_vectors(left, right)
        # Scale-invariant comparison against competing metric-weighted invariant terms:
        # gram_determinant == 4 * (|B_spatial|^2 - |B_time|^2), so 4 * (|B_spatial|^2 + |B_time|^2)
        # scales identically as length^4 under any coordinate rescaling.
        spatial_sq = float(bivector[6] ** 2 + bivector[10] ** 2 + bivector[12] ** 2)
        time_sq = float(bivector[3] ** 2 + bivector[5] ** 2 + bivector[9] ** 2)
        metric_scale = 4.0 * (spatial_sq + time_sq)
        threshold = float(tolerance) * metric_scale
        if gram_determinant > threshold:
            causal_type: FaceCausalType | None = FaceCausalType.SPACELIKE
        elif gram_determinant < -threshold:
            causal_type = FaceCausalType.TIMELIKE
        else:
            causal_type = None
        # For a simple blade B, B wedge B is its grade-four square component.
        simplicity_residual = float(np.linalg.norm(grade(geometric_product(bivector, bivector), 4)))
        return TriangleGeometry(
            vertices=triangle,
            area=float(area),
            gram_determinant=float(gram_determinant),
            causal_type=causal_type,
            bivector=bivector,
            simplicity_residual=simplicity_residual,
        )

    def facet_normal(
        self,
        facet: Sequence[int],
        outward: bool = True,
        *,
        allow_null: bool = False,
    ) -> np.ndarray:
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
            if not allow_null:
                raise ValueError("null tetrahedral normals are not supported")
            normal = normal / float(np.linalg.norm(normal))
        else:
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
        if len(left_tuple) != 4 or len(set(left_tuple)) != 4 or not set(left_tuple).issubset(self.labels):
            raise ValueError("left_facet must be four distinct labels of this simplex")
        if len(right_tuple) != 4 or len(set(right_tuple)) != 4 or not set(right_tuple).issubset(self.labels):
            raise ValueError("right_facet must be four distinct labels of this simplex")
        shared = tuple(lbl for lbl in self.labels if lbl in left_tuple and lbl in right_tuple)
        if len(shared) != 3:
            raise ValueError("dihedral_angle requires two distinct facets sharing a triangle hinge")
        hinge: tuple[int, int, int] = (shared[0], shared[1], shared[2])
        tri = self.triangle(hinge)
        hinge_causal = "null" if tri.causal_type is None else tri.causal_type.value

        left_char = self.facet_causal_character(left_tuple)
        right_char = self.facet_causal_character(right_tuple)
        if left_char == "null" or right_char == "null":
            return DihedralAngle(
                left_facet=left_tuple,
                right_facet=right_tuple,
                kind="null",
                value=float("nan"),
                invariant_argument=float("nan"),
                hinge=hinge,
                hinge_causal_type=hinge_causal,
                signed_schlafli_value=None,
                wedge_sign=None,
            )

        left = self.facet_normal(left_tuple)
        right = self.facet_normal(right_tuple)
        left_square = minkowski_dot(left, left)
        right_square = minkowski_dot(right, right)
        normalized = minkowski_dot(left, right) / np.sqrt(abs(left_square * right_square))
        if left_square > 0 and right_square > 0:
            wedge = 1 if normalized >= 0.0 else -1
            value = float(np.arccosh(max(1.0, abs(normalized))))
            kind = "hyperbolic"
            signed_val: float | None = float(wedge * value)
        elif left_square < 0 and right_square < 0:
            if hinge_causal == "timelike":
                argument = float(np.clip(-normalized, -1.0, 1.0))
                value = float(np.arccos(argument))
                kind = "elliptic"
                wedge = None
                signed_val = value
            elif hinge_causal == "spacelike":
                # Orthogonal 2-plane to a spacelike hinge is Lorentzian (+-): hyperbolic dihedral!
                wedge = 1 if normalized >= 0.0 else -1
                value = float(np.arccosh(max(1.0, abs(normalized))))
                kind = "hyperbolic"
                signed_val = float(wedge * value)
            else:
                wedge = 1 if normalized >= 0.0 else -1
                value = 0.0
                kind = "parabolic"
                signed_val = 0.0
        else:
            value = float(np.arcsinh(normalized))
            kind = "mixed"
            wedge = None
            signed_val = value
        return DihedralAngle(
            left_facet=left_tuple,
            right_facet=right_tuple,
            kind=kind,
            value=value,
            invariant_argument=float(normalized),
            hinge=hinge,
            hinge_causal_type=hinge_causal,
            signed_schlafli_value=signed_val,
            wedge_sign=wedge,
        )

    @property
    def facet_incidence_signs(self) -> tuple[int, int, int, int, int]:
        """Parent boundary incidence signs ``((-1)^a)`` for ``self.facets``."""

        return (1, -1, 1, -1, 1)

    def apply_lorentz_versor(
        self, versor: np.ndarray, *, tolerance: float = 1e-10
    ) -> LorentzianSimplex:
        """Transform all five vertices by a normalized even ``Cl(1,3)`` spin versor ``R``."""

        v_arr = np.asarray(versor, dtype=float)
        if v_arr.shape != (16,) or not np.all(np.isfinite(v_arr)):
            raise ValueError("versor must be a finite 16-component Cl(1,3) multivector")
        scale = max(1.0, float(np.linalg.norm(v_arr)))
        odd_norm = float(np.linalg.norm(grade(v_arr, 1)) + np.linalg.norm(grade(v_arr, 3)))
        if odd_norm > tolerance * scale:
            raise ValueError(f"versor must be an even Cl(1,3) spin versor (odd norm={odd_norm:.3e})")
        norm_err = float(np.linalg.norm(geometric_product(v_arr, reverse(v_arr)) - ONE))
        if norm_err > tolerance:
            raise ValueError(f"versor must be normalized (||R ~R - 1||={norm_err:.3e})")
        matrix = lorentz_from_versor(v_arr)
        metric_err = float(np.linalg.norm(matrix.T @ MINKOWSKI_METRIC @ matrix - MINKOWSKI_METRIC))
        det_err = abs(float(np.linalg.det(matrix)) - 1.0)
        if metric_err > tolerance or det_err > tolerance or float(matrix[0, 0]) < 1.0 - tolerance:
            raise ValueError(
                "versor does not induce a proper orthochronous Lorentz transformation "
                f"(metric_err={metric_err:.3e}, det_err={det_err:.3e}, Lambda_00={matrix[0, 0]:.6g})"
            )
        transformed = (matrix @ self.coordinates.T).T
        return LorentzianSimplex(self.labels, transformed)

    def to_spacetime_tetrahedra(self, *, tolerance: float = 1e-10) -> tuple[SpacetimeTetrahedron, ...]:
        """Extract all five boundary facets (spacelike, timelike, or null) as local ``SpacetimeTetrahedron``s.

        The five facets are ordered opposite ``self.labels[0..4]``. Each local
        tetrahedron carries its intrinsic oriented faces; multiplying facet ``a``
        by its parent boundary incidence sign ``self.facet_incidence_signs[a] = (-1)^a``
        restores exact boundary-of-boundary cancellation
        ``(-1)^a B_{a,t} + (-1)^b B_{b,t} = 0`` across all ten shared triangles.
        """

        from .spacetime_tetrahedron import SpacetimeTetrahedron

        return tuple(
            SpacetimeTetrahedron.from_simplex_facet(self, facet, tolerance=tolerance)
            for facet in self.facets
        )

    def boundary_of_boundary_cancellation_residual(self, *, tolerance: float = 1e-10) -> float:
        """Maximum ``||(-1)^a B_{a,t} + (-1)^b B_{b,t}||_2`` across all ten shared triangles."""

        tets = self.to_spacetime_tetrahedra(tolerance=tolerance)
        signs = self.facet_incidence_signs
        max_err = 0.0
        for a, b in combinations(range(5), 2):
            h_set = {self.labels[idx] for idx in range(5) if idx not in (a, b)}
            fa = next(f for f in tets[a].faces if set(f.vertices) == h_set)
            fb = next(f for f in tets[b].faces if set(f.vertices) == h_set)
            max_err = max(max_err, float(np.linalg.norm(signs[a] * fa.bivector + signs[b] * fb.bivector)))
        return float(max_err)


@dataclass(frozen=True)
class SimplexReconstructionResult:
    """A Lorentzian realization and invariant reconstruction diagnostics."""

    simplex: LorentzianSimplex
    edge_gram_eigenvalues: tuple[float, float, float, float]
    edge_gram_determinant: float
    volume_gram_residual: float
    max_edge_square_residual: float
    minimum_abs_triangle_gram_determinant: float
    minimum_abs_facet_gram_determinant: float
    generic_boundary: bool
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def inertia(self) -> tuple[int, int, int]:
        values = np.asarray(self.edge_gram_eigenvalues)
        return (
            int(np.count_nonzero(values > 0.0)),
            int(np.count_nonzero(values < 0.0)),
            int(np.count_nonzero(values == 0.0)),
        )


def reconstruct_lorentzian_simplex(
    labels: Sequence[int],
    edge_squares: Mapping[Edge, float],
    *,
    orientation: int = 1,
    tolerance: float = 1e-10,
    require_generic_boundary: bool = True,
) -> SimplexReconstructionResult:
    """Reconstruct a labelled four-simplex from ten signed edge squares.

    The edge Gram matrix must have inertia ``(+---)``. Its spectral
    factorization fixes a Poincare gauge; ``orientation`` selects the remaining
    parity branch. A generic boundary additionally excludes null triangles and
    null tetrahedral facets, which are lower-dimensional degeneracies.
    """

    labels = tuple(labels)
    if len(labels) != 5 or len(set(labels)) != 5:
        raise ValueError("reconstruction requires five distinct simplex labels")
    if orientation not in (-1, 1):
        raise ValueError("simplex orientation must be +/-1")
    if tolerance <= 0:
        raise ValueError("reconstruction tolerance must be positive")

    normalized = _normalized_edge_data(labels, edge_squares)
    gram = _edge_gram(labels, normalized)
    positive, negative, zero, eigenvalue_tuple = _matrix_inertia(gram, tolerance)
    if (positive, negative, zero) != (1, 3, 0):
        raise ValueError(
            "edge data do not define a nondegenerate Lorentzian four-simplex: "
            f"Gram inertia is ({positive},{negative},{zero}), expected (1,3,0)"
        )

    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    positive_index = int(np.flatnonzero(eigenvalues > 0.0)[0])
    negative_indices = [int(index) for index in np.flatnonzero(eigenvalues < 0.0)]
    order = [positive_index, *negative_indices]
    edge_matrix = eigenvectors[:, order] @ np.diag(
        np.sqrt(np.abs(eigenvalues[order]))
    )
    if np.sign(np.linalg.det(edge_matrix)) != orientation:
        edge_matrix[:, -1] *= -1.0

    coordinates = np.vstack([np.zeros(4), edge_matrix])
    simplex = LorentzianSimplex(labels, coordinates)
    residuals = [
        abs(simplex.edge_squared(*edge) - value)
        for edge, value in normalized.items()
    ]
    edge_scale = max(abs(value) for value in normalized.values())
    if edge_scale == 0.0:
        edge_scale = 1.0
    max_edge_residual = float(max(residuals, default=0.0))
    if max_edge_residual > 20.0 * tolerance * edge_scale:
        raise RuntimeError(
            "spectral Lorentzian reconstruction failed its edge invariant"
        )

    triangle_determinants = tuple(
        simplex.triangle(triangle).gram_determinant
        for triangle in combinations(labels, 3)
    )
    facet_determinants = tuple(
        float(np.linalg.det(simplex.facet_gram(facet)))
        for facet in combinations(labels, 4)
    )
    triangle_threshold = tolerance * edge_scale**2
    facet_threshold = tolerance * edge_scale**3
    generic_boundary = bool(
        all(abs(value) > triangle_threshold for value in triangle_determinants)
        and all(abs(value) > facet_threshold for value in facet_determinants)
    )
    if require_generic_boundary and not generic_boundary:
        raise ValueError(
            "the four-simplex is four-dimensionally nondegenerate but has a null "
            "triangle or tetrahedral boundary facet"
        )

    gram_determinant = float(np.linalg.det(gram))
    return SimplexReconstructionResult(
        simplex=simplex,
        edge_gram_eigenvalues=eigenvalue_tuple,  # type: ignore[arg-type]
        edge_gram_determinant=gram_determinant,
        volume_gram_residual=abs(
            gram_determinant + (24.0 * simplex.four_volume) ** 2
        ),
        max_edge_square_residual=max_edge_residual,
        minimum_abs_triangle_gram_determinant=float(
            min(abs(value) for value in triangle_determinants)
        ),
        minimum_abs_facet_gram_determinant=float(
            min(abs(value) for value in facet_determinants)
        ),
        generic_boundary=generic_boundary,
    )


@dataclass(frozen=True)
class ShapeMatchingResult:
    triangle: tuple[int, int, int]
    left_edge_squares: tuple[float, float, float]
    right_edge_squares: tuple[float, float, float]
    left_intrinsic_gram: tuple[float, float, float]
    right_intrinsic_gram: tuple[float, float, float]
    constraint_residuals: tuple[float, float, float]
    max_residual: float
    max_normalized_residual: float
    area_residual: float
    matches: bool
    evidence: EvidenceTier = EvidenceTier.EXACT


def compare_shared_triangle_shape(
    left: LorentzianSimplex,
    right: LorentzianSimplex,
    triangle: Sequence[int],
    tolerance: float = 1e-9,
    relative_tolerance: float = 1e-9,
) -> ShapeMatchingResult:
    triangle = tuple(triangle)
    if len(triangle) != 3 or len(set(triangle)) != 3:
        raise ValueError("a shared triangle requires three distinct labels")
    if tolerance < 0 or relative_tolerance < 0:
        raise ValueError("shape-matching tolerances must be nonnegative")
    edge_labels = tuple(combinations(triangle, 2))
    left_squares = tuple(left.edge_squared(*edge) for edge in edge_labels)
    right_squares = tuple(right.edge_squared(*edge) for edge in edge_labels)
    residuals = tuple(
        abs(a - b) for a, b in zip(left_squares, right_squares, strict=True)
    )
    thresholds = tuple(
        tolerance + relative_tolerance * max(abs(a), abs(b))
        for a, b in zip(left_squares, right_squares, strict=True)
    )
    normalized = tuple(
        residual / threshold if threshold > 0.0 else float(residual > 0.0)
        for residual, threshold in zip(residuals, thresholds, strict=True)
    )

    def intrinsic_gram(
        squares: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        first, second, opposite = squares
        return (first, 0.5 * (first + second - opposite), second)

    left_triangle = left.triangle(triangle)
    right_triangle = right.triangle(triangle)
    return ShapeMatchingResult(
        triangle=triangle,
        left_edge_squares=left_squares,
        right_edge_squares=right_squares,
        left_intrinsic_gram=intrinsic_gram(left_squares),
        right_intrinsic_gram=intrinsic_gram(right_squares),
        constraint_residuals=residuals,
        max_residual=float(max(residuals)),
        max_normalized_residual=float(max(normalized)),
        area_residual=abs(left_triangle.area - right_triangle.area),
        matches=bool(all(value <= 1.0 for value in normalized)),
    )


@dataclass(frozen=True)
class EdgeShapeConstraint:
    edge: Edge
    left_squared_length: float
    right_squared_length: float
    residual: float
    threshold: float
    matches: bool


@dataclass(frozen=True)
class SharedTetrahedronShapeMatchingResult:
    """All four triangle metrics on a labelled shared tetrahedron."""

    tetrahedron: tuple[int, int, int, int]
    triangles: tuple[
        ShapeMatchingResult,
        ShapeMatchingResult,
        ShapeMatchingResult,
        ShapeMatchingResult,
    ]
    independent_edges: tuple[
        EdgeShapeConstraint,
        EdgeShapeConstraint,
        EdgeShapeConstraint,
        EdgeShapeConstraint,
        EdgeShapeConstraint,
        EdgeShapeConstraint,
    ]
    max_residual: float
    max_normalized_residual: float
    matches: bool
    triangle_metric_constraints: int = 12
    independent_edge_constraints: int = 6
    evidence: EvidenceTier = EvidenceTier.EXACT

    def require_match(self) -> None:
        if not self.matches:
            raise ShapeMatchingError(self)


class ShapeMatchingError(ValueError):
    """Raised when a two-vertex geometry fails a shared metric constraint."""

    def __init__(self, result: SharedTetrahedronShapeMatchingResult) -> None:
        failed = [
            constraint.edge
            for constraint in result.independent_edges
            if not constraint.matches
        ]
        super().__init__(
            "shared-tetrahedron shape matching failed on edges "
            f"{failed}; maximum normalized residual={result.max_normalized_residual:.6g}"
        )
        self.result = result


def compare_shared_tetrahedron_shape(
    left: LorentzianSimplex,
    right: LorentzianSimplex,
    tetrahedron: Sequence[int],
    tolerance: float = 1e-9,
    relative_tolerance: float = 1e-9,
) -> SharedTetrahedronShapeMatchingResult:
    """Check all four induced triangle metrics, including six unique edges."""

    tetrahedron = tuple(tetrahedron)
    if len(tetrahedron) != 4 or len(set(tetrahedron)) != 4:
        raise ValueError("a shared tetrahedron requires four distinct labels")
    if not set(tetrahedron).issubset(left.labels) or not set(tetrahedron).issubset(
        right.labels
    ):
        raise ValueError("shared tetrahedron labels must occur in both simplices")

    triangles = tuple(
        compare_shared_triangle_shape(
            left,
            right,
            triangle,
            tolerance=tolerance,
            relative_tolerance=relative_tolerance,
        )
        for triangle in combinations(tetrahedron, 3)
    )
    edge_constraints = []
    for edge in combinations(tetrahedron, 2):
        canonical = _canonical_edge(*edge)
        left_value = left.edge_squared(*edge)
        right_value = right.edge_squared(*edge)
        residual = abs(left_value - right_value)
        threshold = tolerance + relative_tolerance * max(
            abs(left_value), abs(right_value)
        )
        edge_constraints.append(
            EdgeShapeConstraint(
                edge=canonical,
                left_squared_length=left_value,
                right_squared_length=right_value,
                residual=float(residual),
                threshold=float(threshold),
                matches=bool(residual <= threshold),
            )
        )
    normalized = tuple(
        constraint.residual / constraint.threshold
        if constraint.threshold > 0.0
        else float(constraint.residual > 0.0)
        for constraint in edge_constraints
    )
    return SharedTetrahedronShapeMatchingResult(
        tetrahedron=tetrahedron,
        triangles=triangles,  # type: ignore[arg-type]
        independent_edges=tuple(edge_constraints),  # type: ignore[arg-type]
        max_residual=float(
            max(constraint.residual for constraint in edge_constraints)
        ),
        max_normalized_residual=float(max(normalized)),
        matches=bool(
            all(triangle.matches for triangle in triangles)
            and all(constraint.matches for constraint in edge_constraints)
        ),
    )


@dataclass(frozen=True)
class SharedTetrahedronAlignment:
    lorentz_matrix: np.ndarray
    translation: np.ndarray
    normal_sign: int
    determinant: float
    metric_residual: float
    shared_vertex_residual: float
    shared_triangle_bivector_residual: float
    left_apex_side: float
    right_apex_side: float
    opposite_sides: bool
    orthochronous: bool
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class GluedLorentzianSimplexPair:
    left: SimplexReconstructionResult
    right: SimplexReconstructionResult
    shared_tetrahedron: tuple[int, int, int, int]
    shape_matching: SharedTetrahedronShapeMatchingResult
    alignment: SharedTetrahedronAlignment
    evidence: EvidenceTier = EvidenceTier.EXACT


def _align_right_simplex(
    left: LorentzianSimplex,
    right: LorentzianSimplex,
    shared: tuple[int, int, int, int],
    *,
    opposite_sides: bool,
) -> tuple[LorentzianSimplex, SharedTetrahedronAlignment]:
    anchor = shared[0]
    left_anchor = left.point(anchor)
    right_anchor = right.point(anchor)
    left_tangents = [left.point(label) - left_anchor for label in shared[1:]]
    right_tangents = [right.point(label) - right_anchor for label in shared[1:]]
    left_normal = left.facet_normal(shared, outward=False)
    right_normal = right.facet_normal(shared, outward=False)
    source_frame = np.column_stack([*right_tangents, right_normal])
    left_apex = next(label for label in left.labels if label not in shared)
    right_apex = next(label for label in right.labels if label not in shared)
    normal_square = minkowski_dot(left_normal, left_normal)
    left_side = (
        minkowski_dot(left_normal, left.point(left_apex) - left_anchor)
        / normal_square
    )

    candidates = []
    for normal_sign in (1, -1):
        target_frame = np.column_stack(
            [*left_tangents, normal_sign * left_normal]
        )
        lorentz_matrix = target_frame @ np.linalg.inv(source_frame)
        translation = left_anchor - lorentz_matrix @ right_anchor
        coordinates = (lorentz_matrix @ right.coordinates.T).T + translation
        aligned = LorentzianSimplex(right.labels, coordinates)
        right_side = (
            minkowski_dot(left_normal, aligned.point(right_apex) - left_anchor)
            / normal_square
        )
        is_opposite = bool(left_side * right_side < 0.0)
        candidates.append(
            (
                normal_sign,
                lorentz_matrix,
                translation,
                aligned,
                right_side,
                is_opposite,
            )
        )
    selected = next(
        candidate for candidate in candidates if candidate[-1] == opposite_sides
    )
    (
        normal_sign,
        lorentz_matrix,
        translation,
        aligned,
        right_side,
        is_opposite,
    ) = selected
    shared_residual = max(
        float(np.linalg.norm(left.point(label) - aligned.point(label)))
        for label in shared
    )
    metric_residual = float(
        np.linalg.norm(
            lorentz_matrix.T @ MINKOWSKI_METRIC @ lorentz_matrix
            - MINKOWSKI_METRIC
        )
    )
    bivector_residual = max(
        float(
            np.linalg.norm(
                left.triangle(triangle).bivector
                - aligned.triangle(triangle).bivector
            )
        )
        for triangle in combinations(shared, 3)
    )
    return aligned, SharedTetrahedronAlignment(
        lorentz_matrix=lorentz_matrix,
        translation=translation,
        normal_sign=normal_sign,
        determinant=float(np.linalg.det(lorentz_matrix)),
        metric_residual=metric_residual,
        shared_vertex_residual=shared_residual,
        shared_triangle_bivector_residual=bivector_residual,
        left_apex_side=float(left_side),
        right_apex_side=float(right_side),
        opposite_sides=is_opposite,
        orthochronous=bool(lorentz_matrix[0, 0] > 0.0),
    )


def reconstruct_glued_lorentzian_simplices(
    left_labels: Sequence[int],
    right_labels: Sequence[int],
    shared_tetrahedron: Sequence[int],
    left_edge_squares: Mapping[Edge, float],
    right_edge_squares: Mapping[Edge, float],
    *,
    left_orientation: int = 1,
    right_orientation: int = -1,
    tolerance: float = 1e-9,
    relative_tolerance: float = 1e-9,
    require_generic_boundary: bool = True,
    require_shared_timelike: bool = True,
) -> GluedLorentzianSimplexPair:
    """Reconstruct, constrain, and glue both Lorentzian four-simplices.

    Shape matching is imposed before any frame alignment. Failure of even one
    of the four triangle metrics raises ``ShapeMatchingError``. The accepted
    right simplex is then Poincare-aligned so the shared vertices coincide and
    the two apexes lie on opposite sides of the timelike tetrahedron.
    """

    left_labels = tuple(left_labels)
    right_labels = tuple(right_labels)
    shared = tuple(shared_tetrahedron)
    if len(shared) != 4 or len(set(shared)) != 4:
        raise ValueError("a gluing interface requires four distinct shared labels")
    if set(left_labels) & set(right_labels) != set(shared):
        raise ValueError(
            "the two four-simplices must intersect exactly in the declared "
            "shared tetrahedron"
        )
    left_result = reconstruct_lorentzian_simplex(
        left_labels,
        left_edge_squares,
        orientation=left_orientation,
        tolerance=tolerance,
        require_generic_boundary=require_generic_boundary,
    )
    right_result = reconstruct_lorentzian_simplex(
        right_labels,
        right_edge_squares,
        orientation=right_orientation,
        tolerance=tolerance,
        require_generic_boundary=require_generic_boundary,
    )
    shape_matching = compare_shared_tetrahedron_shape(
        left_result.simplex,
        right_result.simplex,
        shared,
        tolerance=tolerance,
        relative_tolerance=relative_tolerance,
    )
    shape_matching.require_match()

    if require_shared_timelike:
        causal_types = (
            left_result.simplex.facet_causal_character(shared, tolerance),
            right_result.simplex.facet_causal_character(shared, tolerance),
        )
        if causal_types != ("timelike", "timelike"):
            raise ValueError(
                "the common tetrahedron must be timelike on both reconstructed "
                f"simplices, got {causal_types}"
            )

    aligned_right, alignment = _align_right_simplex(
        left_result.simplex,
        right_result.simplex,
        shared,  # type: ignore[arg-type]
        opposite_sides=True,
    )
    return GluedLorentzianSimplexPair(
        left=left_result,
        right=replace(right_result, simplex=aligned_right),
        shared_tetrahedron=shared,  # type: ignore[arg-type]
        shape_matching=shape_matching,
        alignment=alignment,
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
