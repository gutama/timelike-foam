"""Spacetime tetrahedra across the three geometries in Clifford-Weyl algebra.

Conceptual layer
----------------
A nondegenerate tetrahedron in 4D Minkowski spacetime ``(+---)`` sits on a 3D
hyperplane whose intrinsic geometry belongs to one of three regimes controlled
by a real parameter ``kappa``:

* ``kappa > 0`` (elliptic / Euclidean): spacelike tetrahedron, intrinsic metric
  ``(-kappa, -1, -1)`` (inertia ``(0, 3, 0)``), timelike normal ``N^2 = +kappa``,
  stabilizer ``Spin(3) ~ SU(2)``;
* ``kappa = 0`` (parabolic / Galilean-Carrollian): null tetrahedron, intrinsic
  metric ``(0, -1, -1)`` (inertia ``(0, 2, 1)``), null normal ``N^2 = 0``
  paired with a Bargmann conjugate null partner ``n_-``, Lorentz stabilizer
  ``ISO(2)`` (with its spin double cover);
* ``kappa < 0`` (hyperbolic / Lorentzian): timelike tetrahedron, intrinsic
  metric ``(-kappa, -1, -1)`` (inertia ``(1, 2, 0)``), spacelike normal
  ``N^2 = +kappa``, stabilizer ``Spin^+(1, 2) ~ SU(1, 1)``.

All three share one smooth 4D embedding inside ``Cl(1,3)`` built from the
Bargmann Witt pair ``n_+/- = (e_0 +/- e_3) / sqrt(2)``:

    u_0(kappa) = (n_+ - kappa n_-) / sqrt(2),   u_1 = e_1,   u_2 = e_2,
    N(kappa)   = (n_+ + kappa n_-) / sqrt(2),

with ``u_0^2 = -kappa``, ``N^2 = +kappa``, and ``N . u_a = 0`` for every
``kappa in R``.

For every face ``f in {0, 1, 2, 3}`` with oriented simple area bivector
``B_f = F_{f,0} (u_1 ^ u_2) + F_{f,1} (u_2 ^ u_0) + F_{f,2} (u_0 ^ u_1)``:

* exact closure ``sum_f B_f = 0`` and normal orthogonality ``N(kappa) |_ B_f = 0``
  hold across all three geometries;
* the face-area quadratic form is literally the three-geometries form of
  ai.viXra:2611.0066:

      -B_f^2 = F_{f,0}^2 + kappa (F_{f,1}^2 + F_{f,2}^2) = Q_kappa(F_{f,0}, |F_{f,perp}|);

* the 3-volume trivector ``V_tau`` satisfies ``V_tau^2 = +kappa vol_coord^2``;
* at ``kappa = 0``, the transverse-null components ``(F_{f,1}, F_{f,2})`` drop
  out of ``B_f^2`` and are recovered by the Bargmann pairing
  ``sqrt(2) |n_- |_ B_f|``;
* the unified Clifford-Weyl algebra ``CW(E, B)`` (ai.viXra:2611.0071) realizes
  the stabilizer Lie algebra ``g_kappa`` simultaneously on bosonic Weyl phase
  space and fermionic Clifford vectors/spinors, alongside graded Gaussian
  positivity and bipartite graded reflection positivity on the 4-cycle
  ``0-1-3-2-0`` of the tetrahedral 1-skeleton (its edges ``(0, 3)`` and
  ``(1, 2)`` are omitted).

Evidence
--------
* Tier A (exact finite algebra): 4D embedding, signed-length reconstruction in
  all three inertias, face bivector closure, ``Q_kappa`` area identity,
  stabilizer rotors, Wick duality ``kappa <-> -kappa``, ``O(c^{-2})``
  contraction, ``CW(E, B)`` ``g_kappa`` / four-face closure algebras, and
  bipartite reflection positivity (Lieb's pi-flux rule on the tetrahedral
  4-cycle).
* Tier C (model-dependent): placing graph Dirac fermions and ``H(N)``-metric
  bosons on the tetrahedral 1-skeleton ``K_4`` with a chosen stabilizer link
  holonomy and focusing coupling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from math import isfinite, sqrt

import numpy as np
from scipy.linalg import expm

from .clifford_weyl import (
    CliffordWeylAlgebra,
    CWElement,
    GaussianPositivityReport,
    GeometryKind,
    GradedReflectionReport,
    OrthosymplecticData,
    PhaseSpaceKappa,
    classify_kappa,
    generalized_cos,
    generalized_sin,
    graded_reflection_gram,
    jordan_wigner_fermions,
    kappa_plane_matrix,
    wick_rotation_residual,
)
from .conventions import CHSeries, EvidenceTier, FaceCausalType
from .curvature import (
    dirac_fiber_metric,
    holonomy_metric_defect,
    spin_holonomy_obstruction,
    spin_plane_generator,
)
from .focusing import (
    FocusingResult,
    GradedWeight,
    covariant_laplacian,
    focusing_analysis,
    graded_weight,
    realified,
    vertex_potential,
)
from .geometry import CHFaceLabel, SharedTimelikeTetrahedron
from .hinge_star import spinor_vector_action
from .lorentz import (
    MINKOWSKI_METRIC,
    ONE,
    bivector_from_vectors,
    bivector_invariants,
    geometric_product,
    lorentz_from_versor,
    outer_product,
    vector_multivector,
)
from .matter_graph import MatterGraph
from .reconstruction import Edge, LorentzianSimplex

_INV_SQRT2 = 1.0 / sqrt(2.0)
_N_PLUS_REF = np.array([_INV_SQRT2, 0.0, 0.0, _INV_SQRT2], dtype=float)
_N_MINUS_REF = np.array([_INV_SQRT2, 0.0, 0.0, -_INV_SQRT2], dtype=float)


def _dot(left: np.ndarray, right: np.ndarray) -> float:
    return float(left @ MINKOWSKI_METRIC @ right)

# Oriented boundary faces of a 3-simplex (v0, v1, v2, v3):
# opposite vertex k gets sign (-1)^k so sum_k B_k = 0 identically.
_FACE_SPECS: tuple[tuple[int, tuple[int, int, int], int], ...] = (
    (0, (1, 2, 3), 1),
    (1, (0, 2, 3), -1),
    (2, (0, 1, 3), 1),
    (3, (0, 1, 2), -1),
)


class TetrahedronCausalType(str, Enum):
    """Causal geometry of a 3D tetrahedron embedded in ``(+---)`` spacetime."""

    SPACELIKE = "spacelike"
    NULL = "null"
    TIMELIKE = "timelike"


def causal_type_from_kappa(kappa: float, tolerance: float = 0.0) -> TetrahedronCausalType:
    """Map ``kappa`` to spacelike (>0), null (=0), or timelike (<0)."""

    kind = classify_kappa(kappa, tolerance=tolerance)
    if kind is GeometryKind.ELLIPTIC:
        return TetrahedronCausalType.SPACELIKE
    if kind is GeometryKind.HYPERBOLIC:
        return TetrahedronCausalType.TIMELIKE
    return TetrahedronCausalType.NULL


def _canonical_edge(left: int, right: int) -> Edge:
    if left == right:
        raise ValueError("an edge requires two distinct vertex labels")
    return (left, right) if left < right else (right, left)


def _left_contraction_vector_bivector(vector: np.ndarray, bivector: np.ndarray) -> np.ndarray:
    """Interior product ``v |_ B = 1/2 (v B - B v)`` in ``Cl(1,3)``."""

    v_mv = vector_multivector(vector.tolist())
    return 0.5 * (geometric_product(v_mv, bivector) - geometric_product(bivector, v_mv))


def _vector_from_multivector(multivector: np.ndarray) -> np.ndarray:
    return np.array([multivector[1 << idx] for idx in range(4)], dtype=float)


def _outward_face_normal(
    frame: TetrahedronFrame,
    coords_3d: np.ndarray,
    opposite: int,
    face: tuple[int, int, int],
) -> np.ndarray:
    """Spacetime vector normal to a face inside a nondegenerate tetrahedron, pointing outward.

    It is fixed by the geometry alone: orthogonal (in the induced metric) to the
    face, tangent to the hyperplane, and pointing away from the opposite vertex.
    Frame orientation, vertex order and mirror images do not change it.
    """

    i0, i1, i2 = face
    metric = frame.intrinsic_metric
    covector = np.cross(coords_3d[i1] - coords_3d[i0], coords_3d[i2] - coords_3d[i0])
    normal = np.linalg.solve(metric, covector)
    if (coords_3d[opposite] - coords_3d[i0]) @ metric @ normal > 0.0:
        normal = -normal
    return np.asarray(normal @ frame.tangent_basis, dtype=float)


# ---------------------------------------------------------------------------
# Three-geometries hyperplane frame in (+---) Minkowski space
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TetrahedronFrame:
    """Hyperplane frame ``(u_0(kappa), u_1, u_2; N(kappa))`` in ``(+---)``.

    Satisfies ``u_0^2 = -kappa``, ``u_1^2 = u_2^2 = -1``, ``N^2 = +kappa``,
    and ``N . u_a = 0`` for every real ``kappa``. The conjugate null vector
    ``conjugate_null`` equals ``Lambda n_-`` so that ``n_+ . n_- = 1`` and
    ``n_- . u_1 = n_- . u_2 = 0`` completes the Bargmann null pair at
    ``kappa = 0``.
    """

    kappa: float
    tangent_basis: np.ndarray
    normal: np.ndarray
    conjugate_null: np.ndarray
    origin: np.ndarray
    evidence: EvidenceTier = EvidenceTier.EXACT

    def __post_init__(self) -> None:
        classify_kappa(self.kappa)
        basis = np.array(self.tangent_basis, dtype=float, copy=True)
        normal = np.array(self.normal, dtype=float, copy=True)
        conj = np.array(self.conjugate_null, dtype=float, copy=True)
        origin = np.array(self.origin, dtype=float, copy=True)
        if basis.shape != (3, 4):
            raise ValueError("tangent_basis must have shape (3, 4)")
        if normal.shape != (4,) or conj.shape != (4,) or origin.shape != (4,):
            raise ValueError("normal, conjugate_null, and origin must have shape (4,)")
        if not all(np.all(np.isfinite(a)) for a in (basis, normal, conj, origin)):
            raise ValueError("frame coordinates must be finite")
        # Validate the full Witt frame rather than trusting a caller's kappa.
        vectors = np.vstack((basis, normal, conj))
        target = np.diag([-self.kappa, -1.0, -1.0, self.kappa, 0.0])
        target[0, 4] = target[4, 0] = _INV_SQRT2
        target[3, 4] = target[4, 3] = _INV_SQRT2
        pairing = vectors @ MINKOWSKI_METRIC @ vectors.T
        rounding_scale = np.abs(vectors) @ np.abs(vectors).T
        if np.any(np.abs(pairing - target) > 1e-8 * np.maximum(1.0, rounding_scale)):
            raise ValueError("frame does not satisfy the declared Minkowski/Witt pairings")
        for array in (basis, normal, conj, origin):
            array.setflags(write=False)
        object.__setattr__(self, "tangent_basis", basis)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "conjugate_null", conj)
        object.__setattr__(self, "origin", origin)

    @classmethod
    def canonical(
        cls,
        kappa: float,
        *,
        lorentz_matrix: np.ndarray | None = None,
        origin: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
    ) -> TetrahedronFrame:
        """Canonical ``kappa``-frame built from the Bargmann Witt pair ``n_+/-``."""

        u0 = _INV_SQRT2 * (_N_PLUS_REF - float(kappa) * _N_MINUS_REF)
        u1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
        u2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=float)
        normal = _INV_SQRT2 * (_N_PLUS_REF + float(kappa) * _N_MINUS_REF)
        conj = _N_MINUS_REF.copy()
        basis = np.vstack([u0, u1, u2])
        if lorentz_matrix is not None:
            lam = np.asarray(lorentz_matrix, dtype=float)
            if lam.shape != (4, 4) or not np.all(np.isfinite(lam)):
                raise ValueError("lorentz_matrix must be finite with shape (4, 4)")
            metric_err = float(np.linalg.norm(lam.T @ MINKOWSKI_METRIC @ lam - MINKOWSKI_METRIC))
            if metric_err > 1e-8:
                raise ValueError("lorentz_matrix does not preserve the (+---) Minkowski metric")
            basis = (lam @ basis.T).T
            normal = lam @ normal
            conj = lam @ conj
        return cls(
            kappa=float(kappa),
            tangent_basis=basis,
            normal=normal,
            conjugate_null=conj,
            origin=np.asarray(origin, dtype=float),
        )

    @property
    def geometry_kind(self) -> GeometryKind:
        return classify_kappa(self.kappa)

    @property
    def causal_type(self) -> TetrahedronCausalType:
        return causal_type_from_kappa(self.kappa)

    @property
    def intrinsic_metric(self) -> np.ndarray:
        """Induced ``3 x 3`` metric ``diag(-kappa, -1, -1)`` on the tangent basis."""

        return np.diag([-self.kappa, -1.0, -1.0])

    def metric_residual(self) -> float:
        """Deviation of ``tangent_basis @ eta @ tangent_basis.T`` from ``diag(-kappa, -1, -1)``."""

        induced = self.tangent_basis @ MINKOWSKI_METRIC @ self.tangent_basis.T
        norm_err = abs(_dot(self.normal, self.normal) - self.kappa)
        ortho_err = max(abs(_dot(self.normal, self.tangent_basis[a])) for a in range(3))
        return float(max(np.linalg.norm(induced - self.intrinsic_metric), norm_err, ortho_err))

    def bivector_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Oriented intrinsic ``Cl(1,3)`` bivector basis ``(u_1^u_2, u_2^u_0, u_0^u_1)``."""

        u0, u1, u2 = self.tangent_basis
        return (
            bivector_from_vectors(u1, u2),
            bivector_from_vectors(u2, u0),
            bivector_from_vectors(u0, u1),
        )

    def stabilizer_bivector(self, axis: str) -> np.ndarray:
        """Stabilizer generator bivector for ``axis in {'01', '02', '12'}``."""

        u0, u1, u2 = self.tangent_basis
        if axis == "01":
            return bivector_from_vectors(u0, u1)
        if axis == "02":
            return bivector_from_vectors(u0, u2)
        if axis == "12":
            return bivector_from_vectors(u1, u2)
        raise ValueError("axis must be one of '01', '02', or '12'")

    def stabilizer_rotor(self, axis: str, angle: float) -> np.ndarray:
        """Exact ``Cl(1,3)`` stabilizer versor ``R(theta) = exp(-theta B / 2)``."""

        biv = self.stabilizer_bivector(axis)
        plane_kappa = 1.0 if axis == "12" else self.kappa
        half = 0.5 * float(angle)
        c_val = float(generalized_cos(plane_kappa, half).real)
        s_val = float(generalized_sin(plane_kappa, half).real)
        return c_val * ONE - s_val * biv

    def stabilizer_dirac_lift(self, axis: str, angle: float) -> np.ndarray:
        """4x4 Dirac spinor lift ``U(theta) = exp(-theta Sigma_axis)`` matching ``stabilizer_rotor``."""

        u0, u1, u2 = self.tangent_basis
        if axis == "01":
            v1, v2 = u0, u1
        elif axis == "02":
            v1, v2 = u0, u2
        elif axis == "12":
            v1, v2 = u1, u2
        else:
            raise ValueError("axis must be one of '01', '02', or '12'")
        return np.asarray(expm(-float(angle) * spin_plane_generator(v1.tolist(), v2.tolist())), dtype=complex)

    def transform(self, lorentz_matrix: np.ndarray, translation: Sequence[float] = (0.0, 0.0, 0.0, 0.0)) -> TetrahedronFrame:
        """Apply a 4D Poincare transformation ``(Lambda, b)`` to this frame."""

        lam = np.asarray(lorentz_matrix, dtype=float)
        if lam.shape != (4, 4) or not np.all(np.isfinite(lam)):
            raise ValueError("lorentz_matrix must be finite with shape (4, 4)")
        metric_err = float(np.linalg.norm(lam.T @ MINKOWSKI_METRIC @ lam - MINKOWSKI_METRIC))
        if metric_err > 1e-8:
            raise ValueError("lorentz_matrix does not preserve the (+---) Minkowski metric")
        shift = np.asarray(translation, dtype=float)
        if shift.shape != (4,):
            raise ValueError("translation must have shape (4,)")
        return TetrahedronFrame(
            kappa=self.kappa,
            tangent_basis=(lam @ self.tangent_basis.T).T,
            normal=lam @ self.normal,
            conjugate_null=lam @ self.conjugate_null,
            origin=lam @ self.origin + shift,
        )


# ---------------------------------------------------------------------------
# Spacetime tetrahedron geometry across all three geometries
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TetrahedronFace:
    """One oriented triangular face of a spacetime tetrahedron."""

    index: int
    vertices: tuple[int, int, int]
    orientation_sign: int
    bivector: np.ndarray
    intrinsic_flux: np.ndarray
    bivector_square: float
    simplicity_residual: float
    normal_orthogonality_residual: float
    metric_area: float
    bargmann_null_area: float
    bivector_kind: str
    causal_type: FaceCausalType | None
    ch_series_hint: CHSeries | None
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class WickDualityReport:
    """Comparison of a ``kappa``-tetrahedron with its Wick-rotated ``(-kappa)`` partner.

    ``edge_wick_residual`` and ``face_wick_residual`` depend on the tetrahedron:
    they compare the partner's six edge squares and four face invariants
    ``-B_f^2`` with the original ``kappa`` forms continued to ``c_0 -> i c_0``.
    ``plane_wick_residual`` is the tetrahedron-independent plane identity
    ``D^{-1} M_kappa(theta) D = M_{-kappa}(i theta)`` at ``theta = 0.7``.
    """

    kappa: float
    partner_kappa: float
    original_causal_type: TetrahedronCausalType
    partner_causal_type: TetrahedronCausalType
    plane_wick_residual: float
    edge_wick_residual: float
    face_wick_residual: float
    fixed_point_at_zero: bool
    evidence: EvidenceTier = EvidenceTier.EXACT


def wick_continuation_residuals(
    original: SpacetimeTetrahedron,
    partner: SpacetimeTetrahedron,
) -> tuple[float, float]:
    """Edge and face residuals of ``partner`` against ``original`` continued by ``c_0 -> i c_0``.

    The ``kappa`` edge form ``-kappa dc_0^2 - dc_1^2 - dc_2^2`` and face form
    ``F_0^2 + kappa (F_1^2 + F_2^2)`` evaluated on Wick-continued coordinates
    must equal the partner's ``(-kappa)`` edge squares and ``-B_f^2``. These
    invariant checks do not establish uniqueness: in particular, metric
    data cannot distinguish different null heights when kappa=0.
    """

    if set(original.labels) != set(partner.labels):
        raise ValueError("Wick comparison requires the same vertex labels")
    continued = original.intrinsic_coordinates.astype(complex)
    continued[:, 0] *= 1j
    metric = original.frame.intrinsic_metric
    index = {label: position for position, label in enumerate(original.labels)}
    edge_residual = max(
        abs(
            (continued[index[b]] - continued[index[a]])
            @ metric
            @ (continued[index[b]] - continued[index[a]])
            - value
        )
        for (a, b), value in partner.edge_squares.items()
    )
    face_residual = 0.0
    partner_faces = {frozenset(f.vertices): f for f in partner.faces}
    for face in original.faces:
        partner_face = partner_faces[frozenset(face.vertices)]
        i0, i1, i2 = (index[label] for label in face.vertices)
        flux = 0.5 * face.orientation_sign * np.cross(
            continued[i1] - continued[i0], continued[i2] - continued[i0]
        )
        law = flux[0] ** 2 + original.kappa * (flux[1] ** 2 + flux[2] ** 2)
        face_residual = max(face_residual, abs(law + partner_face.bivector_square))
    return float(edge_residual), float(face_residual)


def _matrix_inertia(matrix: np.ndarray, tolerance: float) -> tuple[int, int, int]:
    eigenvalues = np.linalg.eigvalsh(np.asarray(matrix, dtype=float))
    scale = float(np.max(np.abs(eigenvalues)))
    if scale == 0.0:
        scale = 1.0
    threshold = tolerance * scale
    pos = int(np.count_nonzero(eigenvalues > threshold))
    neg = int(np.count_nonzero(eigenvalues < -threshold))
    zero = len(eigenvalues) - pos - neg
    return pos, neg, zero


@dataclass(frozen=True)
class SpacetimeTetrahedron:
    """A 3-simplex embedded in 4D Minkowski space across all three geometries."""

    labels: tuple[int, int, int, int]
    frame: TetrahedronFrame
    intrinsic_coordinates: np.ndarray
    spacetime_coordinates: np.ndarray
    edge_gram: np.ndarray
    edge_gram_inertia: tuple[int, int, int]
    faces: tuple[TetrahedronFace, TetrahedronFace, TetrahedronFace, TetrahedronFace]
    volume_trivector: np.ndarray
    volume_trivector_square: float
    coordinate_volume: float
    metric_three_volume: float
    bargmann_three_volume: float
    closure_residual: float
    intrinsic_flux_closure_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def kappa(self) -> float:
        return self.frame.kappa

    @property
    def geometry_kind(self) -> GeometryKind:
        return self.frame.geometry_kind

    @property
    def causal_type(self) -> TetrahedronCausalType:
        return self.frame.causal_type

    @property
    def coordinate_map(self) -> dict[int, np.ndarray]:
        return {label: self.spacetime_coordinates[idx] for idx, label in enumerate(self.labels)}

    @property
    def edge_squares(self) -> dict[Edge, float]:
        points = dict(zip(self.labels, self.intrinsic_coordinates, strict=True))
        metric = self.frame.intrinsic_metric
        return {
            _canonical_edge(left, right): float((points[right] - points[left]) @ metric @ (points[right] - points[left]))
            for left, right in combinations(self.labels, 2)
        }

    @classmethod
    def from_intrinsic_coordinates(
        cls,
        coordinates_3d: Sequence[Sequence[float]] | np.ndarray,
        kappa: float,
        *,
        labels: tuple[int, int, int, int] = (0, 1, 2, 3),
        frame: TetrahedronFrame | None = None,
        tolerance: float = 1e-10,
    ) -> SpacetimeTetrahedron:
        """Build a spacetime tetrahedron from intrinsic 3D coordinates and ``kappa``."""

        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        classify_kappa(kappa)
        coords = np.array(coordinates_3d, dtype=float, copy=True)
        if coords.shape != (4, 3) or not np.all(np.isfinite(coords)):
            raise ValueError("intrinsic coordinates must be finite with shape (4, 3)")
        if len(labels) != 4 or len(set(labels)) != 4:
            raise ValueError("a tetrahedron requires four distinct vertex labels")
        coord_edges = coords[1:] - coords[0]
        coord_vol = float(np.linalg.det(coord_edges) / 6.0)
        edge_scale = float(np.linalg.norm(coord_edges))
        if edge_scale == 0.0 or abs(coord_vol) <= tolerance * (edge_scale**3):
            raise ValueError("the four intrinsic vertices are affinely degenerate")

        active_frame = TetrahedronFrame.canonical(kappa) if frame is None else frame
        if active_frame.kappa != float(kappa):
            raise ValueError("supplied frame kappa does not match requested kappa")
        spacetime = active_frame.origin + coords @ active_frame.tangent_basis
        return cls._assemble(labels, active_frame, coords, spacetime, tolerance=tolerance)

    @classmethod
    def _assemble(
        cls,
        labels: tuple[int, int, int, int],
        frame: TetrahedronFrame,
        coords_3d: np.ndarray,
        spacetime: np.ndarray,
        *,
        tolerance: float = 1e-10,
    ) -> SpacetimeTetrahedron:
        edges_4d = spacetime[1:] - spacetime[0]
        coord_edges = coords_3d[1:] - coords_3d[0]
        # Sylvester's law of inertia: a nonsingular intrinsic edge matrix is
        # congruent to diag(-kappa,-1,-1). Do not reclassify a known small
        # nonzero kappa as exactly null using a numerical eigenvalue cutoff.
        edge_gram = coord_edges @ frame.intrinsic_metric @ coord_edges.T
        inertia = (0, 3, 0) if frame.kappa > 0 else (1, 2, 0) if frame.kappa < 0 else (0, 2, 1)
        coord_vol = float(np.linalg.det(coord_edges) / 6.0)
        embedded_edges = coord_edges @ frame.tangent_basis
        if np.linalg.norm(edges_4d - embedded_edges) > max(tolerance, 1e-14) * max(
            np.linalg.norm(edges_4d), np.linalg.norm(embedded_edges)
        ):
            raise ValueError("spacetime vertices do not agree with the intrinsic frame")

        v_edge_1 = vector_multivector(edges_4d[0])
        v_edge_2 = vector_multivector(edges_4d[1])
        v_edge_3 = vector_multivector(edges_4d[2])
        vol_trivector = (1.0 / 6.0) * outer_product(outer_product(v_edge_1, v_edge_2), v_edge_3)
        # Evaluate scalar invariants in the intrinsic basis to avoid subtracting
        # nearly equal timelike/spacelike ambient components near kappa=0.
        vol_sq = float(frame.kappa * coord_vol**2)

        faces_list: list[TetrahedronFace] = []
        bivector_sum = np.zeros(16, dtype=float)
        flux_sum = np.zeros(3, dtype=float)
        for face_idx, (i0, i1, i2), sign in _FACE_SPECS:
            tri_labels = (labels[i0], labels[i1], labels[i2])
            d1_4d = spacetime[i1] - spacetime[i0]
            d2_4d = spacetime[i2] - spacetime[i0]
            biv = 0.5 * float(sign) * bivector_from_vectors(d1_4d, d2_4d)
            d1_3d = coords_3d[i1] - coords_3d[i0]
            d2_3d = coords_3d[i2] - coords_3d[i0]
            flux = 0.5 * float(sign) * np.cross(d1_3d, d2_3d)
            bivector_sum += biv
            flux_sum += flux

            _, biv_pseudo = bivector_invariants(biv)
            q_transverse = float(flux[0]**2)
            q_longitudinal = float(frame.kappa * (flux[1]**2 + flux[2]**2))
            biv_sq = -(q_transverse + q_longitudinal)
            # Relative tolerance on potentially cancelling terms, rather than
            # a frame-dependent ambient Euclidean norm. At kappa=0 allow
            # roundoff in the transverse projection of a null face.
            biv_scale = max(abs(q_transverse), abs(q_longitudinal))
            if frame.kappa == 0:
                biv_scale = float(np.dot(flux, flux))
            biv_tol = tolerance * biv_scale if biv_scale > 0.0 else tolerance
            # In (+---): spacelike triangle has B^2 < 0 (elliptic), timelike has B^2 > 0 (hyperbolic)
            if biv_sq < -biv_tol:
                face_causal: FaceCausalType | None = FaceCausalType.SPACELIKE
                biv_kind = "elliptic"
            elif biv_sq > biv_tol:
                face_causal = FaceCausalType.TIMELIKE
                biv_kind = "hyperbolic"
            else:
                face_causal = None
                biv_kind = "parabolic"

            ch_hint: CHSeries | None = None
            if frame.causal_type is TetrahedronCausalType.TIMELIKE:
                if face_causal is FaceCausalType.SPACELIKE:
                    ch_hint = (
                        CHSeries.DISCRETE_PLUS
                        if _outward_face_normal(frame, coords_3d, face_idx, (i0, i1, i2))[0] > 0.0
                        else CHSeries.DISCRETE_MINUS
                    )
                elif face_causal is FaceCausalType.TIMELIKE:
                    ch_hint = CHSeries.CONTINUOUS

            normal_contraction = _left_contraction_vector_bivector(frame.normal, biv)
            bargmann_contraction = _vector_from_multivector(
                _left_contraction_vector_bivector(frame.conjugate_null, biv)
            )
            bargmann_sq = _dot(bargmann_contraction, bargmann_contraction)
            # For null faces n_- |_ B is purely transverse spacelike with norm |F_perp| / sqrt(2)
            bargmann_area = float(sqrt(2.0 * max(0.0, -bargmann_sq)))

            faces_list.append(
                TetrahedronFace(
                    index=face_idx,
                    vertices=tri_labels,
                    orientation_sign=sign,
                    bivector=biv,
                    intrinsic_flux=flux,
                    bivector_square=float(biv_sq),
                    simplicity_residual=float(abs(biv_pseudo)),
                    normal_orthogonality_residual=float(np.linalg.norm(normal_contraction)),
                    metric_area=float(sqrt(abs(biv_sq))),
                    bargmann_null_area=bargmann_area,
                    bivector_kind=biv_kind,
                    causal_type=face_causal,
                    ch_series_hint=ch_hint,
                )
            )

        f0, f1, f2, f3 = faces_list
        return cls(
            labels=labels,
            frame=frame,
            intrinsic_coordinates=coords_3d,
            spacetime_coordinates=spacetime,
            edge_gram=edge_gram,
            edge_gram_inertia=inertia,
            faces=(f0, f1, f2, f3),
            volume_trivector=vol_trivector,
            volume_trivector_square=vol_sq,
            coordinate_volume=coord_vol,
            metric_three_volume=float(sqrt(abs(vol_sq))),
            bargmann_three_volume=float(abs(coord_vol)),
            closure_residual=float(np.linalg.norm(bivector_sum)),
            intrinsic_flux_closure_residual=float(np.linalg.norm(flux_sum)),
        )

    @classmethod
    def from_edge_squares(
        cls,
        labels: tuple[int, int, int, int],
        edge_squares: Mapping[Edge, float],
        *,
        null_heights: Sequence[float] | None = None,
        orientation: int = 1,
        tolerance: float = 1e-10,
    ) -> SpacetimeTetrahedron:
        """Reconstruct a spacetime tetrahedron from six signed squared edge lengths.

        Admits all three causal inertias in ``(+---)``:

        * ``(0, 3, 0)`` -> spacelike (``kappa = +1``);
        * ``(1, 2, 0)`` -> timelike (``kappa = -1``);
        * ``(0, 2, 1)`` -> null (``kappa = 0``), where edge lengths alone fix
          only the transverse Euclidean triangle; ``null_heights`` supplies the
          Bargmann conjugate null coordinates ``sqrt(2) (n_- . X_v)`` needed to
          lift the degenerate direction (ai.viXra:2611.0066, Corollary 3.2).
        """

        if len(labels) != 4 or len(set(labels)) != 4:
            raise ValueError("a tetrahedron requires four distinct vertex labels")
        if orientation not in (-1, 1):
            raise ValueError("orientation must be +1 or -1")
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        expected = {_canonical_edge(*edge) for edge in combinations(labels, 2)}
        normalized: dict[Edge, float] = {}
        for raw_edge, raw_val in edge_squares.items():
            edge = _canonical_edge(*raw_edge)
            if edge in normalized:
                raise ValueError(f"duplicate squared length for edge {edge}")
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError(f"non-finite squared length on edge {edge}")
            normalized[edge] = val
        if set(normalized) != expected:
            raise ValueError("edge_squares must specify exactly the six tetrahedral edges")

        base = labels[0]
        others = labels[1:]

        def sq(a: int, b: int) -> float:
            return 0.0 if a == b else normalized[_canonical_edge(a, b)]

        gram = np.array(
            [[0.5 * (sq(base, i) + sq(base, j) - sq(i, j)) for j in others] for i in others],
            dtype=float,
        )
        inertia = _matrix_inertia(gram, tolerance)
        eigenvalues, eigenvectors = np.linalg.eigh(gram)

        if inertia == (0, 3, 0):
            kappa = 1.0
            edge_mat = eigenvectors @ np.diag(np.sqrt(np.abs(eigenvalues)))
            if np.sign(np.linalg.det(edge_mat)) != orientation:
                edge_mat[:, -1] *= -1.0
            coords_3d = np.vstack([np.zeros(3), edge_mat])
        elif inertia == (1, 2, 0):
            kappa = -1.0
            pos_idx = int(np.flatnonzero(eigenvalues > 0.0)[0])
            neg_indices = [int(idx) for idx in np.flatnonzero(eigenvalues < 0.0)]
            order = [pos_idx, *neg_indices]
            edge_mat = eigenvectors[:, order] @ np.diag(np.sqrt(np.abs(eigenvalues[order])))
            if np.sign(np.linalg.det(edge_mat)) != orientation:
                edge_mat[:, -1] *= -1.0
            coords_3d = np.vstack([np.zeros(3), edge_mat])
        elif inertia == (0, 2, 1):
            kappa = 0.0
            scale = float(np.max(np.abs(eigenvalues)))
            if scale == 0.0:
                scale = 1.0
            neg_indices = [int(idx) for idx in np.flatnonzero(eigenvalues < -tolerance * scale)]
            zero_indices = [int(idx) for idx in range(3) if idx not in neg_indices]
            if len(neg_indices) != 2 or len(zero_indices) != 1:
                raise ValueError("failed to separate null and transverse eigenspaces")
            transverse = eigenvectors[:, neg_indices] @ np.diag(np.sqrt(np.abs(eigenvalues[neg_indices])))
            if null_heights is None:
                # Choose heights orthogonal to the transverse span so coordinate volume is nonzero.
                z_vec = eigenvectors[:, zero_indices[0]]
                heights_rel = z_vec / max(1e-12, float(np.linalg.norm(z_vec)))
                heights = np.concatenate(([0.0], heights_rel))
            else:
                heights = np.asarray(null_heights, dtype=float)
                if heights.shape != (4,):
                    raise ValueError("null_heights must have shape (4,)")
            coords_3d = np.column_stack([heights, np.vstack([np.zeros(2), transverse])])
            if np.sign(np.linalg.det(coords_3d[1:] - coords_3d[0])) != orientation:
                coords_3d[:, 2] *= -1.0
        else:
            raise ValueError(
                f"edge Gram inertia {inertia} does not embed in (+---) Minkowski space; "
                "expected (0,3,0), (1,2,0), or (0,2,1)"
            )

        tet = cls.from_intrinsic_coordinates(coords_3d, kappa=kappa, labels=labels, tolerance=tolerance)
        edge_scale = max(abs(v) for v in normalized.values())
        if edge_scale == 0.0:
            edge_scale = 1.0
        max_err = max(abs(tet.edge_squares[e] - v) for e, v in normalized.items())
        if max_err > 50.0 * tolerance * edge_scale:
            raise RuntimeError(f"tetrahedron reconstruction violated edge lengths (err={max_err:.3e})")
        return tet

    @classmethod
    def from_simplex_facet(
        cls,
        simplex: LorentzianSimplex,
        facet: Sequence[int],
        *,
        tolerance: float = 1e-10,
    ) -> SpacetimeTetrahedron:
        """Extract any spacelike, timelike, or null tetrahedral facet of a ``LorentzianSimplex``."""

        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        facet_tuple = tuple(int(v) for v in facet)
        if len(facet_tuple) != 4 or len(set(facet_tuple)) != 4:
            raise ValueError("a tetrahedral facet requires four distinct labels")
        if not set(facet_tuple).issubset(simplex.labels):
            raise ValueError("facet labels must belong to the simplex")
        points = np.vstack([simplex.point(label) for label in facet_tuple])
        origin = points[0]
        edges = points[1:] - origin
        gram = edges @ MINKOWSKI_METRIC @ edges.T
        inertia = _matrix_inertia(gram, tolerance)
        eigenvalues, eigenvectors = np.linalg.eigh(gram)

        if inertia == (0, 3, 0):
            kappa = 1.0
            basis = np.vstack(
                [(eigenvectors[:, idx] @ edges) / sqrt(-eigenvalues[idx]) for idx in range(3)]
            )
            _, _, vh = np.linalg.svd(edges @ MINKOWSKI_METRIC)
            normal = vh[-1]
            normal = normal / sqrt(_dot(normal, normal))
            if normal[0] < 0.0:
                normal = -normal
            u0, u1, u2 = basis
            n_minus = _INV_SQRT2 * (normal - u0)
            coords_3d = np.array(
                [[-_dot(p - origin, u0), -_dot(p - origin, u1), -_dot(p - origin, u2)] for p in points],
                dtype=float,
            )
        elif inertia == (1, 2, 0):
            kappa = -1.0
            pos_idx = int(np.flatnonzero(eigenvalues > 0.0)[0])
            neg_indices = [int(idx) for idx in np.flatnonzero(eigenvalues < 0.0)]
            u0 = (eigenvectors[:, pos_idx] @ edges) / sqrt(eigenvalues[pos_idx])
            if u0[0] < 0.0:
                u0 = -u0
            u1 = (eigenvectors[:, neg_indices[0]] @ edges) / sqrt(-eigenvalues[neg_indices[0]])
            u2 = (eigenvectors[:, neg_indices[1]] @ edges) / sqrt(-eigenvalues[neg_indices[1]])
            basis = np.vstack([u0, u1, u2])
            _, _, vh = np.linalg.svd(edges @ MINKOWSKI_METRIC)
            normal = vh[-1]
            normal = normal / sqrt(-_dot(normal, normal))
            n_minus = _INV_SQRT2 * (u0 - normal)
            coords_3d = np.array(
                [[_dot(p - origin, u0), -_dot(p - origin, u1), -_dot(p - origin, u2)] for p in points],
                dtype=float,
            )
        elif inertia == (0, 2, 1):
            kappa = 0.0
            scale = float(np.max(np.abs(eigenvalues)))
            if scale == 0.0:
                scale = 1.0
            neg_indices = [int(idx) for idx in np.flatnonzero(eigenvalues < -tolerance * scale)]
            zero_idx = next(idx for idx in range(3) if idx not in neg_indices)
            null_raw = eigenvectors[:, zero_idx] @ edges
            null_norm = float(np.linalg.norm(null_raw))
            if null_norm == 0.0 or abs(null_raw[0]) < 1e-14 * null_norm:
                raise ValueError("degenerate zero-time null direction")
            if null_raw[0] < 0.0:
                null_raw = -null_raw
            n_plus = _INV_SQRT2 * (null_raw / null_raw[0])
            n_minus = np.array([n_plus[0], -n_plus[1], -n_plus[2], -n_plus[3]], dtype=float)
            # Project transverse basis orthogonal to both n_+ and n_-
            raw_u1 = (eigenvectors[:, neg_indices[0]] @ edges) / sqrt(-eigenvalues[neg_indices[0]])
            raw_u2 = (eigenvectors[:, neg_indices[1]] @ edges) / sqrt(-eigenvalues[neg_indices[1]])
            u1 = raw_u1 - _dot(raw_u1, n_minus) * n_plus
            u2 = raw_u2 - _dot(raw_u2, n_minus) * n_plus
            u0 = _INV_SQRT2 * n_plus
            normal = u0.copy()
            basis = np.vstack([u0, u1, u2])
            coords_3d = np.array(
                [
                    [
                        sqrt(2.0) * _dot(p - origin, n_minus),
                        -_dot(p - origin, u1),
                        -_dot(p - origin, u2),
                    ]
                    for p in points
                ],
                dtype=float,
            )
        else:
            raise ValueError(f"unsupported facet Gram inertia {inertia}")

        frame = TetrahedronFrame(
            kappa=kappa,
            tangent_basis=basis,
            normal=normal,
            conjugate_null=n_minus,
            origin=origin,
        )
        return cls._assemble(
            (facet_tuple[0], facet_tuple[1], facet_tuple[2], facet_tuple[3]),
            frame,
            coords_3d,
            points,
            tolerance=tolerance,
        )

    def apply_stabilizer_rotor(self, axis: str, angle: float) -> SpacetimeTetrahedron:
        """Transform the tetrahedron by a ``Cl(1,3)`` stabilizer rotor ``R_kappa(theta)``."""

        versor = self.frame.stabilizer_rotor(axis, angle)
        lam = lorentz_from_versor(versor)
        transformed_points = (lam @ (self.spacetime_coordinates - self.frame.origin).T).T + self.frame.origin
        # Keep the same hyperplane frame (stabilizer preserves N(kappa) and tangent hyperplane)
        # while rotating/boosting/shearing the intrinsic coordinates inside the hyperplane.
        plane_kappa = 1.0 if axis == "12" else self.kappa
        mat = kappa_plane_matrix(plane_kappa, angle).real
        new_coords = self.intrinsic_coordinates.copy()
        if axis == "01":
            # (c1, c0) -> M_kappa(angle) (c1, c0)
            pair = np.column_stack([new_coords[:, 1], new_coords[:, 0]]) @ mat.T
            new_coords[:, 1], new_coords[:, 0] = pair[:, 0], pair[:, 1]
        elif axis == "02":
            pair = np.column_stack([new_coords[:, 2], new_coords[:, 0]]) @ mat.T
            new_coords[:, 2], new_coords[:, 0] = pair[:, 0], pair[:, 1]
        elif axis == "12":
            # B_12 = u_1 ^ u_2 rotates (c2, c1) by M_{+1}(angle)
            pair = np.column_stack([new_coords[:, 2], new_coords[:, 1]]) @ mat.T
            new_coords[:, 2], new_coords[:, 1] = pair[:, 0], pair[:, 1]
        else:
            raise ValueError("axis must be '01', '02', or '12'")
        return SpacetimeTetrahedron._assemble(
            self.labels,
            self.frame,
            new_coords,
            transformed_points,
        )

    def wick_partner(self) -> tuple[SpacetimeTetrahedron, WickDualityReport]:
        """Construct the Wick-dual ``(-kappa)``-tetrahedron on the same intrinsic coordinates.

        Exchanges spacelike (``kappa > 0``) and timelike (``kappa < 0``)
        tetrahedra while fixing the null tetrahedron (``kappa = 0``).
        """

        partner = SpacetimeTetrahedron.from_intrinsic_coordinates(
            self.intrinsic_coordinates,
            kappa=-self.kappa,
            labels=self.labels,
        )
        edge_residual, face_residual = wick_continuation_residuals(self, partner)
        report = WickDualityReport(
            kappa=self.kappa,
            partner_kappa=partner.kappa,
            original_causal_type=self.causal_type,
            partner_causal_type=partner.causal_type,
            plane_wick_residual=wick_rotation_residual(self.kappa, 0.7),
            edge_wick_residual=edge_residual,
            face_wick_residual=face_residual,
            fixed_point_at_zero=bool(self.kappa == 0.0),
        )
        return partner, report

    def to_shared_timelike_tetrahedron(
        self,
        *,
        gamma: float = 1.2,
        k_override: float | None = None,
        name: str = "tau_from_spacetime_tetrahedron",
    ) -> SharedTimelikeTetrahedron:
        """Bridge a timelike (``kappa < 0``) tetrahedron to ``SharedTimelikeTetrahedron``.

        Labels are quantized; each face keeps its geometric metric area.

        * Spacelike face: the half-integer ``k >= 3/2`` whose
          ``gamma sqrt(k(k-1))`` is closest to the area. ``k = 1`` is never
          produced, because it labels zero area.
        * Timelike face: ``s`` with ``gamma sqrt(s^2 + 1/4) = A`` exactly. An area
          below ``gamma/2`` has no principal-series label and raises; lower
          ``gamma``.

        ``area_formula_residuals()`` on the result reports the discrete
        quantization error face by face. ``k_override`` assigns one ``k`` to
        every spacelike face, as the paired backend requires. It ignores the
        geometry, and the residuals then measure the distance to the equal-area
        tetrahedron.
        """

        if self.causal_type is not TetrahedronCausalType.TIMELIKE:
            raise ValueError("SharedTimelikeTetrahedron requires a timelike (kappa < 0) tetrahedron")
        if gamma <= 0.0:
            raise ValueError("the Barbero-Immirzi parameter gamma must be positive")
        normal_norm = sqrt(-_dot(self.frame.normal, self.frame.normal))
        unit_normal = self.frame.normal / normal_norm
        face_labels: list[CHFaceLabel] = []
        for face in self.faces:
            if face.causal_type is FaceCausalType.SPACELIKE:
                series = face.ch_series_hint or CHSeries.DISCRETE_PLUS
                if k_override is not None:
                    k_val = float(k_override)
                else:
                    k_val = nearest_discrete_label(face.metric_area, gamma)
                face_labels.append(
                    CHFaceLabel(
                        causal_type=FaceCausalType.SPACELIKE,
                        series=series,
                        k=k_val,
                        area=face.metric_area,
                    )
                )
            elif face.causal_type is FaceCausalType.TIMELIKE:
                if face.metric_area < 0.5 * gamma:
                    raise ValueError(
                        f"timelike face area {face.metric_area:.6g} is below gamma/2 = {0.5 * gamma:.6g}; "
                        "it has no principal-series label (lower gamma)"
                    )
                raw_s = sqrt((face.metric_area / gamma) ** 2 - 0.25)
                face_labels.append(
                    CHFaceLabel.continuous(s=raw_s, gamma=gamma, area=face.metric_area)
                )
            else:
                raise ValueError("SharedTimelikeTetrahedron does not accept null faces")
        fl0, fl1, fl2, fl3 = face_labels
        return SharedTimelikeTetrahedron(
            normal=(float(unit_normal[0]), float(unit_normal[1]), float(unit_normal[2]), float(unit_normal[3])),
            faces=(fl0, fl1, fl2, fl3),
            gamma=gamma,
            name=name,
        )


def nearest_discrete_label(area: float, gamma: float) -> float:
    """Half-integer ``k >= 3/2`` minimizing ``|gamma sqrt(k(k-1)) - area|``."""

    if area <= 0.0 or gamma <= 0.0:
        raise ValueError("area and gamma must be positive")
    exact = 0.5 * (1.0 + sqrt(1.0 + 4.0 * (area / gamma) ** 2))
    candidates = {max(1.5, 0.5 * np.floor(2.0 * exact)), max(1.5, 0.5 * np.ceil(2.0 * exact))}
    return float(min(candidates, key=lambda k: abs(gamma * sqrt(k * (k - 1.0)) - area)))


def reference_spacetime_tetrahedron(
    kappa: float,
    *,
    labels: tuple[int, int, int, int] = (0, 1, 2, 3),
) -> SpacetimeTetrahedron:
    """Asymmetric nondegenerate reference tetrahedron smooth across all ``kappa``.

    At ``kappa = -1`` (timelike) this tetrahedron has one spacelike face
    (opposite vertex 3) and three timelike faces, while at ``kappa = +1`` all
    four faces are spacelike and at ``kappa = 0`` it has nondegenerate null and
    transverse structure.
    """

    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.45, 1.15, 0.10],
            [-0.25, 0.20, 1.25],
            [1.10, 0.55, 0.40],
        ],
        dtype=float,
    )
    return SpacetimeTetrahedron.from_intrinsic_coordinates(coords, kappa=kappa, labels=labels)


def paired_spacelike_face_timelike_tetrahedron(
    *,
    labels: tuple[int, int, int, int] = (1, 2, 3, 4),
) -> SpacetimeTetrahedron:
    """Timelike (``kappa = -1``) tetrahedron with four spacelike faces in ``(+,-,+,-)`` sheet balance.

    Its transverse ``(x, y)`` projection is a convex quadrilateral with small
    time slope so ``F_{f,0}^2 > F_{f,1}^2 + F_{f,2}^2`` on all four triangles
    and the oriented signs alternate ``(D+, D-, D+, D-)``, matching
    ``SharedTimelikeTetrahedron.paired_discrete``.
    """

    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.20, 1.00, 0.00],
            [0.02, 1.10, 1.05],
            [0.25, 0.05, 1.00],
        ],
        dtype=float,
    )
    return SpacetimeTetrahedron.from_intrinsic_coordinates(coords, kappa=-1.0, labels=labels)


# ---------------------------------------------------------------------------
# Contraction scan: kappa = +/- 1/c^2 -> 0 (null / Galilean tetrahedron)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractionPoint:
    speed_of_light: float
    kappa: float
    rotor_action_error: float
    bivector_square_error: float
    volume_square_error: float


@dataclass(frozen=True)
class ContractionScanReport:
    sign: int
    velocity: float
    points: tuple[ContractionPoint, ...]
    fitted_rotor_slope: float
    fitted_bivector_slope: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def scan_tetrahedron_contraction(
    speeds: Sequence[float] = (4.0, 8.0, 16.0, 32.0, 64.0),
    *,
    sign: int = -1,
    velocity: float = 0.6,
) -> ContractionScanReport:
    """Measure the ``O(c^{-2})`` contraction from ``kappa = sign / c^2`` to the null tetrahedron."""

    if sign not in (-1, 1):
        raise ValueError("sign must be -1 (Lorentzian -> null) or +1 (Euclidean -> null)")
    if not isfinite(velocity) or float(velocity) == 0.0:
        raise ValueError("velocity must be nonzero to fit a rotor contraction slope")
    speed_values = [float(c_val) for c_val in speeds]
    if any(not isfinite(c_val) or c_val <= 0.0 for c_val in speed_values):
        raise ValueError("speed_of_light must be positive")
    if len(set(speed_values)) < 2:
        raise ValueError("at least two distinct positive speeds are required to fit a slope")
    null_tet = reference_spacetime_tetrahedron(0.0)
    null_rotated = null_tet.apply_stabilizer_rotor("01", velocity)
    null_biv_sq = np.array([f.bivector_square for f in null_tet.faces])

    points: list[ContractionPoint] = []
    for c_float in speed_values:
        kappa = (float(sign) / c_float) / c_float
        if kappa == 0 or not isfinite(kappa):
            raise ValueError("speed produces an unrepresentable nonzero kappa")
        tet = reference_spacetime_tetrahedron(kappa)
        rotated = tet.apply_stabilizer_rotor("01", velocity)
        rotor_err = float(
            np.linalg.norm(rotated.intrinsic_coordinates - null_rotated.intrinsic_coordinates)
        )
        biv_sq = np.array([f.bivector_square for f in tet.faces])
        biv_err = float(np.linalg.norm(biv_sq - null_biv_sq))
        vol_err = float(abs(tet.volume_trivector_square - null_tet.volume_trivector_square))
        points.append(
            ContractionPoint(
                speed_of_light=c_float,
                kappa=kappa,
                rotor_action_error=rotor_err,
                bivector_square_error=biv_err,
                volume_square_error=vol_err,
            )
        )
    if any(pt.rotor_action_error <= 0 or pt.bivector_square_error <= 0 for pt in points):
        raise ValueError("contraction residuals reached numerical resolution; cannot fit a slope")
    log_c = np.log([pt.speed_of_light for pt in points])
    rotor_slope = float(np.polyfit(log_c, np.log([pt.rotor_action_error for pt in points]), 1)[0])
    biv_slope = float(np.polyfit(log_c, np.log([pt.bivector_square_error for pt in points]), 1)[0])
    return ContractionScanReport(
        sign=sign,
        velocity=float(velocity),
        points=tuple(points),
        fitted_rotor_slope=rotor_slope,
        fitted_bivector_slope=biv_slope,
    )


# ---------------------------------------------------------------------------
# Clifford-Weyl algebra realization CW_tet(kappa) on a spacetime tetrahedron
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TetrahedronCWAlgebra:
    """Unified bosonic-fermionic ``CW(E, B)`` stabilizer realization for geometry ``kappa``.

    * Bosonic Weyl sector: ``(q0, p0, q1, p1, q2, p2)`` with ``[q_a, p_b] = i delta_{ab}``
      and quadratic ``g_kappa`` generators ``L_3 = q_1 p_2 - q_2 p_1``,
      ``L_1 = q_0 p_1 - kappa q_1 p_0``, ``L_2 = q_0 p_2 - kappa q_2 p_0``.
    * Fermionic Clifford sector: intrinsic ``(u0, u1, u2)`` with metric
      ``diag(-kappa, -1, -1)`` (or nondegenerate 4D Bargmann/Minkowski
      ``(n+, n-, u1, u2)`` when ``include_bargmann_partner=True``) and spin
      generators ``S_3 = (i/2) u_1 u_2``, ``S_1 = (i/2) u_0 u_1``,
      ``S_2 = (i/2) u_0 u_2``.
    * Total generators ``J_a = L_a + S_a`` live in ``Q(S^2 E)`` and obey the
      exact ``g_kappa`` Lie algebra for all ``kappa in R``.
    """

    kappa: float
    include_bargmann_partner: bool
    algebra: CliffordWeylAlgebra
    weyl_generators: tuple[CWElement, CWElement, CWElement]
    clifford_generators: tuple[CWElement, CWElement, CWElement]
    total_generators: tuple[CWElement, CWElement, CWElement]
    weyl_casimir: CWElement
    clifford_normal: CWElement | None
    phase_space_mode: PhaseSpaceKappa
    evidence: EvidenceTier = EvidenceTier.EXACT

    @classmethod
    def create(cls, kappa: float, *, include_bargmann_partner: bool = False) -> TetrahedronCWAlgebra:
        k_val = float(kappa)
        boson_names = ("q0", "p0", "q1", "p1", "q2", "p2")
        sigma = np.zeros((6, 6), dtype=float)
        for mode in range(3):
            sigma[2 * mode, 2 * mode + 1] = 1.0
            sigma[2 * mode + 1, 2 * mode] = -1.0

        fermion_names: tuple[str, ...]
        if include_bargmann_partner:
            # Nondegenerate 4D Minkowski Cl(1,3) in Bargmann Witt basis (n+, n-, u1, u2):
            # {n+, n-} = 2, n+^2 = n-^2 = 0, u1^2 = u2^2 = -1, n+^* = n-, u_a^* = -u_a
            fermion_names = ("n+", "n-", "u1", "u2")
            eta = np.array(
                [
                    [0.0, 1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, -1.0],
                ],
                dtype=float,
            )
            f_star = np.array(
                [
                    [0.0, 1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, -1.0],
                ],
                dtype=complex,
            )
        else:
            fermion_names = ("u0", "u1", "u2")
            eta = np.diag([-k_val, -1.0, -1.0])
            # Match Hilbert star admissibility: self-adjoint if square > 0, anti-self-adjoint if square < 0
            u0_star = 1.0 if k_val < 0.0 else -1.0
            f_star = np.diag([u0_star, -1.0, -1.0]).astype(complex)

        data = OrthosymplecticData.from_blocks(
            boson_names=boson_names,
            symplectic=sigma,
            fermion_names=fermion_names,
            metric=eta,
            fermion_star=f_star,
        )
        algebra = CliffordWeylAlgebra(data)
        q0, p0, q1, p1, q2, p2 = (algebra.generator(name) for name in boson_names)
        if include_bargmann_partner:
            n_plus, n_minus, u1, u2 = (algebra.generator(name) for name in fermion_names)
            u0 = _INV_SQRT2 * (n_plus - k_val * n_minus)
            normal: CWElement | None = _INV_SQRT2 * (n_plus + k_val * n_minus)
        else:
            u0, u1, u2 = (algebra.generator(name) for name in fermion_names)
            normal = None

        l1 = q0 * p1 - k_val * (q1 * p0)
        l2 = q0 * p2 - k_val * (q2 * p0)
        l3 = q1 * p2 - q2 * p1
        s1 = 0.5j * (u0 * u1)
        s2 = 0.5j * (u0 * u2)
        s3 = 0.5j * (u1 * u2)
        j1, j2, j3 = l1 + s1, l2 + s2, l3 + s3
        casimir = k_val * (l3 * l3) + (l1 * l1) + (l2 * l2)
        return cls(
            kappa=k_val,
            include_bargmann_partner=include_bargmann_partner,
            algebra=algebra,
            weyl_generators=(l1, l2, l3),
            clifford_generators=(s1, s2, s3),
            total_generators=(j1, j2, j3),
            weyl_casimir=casimir,
            clifford_normal=normal,
            phase_space_mode=PhaseSpaceKappa.create(k_val),
        )

    def algebra_residuals(self) -> dict[str, float]:
        """Verify ``g_kappa`` relations on Weyl, Clifford, and total generators plus Casimir/normal."""

        alg = self.algebra
        k_val = self.kappa

        def triple_err(gens: tuple[CWElement, CWElement, CWElement]) -> float:
            g1, g2, g3 = gens
            r1 = (alg.graded_commutator(g3, g1) - 1j * g2).norm()
            r2 = (alg.graded_commutator(g3, g2) + 1j * g1).norm()
            r3 = (alg.graded_commutator(g1, g2) - 1j * k_val * g3).norm()
            return float(max(r1, r2, r3))

        l1, l2, l3 = self.weyl_generators
        s1, s2, s3 = self.clifford_generators
        casimir_err = max(
            alg.graded_commutator(self.weyl_casimir, gen).norm() for gen in (l1, l2, l3)
        )
        cross_err = max(
            alg.graded_commutator(l_op, s_op).norm()
            for l_op in (l1, l2, l3)
            for s_op in (s1, s2, s3)
        )
        results = {
            "weyl_g_kappa": triple_err(self.weyl_generators),
            "clifford_g_kappa": triple_err(self.clifford_generators),
            "total_g_kappa": triple_err(self.total_generators),
            "weyl_casimir": float(casimir_err),
            "boson_fermion_commute": float(cross_err),
        }
        if self.clifford_normal is not None:
            results["normal_stabilized"] = float(
                max(alg.graded_commutator(s_op, self.clifford_normal).norm() for s_op in (s1, s2, s3))
            )
            results["normal_square"] = float(
                abs((self.clifford_normal * self.clifford_normal - self.kappa).norm())
            )
        return results


@dataclass(frozen=True)
class TetrahedronFourFaceCW:
    """Four-face Weyl closure algebra on a spacetime tetrahedron for geometry ``kappa``."""

    kappa: float
    algebra: CliffordWeylAlgebra
    face_generators: tuple[tuple[CWElement, CWElement, CWElement], ...]
    total_closure: tuple[CWElement, CWElement, CWElement]
    evidence: EvidenceTier = EvidenceTier.EXACT

    @classmethod
    def create(cls, kappa: float) -> TetrahedronFourFaceCW:
        k_val = float(kappa)
        boson_names: list[str] = []
        sigma = np.zeros((24, 24), dtype=float)
        for face in range(4):
            for axis in range(3):
                idx = 2 * (3 * face + axis)
                boson_names.extend((f"q{face}_{axis}", f"p{face}_{axis}"))
                sigma[idx, idx + 1] = 1.0
                sigma[idx + 1, idx] = -1.0
        algebra = CliffordWeylAlgebra(
            OrthosymplecticData.from_blocks(boson_names=boson_names, symplectic=sigma)
        )
        faces: list[tuple[CWElement, CWElement, CWElement]] = []
        for face in range(4):
            q0 = algebra.generator(f"q{face}_0")
            p0 = algebra.generator(f"p{face}_0")
            q1 = algebra.generator(f"q{face}_1")
            p1 = algebra.generator(f"p{face}_1")
            q2 = algebra.generator(f"q{face}_2")
            p2 = algebra.generator(f"p{face}_2")
            faces.append((q0 * p1 - k_val * (q1 * p0), q0 * p2 - k_val * (q2 * p0), q1 * p2 - q2 * p1))
        g1 = sum((f[0] for f in faces), start=algebra.zero())
        g2 = sum((f[1] for f in faces), start=algebra.zero())
        g3 = sum((f[2] for f in faces), start=algebra.zero())
        return cls(
            kappa=k_val,
            algebra=algebra,
            face_generators=tuple(faces),
            total_closure=(g1, g2, g3),
        )

    def closure_algebra_residuals(self) -> dict[str, float]:
        """Verify ``g_kappa`` on total closure generators and commutativity between distinct faces."""

        alg = self.algebra
        g1, g2, g3 = self.total_closure
        k_val = self.kappa
        total_err = max(
            (alg.graded_commutator(g3, g1) - 1j * g2).norm(),
            (alg.graded_commutator(g3, g2) + 1j * g1).norm(),
            (alg.graded_commutator(g1, g2) - 1j * k_val * g3).norm(),
        )
        inter_face_err = max(
            alg.graded_commutator(self.face_generators[f1][a], self.face_generators[f2][b]).norm()
            for f1 in range(4)
            for f2 in range(f1 + 1, 4)
            for a in range(3)
            for b in range(3)
        )
        return {
            "total_closure_g_kappa": float(total_err),
            "inter_face_commute": float(inter_face_err),
        }


# ---------------------------------------------------------------------------
# Tetrahedral matter probe (K_4 Dirac + focusing) & bipartite reflection positivity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TetrahedronMatterProbe:
    """Fermion determinant, boson focusing, and holonomy detectors on tetrahedral ``K_4``."""

    causal_type: TetrahedronCausalType
    kappa: float
    axis: str
    holonomy_angle: float
    spin_holonomy: np.ndarray
    spin_lift_residual: float
    spectral_obstruction: complex
    metric_defect: float
    fermion_determinant: complex
    focusing: FocusingResult
    graded_weight: GradedWeight
    evidence: EvidenceTier = EvidenceTier.MODEL


def tetrahedron_matter_probe(
    tetrahedron: SpacetimeTetrahedron,
    *,
    axis: str = "01",
    holonomy_angle: float = 0.4,
    mass: float = 0.5,
    focusing_coupling: float = 0.05,
    observer: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
) -> TetrahedronMatterProbe:
    """Evaluate Dirac fermions and ``H(N)``-metric bosons on the tetrahedron's ``K_4`` 1-skeleton.

    Places the 4x4 Dirac spin lift ``U_kappa(theta)`` of the tetrahedron's
    stabilizer rotor on edge ``(labels[0], labels[3])`` while the remaining five
    edges carry identity transport. The matter placement and coupling are model
    choices (Tier C); the spin-lift vector match and holonomy identities are
    exact (Tier A).
    """

    versor = tetrahedron.frame.stabilizer_rotor(axis, holonomy_angle)
    lorentz_vec = lorentz_from_versor(versor)
    spin_hol = tetrahedron.frame.stabilizer_dirac_lift(axis, holonomy_angle)
    lift_residual = float(np.linalg.norm(spinor_vector_action(spin_hol) - lorentz_vec))

    vertices = tetrahedron.labels
    edges = tuple(combinations(vertices, 2))
    eye4 = np.eye(4, dtype=complex)
    links = tuple(spin_hol if edge == (vertices[0], vertices[3]) else eye4 for edge in edges)
    graph = MatterGraph(vertices=vertices, edges=edges, links=links, mass=mass, name="tetrahedron-K4")
    metric = dirac_fiber_metric(observer)
    laplacian = covariant_laplacian(vertices, edges, links, mass, fiber_metrics=[metric] * 4)
    # Mean face area as a positive model scale: the metric area of each non-null
    # face, and the Bargmann area |F_perp| only for a null face, whose metric
    # area vanishes.
    area_scale = sum(
        f.metric_area if f.causal_type is not None else f.bargmann_null_area for f in tetrahedron.faces
    ) / 4.0
    potential = vertex_potential([metric] * 4, [focusing_coupling * area_scale] * 4)
    focus = focusing_analysis(laplacian, potential)
    weight = graded_weight(graph.dirac_matrix, focus)
    return TetrahedronMatterProbe(
        causal_type=tetrahedron.causal_type,
        kappa=tetrahedron.kappa,
        axis=axis,
        holonomy_angle=float(holonomy_angle),
        spin_holonomy=spin_hol,
        spin_lift_residual=lift_residual,
        spectral_obstruction=spin_holonomy_obstruction(spin_hol),
        metric_defect=holonomy_metric_defect(spin_hol, metric),
        fermion_determinant=graph.determinant,
        focusing=focus,
        graded_weight=weight,
    )


def _particle_hole_reflection(
    operator: np.ndarray,
    *,
    f_ops: Sequence[np.ndarray],
    fdag_ops: Sequence[np.ndarray],
) -> np.ndarray:
    """Particle-hole reflection ``Theta`` of ai.viXra:2611.0071 §5.2 on the tetrahedral 4-cycle.

    Bipartition: ``Lambda_- = {0, 1}`` (colourings ``+1, -1``),
    ``Lambda_+ = {2, 3}``, involution ``0 <-> 2``, ``1 <-> 3``:
    * ``Theta(f_2) = -i (+1) f_0^dagger = -i f_0^dagger``
    * ``Theta(f_3) = -i (-1) f_1^dagger = +i f_1^dagger``
    * ``Theta(f_0) = +i (+1) f_2^dagger = +i f_2^dagger``
    * ``Theta(f_1) = +i (-1) f_3^dagger = -i f_3^dagger``.
    """

    # Build the unitary W implementing W conj(f_j) W^dagger = Theta(f_j).
    # Because f_j is real, W f_j W^dagger = alpha_j f_{theta(j)}^dagger.
    # On the vacuum |0>, f_j |0> = 0 => f_{theta(j)}^dagger W |0> = 0, so W |0> = |1,1,1,1>.
    dim = 16
    targets = (
        (2, 1j),   # Theta(f_0) = +i f_2^dagger
        (3, -1j),  # Theta(f_1) = -i f_3^dagger
        (0, -1j),  # Theta(f_2) = -i f_0^dagger
        (1, 1j),   # Theta(f_3) = +i f_1^dagger
    )
    vacuum = np.zeros(dim, dtype=complex)
    vacuum[0] = 1.0
    filled = fdag_ops[0] @ fdag_ops[1] @ fdag_ops[2] @ fdag_ops[3] @ vacuum

    unitary = np.zeros((dim, dim), dtype=complex)
    for state in range(dim):
        bits = [bit for bit in range(4) if (state >> (3 - bit)) & 1]
        ket = vacuum.copy()
        image = filled.copy()
        for bit in bits:
            ket = fdag_ops[bit] @ ket
            partner, phase = targets[bit]
            # Theta(f_bit^dagger) = (Theta(f_bit))^dagger = conj(phase) f_partner
            image = phase.conjugate() * (f_ops[partner] @ image)
        unitary += np.outer(image, ket.conj())
    return unitary @ np.asarray(operator, dtype=complex).conj() @ unitary.conj().T


def tetrahedron_bipartite_reflection(
    *,
    t_in_half: float = 1.0,
    t_cross_02: float = 1.0,
    t_cross_13: float = -1.0,
    density_coupling: float = 0.25,
    beta: float = 1.0,
    even_only: bool = False,
) -> GradedReflectionReport:
    """Test graded reflection positivity and Lieb's flux rule on the tetrahedral 4-cycle.

    The tetrahedral 1-skeleton ``K_4`` contains the reflection-symmetric 4-cycle
    ``0 - 1 - 3 - 2 - 0`` across the bipartition ``Lambda_- = {0, 1}`` and
    ``Lambda_+ = {2, 3}`` (with crossing edges ``(0, 2)`` and ``(1, 3)``; the
    non-reflection-paired edges ``(0, 3)`` and ``(1, 2)`` are omitted). Under
    the particle-hole reflection ``Theta(f_2) = f_0^dagger``,
    ``Theta(f_3) = -f_1^dagger``, the crossing-bond couplings in the canonical
    twisted form ``-i sum_alpha kappa_alpha Theta(B_alpha) B_alpha`` carry the
    signs ``(+t_cross_02, -t_cross_13)``:

    At beta=0 the trace has no hopping dependence. The routine is a finite
    Gram-matrix diagnostic at the supplied parameters, not a proof of
    reflection positivity for arbitrary Hamiltonians or temperatures.

    - Full ``A_+`` twisted reflection positivity (ai.viXra:2611.0071
      Proposition 5.5(iii)) requires ``t_cross_02 >= 0``, ``t_cross_13 <= 0``,
      and ``density_coupling >= 0``.
    - Flipping both crossing signs (``t_cross_02 <= 0``, ``t_cross_13 >= 0``,
      still ``pi`` flux) multiplies every odd sector entry by ``-1``: full
      ``A_+`` loses positivity, whereas the even subalgebra ``A_+^{0}``
      (``even_only=True``) remains reflection positive (Corollary 5.3).
    - Zero flux (``t_cross_02 * t_cross_13 > 0``) mixes the two crossing signs
      and violates reflection positivity already on the even subalgebra
      ``A_+^{0}`` (Proposition 5.6, Lieb's ``pi``-flux rule for a 4-cycle).
    """

    f_ops, fdag_ops = jordan_wigner_fermions(4)
    eye = np.eye(16, dtype=complex)
    densities = tuple(fdag_ops[idx] @ f_ops[idx] - 0.5 * eye for idx in range(4))

    def hop(a: int, b: int, coeff: float) -> np.ndarray:
        return -float(coeff) * (fdag_ops[a] @ f_ops[b] + fdag_ops[b] @ f_ops[a])

    hamiltonian = (
        hop(0, 1, t_in_half)
        + hop(2, 3, t_in_half)
        + hop(0, 2, t_cross_02)
        + hop(1, 3, t_cross_13)
        + float(density_coupling) * (densities[0] @ densities[2] + densities[1] @ densities[3])
    )
    # Monomial basis of A_+ (or A_+^{0} when even_only=True) from Majoranas of sites 2 and 3
    m_ops = [
        f_ops[2] + fdag_ops[2],
        -1j * (f_ops[2] - fdag_ops[2]),
        f_ops[3] + fdag_ops[3],
        -1j * (f_ops[3] - fdag_ops[3]),
    ]
    right_basis: list[tuple[np.ndarray, int]] = []
    reflected_basis: list[tuple[np.ndarray, int]] = []
    for mask in range(16):
        op = eye.copy()
        parity = 0
        for bit in range(4):
            if (mask >> bit) & 1:
                op = op @ m_ops[bit]
                parity ^= 1
        if even_only and parity == 1:
            continue
        right_basis.append((op, parity))
        reflected_basis.append((_particle_hole_reflection(op, f_ops=f_ops, fdag_ops=fdag_ops), parity))
    return graded_reflection_gram(hamiltonian, right_basis, reflected_basis, beta=beta)


def tetrahedron_gaussian_state(
    focusing_operator: np.ndarray,
    *,
    thermal_scale: float = 0.5,
    fermionic_skew: np.ndarray | None = None,
    tolerance: float = 1e-10,
) -> GaussianPositivityReport:
    """Bridge a focusing operator ``F`` and four-vertex Majoranas to ``CW(E, B)`` Theorem 3.5.

    Realifies a Hermitian nonsingular focusing operator ``F`` into a real
    symmetric ``2m x 2m`` matrix ``F_R``, forms the bosonic covariance
    ``V = thermal_scale * block_diag(F_R^{-1}, F_R)`` (with ``thermal_scale > 0``)
    in ``(q, p)`` canonical order, and pairs it with a four-vertex Majorana
    block ``Gamma_F = I + i M``. By Theorem 3.5 of ai.viXra:2611.0071, the
    resulting graded Wick functional is a positive state if and only if
    ``F > 0``, ``thermal_scale >= 1/2``, and ``||M|| <= 1``.

    The ``F > 0`` condition holds by construction, since ``F`` enters the
    covariance directly. This is a consistency demonstration of the graded
    Gaussian criterion, not independent evidence about focusing.
    """

    if not np.isfinite(thermal_scale) or thermal_scale <= 0.0:
        raise ValueError("thermal_scale must be a finite positive scalar")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be a finite non-negative scalar")

    f_mat = np.asarray(focusing_operator, dtype=complex)
    if f_mat.ndim != 2 or f_mat.shape[0] != f_mat.shape[1] or f_mat.shape[0] == 0:
        raise ValueError("focusing_operator must be a non-empty square matrix")
    if not np.all(np.isfinite(f_mat)):
        raise ValueError("focusing_operator must contain only finite entries")
    herm_err = float(np.max(np.abs(f_mat - f_mat.conj().T)))
    if herm_err > max(tolerance, 1e-12) * float(np.max(np.abs(f_mat))):
        raise ValueError(f"focusing_operator must be Hermitian (residual={herm_err:.3e})")

    f_real = realified(f_mat)
    f_sym = 0.5 * (f_real + f_real.T)
    eigs = np.linalg.eigvalsh(f_sym)
    max_abs = float(np.max(np.abs(eigs)))
    min_abs = float(np.min(np.abs(eigs)))
    if max_abs == 0.0 or min_abs <= max(tolerance, 1e-12) * max_abs:
        raise ValueError(
            "focusing_operator is singular (zero mode at critical coupling); "
            "covariance F^{-1} is undefined"
        )

    n_modes = f_sym.shape[0]
    f_inv = np.linalg.inv(f_sym)

    boson_names = tuple(f"q{i}" for i in range(n_modes)) + tuple(f"p{i}" for i in range(n_modes))
    eye_m = np.eye(n_modes, dtype=float)
    zeros_m = np.zeros((n_modes, n_modes), dtype=float)
    sigma = np.block([[zeros_m, eye_m], [-eye_m, zeros_m]])

    if fermionic_skew is None:
        m_skew = np.array(
            [
                [0.0, 0.4, 0.0, 0.0],
                [-0.4, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.6],
                [0.0, 0.0, -0.6, 0.0],
            ],
            dtype=float,
        )
    else:
        raw_skew = np.asarray(fermionic_skew)
        if np.any(np.imag(raw_skew) != 0):
            raise ValueError("fermionic_skew M must be real")
        m_skew = np.asarray(raw_skew.real, dtype=float)
        if m_skew.ndim != 2 or m_skew.shape[0] != m_skew.shape[1]:
            raise ValueError("fermionic_skew must be a square matrix")
        if not np.all(np.isfinite(m_skew)):
            raise ValueError("fermionic_skew must contain only finite entries")
        if float(np.linalg.norm(m_skew + m_skew.T)) > 1e-12 * max(1.0, float(np.linalg.norm(m_skew))):
            raise ValueError("fermionic_skew M must be real antisymmetric")
    n_maj = m_skew.shape[0]
    fermion_names = tuple(f"c{i}" for i in range(n_maj))

    data = OrthosymplecticData.from_blocks(
        boson_names=boson_names,
        symplectic=sigma,
        fermion_names=fermion_names,
        metric=np.eye(n_maj, dtype=float),
    )
    algebra = CliffordWeylAlgebra(data)

    v_bos = float(thermal_scale) * np.block([[f_inv, zeros_m], [zeros_m, f_sym]])
    gamma_bos = v_bos + 0.5j * sigma
    gamma_fer = np.eye(n_maj, dtype=complex) + 1j * m_skew
    dim = 2 * n_modes + n_maj
    gamma = np.zeros((dim, dim), dtype=complex)
    gamma[: 2 * n_modes, : 2 * n_modes] = gamma_bos
    gamma[2 * n_modes :, 2 * n_modes :] = gamma_fer
    return algebra.check_gaussian_positivity(gamma, tolerance=tolerance)

