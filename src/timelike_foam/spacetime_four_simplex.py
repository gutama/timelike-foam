"""Unified spacetime four-simplex across three geometries in ``Cl_kappa`` and ``CW(E, B)``.

Brings the four-simplex layer to full parity with ``SpacetimeTetrahedron`` across
all three 4D geometries parameterized by the causal curvature parameter ``kappa in R``
(kept distinct from any quantization or hypercomplex scalar in the Clifford-Weyl
manuscripts) with metric ``g_kappa = diag(-kappa, -1, -1, -1)``:

* ``kappa > 0`` (**Euclidean**, ``Cl(0,4)``, inertia ``(0,4,0)``, symmetry ``SO(4)``);
* ``kappa = 0`` (**Carroll-type degenerate null**, ``Cl(0,3,1)``, inertia ``(0,3,1)``,
  with transformations ``c_0 -> c_0 + v . x``; the 6-generator ``ISO(3)`` algebra
  generates the volume-preserving connected subgroup of the degenerate-metric
  stabilizer, excluding radical rescalings ``c_0 -> alpha c_0``, with a 5D Bargmann
  Witt lift into ``Cl(1,4)``);
* ``kappa < 0`` (**Lorentzian**, ``Cl(1,3)``, inertia ``(1,3,0)``, symmetry
  ``SO^+(1,3)``; identical at ``kappa = -1`` to ``LorentzianSimplex`` in ``+---``).

Every ``SpacetimeFourSimplex`` carries all four simple-blade grades in the
16-component bitmask ``Cl_kappa(4)`` algebra (edges, 10 simple triangle
2-vectors ``B_t``, 5 oriented simple facet 3-vectors ``V_a``, and the oriented
4-volume blade ``W``), satisfying exact flat-face Fundamental Theorem of
Geometric Calculus (FTGC) identities ``sum_a V_a = 0`` (``f = 1``) and
``sum_a x_a ^ V_a = 4 W`` (``f = x``, translation-invariant even with null
facets), exact analytic 4D Euclidean and Lorentzian Schlafli identities
``sum_t A_t d(signed_angle_t) = 0``, signed-length reconstruction across all
three 4D inertias, Wick duality ``kappa <-> -kappa``, ``O(c^-2)`` contraction,
five-facet ``SpacetimeTetrahedron`` and coherent-intertwiner boundary extraction,
4D ``CW(E, B)`` ``g_kappa^(4)`` and five-facet closure algebras, and ``K_5``
Dirac/focusing/reflection-positivity probes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from math import pi, sqrt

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
    kappa_plane_matrix,
    wick_rotation_residual,
)
from .coherent_intertwiners import (
    TetrahedronCoherentReport,
    coherent_intertwiner_for_tetrahedron,
)
from .conventions import EvidenceTier, FaceCausalType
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
    vertex_potential,
)
from .hinge_star import spinor_vector_action
from .lorentz import (
    bivector_exp,
    bivector_from_vectors,
    lorentz_from_versor,
)
from .matter_graph import MatterGraph
from .reconstruction import (
    Edge,
    LorentzianSimplex,
    _canonical_edge,
    _edge_gram,
    _matrix_inertia,
    _normalized_edge_data,
)
from .spacetime_tetrahedron import (
    SpacetimeTetrahedron,
    TetrahedronCausalType,
    tetrahedron_bipartite_reflection,
    tetrahedron_gaussian_state,
)

_INV_SQRT2 = 1.0 / sqrt(2.0)
_FOUR_DIM = 16
_GRADES_4D = tuple(mask.bit_count() for mask in range(_FOUR_DIM))
_PLANES_4D: tuple[str, ...] = ("01", "02", "03", "12", "13", "23")
_PLANE_INDICES: dict[str, tuple[int, int]] = {
    "01": (0, 1),
    "02": (0, 2),
    "03": (0, 3),
    "12": (1, 2),
    "13": (1, 3),
    "23": (2, 3),
}


def _canonical_triangle(v0: int, v1: int, v2: int) -> tuple[int, int, int]:
    if len({v0, v1, v2}) != 3:
        raise ValueError("a triangle key requires three distinct vertex labels")
    a, b, c = sorted((v0, v1, v2))
    return (a, b, c)


class FourSimplexCausalType(Enum):
    """Three-geometry classification of a 4-simplex by exact sign of curvature ``kappa``."""

    EUCLIDEAN = "euclidean"
    GALILEAN_NULL = "galilean-null"
    LORENTZIAN = "lorentzian"


def four_simplex_causal_type_from_kappa(kappa: float, tolerance: float = 0.0) -> FourSimplexCausalType:
    """Classify 4D geometry by exact sign of ``kappa`` by default (matching ``classify_kappa``)."""

    kind = classify_kappa(float(kappa), tolerance=float(tolerance))
    if kind is GeometryKind.ELLIPTIC:
        return FourSimplexCausalType.EUCLIDEAN
    if kind is GeometryKind.HYPERBOLIC:
        return FourSimplexCausalType.LORENTZIAN
    return FourSimplexCausalType.GALILEAN_NULL


# ---------------------------------------------------------------------------
# 16-component Cl_kappa(4) blade algebra for g_kappa = diag(-kappa, -1, -1, -1)
# ---------------------------------------------------------------------------


def _metric_4d(kappa: float) -> np.ndarray:
    return np.diag([-float(kappa), -1.0, -1.0, -1.0])


def _blade_product_4d(left: int, right: int, metric_diag: tuple[float, float, float, float]) -> tuple[float, int]:
    result = left
    sign = 1.0
    bit = 0
    remainder = right
    while remainder:
        if remainder & 1:
            higher = (result & ~((1 << (bit + 1)) - 1)).bit_count()
            if higher & 1:
                sign = -sign
            if result & (1 << bit):
                result ^= 1 << bit
                sign *= metric_diag[bit]
            else:
                result |= 1 << bit
        remainder >>= 1
        bit += 1
    return sign, result


def _build_4d_product_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    outer_t = np.zeros((_FOUR_DIM, _FOUR_DIM, _FOUR_DIM), dtype=float)
    gp_const_t = np.zeros((_FOUR_DIM, _FOUR_DIM, _FOUR_DIM), dtype=float)
    gp_kappa_t = np.zeros((_FOUR_DIM, _FOUR_DIM, _FOUR_DIM), dtype=float)
    unit_diag = (1.0, 1.0, 1.0, 1.0)
    spatial_diag = (0.0, -1.0, -1.0, -1.0)
    neg_unit_diag = (-1.0, -1.0, -1.0, -1.0)
    for i in range(_FOUR_DIM):
        for j in range(_FOUR_DIM):
            if not (i & j):
                sgn, mask = _blade_product_4d(i, j, unit_diag)
                outer_t[i, mask, j] = sgn
            if (i & 1) and (j & 1):
                sgn, mask = _blade_product_4d(i, j, neg_unit_diag)
                gp_kappa_t[i, mask, j] = sgn
            else:
                sgn, mask = _blade_product_4d(i, j, spatial_diag)
                gp_const_t[i, mask, j] = sgn
    outer_2d = outer_t.reshape(_FOUR_DIM, _FOUR_DIM * _FOUR_DIM)
    gp_const_2d = gp_const_t.reshape(_FOUR_DIM, _FOUR_DIM * _FOUR_DIM)
    gp_kappa_2d = gp_kappa_t.reshape(_FOUR_DIM, _FOUR_DIM * _FOUR_DIM)
    rev_signs = np.array(
        [-1.0 if ((g * (g - 1) // 2) & 1) else 1.0 for g in _GRADES_4D],
        dtype=float,
    )
    grade_masks = tuple(
        np.array([1.0 if g == k else 0.0 for g in _GRADES_4D], dtype=float)
        for k in range(5)
    )
    for arr in (outer_2d, gp_const_2d, gp_kappa_2d, rev_signs, *grade_masks):
        arr.setflags(write=False)
    return outer_2d, gp_const_2d, gp_kappa_2d, rev_signs, grade_masks


(
    _OUTER_4D_TABLE,
    _GP_4D_CONST_TABLE,
    _GP_4D_KAPPA_TABLE,
    _REV_4D_SIGNS,
    _GRADE_4D_MASKS,
) = _build_4d_product_tables()


def _vec4_mv(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=float)
    if arr.shape != (4,):
        raise ValueError("4D vector must have length 4")
    mv = np.zeros(_FOUR_DIM, dtype=float)
    mv[1], mv[2], mv[4], mv[8] = arr[0], arr[1], arr[2], arr[3]
    return mv


def _outer_4d(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Metric-free exterior product on 16-component 4D multivectors."""

    return np.asarray((left @ _OUTER_4D_TABLE).reshape(_FOUR_DIM, _FOUR_DIM) @ right, dtype=float)


def _gp_4d(left: np.ndarray, right: np.ndarray, kappa: float) -> np.ndarray:
    """Geometric product in 4D ``Cl_kappa`` with ``g_kappa = diag(-kappa, -1, -1, -1)``."""

    mat = (left @ _GP_4D_CONST_TABLE) + float(kappa) * (left @ _GP_4D_KAPPA_TABLE)
    return np.asarray(mat.reshape(_FOUR_DIM, _FOUR_DIM) @ right, dtype=float)


def _rev_4d(mv: np.ndarray) -> np.ndarray:
    return np.asarray(mv, dtype=float) * _REV_4D_SIGNS


def _grade_4d(mv: np.ndarray, k: int) -> np.ndarray:
    if 0 <= k <= 4:
        return np.asarray(mv, dtype=float) * _GRADE_4D_MASKS[k]
    return np.zeros(_FOUR_DIM, dtype=float)


def _reversion_scalar_4d(left: np.ndarray, right: np.ndarray, kappa: float) -> float:
    """Khosravi-Taylor reversion scalar pairing ``<left ~right>_0`` in ``Cl_kappa(4)``."""

    return float(_gp_4d(left, _rev_4d(right), kappa)[0])


def _bargmann_norm_k_blade(blade: np.ndarray) -> float:
    """Euclidean norm of the ``e_0``-stripped (Bargmann ``n_- |_``) spatial contraction of a k-blade."""

    # Bit 0 corresponds to e_0 = n_+. Dropping bit 0 gives the spatial (k-1)-blade contracted with n_-.
    # In Cl(1,4) Witt pairing {n+, n-} = 2 with n-^2 = 0, |n- |_ (n+ ^ S)|_Euc = |S|_Euc.
    acc = 0.0
    for mask in np.flatnonzero(blade):
        if int(mask) & 1:
            acc += float(blade[mask]) ** 2
    return float(sqrt(acc))


# ---------------------------------------------------------------------------
# Four-simplex geometric records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FourSimplexTriangle:
    """Codimension-2 triangle (hinge) of a ``SpacetimeFourSimplex``."""

    vertices: tuple[int, int, int]
    bivector: np.ndarray
    reversion_norm: float
    metric_area: float
    bargmann_null_area: float
    simplicity_residual: float
    causal_type: FaceCausalType | None
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class FourSimplexFacet:
    """Oriented tetrahedral facet (simple 3-blade) of a ``SpacetimeFourSimplex``.

    ``outward_conormal`` is the unit-normalized affine conormal covector
    ``alpha_a in (R^4)*`` satisfying ``alpha_a(e_k) = 0`` on facet edges and
    ``alpha_a(x_opp - x_0) < 0`` (strictly ``GL(4)``-covariant). At ``kappa = 0``,
    a spacelike facet's ``outward_normal`` is the unique unit radical vector
    ``sgn(alpha_a(e_0)) e_0`` pointing to the outward affine side (Carroll-shear
    invariant), while a null facet's ``outward_normal`` is the spatial covector-dual
    vector ``(0, -alpha_1, -alpha_2, -alpha_3) / ||alpha_sp||``.
    """

    index: int
    opposite_vertex: int
    vertices: tuple[int, int, int, int]
    orientation_sign: int
    trivector: np.ndarray
    reversion_norm: float
    metric_three_volume: float
    bargmann_three_volume: float
    simplicity_residual: float
    gram_inertia: tuple[int, int, int]
    causal_type: TetrahedronCausalType
    outward_normal: np.ndarray | None
    outward_conormal: np.ndarray
    triangle_closure_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class FourSimplexHingeDihedral:
    """Dihedral angle between two tetrahedral facets meeting along a triangle hinge.

    For ``kind`` in ``{"elliptic", "spatial-elliptic"}``, ``value`` is the
    exterior (normal-to-normal) angle ``arccos(-g_ab)`` matching
    ``LorentzianSimplex.dihedral_angle``, and ``interior_angle`` equals
    ``pi - value = arccos(+g_ab)``.
    """

    hinge: tuple[int, int, int]
    left_facet_index: int
    right_facet_index: int
    hinge_causal_type: str
    kind: str
    value: float
    invariant_argument: float
    signed_schlafli_value: float | None
    wedge_sign: int | None
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def interior_angle(self) -> float | None:
        """Interior dihedral angle ``pi - value`` for elliptic/spatial-elliptic hinges."""

        if self.kind in ("elliptic", "spatial-elliptic"):
            return float(pi - self.value)
        return None


@dataclass(frozen=True)
class FourSimplexWickReport:
    """Wick duality residuals between ``kappa`` and ``-kappa`` four-simplices."""

    kappa: float
    partner_kappa: float
    original_causal_type: FourSimplexCausalType
    partner_causal_type: FourSimplexCausalType
    plane_wick_residual: float
    edge_wick_residual: float
    triangle_wick_residual: float
    facet_wick_residual: float
    fixed_point_at_zero: bool
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class FourSimplexSchlafliReport:
    """4D Schlafli identity ``sum_t A_t d(signed_angle_t) == 0`` across all ten hinges.

    ``analytic_residual`` and ``finite_difference_residual`` are absolute sums
    with units of area, so they scale as length squared under a change of
    coordinate units. ``residual_scale = sum_t |A_t d(signed_angle_t)|`` sets
    the size of the cancelling terms; ``relative_analytic_residual`` and
    ``relative_finite_difference_residual`` divide by it and are unit-free.
    """

    kappa: float
    analytic_residual: float
    finite_difference_residual: float | None
    hinge_contributions: dict[tuple[int, int, int], float]
    finite_difference_status: str = "complete"
    evidence: EvidenceTier = EvidenceTier.EXACT
    residual_scale: float = 0.0
    relative_analytic_residual: float = 0.0
    relative_finite_difference_residual: float | None = None


@dataclass(frozen=True)
class FourSimplexContractionPoint:
    """Single ``kappa = sign / c^2`` point in the 4D ``O(c^-2)`` contraction scan."""

    speed: float
    kappa: float
    rotor_residual: float
    bivector_residual: float
    trivector_residual: float


@dataclass(frozen=True)
class FourSimplexContractionReport:
    """``O(c^-2)`` contraction of a 4-simplex into the degenerate ``kappa = 0`` geometry."""

    sign: int
    points: tuple[FourSimplexContractionPoint, ...]
    fitted_rotor_slope: float
    fitted_bivector_slope: float
    fitted_trivector_slope: float
    evidence: EvidenceTier = EvidenceTier.EXACT


# ---------------------------------------------------------------------------
# Core SpacetimeFourSimplex
# ---------------------------------------------------------------------------


def _rotor_4d_matrix(kappa: float, plane: str, angle: float) -> np.ndarray:
    if plane not in _PLANE_INDICES:
        raise ValueError(f"plane must be one of {_PLANES_4D}")
    i0, i1 = _PLANE_INDICES[plane]
    plane_kappa = float(kappa) if i0 == 0 else 1.0
    m2 = kappa_plane_matrix(plane_kappa, float(angle)).real
    mat = np.eye(4, dtype=float)
    # Match spacetime_tetrahedron convention: (c_i1, c_i0) -> M_kappa(angle) (c_i1, c_i0)
    # so for kappa = 0, c_0 -> c_0 + angle * c_i1 and spatial coordinates stay fixed!
    mat[i1, i1] = m2[0, 0]
    mat[i1, i0] = m2[0, 1]
    mat[i0, i1] = m2[1, 0]
    mat[i0, i0] = m2[1, 1]
    return mat


def _facet_triangle_closure_residual(pts: np.ndarray) -> float:
    """Verify ``sum_{t in facet} B_t == 0`` for a 4-vertex facet."""

    face_specs = ((1, 2, 3, 1.0), (0, 2, 3, -1.0), (0, 1, 3, 1.0), (0, 1, 2, -1.0))
    total = np.zeros(_FOUR_DIM, dtype=float)
    for i0, i1, i2, sgn in face_specs:
        biv = 0.5 * sgn * _outer_4d(_vec4_mv(pts[i1] - pts[i0]), _vec4_mv(pts[i2] - pts[i0]))
        total += biv
    return float(np.linalg.norm(total))


@dataclass(frozen=True)
class SpacetimeFourSimplex:
    """Unified 4-simplex across Euclidean (``kappa>0``), null (``kappa=0``), and Lorentzian (``kappa<0``) geometries."""

    labels: tuple[int, int, int, int, int]
    kappa: float
    causal_type: FourSimplexCausalType
    coordinates: np.ndarray
    edge_gram: np.ndarray
    edge_gram_inertia: tuple[int, int, int]
    triangles: tuple[FourSimplexTriangle, ...]
    facets: tuple[FourSimplexFacet, ...]
    dihedrals: tuple[FourSimplexHingeDihedral, ...]
    four_volume_blade: np.ndarray
    oriented_four_volume: float
    metric_four_volume: float
    bargmann_four_volume: float
    facet_trivector_closure_residual: float
    max_facet_triangle_closure_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT

    @classmethod
    def from_coordinates(
        cls,
        coordinates: Sequence[Sequence[float]] | np.ndarray,
        *,
        kappa: float = -1.0,
        labels: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4),
        tolerance: float = 1e-10,
    ) -> SpacetimeFourSimplex:
        """Construct a nondegenerate 4-simplex in metric ``g_kappa = diag(-kappa, -1, -1, -1)``."""

        k_val = float(kappa)
        if not np.isfinite(k_val):
            raise ValueError("kappa must be finite")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        coords = np.asarray(coordinates, dtype=float)
        if coords.shape != (5, 4) or not np.all(np.isfinite(coords)):
            raise ValueError("a four-simplex requires finite coordinates with shape (5, 4)")
        if len(labels) != 5 or len(set(labels)) != 5:
            raise ValueError("a four-simplex requires five distinct labels")

        causal = four_simplex_causal_type_from_kappa(k_val)
        edge_mat = coords[1:] - coords[0]
        if k_val != 0.0:
            s_diag = np.array([sqrt(abs(k_val)), 1.0, 1.0, 1.0], dtype=float)
            eta_unit = np.diag([-1.0, -1.0, -1.0, -1.0] if k_val > 0.0 else [1.0, -1.0, -1.0, -1.0])
            hat_coords = coords * s_diag[None, :]
            rank_mat = edge_mat * s_diag[None, :]
        else:
            s_diag = np.ones(4, dtype=float)
            eta_unit = np.diag([0.0, -1.0, -1.0, -1.0])
            hat_coords = coords
            rank_mat = edge_mat

        sv = np.linalg.svd(rank_mat, compute_uv=False)
        if float(sv[0]) == 0.0 or float(sv[-1]) <= 1e-12 * float(sv[0]):
            raise ValueError("four-simplex coordinates are affinely degenerate")

        g_mat = _metric_4d(k_val)
        e_gram = rank_mat @ eta_unit @ rank_mat.T if k_val != 0.0 else edge_mat @ g_mat @ edge_mat.T
        # By Sylvester's law of inertia, a nonsingular 4x4 edge matrix has the exact
        # signature of g_kappa determined by the exact sign of kappa.
        if causal is FourSimplexCausalType.EUCLIDEAN:
            inertia = (0, 4, 0)
        elif causal is FourSimplexCausalType.LORENTZIAN:
            inertia = (1, 3, 0)
        else:
            inertia = (0, 3, 1)

        # 4-volume blade W = (1/24) e_01 ^ e_02 ^ e_03 ^ e_04
        w_blade = _vec4_mv(edge_mat[0])
        for row in edge_mat[1:]:
            w_blade = _outer_4d(w_blade, _vec4_mv(row))
        w_blade = w_blade / 24.0
        coord_vol = float(np.linalg.det(edge_mat) / 24.0)
        metric_vol4 = float(abs(np.linalg.det(rank_mat)) / 24.0) if k_val != 0.0 else 0.0

        # 10 triangles (hinges) with strictly scale-invariant causal classification
        tri_list: list[FourSimplexTriangle] = []
        tri_map: dict[tuple[int, int, int], FourSimplexTriangle] = {}
        for idx0, idx1, idx2 in combinations(range(5), 3):
            t_labels = (labels[idx0], labels[idx1], labels[idx2])
            d1 = coords[idx1] - coords[idx0]
            d2 = coords[idx2] - coords[idx0]
            biv = 0.5 * _outer_4d(_vec4_mv(d1), _vec4_mv(d2))
            spatial_sq = float(biv[6] ** 2 + biv[10] ** 2 + biv[12] ** 2)
            time_sq = float(biv[3] ** 2 + biv[5] ** 2 + biv[9] ** 2)
            rev_norm = spatial_sq + k_val * time_sq
            simp_res = float(np.linalg.norm(_grade_4d(_gp_4d(biv, biv, k_val), 4)))
            if k_val > 0.0:
                # Positive-definite (-g_kappa): every nondegenerate triangle has rev_norm > 0
                t_causal: FaceCausalType | None = FaceCausalType.SPACELIKE
            elif k_val < 0.0:
                # Lorentzian: compare |B_spatial|^2 - |kappa| |B_time|^2 against |B_spatial|^2 + |kappa| |B_time|^2
                metric_scale = spatial_sq + abs(k_val) * time_sq
                tol_tri = tolerance * metric_scale
                if rev_norm > tol_tri:
                    t_causal = FaceCausalType.SPACELIKE
                elif rev_norm < -tol_tri:
                    t_causal = FaceCausalType.TIMELIKE
                else:
                    t_causal = None
            else:
                # Carroll-type null metric g_0: rev_norm == spatial_sq, scale against total |B|^2
                tol_tri = tolerance * (spatial_sq + time_sq)
                t_causal = FaceCausalType.SPACELIKE if spatial_sq > tol_tri else None

            t_rec = FourSimplexTriangle(
                vertices=t_labels,
                bivector=biv,
                reversion_norm=rev_norm,
                metric_area=float(sqrt(abs(rev_norm))),
                bargmann_null_area=_bargmann_norm_k_blade(biv),
                simplicity_residual=simp_res,
                causal_type=t_causal,
            )
            tri_list.append(t_rec)
            tri_map[t_labels] = t_rec

        # 5 oriented tetrahedral facets
        facet_list: list[FourSimplexFacet] = []
        hat_normals: list[np.ndarray | None] = []
        tri_sum = np.zeros(_FOUR_DIM, dtype=float)
        for opp in range(5):
            f_idxs = tuple(i for i in range(5) if i != opp)
            f_labels = (labels[f_idxs[0]], labels[f_idxs[1]], labels[f_idxs[2]], labels[f_idxs[3]])
            sgn = -1 if opp % 2 == 1 else 1
            f_pts = coords[list(f_idxs)]
            fe = f_pts[1:] - f_pts[0]
            triv = (float(sgn) / 6.0) * _outer_4d(_outer_4d(_vec4_mv(fe[0]), _vec4_mv(fe[1])), _vec4_mv(fe[2]))
            tri_sum += triv
            # In diag(-kappa, -1, -1, -1), spatial 3-blade e123 (mask 14) has <e123 ~e123> = -1,
            # while time-space 3-blades e012 (7), e013 (11), e023 (13) each have <b ~b> = -kappa.
            sp3_sq = float(triv[14] ** 2)
            t3_sq = float(triv[7] ** 2 + triv[11] ** 2 + triv[13] ** 2)
            rev3 = -sp3_sq - k_val * t3_sq
            simp3 = float(np.linalg.norm(_outer_4d(triv, triv)))

            # GL(4)-covariant outward affine conormal alpha_a: alpha_a(e_k) = 0, alpha_a(x_opp - x_0) < 0.
            # For kappa != 0, extract it directly from the facet 3-blade components (exact 3x3
            # minors of fe) so rescaling time by sqrt(|kappa|) never mixes scales across
            # components. At kappa = 0 there is no rescaling, so keep the SVD null vector: with
            # the blade minors, ulp-level jitter of the Carroll slopes along the exact spatial
            # gauge shifts reaches the matter action, and the solver's second differences
            # amplify it into a larger gauge-null Hessian residual.
            alpha_raw = np.array([triv[14], -triv[13], triv[11], -triv[7]], dtype=float)
            alpha_norm = float(np.linalg.norm(alpha_raw))
            if k_val == 0.0 or not np.isfinite(alpha_norm) or alpha_norm == 0.0:
                _, _, vh_aff = np.linalg.svd(fe)
                conormal = vh_aff[-1]
                conormal = conormal / float(np.linalg.norm(conormal))
            else:
                conormal = alpha_raw / alpha_norm
            if float(conormal @ (coords[opp] - f_pts[0])) > 0.0:
                conormal = -conormal

            outward_normal: np.ndarray | None
            hat_n: np.ndarray | None
            if k_val > 0.0:
                # Euclidean: negative-definite g_kappa guarantees every facet is spacelike (0, 3, 0).
                fp, fn, fz = 0, 3, 0
                f_causal = TetrahedronCausalType.SPACELIKE
                sk = float(s_diag[0])
                if k_val <= 1.0:
                    raw_hat = np.array(
                        [-conormal[0], -sk * conormal[1], -sk * conormal[2], -sk * conormal[3]],
                        dtype=float,
                    )
                else:
                    raw_hat = np.array(
                        [-conormal[0] / sk, -conormal[1], -conormal[2], -conormal[3]],
                        dtype=float,
                    )
                hat_n = raw_hat / float(np.linalg.norm(raw_hat))
                hat_f_pts = hat_coords[list(f_idxs)]
                hat_inward = hat_coords[opp] - hat_f_pts[0]
                if float(hat_n @ (eta_unit @ hat_inward)) > 0.0:
                    hat_n = -hat_n
                outward_normal = hat_n / s_diag
            elif k_val < 0.0:
                # Lorentzian: work in rescaled unit-Minkowski coordinates hat_x = S_kappa x
                hat_f_pts = hat_coords[list(f_idxs)]
                hat_fe = hat_f_pts[1:] - hat_f_pts[0]
                f_gram = hat_fe @ eta_unit @ hat_fe.T
                fp, fn, fz, _ = _matrix_inertia(f_gram, tolerance)
                if fz > 0:
                    f_causal = TetrahedronCausalType.NULL
                elif fp == 1 and fn == 2:
                    f_causal = TetrahedronCausalType.TIMELIKE
                elif fp == 0 and fn == 3:
                    f_causal = TetrahedronCausalType.SPACELIKE
                else:
                    raise ValueError(f"unexpected facet Gram inertia {(fp, fn, fz)}")
                sk = float(s_diag[0])
                if abs(k_val) <= 1.0:
                    raw_hat = np.array(
                        [conormal[0], -sk * conormal[1], -sk * conormal[2], -sk * conormal[3]],
                        dtype=float,
                    )
                else:
                    raw_hat = np.array(
                        [conormal[0] / sk, -conormal[1], -conormal[2], -conormal[3]],
                        dtype=float,
                    )
                hat_n = raw_hat / float(np.linalg.norm(raw_hat))
                n_sq = float(hat_n @ eta_unit @ hat_n)
                if fz == 0 and abs(n_sq) > tolerance:
                    hat_n = hat_n / sqrt(abs(n_sq))
                hat_inward = hat_coords[opp] - hat_f_pts[0]
                if float(hat_n @ eta_unit @ hat_inward) > 0.0:
                    hat_n = -hat_n
                outward_normal = hat_n / s_diag
            else:
                # Carroll-type degenerate null metric g_0 = diag(0, -1, -1, -1)
                f_gram = fe @ g_mat @ fe.T
                fp, fn, fz, _ = _matrix_inertia(f_gram, tolerance)
                if fz > 0:
                    f_causal = TetrahedronCausalType.NULL
                    # Vertical null facet containing e_0: conormal is purely spatial (alpha_0 == 0).
                    # Dual spatial vector n_vec = (0, -alpha_sp / ||alpha_sp||) satisfies
                    # n_vec^T g_0 v = alpha . v < 0 on inward vectors and is Carroll-shear invariant.
                    sp_norm = float(np.linalg.norm(conormal[1:]))
                    n_sp = -conormal[1:] / sp_norm
                    outward_normal = np.array([0.0, n_sp[0], n_sp[1], n_sp[2]], dtype=float)
                elif fp == 0 and fn == 3:
                    f_causal = TetrahedronCausalType.SPACELIKE
                    # Radical generator e_0 = (1, 0, 0, 0) is fixed by every Carroll shear M_0(v),
                    # so alpha_a(e_0) = conormal[0] != 0 is strictly shear invariant; orient the
                    # unit radical vector to the outward affine side alpha_a(n_a) > 0.
                    outward_normal = np.array([1.0 if conormal[0] >= 0.0 else -1.0, 0.0, 0.0, 0.0], dtype=float)
                else:
                    raise ValueError(f"unexpected facet Gram inertia {(fp, fn, fz)} at kappa=0")
                hat_n = outward_normal

            hat_normals.append(hat_n)
            facet_list.append(
                FourSimplexFacet(
                    index=opp,
                    opposite_vertex=labels[opp],
                    vertices=f_labels,
                    orientation_sign=sgn,
                    trivector=triv,
                    reversion_norm=rev3,
                    metric_three_volume=float(sqrt(abs(rev3))),
                    bargmann_three_volume=_bargmann_norm_k_blade(triv),
                    simplicity_residual=simp3,
                    gram_inertia=(fp, fn, fz),
                    causal_type=f_causal,
                    outward_normal=outward_normal,
                    outward_conormal=conormal,
                    triangle_closure_residual=_facet_triangle_closure_residual(f_pts),
                )
            )

        # 10 hinge dihedral angles (computed in conditioned unit-signature frame when kappa != 0)
        dihed_list: list[FourSimplexHingeDihedral] = []
        for a, b in combinations(range(5), 2):
            h_idxs = tuple(i for i in range(5) if i not in (a, b))
            hinge = (labels[h_idxs[0]], labels[h_idxs[1]], labels[h_idxs[2]])
            t_rec = tri_map[hinge]
            h_causal = "null" if t_rec.causal_type is None else t_rec.causal_type.value
            fa, fb = facet_list[a], facet_list[b]
            na_hat, nb_hat = hat_normals[a], hat_normals[b]
            if k_val == 0.0:
                if (
                    fa.causal_type is TetrahedronCausalType.NULL
                    and fb.causal_type is TetrahedronCausalType.NULL
                    and na_hat is not None
                    and nb_hat is not None
                ):
                    norm_dot = float(na_hat @ g_mat @ nb_hat)
                    val = float(np.arccos(np.clip(-norm_dot, -1.0, 1.0)))
                    dihed_list.append(
                        FourSimplexHingeDihedral(
                            hinge=hinge,
                            left_facet_index=a,
                            right_facet_index=b,
                            hinge_causal_type=h_causal,
                            kind="spatial-elliptic",
                            value=val,
                            invariant_argument=norm_dot,
                            signed_schlafli_value=val,
                            wedge_sign=None,
                        )
                    )
                else:
                    dihed_list.append(
                        FourSimplexHingeDihedral(
                            hinge=hinge,
                            left_facet_index=a,
                            right_facet_index=b,
                            hinge_causal_type=h_causal,
                            kind="null",
                            value=float("nan"),
                            invariant_argument=float("nan"),
                            signed_schlafli_value=None,
                            wedge_sign=None,
                        )
                    )
                continue

            if (
                fa.causal_type is TetrahedronCausalType.NULL
                or fb.causal_type is TetrahedronCausalType.NULL
                or na_hat is None
                or nb_hat is None
            ):
                dihed_list.append(
                    FourSimplexHingeDihedral(
                        hinge=hinge,
                        left_facet_index=a,
                        right_facet_index=b,
                        hinge_causal_type=h_causal,
                        kind="null",
                        value=float("nan"),
                        invariant_argument=float("nan"),
                        signed_schlafli_value=None,
                        wedge_sign=None,
                    )
                )
                continue

            sa = float(na_hat @ eta_unit @ na_hat)
            sb = float(nb_hat @ eta_unit @ nb_hat)
            g_ab = float(na_hat @ eta_unit @ nb_hat) / sqrt(abs(sa * sb))
            if k_val > 0.0:
                val = float(np.arccos(np.clip(-g_ab, -1.0, 1.0)))
                dihed_list.append(
                    FourSimplexHingeDihedral(
                        hinge=hinge,
                        left_facet_index=a,
                        right_facet_index=b,
                        hinge_causal_type=h_causal,
                        kind="elliptic",
                        value=val,
                        invariant_argument=g_ab,
                        signed_schlafli_value=val,
                        wedge_sign=None,
                    )
                )
            else:
                if sa > 0.0 and sb > 0.0:
                    wedge = 1 if g_ab >= 0.0 else -1
                    val = float(np.arccosh(max(1.0, abs(g_ab))))
                    kind = "hyperbolic"
                    signed_v: float | None = float(wedge * val)
                elif sa < 0.0 and sb < 0.0:
                    if h_causal == "timelike":
                        val = float(np.arccos(np.clip(-g_ab, -1.0, 1.0)))
                        kind = "elliptic"
                        wedge = None
                        signed_v = val
                    elif h_causal == "spacelike":
                        wedge = 1 if g_ab >= 0.0 else -1
                        val = float(np.arccosh(max(1.0, abs(g_ab))))
                        kind = "hyperbolic"
                        signed_v = float(wedge * val)
                    else:
                        wedge = 1 if g_ab >= 0.0 else -1
                        val = 0.0
                        kind = "parabolic"
                        signed_v = 0.0
                else:
                    val = float(np.arcsinh(g_ab))
                    kind = "mixed"
                    wedge = None
                    signed_v = val
                dihed_list.append(
                    FourSimplexHingeDihedral(
                        hinge=hinge,
                        left_facet_index=a,
                        right_facet_index=b,
                        hinge_causal_type=h_causal,
                        kind=kind,
                        value=val,
                        invariant_argument=g_ab,
                        signed_schlafli_value=signed_v,
                        wedge_sign=wedge,
                    )
                )

        return cls(
            labels=labels,
            kappa=k_val,
            causal_type=causal,
            coordinates=coords.copy(),
            edge_gram=e_gram,
            edge_gram_inertia=inertia,
            triangles=tuple(tri_list),
            facets=tuple(facet_list),
            dihedrals=tuple(dihed_list),
            four_volume_blade=w_blade,
            oriented_four_volume=coord_vol,
            metric_four_volume=metric_vol4,
            bargmann_four_volume=abs(coord_vol),
            facet_trivector_closure_residual=float(np.linalg.norm(tri_sum)),
            max_facet_triangle_closure_residual=max(f.triangle_closure_residual for f in facet_list),
        )

    @classmethod
    def from_edge_squares(
        cls,
        labels: tuple[int, int, int, int, int],
        edge_squares: Mapping[Edge, float],
        *,
        kappa: float = -1.0,
        orientation: int = 1,
        null_time_coordinates: Sequence[float] | None = None,
        tolerance: float = 1e-10,
    ) -> SpacetimeFourSimplex:
        """Reconstruct a 4-simplex from ten signed squared edge lengths across all three 4D inertias.

        The ambient signature is determined strictly by the exact sign of ``kappa``
        (never silently switched when ``|kappa|`` is small):

        * ``kappa > 0``: requires resolved Gram inertia ``(0, 4, 0)`` (Euclidean).
        * ``kappa < 0``: requires resolved Gram inertia ``(1, 3, 0)`` (Lorentzian).
        * ``kappa = 0``: requires resolved Gram inertia ``(0, 3, 1)`` (Carroll-type null);
          the radical coordinate ``c_0`` lies in ``ker(g_0)`` and is supplied
          via ``null_time_coordinates`` (or defaults to the null eigenvector
          normalized to unit 4-volume sign).

        If ``kappa != 0`` produces an eigenvalue below ``tolerance * max|eig|``,
        reconstruction raises ``ValueError`` explicitly rather than changing regime.
        A simplex built by ``from_coordinates`` round-trips through its own edge
        squares exactly when its ``edge_gram_resolution`` exceeds ``tolerance``;
        below that, ten edge squares do not determine it to the requested
        precision even though its coordinates do.
        """

        k_val = float(kappa)
        if not np.isfinite(k_val):
            raise ValueError("kappa must be finite")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        if orientation not in (-1, 1):
            raise ValueError("orientation must be +/-1")
        if len(labels) != 5 or len(set(labels)) != 5:
            raise ValueError("reconstruction requires five distinct labels")
        normalized = _normalized_edge_data(labels, edge_squares)
        gram = _edge_gram(labels, normalized)
        p_cnt, n_cnt, z_cnt, _ = _matrix_inertia(gram, tolerance)
        causal = four_simplex_causal_type_from_kappa(k_val)
        expected = {
            FourSimplexCausalType.EUCLIDEAN: (0, 4, 0),
            FourSimplexCausalType.LORENTZIAN: (1, 3, 0),
            FourSimplexCausalType.GALILEAN_NULL: (0, 3, 1),
        }[causal]
        if (p_cnt, n_cnt, z_cnt) != expected:
            if k_val != 0.0 and z_cnt > 0:
                magnitudes = np.sort(np.abs(np.linalg.eigvalsh(gram)))[::-1]
                resolution = float(magnitudes[3] / magnitudes[0]) if float(magnitudes[0]) > 0.0 else 0.0
                raise ValueError(
                    f"edge Gram inertia {(p_cnt, n_cnt, z_cnt)} has an unresolved near-zero "
                    f"eigenvalue at tolerance={tolerance:g} and does not match expected "
                    f"{expected} for kappa={k_val:g}: the edge-Gram resolution is "
                    f"{resolution:.3g}, so these edge squares determine the simplex only for "
                    "tolerance below it (build from coordinates to keep full precision)"
                )
            raise ValueError(
                f"edge Gram inertia {(p_cnt, n_cnt, z_cnt)} does not match expected {expected} for kappa={k_val:g}"
            )

        eigvals, eigvecs = np.linalg.eigh(gram)
        edge_mat = np.zeros((4, 4), dtype=float)
        if causal is FourSimplexCausalType.EUCLIDEAN:
            order = [0, 1, 2, 3]
            scales = np.array([sqrt(abs(eigvals[order[0]]) / k_val), *(sqrt(abs(eigvals[i])) for i in order[1:])])
            edge_mat = eigvecs[:, order] @ np.diag(scales)
        elif causal is FourSimplexCausalType.LORENTZIAN:
            pos_idx = int(np.flatnonzero(eigvals > 0.0)[0])
            neg_idxs = [int(i) for i in np.flatnonzero(eigvals < 0.0)]
            order = [pos_idx, *neg_idxs]
            scales = np.array([sqrt(abs(eigvals[pos_idx]) / abs(k_val)), *(sqrt(abs(eigvals[i])) for i in neg_idxs)])
            edge_mat = eigvecs[:, order] @ np.diag(scales)
        else:
            zero_idx = int(np.argmin(np.abs(eigvals)))
            neg_idxs = [i for i in range(4) if i != zero_idx]
            spatial = eigvecs[:, neg_idxs] @ np.diag([sqrt(abs(eigvals[i])) for i in neg_idxs])
            if null_time_coordinates is not None:
                t_arr = np.asarray(null_time_coordinates, dtype=float)
                if t_arr.shape != (5,) or not np.all(np.isfinite(t_arr)):
                    raise ValueError("null_time_coordinates must be a finite length-5 vector")
                col0 = t_arr[1:] - t_arr[0]
            else:
                col0 = eigvecs[:, zero_idx]
            edge_mat = np.column_stack([col0, spatial])

        if np.sign(np.linalg.det(edge_mat)) != orientation:
            edge_mat[:, -1] *= -1.0
        coords = np.vstack([np.zeros(4, dtype=float), edge_mat])
        if causal is FourSimplexCausalType.GALILEAN_NULL and null_time_coordinates is not None:
            coords[:, 0] += float(np.asarray(null_time_coordinates, dtype=float)[0])
        return cls.from_coordinates(coords, kappa=k_val, labels=labels, tolerance=tolerance)

    @classmethod
    def from_lorentzian_simplex(cls, simplex: LorentzianSimplex, *, tolerance: float = 1e-10) -> SpacetimeFourSimplex:
        """Lift a ``LorentzianSimplex`` into ``SpacetimeFourSimplex`` at ``kappa = -1.0``."""

        return cls.from_coordinates(simplex.coordinates, kappa=-1.0, labels=simplex.labels, tolerance=tolerance)

    def to_lorentzian_simplex(self) -> LorentzianSimplex:
        """Convert a Lorentzian (``kappa < 0``) 4-simplex to a Minkowski ``LorentzianSimplex``."""

        if self.kappa >= 0.0:
            raise ValueError("to_lorentzian_simplex requires kappa < 0 (Lorentzian geometry)")
        coords = self.coordinates.copy()
        coords[:, 0] *= sqrt(abs(self.kappa))
        return LorentzianSimplex(self.labels, coords)

    @property
    def edge_squares(self) -> dict[Edge, float]:
        g_mat = _metric_4d(self.kappa)
        return {
            _canonical_edge(self.labels[i], self.labels[j]): float(
                (self.coordinates[j] - self.coordinates[i]) @ g_mat @ (self.coordinates[j] - self.coordinates[i])
            )
            for i, j in combinations(range(5), 2)
        }

    @property
    def edge_gram_resolution(self) -> float:
        """Scale-invariant resolution of the metric edge Gram that ``from_edge_squares`` inverts.

        The ratio of the smallest |eigenvalue| that must be resolved (the fourth
        for ``kappa != 0``, the third for the rank-three Carroll-null Gram at
        ``kappa = 0``) to the largest. Edge squares lose precision quadratically
        relative to coordinates, so ``from_coordinates`` can represent simplices
        that ten edge squares cannot pin down: ``from_edge_squares(self.labels,
        self.edge_squares, kappa=self.kappa, tolerance=t)`` succeeds exactly when
        this ratio exceeds ``t`` (up to rounding at the threshold).
        """

        magnitudes = np.sort(np.abs(np.linalg.eigvalsh(self.edge_gram)))[::-1]
        if float(magnitudes[0]) == 0.0:
            return 0.0
        rank = 4 if self.kappa != 0.0 else 3
        return float(magnitudes[rank - 1] / magnitudes[0])

    def ftgc_volume_residual(self, origin_shift: Sequence[float] | None = None) -> float:
        """Verify flat-face FTGC ``f = x`` identity ``||sum_a (x_a + t) ^ V_a - 4 W||_2 == 0``."""

        shift = np.zeros(4, dtype=float) if origin_shift is None else np.asarray(origin_shift, dtype=float)
        if shift.shape != (4,) or not np.all(np.isfinite(shift)):
            raise ValueError("origin_shift must be a finite length-4 vector")
        total = np.zeros(_FOUR_DIM, dtype=float)
        for facet in self.facets:
            v_idx = self.labels.index(facet.vertices[0])
            total += _outer_4d(_vec4_mv(self.coordinates[v_idx] + shift), facet.trivector)
        return float(np.linalg.norm(total - 4.0 * self.four_volume_blade))

    def apply_rotor(self, plane: str, angle: float) -> SpacetimeFourSimplex:
        """Apply a 4D ``Cl_kappa`` rotor in one of the six planes ``01, 02, 03, 12, 13, 23``."""

        mat = _rotor_4d_matrix(self.kappa, plane, angle)
        new_coords = self.coordinates @ mat.T
        return SpacetimeFourSimplex.from_coordinates(new_coords, kappa=self.kappa, labels=self.labels)

    def wick_partner(self) -> tuple[SpacetimeFourSimplex, FourSimplexWickReport]:
        """Construct the Wick-dual ``(-kappa)`` four-simplex on the same coordinates."""

        partner = SpacetimeFourSimplex.from_coordinates(self.coordinates, kappa=-self.kappa, labels=self.labels)
        # Edge Wick identity: s_e(kappa) + s_e(-kappa) == -2 * sum_{i=1}^3 (dx_i)^2
        edge_err = 0.0
        for i, j in combinations(range(5), 2):
            e_key = _canonical_edge(self.labels[i], self.labels[j])
            dx = self.coordinates[j] - self.coordinates[i]
            expected_sum = -2.0 * float(np.dot(dx[1:], dx[1:]))
            edge_err = max(edge_err, abs((self.edge_squares[e_key] + partner.edge_squares[e_key]) - expected_sum))
        # Triangle Wick identity: <B_t ~B_t>(kappa) + <B_t ~B_t>(-kappa) == 2 * |B_t,spatial|^2
        tri_err = 0.0
        for t1, t2 in zip(self.triangles, partner.triangles, strict=True):
            sp_sq = sum(float(t1.bivector[m]) ** 2 for m in range(_FOUR_DIM) if _GRADES_4D[m] == 2 and not (m & 1))
            tri_err = max(tri_err, abs((t1.reversion_norm + t2.reversion_norm) - 2.0 * sp_sq))
        # Facet 3-blade Wick identity: <V_a ~V_a>(kappa) + <V_a ~V_a>(-kappa) == -2 * |V_a,spatial|^2
        # (in diag(-k,-1,-1,-1), spatial 3-blade e123 has <e123 ~e123> = e1^2 e2^2 e3^2 = -1!)
        fac_err = 0.0
        for f1, f2 in zip(self.facets, partner.facets, strict=True):
            sp3_sq = float(f1.trivector[14]) ** 2  # mask 14 = 0b1110 = e1^e2^e3
            fac_err = max(fac_err, abs((f1.reversion_norm + f2.reversion_norm) + 2.0 * sp3_sq))
        report = FourSimplexWickReport(
            kappa=self.kappa,
            partner_kappa=partner.kappa,
            original_causal_type=self.causal_type,
            partner_causal_type=partner.causal_type,
            plane_wick_residual=wick_rotation_residual(self.kappa, 0.7),
            edge_wick_residual=float(edge_err),
            triangle_wick_residual=float(tri_err),
            facet_wick_residual=float(fac_err),
            fixed_point_at_zero=bool(self.kappa == 0.0),
        )
        return partner, report

    @property
    def facet_incidence_signs(self) -> tuple[int, int, int, int, int]:
        """Parent boundary incidence signs ``((-1)^a)`` for ``self.facets``."""

        return (1, -1, 1, -1, 1)

    def boundary_of_boundary_cancellation_residual(self, *, tolerance: float = 1e-10) -> float:
        """Verify ``partial^2 = 0``: ``max_t ||(-1)^a B_{a,t} + (-1)^b B_{b,t}||_2 == 0``.

        Checks both the ambient ``Cl_kappa(4)`` oriented facet boundary bivectors
        across all three geometries and, for ``kappa < 0``, the ambient ``Cl(1,3)``
        bivectors of the five extracted ``SpacetimeTetrahedron`` facets.
        """

        face_specs = ((1, 2, 3, 1.0), (0, 2, 3, -1.0), (0, 1, 3, 1.0), (0, 1, 2, -1.0))
        facet_bivs: list[dict[tuple[int, int, int], np.ndarray]] = []
        for facet in self.facets:
            idxs = [self.labels.index(lbl) for lbl in facet.vertices]
            pts = self.coordinates[idxs]
            biv_map: dict[tuple[int, int, int], np.ndarray] = {}
            for i0, i1, i2, loc_sgn in face_specs:
                key = _canonical_triangle(facet.vertices[i0], facet.vertices[i1], facet.vertices[i2])
                biv_map[key] = 0.5 * loc_sgn * _outer_4d(_vec4_mv(pts[i1] - pts[i0]), _vec4_mv(pts[i2] - pts[i0]))
            facet_bivs.append(biv_map)

        max_err = 0.0
        signs = self.facet_incidence_signs
        for d_rec in self.dihedrals:
            a, b = d_rec.left_facet_index, d_rec.right_facet_index
            key = _canonical_triangle(*d_rec.hinge)
            max_err = max(max_err, float(np.linalg.norm(signs[a] * facet_bivs[a][key] + signs[b] * facet_bivs[b][key])))

        if self.kappa < 0.0:
            max_err = max(
                max_err,
                self.to_lorentzian_simplex().boundary_of_boundary_cancellation_residual(tolerance=tolerance),
            )
        return float(max_err)

    def schlafli_variation(
        self,
        perturbation: Sequence[Sequence[float]] | np.ndarray | None = None,
        *,
        fd_step: float = 1e-6,
    ) -> FourSimplexSchlafliReport:
        """Verify the exact 4D Schlafli identity ``sum_t A_t d(signed_angle_t) == 0``.

        Solves the exact 4x4 linear system ``(hat_E_a eta) d(hat_n_a) = -(d(hat_E_a) eta) hat_n_a``,
        ``hat_n_a^T eta d(hat_n_a) = 0`` in the unit-signature rescaled frame
        ``hat_x = diag(sqrt(|kappa|), 1, 1, 1) x`` for scale- and ``kappa``-conditioned
        analytic ``dn_a`` (Tier A machine precision), cross-checked by central finite
        differences along ``perturbation``.

        Requires ``kappa != 0`` and all five facets and ten hinges to be non-null.
        For the finite-difference cross-check, BOTH ``+fd_step`` and ``-fd_step``
        endpoints must stay nondegenerate and preserve the exact non-null causal
        branch (``kind``, ``hinge_causal_type``, ``wedge_sign``) on all ten hinges;
        otherwise ``finite_difference_residual`` is reported as ``None`` with
        ``finite_difference_status="branch-crossed"`` instead of a partial sum.
        """

        if self.kappa == 0.0:
            raise ValueError("nondegenerate 4D Schlafli variation requires kappa != 0")
        if not np.isfinite(fd_step) or fd_step < 0.0:
            raise ValueError("fd_step must be finite and nonnegative")
        if any(f.causal_type is TetrahedronCausalType.NULL for f in self.facets):
            raise ValueError("4D Schlafli variation requires all five facets to be non-null")
        if any(t.causal_type is None for t in self.triangles):
            raise ValueError("4D Schlafli variation requires all ten hinge triangles to be non-null")

        s_diag = np.array([sqrt(abs(self.kappa)), 1.0, 1.0, 1.0], dtype=float)
        eta_unit = np.diag([-1.0, -1.0, -1.0, -1.0] if self.kappa > 0.0 else [1.0, -1.0, -1.0, -1.0])
        hat_coords = self.coordinates * s_diag[None, :]
        hat_scale = max(float(np.linalg.norm(hat_coords - hat_coords[0])), 1e-300)

        if perturbation is None:
            raw = np.array(
                [
                    [0.05, -0.03, 0.07, -0.02],
                    [-0.04, 0.06, -0.01, 0.08],
                    [0.03, 0.02, -0.05, 0.04],
                    [-0.02, -0.07, 0.04, -0.03],
                    [0.06, 0.01, -0.02, 0.05],
                ],
                dtype=float,
            )
            # Scale default perturbation in unit-signature coordinates so Schlafli stays
            # conditioned across arbitrary coordinate scales and near-null kappa != 0.
            d_pts = (raw * hat_scale) / s_diag[None, :]
        else:
            d_pts = np.asarray(perturbation, dtype=float)
            if d_pts.shape != (5, 4) or not np.all(np.isfinite(d_pts)):
                raise ValueError("perturbation must be a finite (5, 4) array")

        hat_d_pts = d_pts * s_diag[None, :]
        hat_normals: list[np.ndarray] = []
        hat_dnormals: list[np.ndarray] = []
        nsqs: list[int] = []
        for facet in self.facets:
            assert facet.outward_normal is not None
            hat_n = facet.outward_normal * s_diag
            hat_normals.append(hat_n)
            idxs = [self.labels.index(lbl) for lbl in facet.vertices]
            e_mat = hat_coords[idxs[1:]] - hat_coords[idxs[0]]
            de_mat = hat_d_pts[idxs[1:]] - hat_d_pts[idxs[0]]
            sys_mat = np.vstack([e_mat @ eta_unit, (hat_n @ eta_unit)[None, :]])
            rhs = np.concatenate([-(de_mat @ eta_unit @ hat_n), [0.0]])
            hat_dnormals.append(np.linalg.solve(sys_mat, rhs))
            nsqs.append(round(float(hat_n @ eta_unit @ hat_n)))

        tri_by_key = {t.vertices: t for t in self.triangles}
        contribs: dict[tuple[int, int, int], float] = {}
        analytic_sum = 0.0
        for d_rec in self.dihedrals:
            a, b = d_rec.left_facet_index, d_rec.right_facet_index
            na, nb = hat_normals[a], hat_normals[b]
            g0 = float(na @ eta_unit @ nb)
            dg = float(hat_dnormals[a] @ eta_unit @ nb + na @ eta_unit @ hat_dnormals[b])
            area = tri_by_key[d_rec.hinge].metric_area
            if self.kappa > 0.0:
                denom = sqrt(max(1e-30, 1.0 - g0 * g0))
            else:
                denom = sqrt(max(1e-30, abs(g0 * g0 - float(nsqs[a] * nsqs[b]))))
            term = area * dg / denom
            contribs[d_rec.hinge] = float(term)
            analytic_sum += term

        fd_res: float | None = None
        fd_status = "disabled"
        if fd_step > 0.0:
            try:
                sp = SpacetimeFourSimplex.from_coordinates(
                    self.coordinates + fd_step * d_pts, kappa=self.kappa, labels=self.labels
                )
                sm = SpacetimeFourSimplex.from_coordinates(
                    self.coordinates - fd_step * d_pts, kappa=self.kappa, labels=self.labels
                )
            except ValueError:
                fd_status = "branch-crossed"
            else:
                branch_ok = all(
                    dp.signed_schlafli_value is not None
                    and dm.signed_schlafli_value is not None
                    and dp.kind == d0.kind == dm.kind
                    and dp.hinge_causal_type == d0.hinge_causal_type == dm.hinge_causal_type
                    and dp.wedge_sign == d0.wedge_sign == dm.wedge_sign
                    for d0, dp, dm in zip(self.dihedrals, sp.dihedrals, sm.dihedrals, strict=True)
                )
                if not branch_ok:
                    fd_status = "branch-crossed"
                else:
                    fd_sum = 0.0
                    for d0, dp, dm in zip(self.dihedrals, sp.dihedrals, sm.dihedrals, strict=True):
                        assert dp.signed_schlafli_value is not None and dm.signed_schlafli_value is not None
                        area = tri_by_key[d0.hinge].metric_area
                        fd_sum += area * (dp.signed_schlafli_value - dm.signed_schlafli_value) / (2.0 * fd_step)
                    fd_res = float(abs(fd_sum))
                    fd_status = "complete"

        residual_scale = float(sum(abs(term) for term in contribs.values()))

        def relative(residual: float) -> float:
            if residual_scale > 0.0:
                return residual / residual_scale
            return 0.0 if residual == 0.0 else float("inf")

        analytic_res = float(abs(analytic_sum))
        return FourSimplexSchlafliReport(
            kappa=self.kappa,
            analytic_residual=analytic_res,
            finite_difference_residual=fd_res,
            hinge_contributions=contribs,
            finite_difference_status=fd_status,
            residual_scale=residual_scale,
            relative_analytic_residual=relative(analytic_res),
            relative_finite_difference_residual=None if fd_res is None else relative(fd_res),
        )

    def boundary_tetrahedra(self, *, tolerance: float = 1e-10) -> tuple[SpacetimeTetrahedron, ...]:
        """Extract all five boundary facets as local ``SpacetimeTetrahedron``s across all three geometries.

        The five facets are ordered opposite ``self.labels[0..4]``. Multiplying
        each facet's oriented triangle bivectors by its parent incidence sign
        ``self.facet_incidence_signs[a] = (-1)^a`` restores exact
        boundary-of-boundary cancellation ``(-1)^a B_{a,t} + (-1)^b B_{b,t} = 0``.
        """

        if self.kappa < 0.0:
            return self.to_lorentzian_simplex().to_spacetime_tetrahedra(tolerance=tolerance)

        g_mat = _metric_4d(self.kappa)
        results: list[SpacetimeTetrahedron] = []
        for facet in self.facets:
            idxs = [self.labels.index(lbl) for lbl in facet.vertices]
            pts = self.coordinates[idxs]
            origin = pts[0]
            rel = pts - origin
            if self.kappa > 0.0:
                scale_vec = np.array([sqrt(self.kappa), 1.0, 1.0, 1.0], dtype=float)
                scaled_rel = rel * scale_vec[None, :]
                basis_q, _ = np.linalg.qr(scaled_rel[1:].T)
                coords_3d = scaled_rel @ basis_q[:, :3]
                if float(np.linalg.det(coords_3d[1:])) < 0.0:
                    coords_3d[:, 2] *= -1.0
                results.append(
                    SpacetimeTetrahedron.from_intrinsic_coordinates(
                        coords_3d, kappa=1.0, labels=facet.vertices, tolerance=tolerance
                    )
                )
            else:
                if facet.causal_type is TetrahedronCausalType.SPACELIKE:
                    coords_3d = rel[:, 1:].copy()
                    if float(np.linalg.det(coords_3d[1:])) < 0.0:
                        coords_3d[:, 2] *= -1.0
                    results.append(
                        SpacetimeTetrahedron.from_intrinsic_coordinates(
                            coords_3d, kappa=1.0, labels=facet.vertices, tolerance=tolerance
                        )
                    )
                else:
                    u_mat, _, _ = np.linalg.svd(rel[1:, 1:].T)
                    spatial_2d = rel[:, 1:] @ u_mat[:, :2]
                    coords_3d = np.column_stack([rel[:, 0], spatial_2d])
                    if float(np.linalg.det(coords_3d[1:])) < 0.0:
                        coords_3d[:, 2] *= -1.0
                    results.append(
                        SpacetimeTetrahedron.from_intrinsic_coordinates(
                            coords_3d, kappa=0.0, labels=facet.vertices, tolerance=tolerance
                        )
                    )
        gram_scale = max(float(np.max(np.abs(self.edge_gram))), 1e-300)
        for facet, tet in zip(self.facets, results, strict=True):
            for i, j in combinations(range(4), 2):
                v_i = self.labels.index(facet.vertices[i])
                v_j = self.labels.index(facet.vertices[j])
                d4 = self.coordinates[v_j] - self.coordinates[v_i]
                sq4 = float(d4 @ g_mat @ d4)
                e3 = tet.intrinsic_coordinates[j] - tet.intrinsic_coordinates[i]
                sq3 = float(-tet.frame.kappa * e3[0] ** 2 - e3[1] ** 2 - e3[2] ** 2)
                if abs(sq4 - sq3) > 1e-8 * max(abs(sq4), gram_scale):
                    raise RuntimeError(f"boundary tetrahedron edge mismatch on facet {facet.index}: {sq4} vs {sq3}")
        return tuple(results)


# ---------------------------------------------------------------------------
# Reference factories and contraction scan
# ---------------------------------------------------------------------------


def regular_euclidean_four_simplex(
    kappa: float = 1.0,
    *,
    labels: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4),
) -> SpacetimeFourSimplex:
    """Regular Euclidean 4-simplex for any ``kappa > 0`` with all ten edge squares equal to ``-2``."""

    k_val = float(kappa)
    if not np.isfinite(k_val) or k_val <= 0.0:
        raise ValueError("regular_euclidean_four_simplex requires finite kappa > 0")
    # Standard regular 4-simplex in R^4 with squared Euclidean edge length 2:
    # place 5 vertices in R^4 via Gram matrix G_ij = 1 + delta_ij (eigenvalues 5, 1, 1, 1)
    # Explicit orthonormal construction with edges = sqrt(2):
    base = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [sqrt(2.0), 0.0, 0.0, 0.0],
            [1.0 / sqrt(2.0), sqrt(1.5), 0.0, 0.0],
            [1.0 / sqrt(2.0), 1.0 / sqrt(6.0), sqrt(4.0 / 3.0), 0.0],
            [1.0 / sqrt(2.0), 1.0 / sqrt(6.0), 1.0 / sqrt(12.0), sqrt(5.0 / 4.0)],
        ],
        dtype=float,
    )
    base[:, 0] /= sqrt(k_val)
    return SpacetimeFourSimplex.from_coordinates(base, kappa=k_val, labels=labels)


def reference_spacetime_four_simplex(
    kappa: float = -1.0,
    *,
    labels: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4),
) -> SpacetimeFourSimplex:
    """Generic nondegenerate 4-simplex usable across ``kappa > 0``, ``kappa = 0``, and ``kappa < 0``."""

    coords = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.3, 1.1, 0.1, -0.2],
            [0.2, -0.1, 1.2, 0.3],
            [-0.1, 0.2, -0.2, 1.3],
            [1.4, 0.35, 0.45, 0.25],
        ],
        dtype=float,
    )
    return SpacetimeFourSimplex.from_coordinates(coords, kappa=kappa, labels=labels)


def null_facet_lorentzian_four_simplex(
    *,
    labels: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4),
) -> SpacetimeFourSimplex:
    """Lorentzian (``kappa = -1``) 4-simplex having an explicit null facet plus spacelike and timelike facets."""

    # Facet (0, 1, 2, 3) lies inside the null hyperplane t = z (normal n_+ = (1, 0, 0, 1), n_+^2 = 0)!
    coords = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.2, 1.1, 0.0, 0.2],
            [-0.1, 0.2, 1.2, -0.1],
            [1.3, 0.3, -0.2, -0.7],
        ],
        dtype=float,
    )
    return SpacetimeFourSimplex.from_coordinates(coords, kappa=-1.0, labels=labels)


def galilean_mixed_facet_four_simplex(
    *,
    labels: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4),
) -> SpacetimeFourSimplex:
    """Galilean/Carrollian (``kappa = 0``) 4-simplex containing both spacelike and null facets."""

    # Edge (0, 4) = (1.3, 0, 0, 0) lies along ker(g_0), so the three facets containing it are null
    # (inertia (0, 2, 1)) with well-defined spatial-elliptic dihedrals, while facets (0,1,2,3) and
    # (1,2,3,4) have full spatial rank (spacelike, inertia (0, 3, 0)).
    coords = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.1, 0.0],
            [0.0, 0.0, 0.0, 1.2],
            [1.3, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    return SpacetimeFourSimplex.from_coordinates(coords, kappa=0.0, labels=labels)


def scan_four_simplex_contraction(
    *,
    speeds: Sequence[float] = (4.0, 8.0, 16.0, 32.0),
    sign: int = -1,
    velocity: float = 0.4,
    coordinates: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> FourSimplexContractionReport:
    """Measure the ``O(c^-2)`` contraction of 4D rotors, bivectors, and 3-blades into ``kappa = 0``."""

    if sign not in (-1, 1):
        raise ValueError("sign must be -1 (Lorentzian -> null) or +1 (Euclidean -> null)")
    speed_vals = [float(c) for c in speeds]
    if any(not np.isfinite(c) or c <= 0.0 for c in speed_vals) or len(set(speed_vals)) < 2:
        raise ValueError("speeds must contain at least two distinct finite positive values")
    base_coords = reference_spacetime_four_simplex(0.0).coordinates if coordinates is None else np.asarray(coordinates, dtype=float)
    null_simplex = SpacetimeFourSimplex.from_coordinates(base_coords, kappa=0.0)
    null_rot = null_simplex.apply_rotor("01", velocity)
    null_mat = _rotor_4d_matrix(0.0, "01", velocity)

    pts: list[FourSimplexContractionPoint] = []
    for c_val in speed_vals:
        k_val = float(sign) / (c_val * c_val)
        mat = _rotor_4d_matrix(k_val, "01", velocity)
        rotor_res = float(np.linalg.norm(mat - null_mat))
        sim = SpacetimeFourSimplex.from_coordinates(base_coords, kappa=k_val).apply_rotor("01", velocity)
        biv_res = max(float(np.linalg.norm(t1.bivector - t0.bivector)) for t1, t0 in zip(sim.triangles, null_rot.triangles, strict=True))
        triv_res = max(float(np.linalg.norm(f1.trivector - f0.trivector)) for f1, f0 in zip(sim.facets, null_rot.facets, strict=True))
        pts.append(
            FourSimplexContractionPoint(
                speed=c_val,
                kappa=k_val,
                rotor_residual=rotor_res,
                bivector_residual=biv_res,
                trivector_residual=triv_res,
            )
        )

    log_c = np.log(speed_vals)

    def fit(vals: list[float]) -> float:
        return float(np.polyfit(log_c, np.log(vals), 1)[0]) if all(v > 1e-14 for v in vals) else float("nan")

    return FourSimplexContractionReport(
        sign=sign,
        points=tuple(pts),
        fitted_rotor_slope=fit([p.rotor_residual for p in pts]),
        fitted_bivector_slope=fit([p.bivector_residual for p in pts]),
        fitted_trivector_slope=fit([p.trivector_residual for p in pts]),
    )


# ---------------------------------------------------------------------------
# Five-facet coherent-intertwiner boundary assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FourSimplexCoherentBoundaryReport:
    """Five-tetrahedron coherent-intertwiner boundary bundle with global 10-triangle label consistency.

    Keeps three pieces of evidence strictly separate:

    * ``cw_harmonic_evidence``: exact finite-dimensional ``CW(E, B)`` harmonic
      closure projection across all five facets (``EvidenceTier.EXACT`` when
      all five harmonic projections resolve).
    * ``unitary_complete`` / ``available_unitary_facets`` /
      ``unavailable_unitary_facets``: whether a resolved unitary intertwiner
      (``SU(2)``, ``SU(1,1)`` discrete series, or regular ``ISO(2)`` Bargmann)
      was constructed on all five boundary tetrahedra, explicitly flagging any
      facet lacking a continuous-series or null-face unitary construction.
    * ``evidence``: ``EXACT`` only when all five CW and unitary intertwiners
      are ``EXACT`` and labels match; ``TRUNCATED`` only when ``unitary_complete``
      holds with at least one controlled truncation; ``OPEN`` whenever any
      boundary facet lacks a resolved unitary intertwiner.
    """

    simplex: SpacetimeFourSimplex
    boundary_tetrahedra: tuple[SpacetimeTetrahedron, ...]
    facet_incidence_signs: tuple[int, int, int, int, int]
    boundary_of_boundary_cancellation_residual: float
    coherent_reports: tuple[TetrahedronCoherentReport, ...]
    shared_triangle_spins: dict[tuple[int, int, int], int]
    shared_triangle_k_labels: dict[tuple[int, int, int], float | None]
    shared_labels_consistent: bool
    shared_triangle_area_residuals: dict[tuple[int, int, int], float]
    shared_triangle_area_squared_residuals: dict[tuple[int, int, int], float]
    max_area_matching_residual: float
    max_area_squared_matching_residual: float
    max_cw_constraint_residual: float
    cw_harmonic_evidence: EvidenceTier
    unitary_complete: bool
    available_unitary_facets: tuple[int, ...]
    unavailable_unitary_facets: dict[int, str]
    evidence: EvidenceTier


def _resolve_global_triangle_spins(
    simplex: SpacetimeFourSimplex,
    spins: Sequence[int] | Mapping[tuple[int, int, int], int] | int | None,
    triangle_spins: Mapping[tuple[int, int, int], int] | int | None,
) -> dict[tuple[int, int, int], int]:
    expected = {_canonical_triangle(*t.vertices) for t in simplex.triangles}
    if triangle_spins is not None and spins is not None:
        raise ValueError("pass either spins or triangle_spins, not both")
    source = triangle_spins if triangle_spins is not None else ((1, 1, 1, 1) if spins is None else spins)

    if isinstance(source, bool):
        raise TypeError("spins must be an integer, a uniform 4-sequence of integers, or a 10-triangle mapping")
    if isinstance(source, (int, np.integer)):
        val = int(source)
        return {key: val for key in sorted(expected)}

    if isinstance(source, Mapping):
        resolved: dict[tuple[int, int, int], int] = {}
        for raw_key, raw_val in source.items():
            if len(raw_key) != 3:
                raise ValueError("triangle spin keys must contain three distinct vertex labels")
            key = _canonical_triangle(int(raw_key[0]), int(raw_key[1]), int(raw_key[2]))
            if key in resolved:
                raise ValueError(f"duplicate triangle spin supplied for {key}")
            if not isinstance(raw_val, (int, np.integer)) or isinstance(raw_val, bool):
                raise TypeError(f"triangle {key} spin must be an integer")
            resolved[key] = int(raw_val)
        missing = expected - set(resolved)
        extra = set(resolved) - expected
        if missing or extra:
            raise ValueError(
                f"triangle_spins must cover exactly the 10 simplex triangles; missing={sorted(missing)}, extra={sorted(extra)}"
            )
        return resolved

    seq = list(source)
    if len(seq) != 4:
        raise ValueError("local spins sequence must have length 4 (or pass a 10-triangle mapping via triangle_spins)")
    if any(not isinstance(s, (int, np.integer)) or isinstance(s, bool) for s in seq):
        raise TypeError("spins must be integers")
    int_seq = [int(s) for s in seq]
    if len(set(int_seq)) != 1:
        raise ValueError(
            "non-uniform 4-element spins assign inconsistent quantum labels across shared triangles; "
            "pass a uniform spin or a 10-triangle mapping via triangle_spins"
        )
    return {key: int_seq[0] for key in sorted(expected)}


def _resolve_global_triangle_k_labels(
    simplex: SpacetimeFourSimplex,
    k_labels: Sequence[float] | Mapping[tuple[int, int, int], float] | float | None,
    triangle_k_labels: Mapping[tuple[int, int, int], float] | float | None,
) -> dict[tuple[int, int, int], float] | None:
    if triangle_k_labels is not None and k_labels is not None:
        raise ValueError("pass either k_labels or triangle_k_labels, not both")
    source = triangle_k_labels if triangle_k_labels is not None else k_labels
    if source is None:
        return None
    expected = {_canonical_triangle(*t.vertices) for t in simplex.triangles}

    if isinstance(source, bool):
        raise TypeError("k_labels must be a float, a uniform 4-sequence of floats, or a 10-triangle mapping")
    if isinstance(source, (int, float, np.integer, np.floating)):
        val = float(source)
        if not np.isfinite(val):
            raise ValueError("k_label must be finite")
        return {key: val for key in sorted(expected)}

    if isinstance(source, Mapping):
        resolved: dict[tuple[int, int, int], float] = {}
        for raw_key, raw_val in source.items():
            if len(raw_key) != 3:
                raise ValueError("triangle k_label keys must contain three distinct vertex labels")
            key = _canonical_triangle(int(raw_key[0]), int(raw_key[1]), int(raw_key[2]))
            if key in resolved:
                raise ValueError(f"duplicate triangle k_label supplied for {key}")
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError(f"triangle {key} k_label must be finite")
            resolved[key] = val
        missing = expected - set(resolved)
        extra = set(resolved) - expected
        if missing or extra:
            raise ValueError(
                f"triangle_k_labels must cover exactly the 10 simplex triangles; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        return resolved

    seq = [float(k) for k in source]
    if len(seq) != 4 or any(not np.isfinite(k) for k in seq):
        raise ValueError(
            "local k_labels sequence must be four finite values (or pass a 10-triangle mapping via triangle_k_labels)"
        )
    if len(set(seq)) != 1:
        raise ValueError(
            "non-uniform 4-element k_labels assign inconsistent quantum labels across shared triangles; "
            "pass a uniform k_label or a 10-triangle mapping via triangle_k_labels"
        )
    return {key: seq[0] for key in sorted(expected)}


def four_simplex_coherent_boundary(
    simplex: SpacetimeFourSimplex | LorentzianSimplex,
    *,
    spins: Sequence[int] | Mapping[tuple[int, int, int], int] | int | None = None,
    k_labels: Sequence[float] | Mapping[tuple[int, int, int], float] | float | None = None,
    triangle_spins: Mapping[tuple[int, int, int], int] | int | None = None,
    triangle_k_labels: Mapping[tuple[int, int, int], float] | float | None = None,
    null_sharpness: float = 10.0,
    null_gauge_fix: bool = False,
) -> FourSimplexCoherentBoundaryReport:
    """Build coherent intertwiners on all five boundary tetrahedra with consistent 10-triangle labels.

    Assigns quantum labels globally to the ten canonical triangles of the
    four-simplex (rejecting inconsistent non-uniform 4-tuples), derives each
    tetrahedron's local face ordering from that global map, checks all ten
    shared-triangle area and label matches plus ``partial^2 = 0`` cancellation,
    and reports CW harmonic closure separately from unitary completeness.
    """

    four_sim = (
        SpacetimeFourSimplex.from_lorentzian_simplex(simplex)
        if isinstance(simplex, LorentzianSimplex)
        else simplex
    )
    global_spins = _resolve_global_triangle_spins(four_sim, spins, triangle_spins)
    global_k = _resolve_global_triangle_k_labels(four_sim, k_labels, triangle_k_labels)

    tets = four_sim.boundary_tetrahedra()
    local_spin_tuples: list[tuple[int, int, int, int]] = []
    local_k_tuples: list[tuple[float, float, float, float] | None] = []
    report_list: list[TetrahedronCoherentReport] = []
    for tet in tets:
        f_keys = tuple(_canonical_triangle(*face.vertices) for face in tet.faces)
        loc_s = (global_spins[f_keys[0]], global_spins[f_keys[1]], global_spins[f_keys[2]], global_spins[f_keys[3]])
        loc_k = (
            None
            if global_k is None
            else (global_k[f_keys[0]], global_k[f_keys[1]], global_k[f_keys[2]], global_k[f_keys[3]])
        )
        local_spin_tuples.append(loc_s)
        local_k_tuples.append(loc_k)
        report_list.append(
            coherent_intertwiner_for_tetrahedron(
                tet,
                spins=loc_s,
                k_labels=loc_k,
                null_sharpness=null_sharpness,
                null_gauge_fix=null_gauge_fix,
            )
        )
    reports = tuple(report_list)

    area_res: dict[tuple[int, int, int], float] = {}
    area_sq_res: dict[tuple[int, int, int], float] = {}
    shared_spins: dict[tuple[int, int, int], int] = {}
    shared_k: dict[tuple[int, int, int], float | None] = {}
    labels_ok = True
    for d_rec in four_sim.dihedrals:
        key = _canonical_triangle(*d_rec.hinge)
        ta = tets[d_rec.left_facet_index]
        tb = tets[d_rec.right_facet_index]
        ia, fa = next((idx, f) for idx, f in enumerate(ta.faces) if _canonical_triangle(*f.vertices) == key)
        ib, fb = next((idx, f) for idx, f in enumerate(tb.faces) if _canonical_triangle(*f.vertices) == key)
        area_res[d_rec.hinge] = abs(fa.metric_area - fb.metric_area)
        area_sq_res[d_rec.hinge] = abs(fa.bivector_square - fb.bivector_square)
        sa = local_spin_tuples[d_rec.left_facet_index][ia]
        sb = local_spin_tuples[d_rec.right_facet_index][ib]
        if sa != sb:
            labels_ok = False
        shared_spins[d_rec.hinge] = sa
        ka_tuple = local_k_tuples[d_rec.left_facet_index]
        kb_tuple = local_k_tuples[d_rec.right_facet_index]
        ka = None if ka_tuple is None else ka_tuple[ia]
        kb = None if kb_tuple is None else kb_tuple[ib]
        if ka != kb:
            labels_ok = False
        shared_k[d_rec.hinge] = ka

    cw_evidence = (
        EvidenceTier.EXACT
        if all(r.cw_intertwiner.evidence is EvidenceTier.EXACT for r in reports)
        else EvidenceTier.OPEN
    )
    available_unitary: list[int] = []
    unavailable_unitary: dict[int, str] = {}
    for idx, rep in enumerate(reports):
        u_rep = rep.unitary_intertwiner
        if u_rep is not None and u_rep.evidence in (EvidenceTier.EXACT, EvidenceTier.TRUNCATED):
            available_unitary.append(idx)
        else:
            reason = (
                rep.unitary_limitation
                if rep.unitary_limitation is not None
                else (
                    "unitary intertwiner unavailable"
                    if u_rep is None
                    else f"unitary intertwiner unresolved ({u_rep.evidence.value})"
                )
            )
            unavailable_unitary[idx] = reason

    unitary_complete = len(available_unitary) == 5
    if not unitary_complete or cw_evidence is EvidenceTier.OPEN or not labels_ok:
        overall_evidence = EvidenceTier.OPEN
    elif all(
        r.unitary_intertwiner is not None and r.unitary_intertwiner.evidence is EvidenceTier.EXACT
        for r in reports
    ):
        overall_evidence = EvidenceTier.EXACT
    else:
        overall_evidence = EvidenceTier.TRUNCATED

    return FourSimplexCoherentBoundaryReport(
        simplex=four_sim,
        boundary_tetrahedra=tets,
        facet_incidence_signs=four_sim.facet_incidence_signs,
        boundary_of_boundary_cancellation_residual=four_sim.boundary_of_boundary_cancellation_residual(),
        coherent_reports=reports,
        shared_triangle_spins=shared_spins,
        shared_triangle_k_labels=shared_k,
        shared_labels_consistent=labels_ok,
        shared_triangle_area_residuals=area_res,
        shared_triangle_area_squared_residuals=area_sq_res,
        max_area_matching_residual=max(area_res.values()),
        max_area_squared_matching_residual=max(area_sq_res.values()),
        max_cw_constraint_residual=max(r.cw_intertwiner.constraint_residual for r in reports),
        cw_harmonic_evidence=cw_evidence,
        unitary_complete=unitary_complete,
        available_unitary_facets=tuple(available_unitary),
        unavailable_unitary_facets=unavailable_unitary,
        evidence=overall_evidence,
    )


# ---------------------------------------------------------------------------
# 4D Clifford-Weyl algebras: g_kappa^(4) and 5-facet boundary closure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FourSimplexCWAlgebra:
    """4D ``g_kappa^(4)`` symmetry algebra (``so(4)`` / ``so(1,3)`` / ``iso(3)``) inside ``CW(E, B)``.

    At ``kappa = 0``, the 6-generator ``iso(3)`` algebra generates the
    volume-preserving connected subgroup of the Carroll degenerate-metric
    stabilizer (excluding radical rescalings ``c_0 -> alpha c_0``).
    """

    kappa: float
    include_bargmann_partner: bool
    algebra: CliffordWeylAlgebra
    weyl_rotations: tuple[CWElement, CWElement, CWElement]
    weyl_boosts: tuple[CWElement, CWElement, CWElement]
    clifford_rotations: tuple[CWElement, CWElement, CWElement]
    clifford_boosts: tuple[CWElement, CWElement, CWElement]
    total_rotations: tuple[CWElement, CWElement, CWElement]
    total_boosts: tuple[CWElement, CWElement, CWElement]
    total_casimir_1: CWElement
    total_casimir_2: CWElement
    weyl_casimir_2: CWElement
    clifford_normal: CWElement | None
    phase_space_mode: PhaseSpaceKappa
    evidence: EvidenceTier = EvidenceTier.EXACT

    @classmethod
    def create(cls, kappa: float, *, include_bargmann_partner: bool = False) -> FourSimplexCWAlgebra:
        k_val = float(kappa)
        if not np.isfinite(k_val):
            raise ValueError("kappa must be finite")
        boson_names = ("q0", "p0", "q1", "p1", "q2", "p2", "q3", "p3")
        sigma = np.zeros((8, 8), dtype=float)
        for mode in range(4):
            sigma[2 * mode, 2 * mode + 1] = 1.0
            sigma[2 * mode + 1, 2 * mode] = -1.0

        fermion_names: tuple[str, ...]
        if include_bargmann_partner:
            # 5D Bargmann Witt lift into Cl(1,4): {n+, n-} = 2, u_1^2 = u_2^2 = u_3^2 = -1
            fermion_names = ("n+", "n-", "u1", "u2", "u3")
            eta = np.zeros((5, 5), dtype=float)
            eta[0, 1] = eta[1, 0] = 1.0
            eta[2, 2] = eta[3, 3] = eta[4, 4] = -1.0
            f_star = eta.astype(complex)
        else:
            fermion_names = ("u0", "u1", "u2", "u3")
            eta = np.diag([-k_val, -1.0, -1.0, -1.0])
            u0_star = 1.0 if k_val < 0.0 else -1.0
            f_star = np.diag([u0_star, -1.0, -1.0, -1.0]).astype(complex)

        alg = CliffordWeylAlgebra(
            OrthosymplecticData.from_blocks(
                boson_names=boson_names,
                symplectic=sigma,
                fermion_names=fermion_names,
                metric=eta,
                fermion_star=f_star,
            )
        )
        q0, p0, q1, p1, q2, p2, q3, p3 = (alg.generator(n) for n in boson_names)
        if include_bargmann_partner:
            np_g, nm_g, u1, u2, u3 = (alg.generator(n) for n in fermion_names)
            u0 = _INV_SQRT2 * (np_g - k_val * nm_g)
            normal: CWElement | None = _INV_SQRT2 * (np_g + k_val * nm_g)
        else:
            u0, u1, u2, u3 = (alg.generator(n) for n in fermion_names)
            normal = None

        w_rot = (q2 * p3 - q3 * p2, q3 * p1 - q1 * p3, q1 * p2 - q2 * p1)
        w_bst = (q0 * p1 - k_val * (q1 * p0), q0 * p2 - k_val * (q2 * p0), q0 * p3 - k_val * (q3 * p0))
        c_rot = (0.5j * (u2 * u3), 0.5j * (u3 * u1), 0.5j * (u1 * u2))
        c_bst = (0.5j * (u0 * u1), 0.5j * (u0 * u2), 0.5j * (u0 * u3))
        t_rot = (w_rot[0] + c_rot[0], w_rot[1] + c_rot[1], w_rot[2] + c_rot[2])
        t_bst = (w_bst[0] + c_bst[0], w_bst[1] + c_bst[1], w_bst[2] + c_bst[2])
        c1_tot = (
            k_val * (t_rot[0] * t_rot[0] + t_rot[1] * t_rot[1] + t_rot[2] * t_rot[2])
            + (t_bst[0] * t_bst[0] + t_bst[1] * t_bst[1] + t_bst[2] * t_bst[2])
        )
        c2_tot = t_rot[0] * t_bst[0] + t_rot[1] * t_bst[1] + t_rot[2] * t_bst[2]
        c2_weyl = w_rot[0] * w_bst[0] + w_rot[1] * w_bst[1] + w_rot[2] * w_bst[2]

        return cls(
            kappa=k_val,
            include_bargmann_partner=include_bargmann_partner,
            algebra=alg,
            weyl_rotations=w_rot,
            weyl_boosts=w_bst,
            clifford_rotations=c_rot,
            clifford_boosts=c_bst,
            total_rotations=t_rot,
            total_boosts=t_bst,
            total_casimir_1=c1_tot,
            total_casimir_2=c2_tot,
            weyl_casimir_2=c2_weyl,
            clifford_normal=normal,
            phase_space_mode=PhaseSpaceKappa.create(k_val),
        )

    def algebra_residuals(self) -> dict[str, float]:
        """Verify 4D ``g_kappa^(4)`` relations, both Casimirs, and 5D Bargmann normal stability."""

        alg = self.algebra
        k_val = self.kappa
        cyc = ((0, 1, 2), (1, 2, 0), (2, 0, 1))

        def check_six(j_ops: tuple[CWElement, CWElement, CWElement], k_ops: tuple[CWElement, CWElement, CWElement]) -> float:
            err = 0.0
            for a, b, c in cyc:
                err = max(err, (alg.graded_commutator(j_ops[a], j_ops[b]) - 1j * j_ops[c]).norm())
                err = max(err, (alg.graded_commutator(j_ops[a], k_ops[b]) - 1j * k_ops[c]).norm())
                err = max(err, (alg.graded_commutator(j_ops[b], k_ops[a]) + 1j * k_ops[c]).norm())
                err = max(err, (alg.graded_commutator(k_ops[a], k_ops[b]) - 1j * k_val * j_ops[c]).norm())
            for a in range(3):
                err = max(err, alg.graded_commutator(j_ops[a], k_ops[a]).norm())
            return float(err)

        all_tot = (*self.total_rotations, *self.total_boosts)
        results = {
            "weyl_g_kappa_4d": check_six(self.weyl_rotations, self.weyl_boosts),
            "clifford_g_kappa_4d": check_six(self.clifford_rotations, self.clifford_boosts),
            "total_g_kappa_4d": check_six(self.total_rotations, self.total_boosts),
            "casimir_1_commutator": float(max(alg.graded_commutator(self.total_casimir_1, g).norm() for g in all_tot)),
            "casimir_2_commutator": float(max(alg.graded_commutator(self.total_casimir_2, g).norm() for g in all_tot)),
            "orbital_helicity_zero": float(self.weyl_casimir_2.norm()),
            "boson_fermion_commute": float(
                max(
                    alg.graded_commutator(w, c).norm()
                    for w in (*self.weyl_rotations, *self.weyl_boosts)
                    for c in (*self.clifford_rotations, *self.clifford_boosts)
                )
            ),
        }
        if self.clifford_normal is not None:
            results["normal_stabilized"] = float(
                max(
                    alg.graded_commutator(g, self.clifford_normal).norm()
                    for g in (*self.clifford_rotations, *self.clifford_boosts)
                )
            )
            results["normal_square"] = float((self.clifford_normal * self.clifford_normal - k_val).norm())
        return results


@dataclass(frozen=True)
class FourSimplexFiveFacetCW:
    """Five-facet 4D Weyl boundary closure algebra ``sum_{a=0}^4 G_a`` in ``CW(E, B)``."""

    kappa: float
    algebra: CliffordWeylAlgebra
    facet_rotations: tuple[tuple[CWElement, CWElement, CWElement], ...]
    facet_boosts: tuple[tuple[CWElement, CWElement, CWElement], ...]
    total_rotations: tuple[CWElement, CWElement, CWElement]
    total_boosts: tuple[CWElement, CWElement, CWElement]
    evidence: EvidenceTier = EvidenceTier.EXACT

    @classmethod
    def create(cls, kappa: float) -> FourSimplexFiveFacetCW:
        k_val = float(kappa)
        if not np.isfinite(k_val):
            raise ValueError("kappa must be finite")
        names: list[str] = []
        for f_idx in range(5):
            for axis in range(4):
                names.extend([f"q{f_idx}_{axis}", f"p{f_idx}_{axis}"])
        n_b = len(names)
        sigma = np.zeros((n_b, n_b), dtype=float)
        for mode in range(n_b // 2):
            sigma[2 * mode, 2 * mode + 1] = 1.0
            sigma[2 * mode + 1, 2 * mode] = -1.0
        alg = CliffordWeylAlgebra(
            OrthosymplecticData.from_blocks(
                boson_names=tuple(names),
                symplectic=sigma,
                fermion_names=(),
                metric=np.zeros((0, 0), dtype=float),
            )
        )
        f_rots: list[tuple[CWElement, CWElement, CWElement]] = []
        f_bsts: list[tuple[CWElement, CWElement, CWElement]] = []
        for f_idx in range(5):
            q0, p0 = alg.generator(f"q{f_idx}_0"), alg.generator(f"p{f_idx}_0")
            q1, p1 = alg.generator(f"q{f_idx}_1"), alg.generator(f"p{f_idx}_1")
            q2, p2 = alg.generator(f"q{f_idx}_2"), alg.generator(f"p{f_idx}_2")
            q3, p3 = alg.generator(f"q{f_idx}_3"), alg.generator(f"p{f_idx}_3")
            f_rots.append((q2 * p3 - q3 * p2, q3 * p1 - q1 * p3, q1 * p2 - q2 * p1))
            f_bsts.append((q0 * p1 - k_val * (q1 * p0), q0 * p2 - k_val * (q2 * p0), q0 * p3 - k_val * (q3 * p0)))

        tot_r = (
            sum((r[0] for r in f_rots), alg.zero()),
            sum((r[1] for r in f_rots), alg.zero()),
            sum((r[2] for r in f_rots), alg.zero()),
        )
        tot_b = (
            sum((b[0] for b in f_bsts), alg.zero()),
            sum((b[1] for b in f_bsts), alg.zero()),
            sum((b[2] for b in f_bsts), alg.zero()),
        )
        return cls(
            kappa=k_val,
            algebra=alg,
            facet_rotations=tuple(f_rots),
            facet_boosts=tuple(f_bsts),
            total_rotations=tot_r,
            total_boosts=tot_b,
        )

    def closure_algebra_residuals(self) -> dict[str, float]:
        """Verify inter-facet commutativity and total 5-facet ``g_kappa^(4)`` closure algebra."""

        alg = self.algebra
        k_val = self.kappa
        cyc = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        j_tot, k_tot = self.total_rotations, self.total_boosts
        tot_err = 0.0
        for a, b, c in cyc:
            tot_err = max(tot_err, (alg.graded_commutator(j_tot[a], j_tot[b]) - 1j * j_tot[c]).norm())
            tot_err = max(tot_err, (alg.graded_commutator(j_tot[a], k_tot[b]) - 1j * k_tot[c]).norm())
            tot_err = max(tot_err, (alg.graded_commutator(j_tot[b], k_tot[a]) + 1j * k_tot[c]).norm())
            tot_err = max(tot_err, (alg.graded_commutator(k_tot[a], k_tot[b]) - 1j * k_val * j_tot[c]).norm())
        for a in range(3):
            tot_err = max(tot_err, alg.graded_commutator(j_tot[a], k_tot[a]).norm())
        cross_err = max(
            alg.graded_commutator(self.facet_boosts[0][0], self.facet_boosts[1][1]).norm(),
            alg.graded_commutator(self.facet_rotations[0][0], self.facet_rotations[4][1]).norm(),
        )
        return {
            "total_closure_g_kappa_4d": float(tot_err),
            "inter_facet_commute": float(cross_err),
        }


# ---------------------------------------------------------------------------
# K_5 matter / focusing / bipartite reflection-positivity probes (Tier C / A)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FourSimplexMatterProbe:
    """``K_5`` Dirac/focusing probe driven by a 4-simplex rotor holonomy (Tier C).

    When ``mass == 0`` (or whenever the flat ``K_5`` Dirac operator has a zero mode),
    ``graph_determinant_ratio`` is ``None`` instead of dividing by zero, while
    ``flat_min_singular_value`` and ``curved_min_singular_value`` provide the
    massless spectral-lifting diagnostic. Similarly, when the covariant boson
    Laplacian or focusing operator is singular (e.g., massless parabolic holonomy),
    ``focusing``, ``graded_weight``, and/or ``gaussian_state`` are reported as ``None``
    alongside ``laplacian_min_eigenvalue``.
    """

    causal_type: FourSimplexCausalType
    kappa: float
    holonomy_angle: float
    holonomy_kind: str
    lorentz_holonomy: np.ndarray
    spin_holonomy: np.ndarray
    spin_lift_residual: float
    spectral_obstruction: complex
    metric_defect: float
    fermion_determinant: complex
    flat_fermion_determinant: complex
    graph_determinant_ratio: complex | None
    flat_min_singular_value: float
    curved_min_singular_value: float
    laplacian_min_eigenvalue: float
    focusing: FocusingResult | None
    graded_weight: GradedWeight | None
    gaussian_state: GaussianPositivityReport | None
    evidence: EvidenceTier = EvidenceTier.MODEL


def four_simplex_matter_probe(
    simplex: SpacetimeFourSimplex,
    *,
    holonomy_angle: float = 0.5,
    mass: float = 0.7,
    focusing_coupling: float = 0.05,
    observer: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    thermal_scale: float = 0.5,
) -> FourSimplexMatterProbe:
    """Attach a ``K_5`` Dirac/focusing matter probe with one active 4D holonomy link (Tier C)."""

    theta = float(holonomy_angle)
    m_val = float(mass)
    if not np.isfinite(theta):
        raise ValueError("holonomy_angle must be finite")
    if not np.isfinite(m_val):
        raise ValueError("mass must be finite")
    if simplex.causal_type is FourSimplexCausalType.EUCLIDEAN:
        v1 = [0.0, 1.0, 0.0, 0.0]
        v2 = [0.0, 0.0, 1.0, 0.0]
        h_kind = "elliptic"
    elif simplex.causal_type is FourSimplexCausalType.LORENTZIAN:
        v1 = [1.0, 0.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0, 0.0]
        h_kind = "hyperbolic"
    else:
        v1 = [_INV_SQRT2, 0.0, 0.0, _INV_SQRT2]
        v2 = [0.0, 1.0, 0.0, 0.0]
        h_kind = "parabolic"

    biv = bivector_from_vectors(v1, v2)
    versor = bivector_exp(-0.5 * theta * biv)
    lam = lorentz_from_versor(versor)
    u_spin = np.asarray(expm(-theta * spin_plane_generator(v1, v2)), dtype=complex)
    lift_residual = float(np.linalg.norm(spinor_vector_action(u_spin) - lam))

    vertices = simplex.labels
    edges = tuple(combinations(vertices, 2))
    active = (vertices[0], vertices[4])
    eye4 = np.eye(4, dtype=complex)
    flat_links = tuple(eye4 for _ in edges)
    curved_links = tuple(u_spin if e == active else eye4 for e in edges)
    flat_graph = MatterGraph(vertices=vertices, edges=edges, links=flat_links, mass=m_val, name="four-simplex-K5-flat")
    curved_graph = MatterGraph(vertices=vertices, edges=edges, links=curved_links, mass=m_val, name="four-simplex-K5")

    flat_sv = np.linalg.svd(flat_graph.dirac_matrix, compute_uv=False)
    curved_sv = np.linalg.svd(curved_graph.dirac_matrix, compute_uv=False)
    flat_min_sv = float(flat_sv[-1])
    curved_min_sv = float(curved_sv[-1])
    flat_det = flat_graph.determinant
    curved_det = curved_graph.determinant
    if abs(flat_det) <= 1e-15 * max(1.0, abs(curved_det)) or flat_min_sv <= 1e-12 * max(1.0, float(flat_sv[0])):
        det_ratio: complex | None = None
    else:
        det_ratio = complex(curved_det / flat_det)

    metric = dirac_fiber_metric(observer)
    laplacian = covariant_laplacian(vertices, edges, curved_links, m_val, fiber_metrics=[metric] * 5)
    lap_eigs = np.linalg.eigvalsh(laplacian)
    lap_min = float(lap_eigs[0])
    lap_max = float(lap_eigs[-1])

    area_scale = (
        sum(t.metric_area if t.causal_type is not None else t.bargmann_null_area for t in simplex.triangles) / 10.0
    )
    potential = vertex_potential([metric] * 5, [focusing_coupling * area_scale] * 5)

    foc: FocusingResult | None
    weight: GradedWeight | None
    gauss: GaussianPositivityReport | None
    if lap_min > 1e-12 * max(1.0, lap_max):
        foc = focusing_analysis(laplacian, potential)
        weight = graded_weight(curved_graph.dirac_matrix, foc)
        try:
            gauss = tetrahedron_gaussian_state(foc.focusing_operator, thermal_scale=thermal_scale)
        except ValueError:
            gauss = None
    else:
        foc = None
        weight = None
        gauss = None

    return FourSimplexMatterProbe(
        causal_type=simplex.causal_type,
        kappa=simplex.kappa,
        holonomy_angle=theta,
        holonomy_kind=h_kind,
        lorentz_holonomy=lam,
        spin_holonomy=u_spin,
        spin_lift_residual=lift_residual,
        spectral_obstruction=spin_holonomy_obstruction(u_spin),
        metric_defect=holonomy_metric_defect(u_spin, metric),
        fermion_determinant=curved_det,
        flat_fermion_determinant=flat_det,
        graph_determinant_ratio=det_ratio,
        flat_min_singular_value=flat_min_sv,
        curved_min_singular_value=curved_min_sv,
        laplacian_min_eigenvalue=lap_min,
        focusing=foc,
        graded_weight=weight,
        gaussian_state=gauss,
    )


def four_simplex_bipartite_reflection(
    *,
    t_in_half: float = 1.0,
    t_cross_02: float = 1.0,
    t_cross_13: float = -1.0,
    density_coupling: float = 0.25,
    beta: float = 1.0,
    even_only: bool = False,
) -> GradedReflectionReport:
    """Bipartite reflection positivity on a 4-cycle subgraph inside the ``K_5`` 1-skeleton (Tier A)."""

    return tetrahedron_bipartite_reflection(
        t_in_half=t_in_half,
        t_cross_02=t_cross_02,
        t_cross_13=t_cross_13,
        density_coupling=density_coupling,
        beta=beta,
        even_only=even_only,
    )
