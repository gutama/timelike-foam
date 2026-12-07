"""Global shared-tetrahedron dual spin connection across Euclidean, Lorentzian, and Carroll geometries.

Constructs the dual spin connection on an arbitrary validated 4D simplicial
complex from ``BulkComplexGeometry`` (``kappa != 0``) or
``CarrollBulkGeometry`` (``kappa = 0``):

* ``kappa > 0`` (**Euclidean**): ``SO(4) / Spin(4)`` gluing with Hermitian
  ``Cl(4,0)`` gamma matrices and identity fiber metrics ``I_4``.
* ``kappa < 0`` (**Lorentzian**): ``SO^+(1,3) / Spin^+(1,3)`` gluing across
  both spacelike and timelike shared tetrahedra, canonical permutation-invariant
  and ``SO^+(1,3)``-equivariant unit future-timelike observers ``N_i``, and
  positive-definite Dirac fiber metrics ``H(N_i) = gamma_0 N_i-slash``.
* ``kappa = 0`` (**Intrinsic Carroll**): volume-preserving ``ISO(3)`` gluing
  across spacelike shared tetrahedra, ``O(1)`` spatial ``Spin(3)`` links
  matching the ``kappa -> 0`` limit, and faithful 4x4 upper-triangular
  ``\\widetilde{ISO}(3)`` Carroll shear links carrying parabolic curvature.

Reconstructed simplices from ``from_edge_squares`` live in arbitrary eigenbases,
so raw gluing matrices need not lie near the identity. Global ``Z_2``-consistent
spin lifts are obtained for ``kappa != 0`` by lifting a BFS spanning tree of the
dual graph via ``global_spin_lift`` and applying principal-branch lifting to pure
curvature holonomies in the tree-aligned gauge.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, cosh, pi, sqrt
from typing import cast

import numpy as np
from scipy.linalg import block_diag, expm, schur

from .bulk_geometry import BulkComplexGeometry, CarrollBulkGeometry
from .bulk_regge import BulkDomainError
from .conventions import EvidenceTier, FaceCausalType
from .curvature import (
    euclidean_gamma_matrices,
    holonomy_metric_defect,
    lorentzian_gamma_matrices,
)
from .lorentz import MINKOWSKI_METRIC, PAULI
from .reconstruction import _canonical_edge
from .simplicial_complex import SimplicialFourComplex, Tetrahedron, Triangle
from .spacetime_four_simplex import SpacetimeFourSimplex
from .spacetime_tetrahedron import TetrahedronCausalType

__all__ = [
    "BulkDomainError",
    "ComplexSpinConnection",
    "build_complex_spin_connection",
    "canonical_simplex_observer",
    "carroll_spin_matrix",
    "global_spin_lift",
]


def _frozen_matrices(mats: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    out = tuple(np.array(m, dtype=complex, copy=True) for m in mats)
    for arr in out:
        arr.setflags(write=False)
    return out


_EUCLIDEAN_GAMMA: tuple[np.ndarray, ...] = _frozen_matrices(euclidean_gamma_matrices())
_LORENTZIAN_GAMMA: tuple[np.ndarray, ...] = _frozen_matrices(lorentzian_gamma_matrices())
_LORENTZIAN_GAMMA_UP: tuple[np.ndarray, ...] = _frozen_matrices(
    tuple(float(MINKOWSKI_METRIC[mu, mu]) * _LORENTZIAN_GAMMA[mu] for mu in range(4))
)
_EUCLIDEAN_GAMMA_STACK: np.ndarray = np.stack(_EUCLIDEAN_GAMMA, axis=0)
_LORENTZIAN_GAMMA_STACK: np.ndarray = np.stack(_LORENTZIAN_GAMMA, axis=0)
_PAULI_STACK: np.ndarray = np.stack(PAULI, axis=0)
for _cached in (_EUCLIDEAN_GAMMA_STACK, _LORENTZIAN_GAMMA_STACK, _PAULI_STACK):
    _cached.setflags(write=False)


@dataclass(frozen=True)
class ComplexSpinConnection:
    """Global dual spin connection, observer fiber metrics, and hinge holonomies."""

    complex: SimplicialFourComplex
    kappa: float
    rotations: dict[tuple[int, int], np.ndarray]
    translations: dict[tuple[int, int], np.ndarray]
    links: dict[tuple[int, int], np.ndarray]
    carroll_shear_links: dict[tuple[int, int], np.ndarray] | None
    shared_facet_normals: dict[tuple[int, int], np.ndarray]
    observers: dict[int, np.ndarray]
    fiber_metrics: tuple[np.ndarray, ...]
    hinge_holonomies: dict[Triangle, tuple[np.ndarray, np.ndarray]]
    shape_residual: float
    spin_residual: float
    hinge_residual: float
    carroll_shear_defect: float
    max_holonomy_commutator: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def _s_diag(kappa: float) -> np.ndarray:
    if kappa == 0.0:
        return np.ones(4, dtype=float)
    return np.array([sqrt(abs(kappa)), 1.0, 1.0, 1.0], dtype=float)


def _unit_signature_metric(kappa: float) -> np.ndarray:
    if kappa > 0.0:
        return -np.eye(4, dtype=float)
    if kappa < 0.0:
        return MINKOWSKI_METRIC.copy()
    return np.diag([0.0, -1.0, -1.0, -1.0])


def canonical_simplex_observer(simplex: SpacetimeFourSimplex) -> np.ndarray:
    """Return the canonical permutation-invariant, ``SO^+(1,3)``-equivariant observer.

    For ``kappa >= 0``, returns ``(1, 0, 0, 0)``.
    For ``kappa < 0``, sums future-directed unit normals of all spacelike facets
    (or, if none exist, future-directed unit vectors of timelike edges, with a
    covariant centroid-Gram timelike eigenvector fallback) and ``eta``-normalizes.
    """
    if simplex.kappa >= 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    s_diag = _s_diag(simplex.kappa)
    eta = MINKOWSKI_METRIC
    hat_pts = simplex.coordinates * s_diag[None, :]

    obs_sum = np.zeros(4, dtype=float)
    has_spacelike_facet = False
    for facet in simplex.facets:
        if facet.causal_type is TetrahedronCausalType.SPACELIKE:
            if facet.outward_normal is None:
                raise BulkDomainError(
                    f"spacelike facet {facet.vertices} in simplex {simplex.labels} lacks a normal"
                )
            hat_n = facet.outward_normal * s_diag
            n_sq = float(hat_n @ eta @ hat_n)
            if n_sq <= 0.0:
                raise BulkDomainError(
                    f"spacelike facet {facet.vertices} in simplex {simplex.labels} normal is not timelike"
                )
            sgn = 1.0 if float(hat_n[0]) >= 0.0 else -1.0
            obs_sum += (sgn / sqrt(n_sq)) * hat_n
            has_spacelike_facet = True

    if not has_spacelike_facet:
        es_map = simplex.edge_squares
        edge_scale = max((abs(val) for val in es_map.values()), default=1.0)
        if edge_scale == 0.0:
            edge_scale = 1.0
        has_timelike_edge = False
        for a in range(5):
            for b in range(a + 1, 5):
                s_ab = es_map[_canonical_edge(simplex.labels[a], simplex.labels[b])]
                if s_ab > 1e-12 * edge_scale:
                    hat_dv = hat_pts[b] - hat_pts[a]
                    dv_sq = float(hat_dv @ eta @ hat_dv)
                    if dv_sq <= 0.0:
                        raise BulkDomainError(
                            f"timelike edge ({simplex.labels[a]}, {simplex.labels[b]}) lost causal norm"
                        )
                    sgn = 1.0 if float(hat_dv[0]) >= 0.0 else -1.0
                    obs_sum += (sgn / sqrt(dv_sq)) * hat_dv
                    has_timelike_edge = True

        if not has_timelike_edge:
            centered = hat_pts - hat_pts.mean(axis=0)
            s_cov = centered.T @ centered
            s_cov = 0.5 * (s_cov + s_cov.T)
            vals_s, vecs_s = np.linalg.eigh(s_cov)
            if float(vals_s[0]) <= 0.0:
                raise BulkDomainError(
                    f"degenerate Lorentzian simplex {simplex.labels} in observer fallback"
                )
            s_half = vecs_s @ np.diag(np.sqrt(vals_s)) @ vecs_s.T
            m_sym = 0.5 * (s_half @ eta @ s_half + (s_half @ eta @ s_half).T)
            vals_m, vecs_m = np.linalg.eigh(m_sym)
            obs_sum = s_half @ vecs_m[:, int(np.argmax(vals_m))]
            if float(obs_sum[0]) < 0.0:
                obs_sum = -obs_sum

    obs_sq = float(obs_sum @ eta @ obs_sum)
    if obs_sq <= 0.0 or float(obs_sum[0]) <= 0.0:
        raise BulkDomainError(
            f"canonical observer for simplex {simplex.labels} is not future-timelike"
        )
    return np.asarray(obs_sum / sqrt(obs_sq), dtype=float)


def _spatial_simplex_frame_3d(coords: np.ndarray, labels: tuple[int, ...]) -> np.ndarray:
    edges = (coords[1:4, 1:] - coords[0, 1:]).T
    cols = np.zeros((3, 3), dtype=float)
    for k in range(3):
        vec = edges[:, k].copy()
        for _ in range(2):
            for prev in range(k):
                vec = vec - float(np.dot(cols[:, prev], vec)) * cols[:, prev]
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            raise BulkDomainError(f"degenerate 3D spatial projection in Carroll simplex {labels}")
        cols[:, k] = vec / norm
    if float(np.linalg.det(cols)) < 0.0:
        cols[:, 2] *= -1.0
    return cols


def _so_skew_log(orth_mat: np.ndarray) -> np.ndarray:
    """Real skew-symmetric logarithm ``Omega`` of any ``M in SO(n)`` via real Schur."""
    dim = orth_mat.shape[0]
    t_raw, z_raw = schur(orth_mat, output="real")
    t_mat = np.asarray(t_raw, dtype=float)
    z_mat = np.asarray(z_raw, dtype=float)

    omega_t = np.zeros((dim, dim), dtype=float)
    neg_ones: list[int] = []
    idx = 0
    while idx < dim:
        if idx + 1 < dim and abs(float(t_mat[idx + 1, idx])) > 0.0:
            c_val = 0.5 * (float(t_mat[idx, idx]) + float(t_mat[idx + 1, idx + 1]))
            s_val = 0.5 * (float(t_mat[idx + 1, idx]) - float(t_mat[idx, idx + 1]))
            angle = float(np.arctan2(s_val, c_val))
            omega_t[idx, idx + 1] = -angle
            omega_t[idx + 1, idx] = angle
            idx += 2
        else:
            if float(t_mat[idx, idx]) < 0.0:
                neg_ones.append(idx)
            idx += 1

    if len(neg_ones) % 2 != 0:
        raise BulkDomainError("proper orthogonal matrix has an odd number of -1 eigenvalues")
    for pair_idx in range(0, len(neg_ones), 2):
        p_i, p_j = neg_ones[pair_idx], neg_ones[pair_idx + 1]
        omega_t[p_i, p_j] = -pi
        omega_t[p_j, p_i] = pi

    omega = z_mat @ omega_t @ z_mat.T
    omega = 0.5 * (omega - omega.T)
    if float(np.linalg.norm(expm(omega) - orth_mat)) > 1e-8 * max(1.0, float(np.linalg.norm(orth_mat))):
        raise BulkDomainError("failed to extract real skew-symmetric logarithm in SO(n)")
    return omega


def _spin4_from_skew(omega: np.ndarray, gamma: Sequence[np.ndarray]) -> np.ndarray:
    gen = np.zeros((4, 4), dtype=complex)
    for a in range(4):
        for b in range(a + 1, 4):
            gen += 0.5 * float(omega[a, b]) * (gamma[a] @ gamma[b])
    return np.asarray(expm(gen), dtype=complex)


def _spin13_from_lorentz_generator(
    omega: np.ndarray,
    gamma_up: Sequence[np.ndarray],
) -> np.ndarray:
    c_raw = MINKOWSKI_METRIC @ omega
    c_mat = 0.5 * (c_raw - c_raw.T)
    gen = np.zeros((4, 4), dtype=complex)
    for a in range(4):
        for b in range(a + 1, 4):
            gen += 0.5 * float(c_mat[a, b]) * (gamma_up[a] @ gamma_up[b])
    return np.asarray(expm(gen), dtype=complex)


def _lorentz_polar_spin_lift(
    mat: np.ndarray,
    gamma_up: Sequence[np.ndarray],
) -> np.ndarray:
    """Continuous Cartan polar lift of ``M in SO^+(1,3)`` to ``Spin^+(1,3)``."""
    u_svd, sig_vals, vh_svd = np.linalg.svd(mat)
    if float(sig_vals[-1]) <= 0.0:
        raise BulkDomainError("polar decomposition encountered non-positive eigenvalue")
    omega_b = u_svd @ np.diag(np.log(sig_vals)) @ u_svd.T
    r_mat = u_svd @ vh_svd
    if (
        abs(float(r_mat[0, 0]) - 1.0) > 1e-7
        or float(np.linalg.norm(r_mat[0, 1:])) > 1e-7
        or float(np.linalg.norm(r_mat[1:, 0])) > 1e-7
    ):
        raise BulkDomainError("polar rotation factor is not purely spatial")
    omega_r = np.zeros((4, 4), dtype=float)
    omega_r[1:, 1:] = _so_skew_log(r_mat[1:, 1:])
    u_b = _spin13_from_lorentz_generator(omega_b, gamma_up)
    u_r = _spin13_from_lorentz_generator(omega_r, gamma_up)
    return np.asarray(u_b @ u_r, dtype=complex)


def _spin3_from_skew(omega3: np.ndarray) -> np.ndarray:
    theta_0 = float(omega3[2, 1])
    theta_1 = float(omega3[0, 2])
    theta_2 = float(omega3[1, 0])
    gen = -0.5j * (theta_0 * PAULI[0] + theta_1 * PAULI[1] + theta_2 * PAULI[2])
    return np.asarray(expm(gen), dtype=complex)


def carroll_spin_matrix(u3: np.ndarray, shear_vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """Build faithful 4x4 upper-triangular ``\\widetilde{ISO}(3)`` Carroll matrix.

    ``[[U_3, (i/2)(v . sigma) U_3], [0, U_3]]``, where ``v`` is the spatial-target
    Carroll shear vector (``v = R_3 M[0, 1:]`` for ``M = [[1, M_01], [0, R_3]]``).
    """
    u3_arr = np.asarray(u3, dtype=complex)
    if u3_arr.shape != (2, 2):
        raise ValueError("u3 must have shape (2, 2)")
    v_arr = np.asarray(shear_vector, dtype=float)
    if v_arr.shape != (3,):
        raise ValueError("shear_vector must have shape (3,)")
    v_slash = (
        float(v_arr[0]) * PAULI[0] + float(v_arr[1]) * PAULI[1] + float(v_arr[2]) * PAULI[2]
    )
    upper_right = 0.5j * (v_slash @ u3_arr)
    zeros = np.zeros((2, 2), dtype=complex)
    return np.asarray(np.block([[u3_arr, upper_right], [zeros, u3_arr]]), dtype=complex)


def global_spin_lift(matrix: np.ndarray, *, kappa: float) -> np.ndarray:
    """Globally lift an arbitrary element of ``SO(4)``, ``SO^+(1,3)``, or ``ISO(3)``."""
    mat = np.asarray(matrix, dtype=float)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise ValueError("matrix must be a finite (4, 4) array")
    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")

    if k_val > 0.0:
        if (
            float(np.linalg.norm(mat.T @ mat - np.eye(4))) > 1e-8
            or abs(float(np.linalg.det(mat)) - 1.0) > 1e-8
        ):
            raise BulkDomainError("matrix is not in SO(4)")
        return _spin4_from_skew(_so_skew_log(mat), _EUCLIDEAN_GAMMA)

    if k_val < 0.0:
        eta = MINKOWSKI_METRIC
        if (
            float(np.linalg.norm(mat.T @ eta @ mat - eta)) > 1e-8
            or abs(float(np.linalg.det(mat)) - 1.0) > 1e-8
            or float(mat[0, 0]) <= 0.0
        ):
            raise BulkDomainError("matrix is not in SO^+(1,3)")
        return _lorentz_polar_spin_lift(mat, _LORENTZIAN_GAMMA_UP)

    e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    g0 = _unit_signature_metric(0.0)
    if (
        float(np.linalg.norm(mat @ e0 - e0)) > 1e-8
        or float(np.linalg.norm(mat.T @ g0 @ mat - g0)) > 1e-8
        or abs(float(np.linalg.det(mat)) - 1.0) > 1e-8
    ):
        raise BulkDomainError("matrix is not in volume-preserving ISO(3)")
    r3 = mat[1:, 1:]
    u3 = _spin3_from_skew(_so_skew_log(r3))
    return carroll_spin_matrix(u3, r3 @ mat[0, 1:])


def _near_flat_principal_spin_lift(
    m_aligned: np.ndarray,
    *,
    kappa: float,
    gamma_e: Sequence[np.ndarray],
    gamma_up: Sequence[np.ndarray],
) -> np.ndarray:
    diff = m_aligned - np.eye(4, dtype=float)
    distance = float(np.linalg.norm(diff, ord=2))
    if distance >= 1.0:
        raise BulkDomainError("gluing is outside the regular near-flat spin patch")

    if kappa > 0.0:
        if (
            float(np.linalg.norm(m_aligned.T @ m_aligned - np.eye(4))) > 1e-8
            or abs(float(np.linalg.det(m_aligned)) - 1.0) > 1e-8
        ):
            raise BulkDomainError("spin logarithm is not skew-symmetric")
        if distance <= 0.25:
            omega = _small_cayley_log(m_aligned, diff)
            return _spin4_from_skew(0.5 * (omega - omega.T), gamma_e)
        return _spin4_from_skew(_so_skew_log(m_aligned), gamma_e)

    eta = MINKOWSKI_METRIC
    if (
        float(np.linalg.norm(m_aligned.T @ eta @ m_aligned - eta)) > 1e-8
        or abs(float(np.linalg.det(m_aligned)) - 1.0) > 1e-8
        or float(m_aligned[0, 0]) <= 0.0
    ):
        raise BulkDomainError("Lorentzian spin logarithm is not metric-skew")
    if distance <= 0.25:
        return _spin13_from_lorentz_generator(_small_cayley_log(m_aligned, diff), gamma_up)
    return _lorentz_polar_spin_lift(m_aligned, gamma_up)


def _small_cayley_log(mat: np.ndarray, diff: np.ndarray) -> np.ndarray:
    """Principal log via 2 atanh((M-I)(M+I)^-1) for ||M-I||_2 <= 1/4.

    The Cayley norm is at most 1/7, so the odd-power tail converges rapidly.
    Evaluation relative to the first nonzero term preserves tiny rotations
    and boosts instead of rounding them to an identity based on angle size.
    """
    cayley = np.linalg.solve((mat + np.eye(mat.shape[0])).T, diff.T).T
    cayley_sq = cayley @ cayley
    term = cayley.copy()
    result = term.copy()
    threshold = np.finfo(float).eps * float(np.linalg.norm(cayley))
    for order in range(3, 41, 2):
        term = term @ cayley_sq
        increment = term / order
        result += increment
        if float(np.linalg.norm(increment)) <= threshold:
            break
    return 2.0 * result


def _align_unit_signature_pair(
    left: SpacetimeFourSimplex,
    right: SpacetimeFourSimplex,
    shared: Tetrahedron,
    *,
    s_diag: np.ndarray,
    eta: np.ndarray,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Align ``right`` into ``left`` across ``shared`` in unit-signature coordinates.

    Returns ``(hat_M_ij, hat_b_ij, hat_n_i, hat_n_j, shape_residual)``.
    """
    shared_set = set(shared)
    anchor = shared[0]

    p_l = {lbl: left.coordinates[idx] * s_diag for idx, lbl in enumerate(left.labels)}
    p_r = {lbl: right.coordinates[idx] * s_diag for idx, lbl in enumerate(right.labels)}
    l_tang = [p_l[v] - p_l[anchor] for v in shared[1:]]
    r_tang = [p_r[v] - p_r[anchor] for v in shared[1:]]

    l_facet = next(f for f in left.facets if set(f.vertices) == shared_set)
    r_facet = next(f for f in right.facets if set(f.vertices) == shared_set)
    if l_facet.outward_normal is None or r_facet.outward_normal is None:
        raise BulkDomainError(f"shared tetrahedron {shared} lacks an outward normal")
    if kappa == 0.0 and (
        l_facet.causal_type is not TetrahedronCausalType.SPACELIKE
        or r_facet.causal_type is not TetrahedronCausalType.SPACELIKE
    ):
        raise BulkDomainError(f"Carroll shared tetrahedron {shared} must be spacelike")

    n_l = np.asarray(l_facet.outward_normal * s_diag, dtype=float)
    n_r = np.asarray(r_facet.outward_normal * s_diag, dtype=float)
    hat_alpha_l = np.asarray(l_facet.outward_conormal / s_diag, dtype=float)

    l_apex = next(v for v in left.labels if v not in shared_set)
    r_apex = next(v for v in right.labels if v not in shared_set)
    l_side = float(hat_alpha_l @ (p_l[l_apex] - p_l[anchor]))

    src = np.column_stack([*r_tang, n_r])
    try:
        src_inv = np.linalg.inv(src)
    except np.linalg.LinAlgError as exc:
        raise BulkDomainError(f"singular alignment frame on shared tetrahedron {shared}") from exc

    e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    a_pts = np.vstack([p_l[v] for v in shared])
    b_pts = np.vstack([p_r[v] for v in shared])
    tet_scale = max(1e-30, float(np.max(np.linalg.norm(a_pts - a_pts[0], axis=1))))

    for nsgn in (1, -1):
        tgt = np.column_stack([*l_tang, float(nsgn) * n_l])
        mat = tgt @ src_inv
        trans = p_l[anchor] - mat @ p_r[anchor]
        r_apex_mapped = mat @ p_r[r_apex] + trans
        r_side = float(hat_alpha_l @ (r_apex_mapped - p_l[anchor]))
        if l_side * r_side < 0.0:
            det_val = float(np.linalg.det(mat))
            if det_val <= 0.0:
                raise BulkDomainError(
                    f"shared tetrahedron {shared} gluing reversed orientation (det={det_val:.3e})"
                )
            shared_res = float(
                np.max(np.linalg.norm((mat @ b_pts.T).T + trans - a_pts, axis=1)) / tet_scale
            )
            metric_res = float(np.linalg.norm(mat.T @ eta @ mat - eta))
            det_res = abs(det_val - 1.0)
            rad_res = float(np.linalg.norm(mat @ e0 - e0)) if kappa == 0.0 else 0.0
            sp_res = (
                float(np.linalg.norm(mat[1:, 1:].T @ mat[1:, 1:] - np.eye(3)))
                if kappa == 0.0
                else 0.0
            )
            shape_res = max(shared_res, metric_res, det_res, rad_res, sp_res)
            return mat, trans, n_l, n_r, shape_res

    raise BulkDomainError(
        f"failed to align simplices across shared tetrahedron {shared} onto opposite sides"
    )


def _compose_cycle(
    cycle: tuple[int, ...],
    rotations: dict[tuple[int, int], np.ndarray],
    translations: dict[tuple[int, int], np.ndarray],
    links: dict[tuple[int, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m_loop = np.eye(4, dtype=float)
    b_loop = np.zeros(4, dtype=float)
    u_loop = np.eye(4, dtype=complex)
    m_len = len(cycle)
    for k in range(m_len):
        a = cycle[k]
        b = cycle[(k + 1) % m_len]
        b_loop = b_loop + m_loop @ translations[(a, b)]
        m_loop = m_loop @ rotations[(a, b)]
        u_loop = u_loop @ links[(a, b)]
    return m_loop, b_loop, u_loop


def _compose_spin_cycle(
    cycle: tuple[int, ...],
    links: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    u_loop = np.eye(4, dtype=complex)
    m_len = len(cycle)
    for k in range(m_len):
        u_loop = u_loop @ links[(cycle[k], cycle[(k + 1) % m_len])]
    return u_loop


def _rotated_cycle(cycle: tuple[int, ...], start_simplex: int) -> tuple[int, ...]:
    idx = cycle.index(start_simplex)
    return cycle[idx:] + cycle[:idx]


def build_complex_spin_connection(
    geometry: BulkComplexGeometry | CarrollBulkGeometry,
) -> ComplexSpinConnection:
    """Build the global shared-tetrahedron dual spin connection and verify all hinge holonomies."""
    if isinstance(geometry, BulkComplexGeometry):
        kappa = float(geometry.kappa)
        if not np.isfinite(kappa) or kappa == 0.0:
            raise ValueError("BulkComplexGeometry requires finite nonzero kappa")
        deficits = geometry.hinge_deficits
        hinge_causal_types: tuple[FaceCausalType, ...] | None = geometry.hinge_causal_types
    elif isinstance(geometry, CarrollBulkGeometry):
        kappa = 0.0
        deficits = geometry.hinge_carroll_deficits
        hinge_causal_types = None
    else:
        raise TypeError(
            "geometry must be a BulkComplexGeometry or CarrollBulkGeometry instance"
        )

    cpx = geometry.complex
    simplices = geometry.simplices
    n_sim = len(cpx.simplices)
    if len(simplices) != n_sim:
        raise ValueError("geometry.simplices length does not match complex")

    s_diag = _s_diag(kappa)
    eta = _unit_signature_metric(kappa)
    gamma_e = _EUCLIDEAN_GAMMA
    gamma_l = _LORENTZIAN_GAMMA
    gamma_up = _LORENTZIAN_GAMMA_UP
    gamma_stack = _LORENTZIAN_GAMMA_STACK if kappa < 0.0 else _EUCLIDEAN_GAMMA_STACK

    observers: dict[int, np.ndarray] = {}
    fiber_list: list[np.ndarray] = []
    for s_idx, sim in enumerate(simplices):
        obs = canonical_simplex_observer(sim)
        observers[s_idx] = obs
        if kappa < 0.0:
            raw_h = gamma_l[0] @ np.tensordot(obs, _LORENTZIAN_GAMMA_STACK, axes=([0], [0]))
            fiber_list.append(0.5 * (raw_h + raw_h.conj().T))
        else:
            fiber_list.append(np.eye(4, dtype=complex))
    fiber_metrics = tuple(fiber_list)

    rotations: dict[tuple[int, int], np.ndarray] = {}
    translations: dict[tuple[int, int], np.ndarray] = {}
    links: dict[tuple[int, int], np.ndarray] = {}
    carroll_shear_links: dict[tuple[int, int], np.ndarray] | None = (
        {} if kappa == 0.0 else None
    )
    shared_facet_normals: dict[tuple[int, int], np.ndarray] = {}
    shape_res = 0.0
    spin_res = 0.0

    for i, j in cpx.dual_edges:
        tau = cpx.dual_edge_tetrahedra[(i, j)]
        m_ij, b_ij, n_i, n_j, edge_shape_res = _align_unit_signature_pair(
            simplices[i],
            simplices[j],
            tau,
            s_diag=s_diag,
            eta=eta,
            kappa=kappa,
        )
        shape_res = max(shape_res, edge_shape_res)

        m_ji = np.linalg.inv(m_ij)
        b_ji = -(m_ji @ b_ij)

        rotations[(i, j)] = m_ij
        rotations[(j, i)] = m_ji
        translations[(i, j)] = b_ij
        translations[(j, i)] = b_ji
        shared_facet_normals[(i, j)] = n_i
        shared_facet_normals[(j, i)] = n_j

    if kappa != 0.0:
        adj: list[list[int]] = [[] for _ in range(n_sim)]
        for i, j in cpx.dual_edges:
            adj[i].append(j)
            adj[j].append(i)
        for nbrs in adj:
            nbrs.sort()

        g_tree: dict[int, np.ndarray] = {0: np.eye(4, dtype=float)}
        tilde_g_tree: dict[int, np.ndarray] = {0: np.eye(4, dtype=complex)}
        tree_edges: set[tuple[int, int]] = set()
        visited = {0}
        queue: deque[int] = deque([0])
        while queue:
            parent = queue.popleft()
            for child in adj[parent]:
                if child in visited:
                    continue
                visited.add(child)
                tree_edges.add((min(parent, child), max(parent, child)))
                queue.append(child)
                m_pc = rotations[(parent, child)]
                g_tree[child] = g_tree[parent] @ m_pc
                tilde_g_tree[child] = tilde_g_tree[parent] @ global_spin_lift(
                    m_pc, kappa=kappa
                )
        if len(visited) != n_sim:
            raise BulkDomainError(
                f"dual graph over simplices is disconnected: visited {len(visited)} of {n_sim}"
            )

        g_tree_inv = {s_idx: np.linalg.inv(mat) for s_idx, mat in g_tree.items()}
        tilde_g_tree_inv = {
            s_idx: np.linalg.inv(mat) for s_idx, mat in tilde_g_tree.items()
        }
        eye4 = np.eye(4, dtype=complex)

        for i, j in cpx.dual_edges:
            m_ij = rotations[(i, j)]
            m_ji = rotations[(j, i)]
            m_aligned = g_tree[i] @ m_ij @ g_tree_inv[j]
            if (i, j) in tree_edges:
                # The spanning-tree gauge makes this link exactly identity,
                # independently of the size of a floating-point residual.
                if float(np.linalg.norm(m_aligned - np.eye(4))) > 1e-8:
                    raise BulkDomainError("spanning-tree alignment is not identity")
                u_aligned = eye4
            else:
                u_aligned = _near_flat_principal_spin_lift(
                    m_aligned,
                    kappa=kappa,
                    gamma_e=gamma_e,
                    gamma_up=gamma_up,
                )
            u_ij = tilde_g_tree_inv[i] @ u_aligned @ tilde_g_tree[j]
            u_ji = np.linalg.inv(u_ij)

            for mat_m, mat_u, mat_u_inv in ((m_ij, u_ij, u_ji), (m_ji, u_ji, u_ij)):
                moved_all = mat_u @ gamma_stack @ mat_u_inv
                target_all = np.einsum("rk,rij->kij", mat_m, gamma_stack)
                diff_all = moved_all - target_all
                spin_res = max(
                    spin_res,
                    float(np.max(np.linalg.norm(diff_all.reshape(4, 16), axis=1))),
                )
                if kappa > 0.0:
                    spin_res = max(
                        spin_res, float(np.linalg.norm(mat_u.conj().T @ mat_u - eye4))
                    )
                else:
                    spin_res = max(
                        spin_res,
                        float(
                            np.linalg.norm(mat_u.conj().T @ gamma_l[0] @ mat_u - gamma_l[0])
                        ),
                    )
            spin_res = max(spin_res, float(np.linalg.norm(u_ij @ u_ji - eye4)))

            links[(i, j)] = u_ij
            links[(j, i)] = u_ji
    else:
        assert isinstance(geometry, CarrollBulkGeometry)
        ref_coords = geometry.reference_coords
        v_idx = cpx.vertex_index
        g_mats: list[np.ndarray] = []
        tilde_g_mats: list[np.ndarray] = []
        tilde_g_invs: list[np.ndarray] = []
        for sim, sigma in zip(simplices, cpx.simplices, strict=True):
            ref_pts = np.vstack([ref_coords[v_idx[v]] for v in sigma])
            f3_sim = _spatial_simplex_frame_3d(sim.coordinates, sim.labels)
            f3_ref = _spatial_simplex_frame_3d(ref_pts, sigma)
            g3_i = f3_ref @ f3_sim.T
            u3_i = _spin3_from_skew(_so_skew_log(g3_i))
            g_mats.append(g3_i)
            tilde_g_mats.append(u3_i)
            tilde_g_invs.append(u3_i.conj().T)

        assert carroll_shear_links is not None
        eye2 = np.eye(2, dtype=complex)
        eye3 = np.eye(3, dtype=float)
        for i, j in cpx.dual_edges:
            m_ij = rotations[(i, j)]
            m_ji = rotations[(j, i)]
            r3_ij = m_ij[1:, 1:]
            r3_aligned = g_mats[i] @ r3_ij @ g_mats[j].T
            if float(np.linalg.norm(r3_aligned - eye3, ord=2)) >= 1.0:
                raise BulkDomainError("gluing is outside the regular near-flat spin patch")
            if float(np.linalg.norm(r3_aligned - eye3)) <= 1e-14 and float(
                np.linalg.norm(r3_ij - eye3)
            ) <= 1e-14:
                u3_ij = eye2.copy()
            else:
                if (
                    float(np.linalg.norm(r3_aligned.T @ r3_aligned - eye3)) > 1e-8
                    or abs(float(np.linalg.det(r3_aligned)) - 1.0) > 1e-8
                ):
                    raise BulkDomainError("Carroll spatial spin logarithm is not skew-symmetric")
                u3_aligned = _spin3_from_skew(_so_skew_log(r3_aligned))
                u3_ij = tilde_g_invs[i] @ u3_aligned @ tilde_g_mats[j]
            u3_ji = u3_ij.conj().T

            for r3_mat, u3_mat in ((r3_ij, u3_ij), (m_ji[1:, 1:], u3_ji)):
                moved3_all = u3_mat @ _PAULI_STACK @ u3_mat.conj().T
                target3_all = np.einsum("ba,bij->aij", r3_mat, _PAULI_STACK)
                diff3_all = moved3_all - target3_all
                spin_res = max(
                    spin_res,
                    float(np.max(np.linalg.norm(diff3_all.reshape(3, 4), axis=1))),
                )
                spin_res = max(spin_res, float(np.linalg.norm(u3_mat.conj().T @ u3_mat - eye2)))

            u_ij = cast(np.ndarray, block_diag(u3_ij, u3_ij))
            u_ji = cast(np.ndarray, block_diag(u3_ji, u3_ji))
            links[(i, j)] = u_ij
            links[(j, i)] = u_ji

            car_ij = carroll_spin_matrix(u3_ij, r3_ij @ m_ij[0, 1:])
            car_ji = carroll_spin_matrix(u3_ji, m_ji[1:, 1:] @ m_ji[0, 1:])
            spin_res = max(spin_res, float(np.linalg.norm(car_ij @ car_ji - np.eye(4))))
            carroll_shear_links[(i, j)] = car_ij
            carroll_shear_links[(j, i)] = car_ji

    hinge_holonomies: dict[Triangle, tuple[np.ndarray, np.ndarray]] = {}
    hinge_res = 0.0
    carroll_shear_defect = 0.0
    loop_source_links = carroll_shear_links if carroll_shear_links is not None else links

    for h_idx, h in enumerate(cpx.interior_triangles):
        cycle = cpx.hinge_cycles[h]
        m_loop, b_loop, u_loop = _compose_cycle(cycle, rotations, translations, loop_source_links)
        hinge_holonomies[h] = (m_loop, u_loop)

        base_sim = simplices[cycle[0]]
        base_map = {
            lbl: base_sim.coordinates[idx] * s_diag for idx, lbl in enumerate(base_sim.labels)
        }
        h_pts = np.vstack([base_map[v] for v in h])
        h_scale = max(1e-30, float(np.max(np.linalg.norm(h_pts - h_pts[0], axis=1))))
        fixed_res = float(np.max(np.linalg.norm((m_loop @ h_pts.T).T + b_loop - h_pts, axis=1)) / h_scale)
        hinge_res = max(hinge_res, fixed_res)

        eps = float(deficits[h_idx])
        if kappa != 0.0:
            assert hinge_causal_types is not None
            is_timelike_hinge = hinge_causal_types[h_idx] is FaceCausalType.TIMELIKE
            if kappa > 0.0 or is_timelike_hinge:
                hinge_res = max(
                    hinge_res,
                    abs(float(np.trace(m_loop)) - (2.0 + 2.0 * cos(eps))),
                    abs(complex(np.trace(u_loop)) - 4.0 * cos(0.5 * eps)),
                )
            else:
                hinge_res = max(
                    hinge_res,
                    abs(float(np.trace(m_loop)) - (2.0 + 2.0 * cosh(eps))),
                    abs(complex(np.trace(u_loop)) - 4.0 * cosh(0.5 * eps)),
                )
        else:
            v_loop_norm = float(np.linalg.norm(m_loop[0, 1:]))
            defect_h = holonomy_metric_defect(u_loop, np.eye(4, dtype=complex))
            carroll_shear_defect += defect_h
            hinge_res = max(
                hinge_res,
                abs(v_loop_norm - abs(eps)),
                float(np.linalg.norm(m_loop[1:, 1:] - np.eye(3))),
                abs(complex(np.trace(u_loop)) - 4.0),
                abs(complex(np.linalg.det(np.eye(4, dtype=complex) - u_loop))),
                abs(defect_h - 0.5 * eps * eps),
            )

    max_holonomy_commutator = 0.0
    for s_idx, inc_hinges in enumerate(cpx.simplex_to_hinges):
        if len(inc_hinges) < 2:
            continue
        based_loops = [
            _compose_spin_cycle(_rotated_cycle(cpx.hinge_cycles[h], s_idx), loop_source_links)
            for h in inc_hinges
        ]
        for a in range(len(based_loops)):
            u_a = based_loops[a]
            for b in range(a + 1, len(based_loops)):
                u_b = based_loops[b]
                comm = float(np.linalg.norm(u_a @ u_b - u_b @ u_a, ord="fro"))
                max_holonomy_commutator = max(max_holonomy_commutator, comm)

    if max(shape_res, spin_res, hinge_res) > 1e-8:
        raise BulkDomainError(
            "dual spin connection verification failed: "
            f"shape={shape_res:.3e}, spin={spin_res:.3e}, hinge={hinge_res:.3e}"
        )

    return ComplexSpinConnection(
        complex=cpx,
        kappa=kappa,
        rotations=rotations,
        translations=translations,
        links=links,
        carroll_shear_links=carroll_shear_links,
        shared_facet_normals=shared_facet_normals,
        observers=observers,
        fiber_metrics=fiber_metrics,
        hinge_holonomies=hinge_holonomies,
        shape_residual=float(shape_res),
        spin_residual=float(spin_res),
        hinge_residual=float(hinge_res),
        carroll_shear_defect=float(carroll_shear_defect),
        max_holonomy_commutator=float(max_holonomy_commutator),
    )
