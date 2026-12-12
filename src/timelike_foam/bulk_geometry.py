"""General finite-complex three-geometry Regge and intrinsic Carroll bulk geometry engine.

Extends the fixed-boundary ``1-to-5`` Euclidean Regge benchmark in
``bulk_regge.py`` to arbitrary valid 4D simplicial complexes across all three
geometries parameterized by ``kappa in R`` with metric
``g_kappa = diag(-kappa, -1, -1, -1)``:

* ``kappa > 0`` (**Euclidean**, inertia ``(0, 4, 0)``): cancellation-free
  branch-tracked ``atan2`` dihedrals;
* ``kappa < 0`` (**Lorentzian**, inertia ``(1, 3, 0)``): orthochronous
  ``SO^+(1,3)``-preserved reconstruction supporting both timelike (elliptic)
  and spacelike (hyperbolic/mixed) hinges and boundary triangles;
* ``kappa = 0`` (**Intrinsic clocked Carroll**, inertia ``(0, 3, 1)``):
  reconstruction from spatial relations ``w`` and clock-sector variables
  ``q_e`` via ``s_e = s_e^(0) - kappa q_e``, leading Carroll Schlafli
  cancellation, and exact radial path integration of
  ``I_Car^(3)(q)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import acosh, asinh, atan2, pi, sqrt
from types import MappingProxyType

import numpy as np

from .bulk_regge import BulkDomainError
from .conventions import EvidenceTier, FaceCausalType
from .hinge_backreaction import carroll_simplex_dihedrals
from .reconstruction import Edge, _canonical_edge, _edge_gram, _normalized_edge_data
from .simplicial_complex import FourSimplex, SimplicialFourComplex, Triangle
from .spacetime_four_simplex import SpacetimeFourSimplex
from .spacetime_tetrahedron import TetrahedronCausalType

__all__ = [
    "BulkComplexGeometry",
    "BulkDomainError",
    "CarrollBulkGeometry",
    "CarrollReggeContractionPoint",
    "CarrollReggeContractionReport",
    "carroll_vacuum_hessian",
    "complex_vacuum_hessian",
    "evaluate_carroll_bulk_regge",
    "evaluate_complex_regge",
    "reconstruct_simplex_orthochronous",
    "verify_carroll_regge_contraction",
    "verify_complex_domain",
]

def _adaptive_tolerance(kappa: float, tolerance: float | None = None) -> float:
    if tolerance is not None:
        tol = float(tolerance)
        if not np.isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        return tol
    k_val = float(kappa)
    if k_val == 0.0:
        return 1e-10
    return min(1e-10, 1e-5 * abs(k_val))


def _expected_inertia(kappa: float) -> tuple[int, int, int]:
    if kappa > 0.0:
        return (0, 4, 0)
    if kappa < 0.0:
        return (1, 3, 0)
    return (0, 3, 1)


def _is_lorentzian_time_flipped(
    ref_simplex: SpacetimeFourSimplex,
    recon: SpacetimeFourSimplex,
) -> bool:
    """Detect whether ``from_edge_squares`` chose the ``(T + P_1)`` time-reversed branch."""
    for rf, cf in zip(ref_simplex.facets, recon.facets, strict=True):
        if (
            rf.causal_type is TetrahedronCausalType.SPACELIKE
            and cf.causal_type is TetrahedronCausalType.SPACELIKE
        ):
            assert rf.outward_normal is not None and cf.outward_normal is not None
            return float(rf.outward_normal[0]) * float(cf.outward_normal[0]) < 0.0

    ref_es = ref_simplex.edge_squares
    rec_es = recon.edge_squares
    best_pair: tuple[float, float] | None = None
    best_sq = 0.0
    for i in range(5):
        for j in range(i + 1, 5):
            e = _canonical_edge(ref_simplex.labels[i], ref_simplex.labels[j])
            if ref_es[e] > 0.0 and rec_es[e] > 0.0 and ref_es[e] > best_sq:
                best_sq = ref_es[e]
                dt_ref = float(ref_simplex.coordinates[j, 0] - ref_simplex.coordinates[i, 0])
                dt_rec = float(recon.coordinates[j, 0] - recon.coordinates[i, 0])
                best_pair = (dt_ref, dt_rec)
    if best_pair is not None:
        return best_pair[0] * best_pair[1] < 0.0

    e_ref = ref_simplex.coordinates[1:] - ref_simplex.coordinates[0]
    e_rec = recon.coordinates[1:] - recon.coordinates[0]
    m_mat = e_rec.T @ np.linalg.inv(e_ref.T)
    return float(m_mat[0, 0]) < 0.0


def reconstruct_simplex_orthochronous(
    labels: FourSimplex,
    edge_squares: Mapping[Edge, float],
    ref_simplex: SpacetimeFourSimplex,
    *,
    kappa: float,
    tolerance: float | None = None,
) -> SpacetimeFourSimplex:
    """Reconstruct a 4-simplex from edge squares preserving 4-volume orientation and orthochronous branch."""
    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    tol = _adaptive_tolerance(k_val, tolerance)
    orientation = 1 if ref_simplex.oriented_four_volume >= 0.0 else -1
    sub_edges: dict[Edge, float] = {}
    for i in range(5):
        for j in range(i + 1, 5):
            e = _canonical_edge(labels[i], labels[j])
            sub_edges[e] = float(edge_squares[e])

    try:
        recon = SpacetimeFourSimplex.from_edge_squares(
            labels,
            sub_edges,
            kappa=k_val,
            orientation=orientation,
            tolerance=tol,
        )
    except ValueError as exc:
        raise BulkDomainError(f"simplex {labels} reconstruction failed: {exc}") from exc

    if k_val < 0.0 and _is_lorentzian_time_flipped(ref_simplex, recon):
        flip = np.diag([-1.0, -1.0, 1.0, 1.0])
        flipped_coords = recon.coordinates @ flip
        try:
            recon = SpacetimeFourSimplex.from_coordinates(
                flipped_coords,
                kappa=k_val,
                labels=labels,
                tolerance=tol,
            )
        except ValueError as exc:
            raise BulkDomainError(f"simplex {labels} orthochronous rebuild failed: {exc}") from exc

    return recon


@dataclass(frozen=True)
class _SpatialClockBasis:
    """Cached spatial QR basis of a reference 4-simplex for cancellation-free clock reconstruction."""

    e_sp: np.ndarray
    u3: np.ndarray
    u_perp: np.ndarray
    r3_inv: np.ndarray
    full_rank: bool


@lru_cache(maxsize=64)
def _cached_spatial_clock_bases(
    simplices: tuple[FourSimplex, ...],
    vertices: tuple[int, ...],
    coords_bytes: bytes,
    shape: tuple[int, int],
) -> tuple[_SpatialClockBasis, ...]:
    coords = np.frombuffer(coords_bytes, dtype=float).reshape(shape)
    v_index = {v: idx for idx, v in enumerate(vertices)}
    bases: list[_SpatialClockBasis] = []
    for sigma in simplices:
        pts = coords[[v_index[v] for v in sigma]]
        e_sp = np.ascontiguousarray(pts[1:, 1:] - pts[0, 1:], dtype=float)
        ref_dt = np.ascontiguousarray(pts[1:, 0] - pts[0, 0], dtype=float)
        sv = np.linalg.svd(e_sp, compute_uv=False)
        full_rank = bool(sv.size == 3 and float(sv[0]) > 0.0 and float(sv[-1]) > 1e-10 * float(sv[0]))
        if full_rank:
            q4, r4 = np.linalg.qr(e_sp, mode="complete")
            u3 = np.ascontiguousarray(q4[:, :3], dtype=float)
            u_perp = np.ascontiguousarray(q4[:, 3], dtype=float)
            if float(u_perp @ ref_dt) < 0.0:
                u_perp = -u_perp
            r3_inv = np.ascontiguousarray(np.linalg.inv(r4[:3, :3]), dtype=float)
        else:
            u3 = np.zeros((4, 3), dtype=float)
            u_perp = np.zeros(4, dtype=float)
            r3_inv = np.zeros((3, 3), dtype=float)
        for arr in (e_sp, u3, u_perp, r3_inv):
            arr.setflags(write=False)
        bases.append(
            _SpatialClockBasis(
                e_sp=e_sp,
                u3=u3,
                u_perp=u_perp,
                r3_inv=r3_inv,
                full_rank=full_rank,
            )
        )
    return tuple(bases)


def _chol_delta_3x3(k_delta: np.ndarray) -> np.ndarray | None:
    """Compute lower-triangular ``dC`` such that ``(I + dC)(I + dC)^T = I + k_delta``.

    Returns ``None`` if ``I + k_delta`` is not strictly positive definite.
    Avoids forming ``I + k_delta`` before factoring so ``O(kappa)`` spatial
    deformations keep full precision when ``|kappa| << 1``.
    """
    if not np.all(np.isfinite(k_delta)):
        return None
    d00 = float(k_delta[0, 0])
    if not (1.0 + d00 > 0.0):
        return None
    c00 = d00 / (1.0 + sqrt(1.0 + d00))
    l00 = 1.0 + c00
    c10 = float(k_delta[1, 0]) / l00
    c20 = float(k_delta[2, 0]) / l00
    r11 = float(k_delta[1, 1]) - c10 * c10
    if not (1.0 + r11 > 0.0):
        return None
    c11 = r11 / (1.0 + sqrt(1.0 + r11))
    l11 = 1.0 + c11
    c21 = (float(k_delta[2, 1]) - c20 * c10) / l11
    r22 = float(k_delta[2, 2]) - c20 * c20 - c21 * c21
    if not (1.0 + r22 > 0.0):
        return None
    c22 = r22 / (1.0 + sqrt(1.0 + r22))
    out = np.array(
        [[c00, 0.0, 0.0], [c10, c11, 0.0], [c20, c21, c22]],
        dtype=float,
    )
    return out if np.all(np.isfinite(out)) else None


def _reconstruct_simplex_from_clock_squares(
    labels: FourSimplex,
    q_map: Mapping[Edge, float],
    edge_squares: Mapping[Edge, float],
    ref_simplex: SpacetimeFourSimplex,
    basis: _SpatialClockBasis,
    *,
    kappa: float,
    tolerance: float,
) -> tuple[SpacetimeFourSimplex, bool]:
    """Reconstruct a 4-simplex from separated spatial edges and clock squares without small-|kappa| cancellation.

    Factors ``G_sigma(kappa) = -E_sp E_sp^T - kappa Q_sigma`` in the orthonormal
    basis ``[U_3, u_perp]`` of ``E_sp``, canceling the common factor ``kappa``
    analytically from the clock-height and clock-tilt blocks so ``t`` and ``X``
    retain full precision down to arbitrarily small ``|kappa|``.

    Returns ``(simplex, factorized)``. ``factorized`` is ``False`` when the
    clock-sector factorization does not apply (rank-deficient reference spatial
    basis, or at ``kappa < 0`` a nonpositive clock height or an indefinite
    spatial Schur block) and the simplex was rebuilt from the formed edge
    squares instead, which reintroduces the ``O(c^2)`` round-off of the
    ``s_spatial - kappa q`` sum. At ``kappa > 0`` a nonpositive clock height or
    an indefinite spatial Schur block raises ``BulkDomainError`` instead.
    """
    k_val = float(kappa)
    if basis.full_rank:
        sub_q: dict[Edge, float] = {}
        for i in range(5):
            for j in range(i + 1, 5):
                e = _canonical_edge(labels[i], labels[j])
                sub_q[e] = float(q_map[e])
        q_mat = _edge_gram(labels, _normalized_edge_data(labels, sub_q))
        q_pp = float(basis.u_perp @ q_mat @ basis.u_perp)
        if q_pp > 0.0:
            tau_p = sqrt(q_pp)
            tau_3 = (basis.u3.T @ (q_mat @ basis.u_perp)) / tau_p
            t_col = basis.u3 @ tau_3 + tau_p * basis.u_perp
            d_3 = basis.u3.T @ q_mat @ basis.u3 - np.outer(tau_3, tau_3)
            delta_sp = basis.r3_inv @ d_3 @ basis.r3_inv.T
            d_c = _chol_delta_3x3(k_val * (0.5 * (delta_sp + delta_sp.T)))
            if d_c is None:
                if k_val > 0.0:
                    raise BulkDomainError(
                        f"simplex {labels} clock-sector spatial Schur block is not positive definite"
                    )
            else:
                # No orientation or time-orientation repair is needed. In the
                # orthonormal basis [U_3, u_perp] the edge matrix
                # [t | E_sp (I + dC)] has determinant -tau_p det(R_3) det(I + dC),
                # with tau_p > 0 on the reference's side of u_perp and
                # det(I + dC) = prod sqrt(1 + r_ii) > 0, so the 4-volume sign and
                # the clock direction always match the reference. A genuine flip
                # of a spacelike facet is a domain exit and is left to
                # verify_complex_domain.
                pts = ref_simplex.coordinates
                sim_coords = pts.copy()
                sim_coords[1:, 0] = pts[0, 0] + t_col
                sim_coords[1:, 1:] = pts[1:, 1:] + basis.e_sp @ d_c
                try:
                    recon = SpacetimeFourSimplex.from_coordinates(
                        sim_coords,
                        kappa=k_val,
                        labels=labels,
                        tolerance=tolerance,
                    )
                except ValueError as exc:
                    raise BulkDomainError(
                        f"simplex {labels} clock-sector reconstruction failed: {exc}"
                    ) from exc
                return recon, True
        elif k_val > 0.0:
            raise BulkDomainError(
                f"simplex {labels} clock-sector height squared is nonpositive ({q_pp:.3e})"
            )

    fallback = reconstruct_simplex_orthochronous(
        labels, edge_squares, ref_simplex, kappa=k_val, tolerance=tolerance
    )
    return fallback, False


def verify_complex_domain(
    complex_data: SimplicialFourComplex,
    simplices: tuple[SpacetimeFourSimplex, ...],
    reference_simplices: tuple[SpacetimeFourSimplex, ...],
    edge_squares: Mapping[Edge, float],
    *,
    kappa: float,
    tolerance: float | None = None,
) -> None:
    """Verify inertia, non-null faces/facets, causal types, time orientation, and shared-tet gluing."""
    k_val = float(kappa)
    rec_tol = _adaptive_tolerance(k_val, tolerance)
    match_tol = max(1e-8, 1e2 * rec_tol) if k_val != 0.0 else 1e-8
    expected_inertia = _expected_inertia(k_val)

    edge_scale = max((abs(float(val)) for val in edge_squares.values()), default=1.0)
    if edge_scale == 0.0:
        edge_scale = 1.0

    for ref_s, sim in zip(reference_simplices, simplices, strict=True):
        if sim.edge_gram_inertia != expected_inertia:
            raise BulkDomainError(
                f"simplex {sim.labels} edge Gram inertia {sim.edge_gram_inertia} != {expected_inertia}"
            )
        if any(t.causal_type is None for t in sim.triangles):
            raise BulkDomainError(f"simplex {sim.labels} contains a null triangle")
        if any(f.causal_type is TetrahedronCausalType.NULL for f in sim.facets):
            raise BulkDomainError(f"simplex {sim.labels} contains a null facet")

        ref_tri_map = {
            _canonical_triangle_key(t.vertices): t for t in ref_s.triangles
        }
        cur_tri_map = {
            _canonical_triangle_key(t.vertices): t for t in sim.triangles
        }
        for key, tri_rec in cur_tri_map.items():
            if tri_rec.causal_type is not ref_tri_map[key].causal_type:
                raise BulkDomainError(
                    f"triangle {key} in simplex {sim.labels} changed causal type "
                    f"from {ref_tri_map[key].causal_type} to {tri_rec.causal_type}"
                )

        for rf, f in zip(ref_s.facets, sim.facets, strict=True):
            if f.causal_type is not rf.causal_type:
                raise BulkDomainError(
                    f"facet {f.vertices} in simplex {sim.labels} changed causal type "
                    f"from {rf.causal_type.value} to {f.causal_type.value}"
                )
            if k_val <= 0.0 and f.causal_type is TetrahedronCausalType.SPACELIKE:
                assert rf.outward_normal is not None and f.outward_normal is not None
                if float(rf.outward_normal[0]) * float(f.outward_normal[0]) <= 0.0:
                    raise BulkDomainError(
                        f"spacelike facet {f.vertices} in simplex {sim.labels} flipped time orientation"
                    )

        sim_es = sim.edge_squares
        for e, val in sim_es.items():
            target = float(edge_squares[e])
            if abs(val - target) > match_tol * max(edge_scale, abs(target)):
                raise BulkDomainError(
                    f"simplex {sim.labels} edge {e} square {val} mismatched target {target}"
                )

    for i, j in complex_data.dual_edges:
        tet = complex_data.dual_edge_tetrahedra[(i, j)]
        left = simplices[i]
        right = simplices[j]
        l_es = left.edge_squares
        r_es = right.edge_squares
        tet_keys = [
            _canonical_edge(tet[a], tet[b]) for a in range(4) for b in range(a + 1, 4)
        ]
        tet_scale = max(max(abs(l_es[k]), abs(r_es[k])) for k in tet_keys)
        if tet_scale == 0.0:
            tet_scale = edge_scale
        for e_key in tet_keys:
            if abs(l_es[e_key] - r_es[e_key]) > match_tol * tet_scale:
                raise BulkDomainError(
                    f"shared tetrahedron {tet} edge {e_key} mismatch: {l_es[e_key]} vs {r_es[e_key]}"
                )

        l_tris = {
            _canonical_triangle_key(t.vertices): t for t in left.triangles
        }
        r_tris = {
            _canonical_triangle_key(t.vertices): t for t in right.triangles
        }
        for skip in range(4):
            tri_key = _canonical_triangle_key(
                tuple(tet[idx] for idx in range(4) if idx != skip)
            )
            tl = l_tris[tri_key]
            tr = r_tris[tri_key]
            if tl.causal_type is not tr.causal_type:
                raise BulkDomainError(
                    f"shared triangle {tri_key} causal type mismatch: {tl.causal_type} vs {tr.causal_type}"
                )
            area_scale = max(tet_scale, tl.metric_area, tr.metric_area)
            if abs(tl.metric_area - tr.metric_area) > match_tol * area_scale:
                raise BulkDomainError(
                    f"shared triangle {tri_key} area mismatch: {tl.metric_area} vs {tr.metric_area}"
                )


def _canonical_triangle_key(verts: Sequence[int]) -> Triangle:
    a, b, c = sorted(int(v) for v in verts)
    return (a, b, c)


def _freeze_simplex_arrays(sim: SpacetimeFourSimplex) -> SpacetimeFourSimplex:
    sim.coordinates.setflags(write=False)
    sim.edge_gram.setflags(write=False)
    sim.four_volume_blade.setflags(write=False)
    for tri in sim.triangles:
        tri.bivector.setflags(write=False)
    for facet in sim.facets:
        facet.trivector.setflags(write=False)
        if facet.outward_normal is not None:
            facet.outward_normal.setflags(write=False)
        facet.outward_conormal.setflags(write=False)
    return sim


@lru_cache(maxsize=64)
def _cached_reference_simplices(
    simplices: tuple[FourSimplex, ...],
    vertex_order: tuple[int, ...],
    coords_bytes: bytes,
    shape: tuple[int, int],
    kappa: float,
    tolerance: float,
) -> tuple[SpacetimeFourSimplex, ...]:
    coords = np.frombuffer(coords_bytes, dtype=float).reshape(shape)
    v_index = {v: idx for idx, v in enumerate(vertex_order)}
    expected_inertia = _expected_inertia(kappa)
    sims: list[SpacetimeFourSimplex] = []
    for sigma in simplices:
        idxs = [v_index[v] for v in sigma]
        try:
            sim = SpacetimeFourSimplex.from_coordinates(
                coords[idxs],
                kappa=kappa,
                labels=sigma,
                tolerance=tolerance,
            )
        except ValueError as exc:
            raise BulkDomainError(f"degenerate reference simplex {sigma}: {exc}") from exc
        if sim.edge_gram_inertia != expected_inertia:
            raise BulkDomainError(
                f"reference simplex {sigma} inertia {sim.edge_gram_inertia} != {expected_inertia}"
            )
        if any(t.causal_type is None for t in sim.triangles):
            raise BulkDomainError(f"reference simplex {sigma} contains a null triangle")
        if any(f.causal_type is TetrahedronCausalType.NULL for f in sim.facets):
            raise BulkDomainError(f"reference simplex {sigma} contains a null facet")
        sims.append(_freeze_simplex_arrays(sim))
    return tuple(sims)


def _build_reference_simplices(
    complex_data: SimplicialFourComplex,
    coords: np.ndarray,
    *,
    kappa: float,
    tolerance: float,
) -> tuple[SpacetimeFourSimplex, ...]:
    coords_arr = np.ascontiguousarray(coords, dtype=float)
    if coords_arr.ndim != 2:
        raise ValueError(f"coordinates must be 2D, got shape {coords_arr.shape}")
    shape: tuple[int, int] = (int(coords_arr.shape[0]), int(coords_arr.shape[1]))
    return _cached_reference_simplices(
        complex_data.simplices,
        complex_data.vertices,
        coords_arr.tobytes(),
        shape,
        float(kappa),
        float(tolerance),
    )


def _cancellation_free_dihedral(
    ref_simplex: SpacetimeFourSimplex,
    simplex: SpacetimeFourSimplex,
    tri: Triangle,
    *,
    kappa: float,
    s_diag: np.ndarray,
) -> tuple[float, float, int, bool]:
    """Return ``(hat_s, ref_hat_s, branch, is_elliptic)`` for triangle ``tri`` in ``simplex``.

    * For elliptic occurrences (``kappa > 0``, or ``kappa < 0`` timelike triangle
      between two timelike facets), ``branch`` is ``+1`` or ``-1`` fixed by the
      reference normals; ``hat_s`` equals ``theta_ext`` on ``branch == +1`` and
      ``theta_ext - pi`` on ``branch == -1`` via half-angle ``atan2``.
    * For Lorentzian spacelike triangles (hyperbolic or mixed), ``branch == 0``,
      ``is_elliptic == False``, and ``hat_s`` equals ``signed_schlafli_value``
      computed without cancellation via ``asinh``/``acosh``.
    """
    d_rec = next(d for d in simplex.dihedrals if _canonical_triangle_key(d.hinge) == tri)
    fa = simplex.facets[d_rec.left_facet_index]
    fb = simplex.facets[d_rec.right_facet_index]
    rfa = ref_simplex.facets[d_rec.left_facet_index]
    rfb = ref_simplex.facets[d_rec.right_facet_index]
    assert fa.outward_normal is not None and fb.outward_normal is not None
    assert rfa.outward_normal is not None and rfb.outward_normal is not None

    na = fa.outward_normal * s_diag
    nb = fb.outward_normal * s_diag
    rna = rfa.outward_normal * s_diag
    rnb = rfb.outward_normal * s_diag

    if kappa > 0.0:
        branch = 1 if float(np.dot(rna, rnb)) >= 0.0 else -1
        diff_n = float(np.linalg.norm(na - nb))
        sum_n = float(np.linalg.norm(na + nb))
        rdiff_n = float(np.linalg.norm(rna - rnb))
        rsum_n = float(np.linalg.norm(rna + rnb))
        if (diff_n == 0.0 and sum_n == 0.0) or (rdiff_n == 0.0 and rsum_n == 0.0):
            raise BulkDomainError(f"degenerate normal pair on triangle {tri}")
        if branch > 0:
            hat_s = 2.0 * atan2(diff_n, sum_n)
            ref_hat_s = 2.0 * atan2(rdiff_n, rsum_n)
        else:
            hat_s = -2.0 * atan2(sum_n, diff_n)
            ref_hat_s = -2.0 * atan2(rsum_n, rdiff_n)
        return hat_s, ref_hat_s, branch, True

    # Lorentzian (kappa < 0)
    tri_rec = next(t for t in simplex.triangles if _canonical_triangle_key(t.vertices) == tri)
    if tri_rec.causal_type is FaceCausalType.TIMELIKE:
        # Both facets are necessarily timelike (sa < 0, sb < 0), orthogonal 2-plane is Euclidean.
        rg_ab = float(rna[0] * rnb[0] - np.dot(rna[1:], rnb[1:]))
        branch = 1 if (-rg_ab) >= 0.0 else -1
        x = sqrt(max(0.0, float(np.sum((na[1:] - nb[1:]) ** 2) - (na[0] - nb[0]) ** 2)))
        y = sqrt(max(0.0, float(np.sum((na[1:] + nb[1:]) ** 2) - (na[0] + nb[0]) ** 2)))
        rx = sqrt(max(0.0, float(np.sum((rna[1:] - rnb[1:]) ** 2) - (rna[0] - rnb[0]) ** 2)))
        ry = sqrt(max(0.0, float(np.sum((rna[1:] + rnb[1:]) ** 2) - (rna[0] + rnb[0]) ** 2)))
        if (x == 0.0 and y == 0.0) or (rx == 0.0 and ry == 0.0):
            raise BulkDomainError(f"degenerate timelike-hinge normal pair on triangle {tri}")
        if branch > 0:
            hat_s = 2.0 * atan2(x, y)
            ref_hat_s = 2.0 * atan2(rx, ry)
        else:
            hat_s = -2.0 * atan2(y, x)
            ref_hat_s = -2.0 * atan2(ry, rx)
        return hat_s, ref_hat_s, branch, True

    # Lorentzian spacelike triangle (hyperbolic or mixed)
    if fa.causal_type is TetrahedronCausalType.SPACELIKE and fb.causal_type is TetrahedronCausalType.SPACELIKE:
        def _hyp_sl_sl(u: np.ndarray, v: np.ndarray) -> float:
            sgn = 1.0 if float(u[0] * v[0]) >= 0.0 else -1.0
            u_sp, v_sp = u[1:], v[1:]
            d0 = (float(np.dot(u_sp, u_sp)) - float(np.dot(v_sp, v_sp))) / (
                abs(float(u[0])) + abs(float(v[0]))
            )
            diff_sp = u_sp - sgn * v_sp
            q_val = max(0.0, float(np.dot(diff_sp, diff_sp)) - d0 * d0)
            return sgn * 2.0 * asinh(0.5 * sqrt(q_val))

        return _hyp_sl_sl(na, nb), _hyp_sl_sl(rna, rnb), 0, False

    if fa.causal_type is TetrahedronCausalType.TIMELIKE and fb.causal_type is TetrahedronCausalType.TIMELIKE:
        def _hyp_tl_tl(u: np.ndarray, v: np.ndarray) -> float:
            g_uv = float(u[0] * v[0] - np.dot(u[1:], v[1:]))
            sgn = 1.0 if g_uv >= 0.0 else -1.0
            if abs(g_uv) < 2.0:
                q_val = max(
                    0.0,
                    float((u[0] + sgn * v[0]) ** 2 - np.sum((u[1:] + sgn * v[1:]) ** 2)),
                )
                return sgn * 2.0 * asinh(0.5 * sqrt(q_val))
            return sgn * acosh(abs(g_uv))

        return _hyp_tl_tl(na, nb), _hyp_tl_tl(rna, rnb), 0, False

    # Mixed (one spacelike, one timelike)
    g_ab = float(na[0] * nb[0] - np.dot(na[1:], nb[1:]))
    rg_ab = float(rna[0] * rnb[0] - np.dot(rna[1:], rnb[1:]))
    return asinh(g_ab), asinh(rg_ab), 0, False


@dataclass(frozen=True)
class BulkComplexGeometry:
    """Evaluated Regge / Hartle-Sorkin geometry on a general finite 4-complex (``kappa != 0``).

    ``interior_edge_squares`` always holds the interior edge squares ``s``. For a
    clock-variable evaluation (``is_carroll_q=True``) the clock squares ``q``
    that were passed in are kept in ``interior_clock_squares`` (``None``
    otherwise), and ``clock_fallback_simplices`` lists the simplices whose
    reconstruction could not use the cancellation-free clock-sector
    factorization and was rebuilt from the formed ``s_spatial - kappa q``
    squares (empty when every simplex was factorized).
    """

    complex: SimplicialFourComplex
    kappa: float
    interior_edge_squares: np.ndarray
    edge_squares: dict[Edge, float]
    simplices: tuple[SpacetimeFourSimplex, ...]
    reference_simplices: tuple[SpacetimeFourSimplex, ...]
    reference_coords: np.ndarray
    hinge_areas: np.ndarray
    hinge_deficits: np.ndarray
    hinge_causal_types: tuple[FaceCausalType, ...]
    boundary_areas: np.ndarray
    boundary_turning_angles: np.ndarray
    action: float
    unsubtracted_action: float
    raw_hs_action: float
    gradient: np.ndarray
    interior_clock_squares: np.ndarray | None = None
    clock_fallback_simplices: tuple[int, ...] = ()
    evidence: EvidenceTier = EvidenceTier.EXACT


def evaluate_complex_regge(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    interior_edge_squares: Sequence[float] | np.ndarray | None = None,
    *,
    kappa: float = 1.0,
    newton_constant: float = 0.005,
    tolerance: float | None = None,
    is_carroll_q: bool = False,
) -> BulkComplexGeometry:
    """Reconstruct a finite 4-complex from interior edge squares and evaluate Hartle-Sorkin Regge action.

    Uses fixed reference branches and cancellation-free half-angle ``atan2``/``asinh``
    dihedrals so flat deficits and boundary turning differences retain full precision
    down to ``|kappa| ~ 1e-4`` and below. When ``is_carroll_q=True``,
    ``interior_edge_squares`` supplies interior clock squares ``q`` with
    ``s = s_spatial - kappa q`` and reconstruction factors ``G_sigma`` in the
    spatial QR basis without forming the ill-conditioned sum first. The result
    then keeps ``q`` in ``interior_clock_squares`` and the formed ``s`` in
    ``interior_edge_squares``; simplices that had to fall back to the
    edge-square reconstruction are listed in ``clock_fallback_simplices``.
    """
    k_val = float(kappa)
    if not np.isfinite(k_val) or k_val == 0.0:
        raise ValueError("evaluate_complex_regge requires finite nonzero kappa (use evaluate_carroll_bulk_regge for kappa == 0)")
    if not np.isfinite(newton_constant) or newton_constant <= 0.0:
        raise ValueError("newton_constant must be finite and positive")

    coords = complex_data.coords_array(reference_coords)
    rec_tol = _adaptive_tolerance(k_val, tolerance)
    ref_simplices = _build_reference_simplices(complex_data, coords, kappa=k_val, tolerance=rec_tol)

    n_int = len(complex_data.interior_edges)
    if is_carroll_q:
        if interior_edge_squares is None:
            q_int = complex_data.flat_clock_squares(coords)
        else:
            q_int = np.asarray(interior_edge_squares, dtype=float).copy()
            if q_int.shape != (n_int,) or not np.all(np.isfinite(q_int)):
                raise ValueError(
                    f"interior clock squares q (is_carroll_q=True) must be a finite length-{n_int} array"
                )
        s_sp_int = complex_data.flat_interior_edge_squares(coords, 0.0)
        s_int = s_sp_int - k_val * q_int
        edge_squares = complex_data.edge_squares_from_interior(
            coords, q_int, k_val, is_carroll_q=True
        )
        v_idx = complex_data.vertex_index
        q_map: dict[Edge, float] = {
            (u, v): float((coords[v_idx[u], 0] - coords[v_idx[v], 0]) ** 2)
            for u, v in complex_data.edges
        }
        for idx, edge in enumerate(complex_data.interior_edges):
            q_map[edge] = float(q_int[idx])
        coords_arr = np.ascontiguousarray(coords, dtype=float)
        bases = _cached_spatial_clock_bases(
            complex_data.simplices,
            complex_data.vertices,
            coords_arr.tobytes(),
            (int(coords_arr.shape[0]), int(coords_arr.shape[1])),
        )
        recon_flags = [
            _reconstruct_simplex_from_clock_squares(
                sigma,
                q_map,
                edge_squares,
                ref_s,
                basis,
                kappa=k_val,
                tolerance=rec_tol,
            )
            for sigma, ref_s, basis in zip(
                complex_data.simplices, ref_simplices, bases, strict=True
            )
        ]
        simplices = tuple(sim for sim, _ in recon_flags)
        clock_fallbacks = tuple(
            idx for idx, (_, factorized) in enumerate(recon_flags) if not factorized
        )
        clock_squares: np.ndarray | None = q_int.copy()
    else:
        clock_fallbacks = ()
        clock_squares = None
        if interior_edge_squares is None:
            s_int = complex_data.flat_interior_edge_squares(coords, k_val)
        else:
            s_int = np.asarray(interior_edge_squares, dtype=float).copy()
            if s_int.shape != (n_int,) or not np.all(np.isfinite(s_int)):
                raise ValueError(f"interior_edge_squares must be a finite length-{n_int} array")

        edge_squares = complex_data.edge_squares_from_interior(
            coords, s_int, k_val, is_carroll_q=False
        )
        simplices = tuple(
            reconstruct_simplex_orthochronous(
                sigma, edge_squares, ref_s, kappa=k_val, tolerance=rec_tol
            )
            for sigma, ref_s in zip(complex_data.simplices, ref_simplices, strict=True)
        )
    verify_complex_domain(
        complex_data,
        simplices,
        ref_simplices,
        edge_squares,
        kappa=k_val,
        tolerance=rec_tol,
    )

    s_diag = np.array([sqrt(abs(k_val)), 1.0, 1.0, 1.0], dtype=float)
    tri_maps = [
        {_canonical_triangle_key(t.vertices): t for t in sim.triangles}
        for sim in simplices
    ]

    int_tris = complex_data.interior_triangles
    hinge_areas = np.zeros(len(int_tris), dtype=float)
    hinge_deficits = np.zeros(len(int_tris), dtype=float)
    hinge_causal_list: list[FaceCausalType] = []
    hinge_index: dict[Triangle, int] = {}

    for h_idx, h in enumerate(int_tris):
        hinge_index[h] = h_idx
        incident = complex_data.hinge_to_simplices[h]
        m_h = len(incident)
        t_rec = tri_maps[incident[0]][h]
        assert t_rec.causal_type is not None
        hinge_areas[h_idx] = t_rec.metric_area
        hinge_causal_list.append(t_rec.causal_type)

        sum_branch = 0.0
        n_neg = 0
        is_elliptic = False
        for s_idx in incident:
            hat_s, _, branch, ell = _cancellation_free_dihedral(
                ref_simplices[s_idx],
                simplices[s_idx],
                h,
                kappa=k_val,
                s_diag=s_diag,
            )
            sum_branch += hat_s
            if branch < 0:
                n_neg += 1
            if ell:
                is_elliptic = True

        if is_elliptic:
            pi_coeff = 2 - m_h + n_neg
            eps_h = (float(pi_coeff) * pi if pi_coeff != 0 else 0.0) + sum_branch
        else:
            eps_h = sum_branch
        hinge_deficits[h_idx] = eps_h

    bdry_tris = complex_data.boundary_triangles
    boundary_areas = np.zeros(len(bdry_tris), dtype=float)
    boundary_turning_angles = np.zeros(len(bdry_tris), dtype=float)
    boundary_turning_unsub = np.zeros(len(bdry_tris), dtype=float)

    for b_idx, b in enumerate(bdry_tris):
        incident = complex_data.boundary_triangle_simplices[b]
        m_b = len(incident)
        t_rec = tri_maps[incident[0]][b]
        boundary_areas[b_idx] = t_rec.metric_area

        sum_diff = 0.0
        sum_branch = 0.0
        n_neg = 0
        is_elliptic = False
        for s_idx in incident:
            hat_s, ref_hat_s, branch, ell = _cancellation_free_dihedral(
                ref_simplices[s_idx],
                simplices[s_idx],
                b,
                kappa=k_val,
                s_diag=s_diag,
            )
            sum_diff += hat_s - ref_hat_s
            sum_branch += hat_s
            if branch < 0:
                n_neg += 1
            if ell:
                is_elliptic = True

        boundary_turning_angles[b_idx] = sum_diff
        if is_elliptic:
            pi_coeff = 1 - m_b + n_neg
            boundary_turning_unsub[b_idx] = (
                (float(pi_coeff) * pi if pi_coeff != 0 else 0.0) + sum_branch
            )
        else:
            boundary_turning_unsub[b_idx] = sum_branch

    raw_hs_action = float(
        np.dot(hinge_areas, hinge_deficits) + np.dot(boundary_areas, boundary_turning_angles)
    )
    unsub_raw = float(
        np.dot(hinge_areas, hinge_deficits) + np.dot(boundary_areas, boundary_turning_unsub)
    )
    prefactor = -1.0 / (8.0 * pi * float(newton_constant))
    action = float(prefactor * raw_hs_action)
    unsubtracted_action = float(prefactor * unsub_raw)

    grad_raw = np.zeros(n_int, dtype=float)
    for e_idx, e in enumerate(complex_data.interior_edges):
        u, v = e
        for h in complex_data.edge_to_hinges[e]:
            h_idx = hinge_index[h]
            w = next(x for x in h if x not in e)
            sigma_h = 1.0 if hinge_causal_list[h_idx] is FaceCausalType.SPACELIKE else -1.0
            s_uw = edge_squares[_canonical_edge(u, w)]
            s_vw = edge_squares[_canonical_edge(v, w)]
            s_uv = edge_squares[e]
            d_area_ds = sigma_h * (s_uw + s_vw - s_uv) / (16.0 * hinge_areas[h_idx])
            grad_raw[e_idx] += hinge_deficits[h_idx] * d_area_ds

    gradient = prefactor * grad_raw
    return BulkComplexGeometry(
        complex=complex_data,
        kappa=k_val,
        interior_edge_squares=s_int.copy(),
        edge_squares=edge_squares,
        simplices=simplices,
        reference_simplices=ref_simplices,
        reference_coords=coords.copy(),
        hinge_areas=hinge_areas,
        hinge_deficits=hinge_deficits,
        hinge_causal_types=tuple(hinge_causal_list),
        boundary_areas=boundary_areas,
        boundary_turning_angles=boundary_turning_angles,
        action=action,
        unsubtracted_action=unsubtracted_action,
        raw_hs_action=raw_hs_action,
        gradient=gradient,
        interior_clock_squares=clock_squares,
        clock_fallback_simplices=clock_fallbacks,
    )


# ---------------------------------------------------------------------------
# Intrinsic kappa = 0 Clocked Carroll Bulk Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CarrollSimplexCache:
    """Precomputed spatial affine relation and facet inverses for one ``kappa = 0`` simplex."""

    labels: FourSimplex
    base_coords: np.ndarray
    w: np.ndarray
    v_ref: float
    adjust_idx: int
    edge_pairs: tuple[tuple[int, int, Edge], ...]
    facet_esp_inv: tuple[np.ndarray, ...]
    facet_signs: tuple[float, ...]
    facet_indices: tuple[tuple[int, ...], ...]


def _prepare_carroll_simplex_cache(
    sigma: FourSimplex,
    pts: np.ndarray,
    ref_simplex: SpacetimeFourSimplex,
) -> _CarrollSimplexCache:
    a_mat = np.vstack([np.ones((1, 5), dtype=float), pts[:, 1:].T])
    _, sv, vh = np.linalg.svd(a_mat, full_matrices=True)
    if float(sv[0]) == 0.0 or float(sv[3]) <= 1e-12 * float(sv[0]):
        raise BulkDomainError(f"simplex {sigma} has degenerate 3D spatial projection at kappa = 0")
    w = vh[-1].copy()
    delta_ref = float(np.dot(w, pts[:, 0]))
    if abs(delta_ref) <= 1e-12 * max(1.0, float(np.linalg.norm(pts[:, 0]))):
        raise BulkDomainError(f"simplex {sigma} has degenerate Carroll 4-volume at kappa = 0")
    if delta_ref < 0.0:
        w = -w
        delta_ref = -delta_ref
    if any(abs(float(val)) <= 1e-12 for val in w):
        raise BulkDomainError(f"simplex {sigma} has a vertical null facet at kappa = 0")

    v_ref = delta_ref * delta_ref
    adjust_idx = int(np.argmax(np.abs(w)))
    pairs = tuple(
        (a, b, _canonical_edge(sigma[a], sigma[b]))
        for a, b in combinations(range(5), 2)
    )

    esp_invs: list[np.ndarray] = []
    f_signs: list[float] = []
    f_idxs_all: list[tuple[int, ...]] = []
    for opp, facet in enumerate(ref_simplex.facets):
        if facet.causal_type is not TetrahedronCausalType.SPACELIKE:
            raise BulkDomainError(
                f"Carroll bulk Regge requires all facets spacelike; facet {facet.vertices} is {facet.causal_type.value}"
            )
        f_idxs = tuple(i for i in range(5) if i != opp)
        esp = pts[list(f_idxs[1:]), 1:] - pts[f_idxs[0], 1:]
        esp_invs.append(np.linalg.inv(esp))
        alpha0 = float(facet.outward_conormal[0])
        f_signs.append(1.0 if alpha0 >= 0.0 else -1.0)
        f_idxs_all.append(f_idxs)

    return _CarrollSimplexCache(
        labels=sigma,
        base_coords=pts.copy(),
        w=w,
        v_ref=v_ref,
        adjust_idx=adjust_idx,
        edge_pairs=pairs,
        facet_esp_inv=tuple(esp_invs),
        facet_signs=tuple(f_signs),
        facet_indices=tuple(f_idxs_all),
    )


def _carroll_simplex_volume_squared(
    cache: _CarrollSimplexCache,
    q_map: Mapping[Edge, float],
) -> float:
    v_sigma = 0.0
    for a, b, edge in cache.edge_pairs:
        v_sigma -= float(cache.w[a]) * float(cache.w[b]) * float(q_map[edge])
    if not np.isfinite(v_sigma) or v_sigma <= 1e-12 * cache.v_ref:
        raise BulkDomainError(
            f"Carroll simplex {cache.labels} volume collapsed or inverted: V_sigma={v_sigma:.3e}"
        )
    return v_sigma


def _carroll_simplex_coordinates_for_q(
    cache: _CarrollSimplexCache,
    q_map: Mapping[Edge, float],
) -> np.ndarray:
    delta_sigma = sqrt(_carroll_simplex_volume_squared(cache, q_map))
    sim_coords = cache.base_coords.copy()
    current_delta = float(np.dot(cache.w, sim_coords[:, 0]))
    sim_coords[cache.adjust_idx, 0] += (delta_sigma - current_delta) / float(cache.w[cache.adjust_idx])
    return sim_coords


def _fast_carroll_simplex_dihedrals(
    cache: _CarrollSimplexCache,
    q_map: Mapping[Edge, float],
) -> dict[Triangle, float]:
    sim_coords = _carroll_simplex_coordinates_for_q(cache, q_map)
    slopes: list[np.ndarray] = []
    for f_idxs, esp_inv in zip(cache.facet_indices, cache.facet_esp_inv, strict=True):
        de0 = sim_coords[list(f_idxs[1:]), 0] - sim_coords[f_idxs[0], 0]
        slopes.append(-(esp_inv @ de0))

    diheds: dict[Triangle, float] = {}
    for a, b in combinations(range(5), 2):
        tri = _canonical_triangle_key(
            tuple(cache.labels[idx] for idx in range(5) if idx not in (a, b))
        )
        diheds[tri] = float(
            cache.facet_signs[a] * cache.facet_signs[b] * np.linalg.norm(slopes[a] - slopes[b])
        )
    return diheds


@dataclass(frozen=True)
class CarrollBulkGeometry:
    """Intrinsic ``kappa = 0`` clocked Carroll bulk Regge geometry and path-integrated action."""

    complex: SimplicialFourComplex
    interior_q: np.ndarray
    reference_coords: np.ndarray
    simplices: tuple[SpacetimeFourSimplex, ...]
    hinge_spatial_areas: np.ndarray
    hinge_carroll_deficits: np.ndarray
    leading_carroll_schlafli_residual: float
    action: float
    raw_carroll_action: float
    gradient: np.ndarray
    raw_gradient: np.ndarray
    evidence: EvidenceTier = EvidenceTier.EXACT


def _freeze_carroll_cache(cache: _CarrollSimplexCache) -> _CarrollSimplexCache:
    cache.base_coords.setflags(write=False)
    cache.w.setflags(write=False)
    for mat in cache.facet_esp_inv:
        mat.setflags(write=False)
    return cache


@lru_cache(maxsize=64)
def _cached_carroll_context(
    complex_data: SimplicialFourComplex,
    coords_bytes: bytes,
    shape: tuple[int, int],
    tolerance: float,
) -> tuple[
    tuple[SpacetimeFourSimplex, ...],
    tuple[_CarrollSimplexCache, ...],
    Mapping[Edge, float],
    Mapping[Edge, float],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Mapping[Triangle, int],
    Mapping[Triangle, float],
]:
    coords = np.frombuffer(coords_bytes, dtype=float).reshape(shape)
    ref_simplices = _cached_reference_simplices(
        complex_data.simplices,
        complex_data.vertices,
        coords_bytes,
        shape,
        0.0,
        tolerance,
    )
    v_index = complex_data.vertex_index
    caches = tuple(
        _freeze_carroll_cache(
            _prepare_carroll_simplex_cache(sigma, coords[[v_index[v] for v in sigma]], ref_s)
        )
        for sigma, ref_s in zip(complex_data.simplices, ref_simplices, strict=True)
    )

    spatial_es = complex_data.flat_edge_squares(coords, 0.0)
    q_flat_map: dict[Edge, float] = {}
    for u, v in complex_data.edges:
        iu, iv = v_index[u], v_index[v]
        q_flat_map[_canonical_edge(u, v)] = float((coords[iu, 0] - coords[iv, 0]) ** 2)
    q_flat = complex_data.flat_clock_squares(coords)

    ref_tri_areas: dict[Triangle, float] = {}
    ref_bdry_psi: dict[Triangle, float] = {b: 0.0 for b in complex_data.boundary_triangles}
    for rs in ref_simplices:
        for d in carroll_simplex_dihedrals(rs):
            t_key = _canonical_triangle_key(d.hinge)
            ref_tri_areas[t_key] = d.area
            if t_key in ref_bdry_psi:
                ref_bdry_psi[t_key] += d.value

    int_tris = complex_data.interior_triangles
    hinge_areas = np.array([ref_tri_areas[h] for h in int_tris], dtype=float)
    bdry_areas = np.array(
        [ref_tri_areas[b] for b in complex_data.boundary_triangles], dtype=float
    )
    ref_bdry_psi_arr = np.array(
        [ref_bdry_psi[b] for b in complex_data.boundary_triangles], dtype=float
    )
    hinge_index = {h: idx for idx, h in enumerate(int_tris)}

    q_flat.setflags(write=False)
    hinge_areas.setflags(write=False)
    bdry_areas.setflags(write=False)
    ref_bdry_psi_arr.setflags(write=False)

    return (
        ref_simplices,
        caches,
        MappingProxyType(spatial_es),
        MappingProxyType(q_flat_map),
        q_flat,
        hinge_areas,
        bdry_areas,
        ref_bdry_psi_arr,
        MappingProxyType(hinge_index),
        MappingProxyType(ref_tri_areas),
    )


def _prepare_carroll_context(
    complex_data: SimplicialFourComplex,
    coords: np.ndarray,
    *,
    tolerance: float | None = None,
) -> tuple[
    tuple[SpacetimeFourSimplex, ...],
    tuple[_CarrollSimplexCache, ...],
    dict[Edge, float],
    dict[Edge, float],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[Triangle, int],
    dict[Triangle, float],
]:
    rec_tol = _adaptive_tolerance(0.0, tolerance)
    coords_arr = np.ascontiguousarray(coords, dtype=float)
    if coords_arr.ndim != 2:
        raise ValueError(f"coordinates must be 2D, got shape {coords_arr.shape}")
    shape: tuple[int, int] = (int(coords_arr.shape[0]), int(coords_arr.shape[1]))
    (
        ref_simplices,
        caches,
        spatial_es,
        q_flat_map,
        q_flat,
        hinge_areas,
        bdry_areas,
        ref_bdry_psi,
        hinge_index,
        ref_tri_areas,
    ) = _cached_carroll_context(
        complex_data,
        coords_arr.tobytes(),
        shape,
        rec_tol,
    )
    return (
        ref_simplices,
        caches,
        dict(spatial_es),
        dict(q_flat_map),
        q_flat.copy(),
        hinge_areas.copy(),
        bdry_areas.copy(),
        ref_bdry_psi.copy(),
        dict(hinge_index),
        dict(ref_tri_areas),
    )


def _carroll_raw_gradient_from_caches(
    complex_data: SimplicialFourComplex,
    caches: tuple[_CarrollSimplexCache, ...],
    spatial_es: Mapping[Edge, float],
    q_flat_map: Mapping[Edge, float],
    q_int: np.ndarray,
    hinge_areas: np.ndarray,
    hinge_index: Mapping[Triangle, int],
) -> np.ndarray:
    q_map = dict(q_flat_map)
    for e, val in zip(complex_data.interior_edges, q_int, strict=True):
        q_map[e] = float(val)

    simplex_diheds = [_fast_carroll_simplex_dihedrals(cache, q_map) for cache in caches]
    hinge_defs = np.zeros(len(complex_data.interior_triangles), dtype=float)
    for h_idx, h in enumerate(complex_data.interior_triangles):
        hinge_defs[h_idx] = sum(
            simplex_diheds[s_idx][h] for s_idx in complex_data.hinge_to_simplices[h]
        )

    raw_grad = np.zeros(len(complex_data.interior_edges), dtype=float)
    for e_idx, e in enumerate(complex_data.interior_edges):
        u, v = e
        for h in complex_data.edge_to_hinges[e]:
            h_idx = hinge_index[h]
            w_v = next(x for x in h if x not in e)
            s0_uw = spatial_es[_canonical_edge(u, w_v)]
            s0_vw = spatial_es[_canonical_edge(v, w_v)]
            s0_uv = spatial_es[e]
            raw_grad[e_idx] += -hinge_defs[h_idx] * (s0_uw + s0_vw - s0_uv) / (16.0 * hinge_areas[h_idx])
    return raw_grad


def evaluate_carroll_bulk_regge(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    interior_q: Sequence[float] | np.ndarray | None = None,
    *,
    newton_constant: float = 0.005,
    tolerance: float | None = None,
) -> CarrollBulkGeometry:
    """Evaluate the intrinsic ``kappa = 0`` clocked Carroll bulk Regge geometry and action."""
    if not np.isfinite(newton_constant) or newton_constant <= 0.0:
        raise ValueError("newton_constant must be finite and positive")

    coords = complex_data.coords_array(reference_coords)
    rec_tol = _adaptive_tolerance(0.0, tolerance)
    (
        ref_simplices,
        caches,
        spatial_es,
        q_flat_map,
        q_flat,
        hinge_areas,
        bdry_areas,
        ref_bdry_psi,
        hinge_index,
        _,
    ) = _prepare_carroll_context(complex_data, coords, tolerance=rec_tol)

    n_int = len(complex_data.interior_edges)
    if interior_q is None:
        q_arr = q_flat.copy()
    else:
        q_arr = np.asarray(interior_q, dtype=float).copy()
        if q_arr.shape != (n_int,) or not np.all(np.isfinite(q_arr)):
            raise ValueError(f"interior_q must be a finite length-{n_int} array")

    q_map = dict(q_flat_map)
    for e, val in zip(complex_data.interior_edges, q_arr, strict=True):
        q_map[e] = float(val)

    sim_list: list[SpacetimeFourSimplex] = []
    for cache in caches:
        sim_coords = _carroll_simplex_coordinates_for_q(cache, q_map)
        try:
            sim = SpacetimeFourSimplex.from_coordinates(
                sim_coords, kappa=0.0, labels=cache.labels, tolerance=rec_tol
            )
        except ValueError as exc:
            raise BulkDomainError(f"Carroll simplex {cache.labels} failed: {exc}") from exc
        sim_list.append(sim)
    simplices = tuple(sim_list)

    verify_complex_domain(
        complex_data,
        simplices,
        ref_simplices,
        spatial_es,
        kappa=0.0,
        tolerance=rec_tol,
    )

    tri_diheds: list[dict[Triangle, float]] = []
    for sim in simplices:
        d_map: dict[Triangle, float] = {}
        for d in carroll_simplex_dihedrals(sim):
            d_map[_canonical_triangle_key(d.hinge)] = d.value
        tri_diheds.append(d_map)

    hinge_carroll_deficits = np.array(
        [
            sum(tri_diheds[s_idx][h] for s_idx in complex_data.hinge_to_simplices[h])
            for h in complex_data.interior_triangles
        ],
        dtype=float,
    )
    bdry_psi = np.array(
        [
            sum(tri_diheds[s_idx][b] for s_idx in complex_data.boundary_triangle_simplices[b])
            for b in complex_data.boundary_triangles
        ],
        dtype=float,
    )
    leading_schlafli = float(
        abs(
            float(np.dot(hinge_areas, hinge_carroll_deficits))
            + float(np.dot(bdry_areas, bdry_psi - ref_bdry_psi))
        )
    )

    raw_gradient = np.zeros(n_int, dtype=float)
    for e_idx, e in enumerate(complex_data.interior_edges):
        u, v = e
        for h in complex_data.edge_to_hinges[e]:
            h_idx = hinge_index[h]
            w_v = next(x for x in h if x not in e)
            s0_uw = spatial_es[_canonical_edge(u, w_v)]
            s0_vw = spatial_es[_canonical_edge(v, w_v)]
            s0_uv = spatial_es[e]
            raw_gradient[e_idx] += (
                -hinge_carroll_deficits[h_idx]
                * (s0_uw + s0_vw - s0_uv)
                / (16.0 * hinge_areas[h_idx])
            )

    # Each signed facet-slope difference is proportional to sqrt(V_sigma).
    # V_sigma(q) is affine in q, so its positive domain is convex and the
    # radial integral of each dihedral is closed-form, even near collapse.
    # With r = sqrt(V_1/V_0), integral_0^1 sqrt(1+t*(r*r-1)) dt
    # = 2*(1+r+r*r)/(3*(1+r)); this has no cancellation at r=1.
    dq = q_arr - q_flat
    raw_carroll_action = 0.0
    if np.any(dq):
        mean_dihedrals: list[dict[Triangle, float]] = []
        for cache in caches:
            v0 = _carroll_simplex_volume_squared(cache, q_flat_map)
            v1 = _carroll_simplex_volume_squared(cache, q_map)
            r = sqrt(v1 / v0)
            factor = 2.0 * (1.0 + r + r * r) / (3.0 * (1.0 + r))
            mean_dihedrals.append({
                h: factor * angle
                for h, angle in _fast_carroll_simplex_dihedrals(cache, q_flat_map).items()
            })
        for e_idx, e in enumerate(complex_data.interior_edges):
            u, v = e
            for h in complex_data.edge_to_hinges[e]:
                mean_deficit = sum(mean_dihedrals[j][h] for j in complex_data.hinge_to_simplices[h])
                w_v = next(x for x in h if x not in e)
                area_derivative = float((
                    spatial_es[_canonical_edge(u, w_v)]
                    + spatial_es[_canonical_edge(v, w_v)] - spatial_es[e]
                ) / (16.0 * hinge_areas[hinge_index[h]]))
                raw_carroll_action -= float(dq[e_idx]) * mean_deficit * area_derivative

    inv_8pi_g = 1.0 / (8.0 * pi * float(newton_constant))
    return CarrollBulkGeometry(
        complex=complex_data,
        interior_q=q_arr.copy(),
        reference_coords=coords.copy(),
        simplices=simplices,
        hinge_spatial_areas=hinge_areas,
        hinge_carroll_deficits=hinge_carroll_deficits,
        leading_carroll_schlafli_residual=leading_schlafli,
        action=float(raw_carroll_action * inv_8pi_g),
        raw_carroll_action=float(raw_carroll_action),
        gradient=raw_gradient * inv_8pi_g,
        raw_gradient=raw_gradient,
    )


def complex_vacuum_hessian(
    complex_data: SimplicialFourComplex,
    coords: Sequence[Sequence[float]] | np.ndarray,
    *,
    kappa: float = 1.0,
    newton_constant: float = 0.005,
    step: float = 1e-6,
    is_carroll_q: bool = False,
) -> np.ndarray:
    """Central-difference Hessian of ``evaluate_complex_regge.action`` at flat ``coords``.

    With ``is_carroll_q=True`` the Hessian is taken with respect to the
    interior clock squares ``q`` (``s = s_spatial - kappa q``), so it equals
    ``kappa^2`` times the edge-square Hessian. Every evaluation then uses the
    cancellation-free clock-sector reconstruction and ``step`` is a step in
    ``q``.
    """
    k_val = float(kappa)
    if not np.isfinite(k_val) or k_val == 0.0:
        raise ValueError("complex_vacuum_hessian requires finite nonzero kappa")
    if not np.isfinite(newton_constant) or newton_constant <= 0.0:
        raise ValueError("newton_constant must be finite and positive")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive")

    c_arr = complex_data.coords_array(coords)
    x0 = (
        complex_data.flat_clock_squares(c_arr)
        if is_carroll_q
        else complex_data.flat_interior_edge_squares(c_arr, k_val)
    )
    n_int = len(x0)
    if n_int == 0:
        return np.zeros((0, 0), dtype=float)
    # dS/dq = -kappa dS/ds
    chain = -k_val if is_carroll_q else 1.0

    def _grad(x: np.ndarray) -> np.ndarray:
        return evaluate_complex_regge(
            complex_data,
            c_arr,
            x,
            kappa=k_val,
            newton_constant=newton_constant,
            is_carroll_q=is_carroll_q,
        ).gradient

    columns = [
        chain * (_grad(x0 + step * v) - _grad(x0 - step * v)) / (2.0 * step)
        for v in np.eye(n_int, dtype=float)
    ]
    hess = np.column_stack(columns)
    return 0.5 * (hess + hess.T)


def carroll_vacuum_hessian(
    complex_data: SimplicialFourComplex,
    coords: Sequence[Sequence[float]] | np.ndarray,
    *,
    newton_constant: float = 0.005,
    step: float = 1e-5,
) -> np.ndarray:
    """Central-difference Hessian of ``evaluate_carroll_bulk_regge.action`` w.r.t. ``q`` at flat ``coords``."""
    if not np.isfinite(newton_constant) or newton_constant <= 0.0:
        raise ValueError("newton_constant must be finite and positive")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive")

    c_arr = complex_data.coords_array(coords)
    (
        _,
        caches,
        spatial_es,
        q_flat_map,
        q_flat,
        hinge_areas,
        _,
        _,
        hinge_index,
        _,
    ) = _prepare_carroll_context(complex_data, c_arr)

    n_int = len(q_flat)
    if n_int == 0:
        return np.zeros((0, 0), dtype=float)

    inv_8pi_g = 1.0 / (8.0 * pi * float(newton_constant))
    columns = [
        (
            _carroll_raw_gradient_from_caches(
                complex_data, caches, spatial_es, q_flat_map, q_flat + step * v, hinge_areas, hinge_index
            )
            - _carroll_raw_gradient_from_caches(
                complex_data, caches, spatial_es, q_flat_map, q_flat - step * v, hinge_areas, hinge_index
            )
        )
        * (inv_8pi_g / (2.0 * step))
        for v in np.eye(n_int, dtype=float)
    ]
    hess = np.column_stack(columns)
    return 0.5 * (hess + hess.T)


@dataclass(frozen=True)
class CarrollReggeContractionPoint:
    """Single ``kappa = sign / c^2`` comparison point against the intrinsic ``kappa = 0`` Carroll limit."""

    sign: int
    speed: float
    kappa: float
    rescaled_hs_action: float
    action_residual: float
    rescaled_gradient: np.ndarray
    gradient_residual: float
    max_deficit_rescaled_residual: float


@dataclass(frozen=True)
class CarrollReggeContractionReport:
    """Controlled ``O(c^-2)`` convergence of ``I_HS_sub(kappa)`` and its gradient from ``kappa = +/- 1/c^2``."""

    carroll: CarrollBulkGeometry
    speeds: tuple[float, ...]
    euclidean_points: tuple[CarrollReggeContractionPoint, ...]
    lorentzian_points: tuple[CarrollReggeContractionPoint, ...]
    euclidean_action_slope: float
    euclidean_gradient_slope: float
    lorentzian_action_slope: float
    lorentzian_gradient_slope: float
    opposite_sign_action_ratio: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def _fit_log_slope(speeds: Sequence[float], errors: Sequence[float]) -> float:
    if len(speeds) < 2 or any(not np.isfinite(err) or err <= 1e-15 for err in errors):
        return float("nan")
    return float(np.polyfit(np.log(speeds), np.log(errors), 1)[0])


def verify_carroll_regge_contraction(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    interior_q: Sequence[float] | np.ndarray,
    *,
    speeds: Sequence[float] = (2.0, 4.0, 8.0, 16.0, 32.0),
    newton_constant: float = 0.005,
) -> CarrollReggeContractionReport:
    """Verify ``O(c^-2)`` contraction of ``I_HS_sub(kappa)`` and its gradient from both ``kappa = +/-1/c^2``."""
    speed_vals = tuple(float(c) for c in speeds)
    if len(speed_vals) < 2 or any(not np.isfinite(c) or c <= 0.0 for c in speed_vals) or len(set(speed_vals)) < 2:
        raise ValueError("speeds must contain at least two distinct finite positive values")
    if not np.isfinite(newton_constant) or newton_constant <= 0.0:
        raise ValueError("newton_constant must be finite and positive")

    coords = complex_data.coords_array(reference_coords)
    q_arr = np.asarray(interior_q, dtype=float)
    carroll = evaluate_carroll_bulk_regge(
        complex_data, coords, q_arr, newton_constant=newton_constant
    )

    euc_pts: list[CarrollReggeContractionPoint] = []
    lor_pts: list[CarrollReggeContractionPoint] = []
    scale_g = -8.0 * pi * float(newton_constant)

    for sign, bucket in ((1, euc_pts), (-1, lor_pts)):
        for c_val in speed_vals:
            k_val = float(sign) / (c_val * c_val)
            sk = sqrt(abs(k_val))
            regge = evaluate_complex_regge(
                complex_data,
                coords,
                q_arr,
                kappa=k_val,
                newton_constant=newton_constant,
                is_carroll_q=True,
            )
            rescaled_action = regge.raw_hs_action / (k_val * sk)
            grad_hs = scale_g * regge.gradient
            rescaled_grad = (grad_hs / (k_val * sk)) * (-k_val)
            action_res = abs(rescaled_action - carroll.raw_carroll_action)
            grad_res = float(np.linalg.norm(rescaled_grad - carroll.raw_gradient))
            def_res = (
                float(np.max(np.abs(regge.hinge_deficits / sk - carroll.hinge_carroll_deficits)))
                if len(carroll.hinge_carroll_deficits) > 0
                else 0.0
            )
            bucket.append(
                CarrollReggeContractionPoint(
                    sign=sign,
                    speed=c_val,
                    kappa=k_val,
                    rescaled_hs_action=float(rescaled_action),
                    action_residual=float(action_res),
                    rescaled_gradient=rescaled_grad,
                    gradient_residual=grad_res,
                    max_deficit_rescaled_residual=def_res,
                )
            )

    euc_act_slope = _fit_log_slope(speed_vals, [p.action_residual for p in euc_pts])
    euc_grad_slope = _fit_log_slope(speed_vals, [p.gradient_residual for p in euc_pts])
    lor_act_slope = _fit_log_slope(speed_vals, [p.action_residual for p in lor_pts])
    lor_grad_slope = _fit_log_slope(speed_vals, [p.gradient_residual for p in lor_pts])

    max_idx = max(range(len(speed_vals)), key=speed_vals.__getitem__)
    d_euc = euc_pts[max_idx].rescaled_hs_action - carroll.raw_carroll_action
    d_lor = lor_pts[max_idx].rescaled_hs_action - carroll.raw_carroll_action
    ratio = float(d_euc / d_lor) if abs(d_lor) > 0.0 else float("nan")

    return CarrollReggeContractionReport(
        carroll=carroll,
        speeds=speed_vals,
        euclidean_points=tuple(euc_pts),
        lorentzian_points=tuple(lor_pts),
        euclidean_action_slope=euc_act_slope,
        euclidean_gradient_slope=euc_grad_slope,
        lorentzian_action_slope=lor_act_slope,
        lorentzian_gradient_slope=lor_grad_slope,
        opposite_sign_action_ratio=ratio,
    )
