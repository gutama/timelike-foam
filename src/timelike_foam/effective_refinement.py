"""Refinement of curved effective spin foams with all bulk areas integrated.

:mod:`timelike_foam.effective_spin_foam` sums one bulk area on Delta3. This
module refines that complex, expands ``log A`` to second order in every bulk
area at a classical Regge solution, and integrates all of them together.

Write ``a = a(s_c + ds) + N eta`` around a classical length-Regge solution,
where ``s`` are the interior edge squares, ``B = d a / d s`` spans the tangent
space of the metric surface ``a(s)`` (the kernel of the gluing Hessian ``K``),
and ``N`` spans the non-metric directions. By the Schlaefli identity,
``S = S_c + eps_c.delta + delta.R.delta / 2`` with ``delta = a - a_c`` and
``R = d eps / d a``. Expanding ``delta = B ds + N eta + (1/2) (d^2 a / ds ds)
ds ds`` along the curved metric surface, the linear source ``i eps_c`` vanishes
on ``B`` (the Regge equations) and adds ``E = sum_t eps_t d^2 a_t / ds ds`` to
``B^T R B``. The sum ``H = B^T R B + E`` is the full length-Regge Hessian.

In the coordinates ``y = (ds, eta)`` the amplitude is a complex Gaussian with
linear source ``i eps_c^T V`` (where ``V = [B, N]``) and quadratic matrix ``M``
whose metric block is ``-i H``, whose non-metric block is ``N^T (K - i R) N``,
and whose mixed block is ``-i B^T R N``. Pushing ``M^-1`` forward to area space
gives the propagator ``P = V M^-1 V^T``:

* ``<delta> = i P eps_c`` and ``cov(delta) = P``,
* for any observable ``O(a)`` with gradient ``v = d O / d a``,
  ``<O> = O_c + i v.P.eps_c`` and ``cov(O) = v.P.v``,
* the integral is damped by ``exp(-Re(eps_c.P.eps_c) / 2)``.

``E`` is of the same order in ``1/a`` as ``B^T R B`` and vanishes on flat
backgrounds. Null vectors of ``H`` are vertex displacements in flat regions;
they are annihilated by ``R``, ``K`` and ``eps_c``, so the results above do
not depend on how that gauge freedom is fixed.

Corrections are of relative order ``1/a`` (loops) and ``alpha gamma`` (the
nonmetric displacement of the complex saddle).

Quadratic order is a continuum approximation to the sum over area labels. It
depends on ``gamma`` and ``alpha`` only through ``alpha * gamma``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import gamma as gamma_function
from math import pi, sqrt

import numpy as np

from .bulk_geometry import (
    _cancellation_free_dihedral,
    reconstruct_simplex_orthochronous,
)
from .conventions import EvidenceTier
from .effective_spin_foam import (
    EffectiveSpinFoam,
    _q_and_jacobian,
    signed_area_square,
    tetrahedron_shape,
)
from .simplicial_complex import SimplicialFourComplex
from .spacetime_tetrahedron import FaceCausalType

Edge = tuple[int, int]
Triangle = tuple[int, int, int]
EdgeSquares = dict[Edge, float]

__all__ = [
    "AreaGaussian",
    "RegulatedAreaSum",
    "SpreadScan",
    "area_gaussian",
    "bisect_edge",
    "regulated_area_sum",
    "relax_interior_edges",
    "subdivide_simplex",
]


def _key(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def subdivide_simplex(
    cplx: SimplicialFourComplex, edge_squares: Mapping[Edge, float], cell: Sequence[int], weights: Sequence[float]
) -> tuple[SimplicialFourComplex, EdgeSquares]:
    """1-to-5 move placing the new vertex at barycentric ``weights`` in the flat interior of ``cell``."""

    verts = tuple(sorted(int(v) for v in cell))
    w = np.asarray(weights, dtype=float)
    if w.shape != (5,) or np.any(w <= 0.0) or abs(float(w.sum()) - 1.0) > 1e-12:
        raise ValueError("five positive barycentric weights summing to one are required")
    new = max(cplx.vertices) + 1
    refined = cplx.pachner_move_one_to_five(cplx.simplices.index(verts), new)  # type: ignore[arg-type]
    out = {_key(*e): float(s) for e, s in edge_squares.items()}
    spread = sum(w[i] * w[j] * out[_key(verts[i], verts[j])] for i, j in combinations(range(5), 2))
    for v in verts:
        out[_key(v, new)] = float(sum(w[i] * out[_key(v, x)] for i, x in enumerate(verts) if x != v) - spread)
    return refined, out


def bisect_edge(
    cplx: SimplicialFourComplex, edge_squares: Mapping[Edge, float], edge: Edge, t: float = 0.5
) -> tuple[SimplicialFourComplex, EdgeSquares]:
    """Insert a vertex at fraction ``t`` of ``edge``, splitting every simplex that contains it.

    Each simplex is flat, so Stewart's theorem fixes the new edges and the
    piecewise-flat geometry (deficits included) is unchanged.
    """

    a, b = _key(*edge)
    if not 0.0 < t < 1.0:
        raise ValueError("t must lie strictly between 0 and 1")
    old = {_key(*e): float(s) for e, s in edge_squares.items()}
    new = max(cplx.vertices) + 1
    cells: list[tuple[int, ...]] = []
    for sigma in cplx.simplices:
        if a in sigma and b in sigma:
            cells.extend(tuple(sorted((set(sigma) - {x}) | {new})) for x in (a, b))
            for v in sigma:
                sa = 0.0 if v == a else old[_key(v, a)]
                sb = 0.0 if v == b else old[_key(v, b)]
                old[_key(v, new)] = (1.0 - t) * sa + t * sb - t * (1.0 - t) * old[(a, b)]
        else:
            cells.append(sigma)
    if len(cells) == len(cplx.simplices):
        raise ValueError(f"edge {edge} is not in the complex")
    refined = SimplicialFourComplex(tuple(cells), name=f"{cplx.name}+{new}")  # type: ignore[arg-type]
    return refined, {e: old[e] for e in refined.edges}


def _metric_directions(model: EffectiveSpinFoam) -> np.ndarray:
    """``B = d a_t / d s_e`` for bulk areas ``t`` and interior edges ``e``."""

    edges = model.complex.interior_edges
    es = model.reference_edge_squares
    column = {e: i for i, e in enumerate(edges)}
    out = np.zeros((len(model.bulk_triangles), len(edges)))
    for row, tri in enumerate(model.bulk_triangles):
        sides = [_key(*p) for p in combinations(tri, 2)]
        squares = [es[e] for e in sides]
        scale = model._tri_sign[tri] / (2.0 * model._tri_area[tri])
        for i, e in enumerate(sides):
            if e in column:
                out[row, column[e]] = scale * (sum(squares) - 2.0 * squares[i]) / 8.0
    return out


def _metric_surface_curvature(model: EffectiveSpinFoam, deficits: np.ndarray) -> np.ndarray:
    """``E = sum_t eps_t d^2 a_t / (d s_e d s_f)`` over the interior edges."""

    column = {e: i for i, e in enumerate(model.complex.interior_edges)}
    es = model.reference_edge_squares
    out = np.zeros((len(column), len(column)))
    second = (1.0 - 2.0 * np.eye(3)) / 8.0
    for tri, eps in zip(model.bulk_triangles, deficits, strict=True):
        sides = [_key(*p) for p in combinations(tri, 2)]
        squares = np.array([es[e] for e in sides])
        first = (np.sum(squares) - 2.0 * squares) / 8.0
        area = model._tri_area[tri]
        hess = model._tri_sign[tri] * second / (2.0 * area) - np.outer(first, first) / (4.0 * area**3)
        for i, e in enumerate(sides):
            for j, f in enumerate(sides):
                if e in column and f in column:
                    out[column[e], column[f]] += eps * hess[i, j]
    return out


def _dihedral_jacobian(model: EffectiveSpinFoam, k: int) -> np.ndarray:
    """``d theta_t / d s_e`` in simplex ``k`` for its ten triangles, in closed form.

    ``N = D G^-1 D^T`` is the Gram matrix of the barycentric gradients, so
    ``dN_ab / ds_ij = (N_ai N_bj + N_aj N_bi) / 2``. For the facets ``a, b``
    that meet at a triangle the angle is a function of ``N_ab / |N_aa
    N_bb|^(1/2)`` whose derivative is ``+-1 / |1 -+ x^2|^(1/2)``. That sign
    depends on the causal branch and is read off a finite difference of the
    package's own dihedral angle.
    """

    topo, ref, s0 = model._topos[k], model._refs[k], model._ref_s[k]
    es = dict(zip(topo.edges, (float(x) for x in s0), strict=True))
    v = sorted(topo.labels)
    gram = np.array(
        [
            [0.5 * (es[(v[0], a)] + es[(v[0], b)] - (es[_key(a, b)] if a != b else 0.0)) for b in v[1:]]
            for a in v[1:]
        ]
    )
    d = np.vstack([-np.ones(4), np.eye(4)])
    nn = d @ np.linalg.inv(gram) @ d.T
    diag = np.diag(nn)
    pairs = list(combinations(range(5), 2))
    s_diag = np.array([sqrt(abs(model.kappa)), 1.0, 1.0, 1.0])
    out = np.empty((10, 10))
    for row, tri in enumerate(topo.triangles):
        a, b = (i for i in range(5) if v[i] not in tri)
        grad = np.array(
            [
                0.5 * (nn[a, i] * nn[b, j] + nn[a, j] * nn[b, i])
                - 0.5 * nn[a, b] * (nn[a, i] * nn[a, j] / diag[a] + nn[b, i] * nn[b, j] / diag[b])
                for i, j in pairs
            ]
        ) / sqrt(abs(diag[a] * diag[b] - nn[a, b] ** 2))
        # Step at which no facet normal can turn null and the simplex stays nondegenerate.
        e = int(np.argmax(np.abs(grad)))
        step = 1e-3 * float(np.min(np.abs(diag))) / float(np.max(np.abs(nn))) ** 2
        hats = []
        for sign in (1.0, -1.0):
            moved = {**es, topo.edges[e]: es[topo.edges[e]] + sign * step}
            sim = reconstruct_simplex_orthochronous(
                topo.labels, moved, ref, kappa=model.kappa, tolerance=model.tolerance
            )
            hats.append(_cancellation_free_dihedral(ref, sim, tri, kappa=model.kappa, s_diag=s_diag)[0])
        numeric = (hats[0] - hats[1]) / (2.0 * step)
        if abs(abs(numeric / grad[e]) - 1.0) > 1e-3:
            raise ArithmeticError(f"dihedral derivative check failed on {topo.labels} at {tri}")
        out[row] = grad if numeric * grad[e] > 0.0 else -grad
    return out


def _regge_hessian_and_gluing(model: EffectiveSpinFoam) -> tuple[np.ndarray, np.ndarray, float]:
    """``R = d eps / d a``, the scaled gluing Jacobian and the largest condition number of ``dQ/ds``.

    Angles and tetrahedron shapes are differentiated in the edge squares of
    one simplex. The exact inverse of ``dQ/ds`` then converts to areas, so a
    nearby fold costs no finite-difference accuracy.
    """

    cplx = model.complex
    index = {t: i for i, t in enumerate(model.bulk_triangles)}
    n = len(index)
    regge = np.zeros((n, n))
    shape_jac: list[dict[tuple[int, ...], np.ndarray]] = []
    worst = 0.0
    for number, (sigma, topo, s0) in enumerate(zip(cplx.simplices, model._topos, model._ref_s, strict=True)):
        tets = list(combinations(sorted(sigma), 4))
        q, jac = _q_and_jacobian(topo, s0)
        worst = max(worst, float(np.linalg.cond(jac)))
        dp = np.empty((5, 6, 10))
        h = 0.1 * float(np.max(np.abs(s0)))
        for e in range(10):
            # Shape entries are quadratic in s, so central differences are exact.
            ends = [
                dict(zip(topo.edges, (float(x) for x in s0 + sign * h * np.eye(10)[e]), strict=True))
                for sign in (1.0, -1.0)
            ]
            for t, tet in enumerate(tets):
                dp[t, :, e] = (tetrahedron_shape(ends[0], tet)[0] - tetrahedron_shape(ends[1], tet)[0]) / (2.0 * h)
        ds_da = np.linalg.inv(jac) * (2.0 * np.sign(q) * np.sqrt(np.abs(q)))[None, :]
        cols = [(k, index[t]) for k, t in enumerate(topo.triangles) if t in index]
        block = _dihedral_jacobian(model, number) @ ds_da
        for k, i in cols:
            for m, j in cols:
                regge[i, j] += block[k, m]
        per: dict[tuple[int, ...], np.ndarray] = {}
        for t, tet in enumerate(tets):
            full = np.zeros((6, n))
            step = dp[t] @ ds_da
            for k, i in cols:
                full[:, i] = step[:, k]
            per[tet] = full
        shape_jac.append(per)
    rows = []
    es = model.reference_edge_squares
    for i, j in cplx.dual_edges:
        tet = cplx.dual_edge_tetrahedra[(i, j)]
        sigma2 = model.alpha * 2.25 * model.gamma * tetrahedron_shape(es, tet)[1]
        rows.append((shape_jac[i][tet] - shape_jac[j][tet]) / sqrt(4.0 * sigma2))
    boundary = set(cplx.boundary_tetrahedra)
    for per in shape_jac:
        for own, full in per.items():
            if own in boundary:
                sigma2 = model.alpha * 2.25 * model.gamma * tetrahedron_shape(es, own)[1]
                rows.append(full / sqrt(4.0 * sigma2))
    return regge, np.vstack(rows), worst


def _metric_blocks(
    areas: np.ndarray, regge: np.ndarray, metric: np.ndarray, curvature: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Metric and complementary bases, orthonormal in ``delta_t / a_t``, with ``R`` and ``E`` on the metric one."""

    if not metric.shape[1]:
        return np.zeros((len(areas), 0)), np.diag(areas), np.zeros((0, 0)), np.zeros((0, 0))
    e = metric.shape[1]
    u, sing, vt = np.linalg.svd(metric / areas[:, None])
    if sing[-1] < 1e-12 * sing[0]:
        raise ValueError("interior edges do not give independent area directions")
    basis = areas[:, None] * u[:, :e]
    to_edges = vt.T / sing
    return basis, areas[:, None] * u[:, e:], basis.T @ regge @ basis, to_edges.T @ curvature @ to_edges


@dataclass(frozen=True)
class SpreadScan:
    """``a_h |cov(eps_h)|`` over ``alpha gamma``, and the smallest value any ``alpha gamma`` reaches."""

    alpha_gamma: np.ndarray
    scaled_variance: np.ndarray

    @property
    def minimum(self) -> float:
        return float(np.min(np.abs(self.scaled_variance)))


@dataclass(frozen=True)
class AreaGaussian:
    """Quadratic effective amplitude in all bulk areas at a classical Regge solution.

    ``hinges`` lists the bulk triangles that tile the coarse hinge. The coarse
    area is the sum of their areas and the coarse deficit is their
    area-weighted mean, so that ``a_h eps_h`` is their contribution to the
    action. Constants are quoted at ``alpha gamma = 1`` unless an argument
    ``alpha_gamma`` is given. All results are scale-free in the form stated.
    """

    areas: np.ndarray
    deficits: np.ndarray
    regge_hessian: np.ndarray
    unit_constraint_hessian: np.ndarray
    metric_directions: np.ndarray
    metric_surface_curvature: np.ndarray
    gauge_dimension: int
    hinge_weights: np.ndarray
    regge_asymmetry: float
    worst_condition: float
    stationarity: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    @property
    def coarse_area(self) -> float:
        return float(np.sum(self.areas[self.hinge_weights > 0]))

    @property
    def coarse_deficit(self) -> float:
        return float(self.hinge_weights @ self.deficits)

    @property
    def physical_metric_modes(self) -> int:
        return self.metric_directions.shape[1] - self.gauge_dimension

    def _split(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Physical metric basis, the ``E`` block on it, and a complementary non-metric basis."""

        metric, rest, regge, curvature = _metric_blocks(
            self.areas, self.regge_hessian, self.metric_directions, self.metric_surface_curvature
        )
        values, vectors = np.linalg.eigh(regge + curvature)
        keep = vectors[:, np.argsort(np.abs(values))[self.gauge_dimension :]]
        return metric @ keep, keep.T @ curvature @ keep, rest

    def propagator(self, alpha_gamma: float, regulator: np.ndarray | None = None) -> np.ndarray:
        """``M^-1`` on the quotient by vertex displacements, with an optional extra real damping matrix."""

        if not alpha_gamma > 0.0:
            raise ValueError("alpha_gamma must be positive")
        phys, curvature, rest = self._split()
        basis = np.hstack([phys, rest])
        m = phys.shape[1]
        k = np.zeros((basis.shape[1],) * 2)
        k[m:, m:] = rest.T @ self.unit_constraint_hessian @ rest / alpha_gamma  # K annihilates metric directions
        if regulator is not None:
            k += basis.T @ regulator @ basis
        r = basis.T @ self.regge_hessian @ basis
        r[:m, :m] += curvature
        return basis @ np.linalg.solve(k - 1j * r, basis.T)

    def _deficit_gradient(self) -> np.ndarray:
        """Gradient ``d eps_h / d a`` of the area-weighted mean ``(sum a_t eps_t) / (sum a_t)``."""

        pick = self.hinge_weights > 0
        extra = np.where(pick, (self.deficits - self.coarse_deficit) / self.coarse_area, 0.0)
        return self.regge_hessian @ self.hinge_weights + extra

    def mean_coarse_deficit(self, alpha_gamma: float) -> complex:
        v = self._deficit_gradient()
        return complex(self.coarse_deficit + 1j * (v @ self.propagator(alpha_gamma) @ self.deficits))

    def scaled_variance(self, alpha_gamma: float) -> complex:
        """``a_h <(eps_h - <eps_h>)^2>`` in units of ``l_P^2``; independent of the overall scale."""

        v = self._deficit_gradient()
        return complex(self.coarse_area * (v @ self.propagator(alpha_gamma) @ v))

    def spread_coefficient(self, alpha_gamma: float) -> float:
        """``Delta eps (a_h / alpha gamma)^(1/2)``: 0.3698 on Delta3 at ``eps_c = -0.6``."""

        return sqrt(abs(self.scaled_variance(alpha_gamma)) / alpha_gamma)

    def metric_variance(self) -> float:
        """Limit ``f`` of ``scaled_variance = i f`` as ``alpha gamma -> 0``: length-Regge fluctuations."""

        phys, curvature, _ = self._split()
        if not phys.shape[1]:
            return 0.0
        v = phys.T @ self._deficit_gradient()
        return float(self.coarse_area * (v @ np.linalg.solve(phys.T @ self.regge_hessian @ phys + curvature, v)))

    def scan(self, alpha_gamma: Sequence[float]) -> SpreadScan:
        g = np.asarray(alpha_gamma, dtype=float)
        return SpreadScan(g, np.array([self.scaled_variance(x) for x in g]))

    def window_constant(self, alpha_gamma: float) -> float:
        """``s`` in the damping ``exp(-s alpha gamma a_h eps_h^2)``; ``x_1/2 = (ln 2 / alpha s)^(1/2)``."""

        damping = 0.5 * float((self.deficits @ self.propagator(alpha_gamma) @ self.deficits).real)
        return damping / (alpha_gamma * self.coarse_area * self.coarse_deficit**2)

    def coarse_hinge(self, alpha_gamma: float) -> tuple[float, float]:
        """``(s, k)`` of the one-hinge amplitude left after integrating the rest at fixed ``a_h``.

        ``cov(a_h)^-1 = 1 / (2 sigma^2) - i eps'`` defines ``s = sigma^2 /
        (alpha gamma a_h)`` and ``k = a_h eps'``.
        """

        pick = (self.hinge_weights > 0).astype(float)
        inverse = 1.0 / complex(pick @ self.propagator(alpha_gamma) @ pick)
        return 1.0 / (2.0 * inverse.real * alpha_gamma * self.coarse_area), -inverse.imag * self.coarse_area


def area_gaussian(
    model: EffectiveSpinFoam, hinges: Sequence[Triangle], *, gauge_tol: float = 1e-6
) -> AreaGaussian:
    """Expand ``log A`` in all bulk areas at the reference geometry of ``model``.

    ``gauge_tol`` separates vertex displacements from physical modes in the
    length-Regge Hessian, relative to its largest eigenvalue.
    """

    index = {t: i for i, t in enumerate(model.bulk_triangles)}
    picked = [index[tuple(sorted(h))] for h in hinges]  # type: ignore[index]
    if not picked:
        raise ValueError("at least one hinge is required")
    areas = model.reference_bulk_areas()
    deficits, _ = model.deficits(model._refs)
    regge, jac, worst = _regge_hessian_and_gluing(model)
    asymmetry = float(np.max(np.abs(regge - regge.T)) / np.max(np.abs(regge)))
    regge = 0.5 * (regge + regge.T)
    metric = _metric_directions(model)
    surface = _metric_surface_curvature(model, deficits)
    gauge = 0
    stationarity = 0.0
    if metric.shape[1]:
        basis, _, block, curvature = _metric_blocks(areas, regge, metric, surface)
        values = np.abs(np.linalg.eigvalsh(block + curvature))
        gauge = int(np.sum(values <= gauge_tol * np.max(values)))
        stationarity = float(np.max(np.abs(basis.T @ deficits)) / np.sum(np.abs(areas * deficits) + 1e-300))
    weights = np.zeros(len(areas))
    weights[picked] = areas[picked] / np.sum(areas[picked])
    unit = 2.0 * jac.T @ jac * (model.alpha * model.gamma)
    return AreaGaussian(
        areas, deficits, regge, unit, metric, surface, gauge, weights, asymmetry, worst, stationarity
    )


def relax_interior_edges(
    cplx: SimplicialFourComplex,
    edge_squares: Mapping[Edge, float],
    *,
    kappa: float = -1.0,
    tol: float = 1e-10,
    max_iter: int = 40,
) -> EdgeSquares:
    """Solve the length-Regge equations ``sum_t eps_t dA_t/ds_e = 0`` at fixed boundary edges.

    Newton steps use the exact Hessian by the Schlaefli identity plus the
    second derivatives of the areas (finite differences of the residual), with
    a pseudo-inverse along vertex displacements and step halving.
    """

    es = {_key(*e): float(s) for e, s in edge_squares.items()}
    edges = cplx.interior_edges

    def residual(x: np.ndarray) -> np.ndarray:
        trial = dict(es)
        trial.update(zip(edges, (float(v) for v in x), strict=True))
        model = EffectiveSpinFoam(cplx, trial, kappa=kappa)
        return _metric_directions(model).T @ model.deficits(model._refs)[0]

    x = np.array([es[e] for e in edges])
    if not len(x):
        return es
    scale = float(np.max(np.abs(x)))
    r = residual(x)
    for _ in range(max_iter):
        if float(np.max(np.abs(r))) < tol:
            es.update(zip(edges, (float(v) for v in x), strict=True))
            return es
        h = 1e-5 * scale
        jac = np.column_stack([(residual(x + d) - residual(x - d)) / (2 * h) for d in h * np.eye(len(x))])
        move = -np.linalg.pinv(jac, rcond=1e-7) @ r
        factor = 1.0
        while factor > 1e-6:
            try:
                trial_r = residual(x + factor * move)
            except ValueError:
                factor *= 0.5
                continue
            if np.linalg.norm(trial_r) < np.linalg.norm(r):
                break
            factor *= 0.5
        else:
            break
        x, r = x + factor * move, trial_r
    raise ArithmeticError(f"Regge equations did not converge: residual {float(np.max(np.abs(r))):.2e}")


class _SimplexTable:
    """Vectorised per-simplex angles and tetrahedron shapes as functions of its bulk areas."""

    def __init__(self, model: EffectiveSpinFoam, k: int) -> None:
        self.topo = topo = model._topos[k]
        self.s_ref = model._ref_s[k]
        self.q_ref = model._ref_q[k]
        index = {t: i for i, t in enumerate(model.bulk_triangles)}
        self.local = [i for i, t in enumerate(topo.triangles) if t in index]
        self.bulk = [index[topo.triangles[i]] for i in self.local]
        self.vertices = sorted(topo.labels)
        self.hats_ref = np.array(
            [h[0] for h in (model._hats(model._refs)[k][t] for t in topo.triangles)], dtype=float
        )
        self.slot = {e: i for i, e in enumerate(topo.edges)}
        self.opposite = [tuple(i for i in range(5) if self.vertices[i] not in t) for t in topo.triangles]
        x, _, grad = self._angle_argument(self.s_ref[None, :])
        jac = _dihedral_jacobian(model, k)
        self.sign = np.sign(np.einsum("te,te->t", jac, grad[0]))
        self.g_ref = x[0]
        self.reference_inertia = self._inertia(self.s_ref[None, :])[0]

    def _normals(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gram = np.empty((len(s), 4, 4))
        v = self.vertices
        for i in range(1, 5):
            for j in range(1, 5):
                far = s[:, self.slot[_key(v[i], v[j])]] if i != j else 0.0
                gram[:, i - 1, j - 1] = 0.5 * (s[:, self.slot[(v[0], v[i])]] + s[:, self.slot[(v[0], v[j])]] - far)
        d = np.vstack([-np.ones(4), np.eye(4)])
        return d @ np.linalg.inv(gram) @ d.T, np.linalg.det(gram)

    def _inertia(self, s: np.ndarray) -> np.ndarray:
        """Signs of the 4-volume, facet normals and triangle areas: the causal regularity data."""

        nn, det = self._normals(s)
        return np.column_stack([np.sign(det), np.sign(np.diagonal(nn, axis1=1, axis2=2)), np.sign(self._areas(s))])

    def _areas(self, s: np.ndarray) -> np.ndarray:
        a, b, c = (s[:, self.topo.tri_edge_index[:, i]] for i in range(3))
        return (2.0 * (a * b + b * c + c * a) - a * a - b * b - c * c) / 16.0

    def _angle_argument(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Primitive ``G(x)`` of ``1 / |1 -+ x^2|^(1/2)`` whose sign-corrected change is the dihedral change."""

        nn, _ = self._normals(s)
        pairs = list(combinations(range(5), 2))
        out, grads = np.empty((len(s), 10)), np.empty((len(s), 10, 10))
        for t, (a, b) in enumerate(self.opposite):
            na, nb, nab = nn[:, a, a], nn[:, b, b], nn[:, a, b]
            x = nab / np.sqrt(np.abs(na * nb))
            same = na * nb > 0.0
            boost = np.sign(x) * np.arccosh(np.maximum(np.abs(x), 1.0))
            out[:, t] = np.where(same, np.where(np.abs(x) <= 1.0, np.arcsin(np.clip(x, -1.0, 1.0)), boost), np.arcsinh(x))
            for e, (i, j) in enumerate(pairs):
                move = 0.5 * (nn[:, a, i] * nn[:, b, j] + nn[:, a, j] * nn[:, b, i])
                move = move - 0.5 * nab * (nn[:, a, i] * nn[:, a, j] / na + nn[:, b, i] * nn[:, b, j] / nb)
                grads[:, t, e] = move / np.sqrt(np.abs(na * nb - nab**2))
        return out, nn, grads

    def _jacobian(self, s: np.ndarray) -> np.ndarray:
        jac = np.zeros((len(s), 10, 10))
        rows = np.arange(10)
        idx = self.topo.tri_edge_index
        for i in range(3):
            jac[:, rows, idx[:, i]] = (s[:, idx[:, (i + 1) % 3]] + s[:, idx[:, (i + 2) % 3]] - s[:, idx[:, i]]) / 8.0
        return jac

    def evaluate(self, areas: np.ndarray, *, substeps: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return edge squares, dihedral angles and an admissibility mask for rows of bulk ``areas``."""

        target = np.repeat(self.q_ref[None, :], len(areas), axis=0)
        target[:, self.local] = np.sign(self.q_ref[self.local]) * areas**2
        s = np.repeat(self.s_ref[None, :], len(areas), axis=0)
        orientation = np.sign(np.linalg.det(self._jacobian(self.s_ref[None, :]))[0])
        ok = np.ones(len(areas), dtype=bool)
        for step in range(1, substeps + 1):
            goal = self.q_ref + (target - self.q_ref) * step / substeps
            for _ in range(8):
                jac = self._jacobian(s)
                ok &= np.sign(np.linalg.det(jac)) == orientation
                jac[~ok] = np.eye(10)
                move = np.linalg.solve(jac, (goal - self._areas(s))[:, :, None])[:, :, 0]
                move[~ok] = 0.0
                s = s + move
                if np.max(np.abs(move)) < 1e-13 * np.max(np.abs(self.s_ref)):
                    break
        ok &= np.max(np.abs(self._areas(s) - target), axis=1) < 1e-10 * np.max(np.abs(self.q_ref))
        s[~ok] = self.s_ref
        ok &= np.all(self._inertia(s) == self.reference_inertia, axis=1)
        s[~ok] = self.s_ref
        return s, self.hats_ref + self.sign * (self._angle_argument(s)[0] - self.g_ref), ok

    def shape(self, s: np.ndarray, tet: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised :func:`tetrahedron_shape`: six entries ``p_ab`` and ``|V^2|``."""

        v = sorted(tet)
        h = np.empty((len(s), 3, 3))
        for i in range(1, 4):
            for j in range(1, 4):
                far = s[:, self.slot[_key(v[i], v[j])]] if i != j else 0.0
                h[:, i - 1, j - 1] = 0.5 * (s[:, self.slot[(v[0], v[i])]] + s[:, self.slot[(v[0], v[j])]] - far)
        rows = [h[:, i] for i in range(3)]
        adj = np.stack([np.cross(rows[1], rows[2]), np.cross(rows[2], rows[0]), np.cross(rows[0], rows[1])], axis=1)
        b = np.vstack([-np.ones(3), np.eye(3)])
        p = b @ adj @ b.T / 4.0
        det = np.einsum("ni,ni->n", rows[0], adj[:, 0])
        return np.stack([p[:, a, c] for a, c in combinations(range(4), 2)], axis=1), np.abs(det) / 36.0


def _lattice_points(form: np.ndarray, centre: np.ndarray, step: np.ndarray, radius: float) -> np.ndarray:
    """Integer labels ``n`` with ``d.form.d <= radius^2`` for ``d = n * step - centre``."""

    upper = np.linalg.cholesky(form).T
    n = len(centre)
    labels = np.zeros((1, n))
    delta = np.zeros((1, n))
    used = np.zeros(1)
    for i in range(n - 1, -1, -1):
        drift = delta[:, i + 1 :] @ upper[i, i + 1 :] / upper[i, i]
        half = np.sqrt(np.maximum(radius**2 - used, 0.0)) / upper[i, i]
        lo = np.ceil((centre[i] - drift - half) / step[i])
        count = np.maximum(np.floor((centre[i] - drift + half) / step[i]) - lo + 1, 0).astype(int)
        parent = np.repeat(np.arange(len(labels)), count)
        offset = np.arange(len(parent)) - np.repeat(np.cumsum(count) - count, count)
        value = lo[parent] + offset
        labels, delta = labels[parent], delta[parent]
        labels[:, i] = value
        delta[:, i] = value * step[i] - centre[i]
        used = used[parent] + (upper[i, i] * (delta[:, i] + drift[parent])) ** 2
    return labels


@dataclass(frozen=True)
class RegulatedAreaSum:
    """Label sum over every bulk area, and the quadratic prediction with the same regulator."""

    terms: int
    excluded: int
    coherence: float
    mean_deficit: complex
    scaled_variance: complex
    gaussian_mean_deficit: complex
    gaussian_scaled_variance: complex
    regulator_width: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def _check_metric_ellipsoid(
    model: EffectiveSpinFoam,
    expansion: AreaGaussian,
    regulator: np.ndarray,
    damping: np.ndarray,
    widths: float,
) -> None:
    """Reject regulators so wide that the curved metric surface exits the tangent sampling ellipsoid."""

    if not expansion.physical_metric_modes:
        return
    metric, _, regge_m, curv_m = _metric_blocks(
        expansion.areas,
        expansion.regge_hessian,
        expansion.metric_directions,
        expansion.metric_surface_curvature,
    )
    _, sing, vt = np.linalg.svd(expansion.metric_directions / expansion.areas[:, None])
    to_edges = vt.T / sing
    values, vectors = np.linalg.eigh(regge_m + curv_m)
    keep = vectors[:, np.argsort(np.abs(values))[expansion.gauge_dimension :]]
    phys = metric @ keep
    phys_edges = to_edges @ keep
    edges = model.complex.interior_edges
    ref_es = model.reference_edge_squares
    radius = min(3.5, 0.75 * widths)
    for col in range(phys.shape[1]):
        step_s = phys_edges[:, col] / sqrt(float(phys[:, col] @ regulator @ phys[:, col]))
        for sign in (1.0, -1.0):
            es = dict(ref_es)
            for idx, edge in enumerate(edges):
                es[edge] += sign * radius * float(step_s[idx])
            a_met = np.empty(len(model.bulk_triangles))
            for row, tri in enumerate(model.bulk_triangles):
                s1, s2, s3 = (es[_key(*pair)] for pair in combinations(tri, 2))
                q = signed_area_square(s1, s2, s3)
                if q * model._tri_sign[tri] <= 0.0:
                    raise ValueError(
                        "metric surface leaves the triangle causal domain inside the sampling ellipsoid; "
                        "use a smaller regulator_width"
                    )
                a_met[row] = sqrt(abs(q))
            delta = a_met - expansion.areas
            dist = sqrt(float(delta @ damping @ delta))
            if dist > widths:
                raise ValueError(
                    f"curved metric surface exits the tangent sampling ellipsoid at {radius:.2f} "
                    f"regulator widths (distance {dist:.2f} > {widths:.2f}); use a smaller "
                    "regulator_width or larger widths"
                )


def regulated_area_sum(
    model: EffectiveSpinFoam,
    hinges: Sequence[Triangle],
    *,
    regulator_width: float,
    widths: float = 6.0,
    max_terms: int = 20_000_000,
    chunk: int = 400_000,
) -> RegulatedAreaSum:
    """Sum the exact amplitude over all bulk area labels at once.

    Metric directions are only oscillatory, so the sum needs a convergence
    factor ``exp(-sum_t (a_t / a_ct - 1)^2 / (2 regulator_width^2))``. Labels
    are kept inside ``widths`` standard deviations of the total damping, and
    the curved metric surface is checked to stay inside that tangent ellipsoid.
    Geometry failures and causally irregular labels are excluded and counted.
    """

    if not (regulator_width > 0.0 and widths > 0.0):
        raise ValueError("regulator_width and widths must be positive")
    expansion = area_gaussian(model, hinges)
    centre, deficits, weights = expansion.areas, expansion.deficits, expansion.hinge_weights
    pick = weights > 0
    regulator = np.diag(1.0 / (regulator_width * centre) ** 2)
    damping = expansion.unit_constraint_hessian / (model.alpha * model.gamma) + regulator
    _check_metric_ellipsoid(model, expansion, regulator, damping, widths)
    step = np.array([1.0 if t is FaceCausalType.TIMELIKE else 0.5 * model.gamma for t in model.bulk_causal_types()])
    cplx = model.complex
    n = len(centre)
    volume = pi ** (n / 2) / gamma_function(n / 2 + 1) * widths**n / sqrt(float(np.linalg.det(damping)))
    if volume / float(np.prod(step)) > 1.2 * max_terms:
        raise ValueError(f"about {volume / float(np.prod(step)):.2g} labels exceed max_terms")
    labels = _lattice_points(damping, centre, step, widths)

    tables = [_SimplexTable(model, k) for k in range(len(cplx.simplices))]
    hinge_of = {t: i for i, t in enumerate(model.bulk_triangles)}
    boundary_area = {t: model._tri_area[t] for t in model.boundary_triangles}
    boundary = set(cplx.boundary_tetrahedra)
    simplex_data = []
    for k, table in enumerate(tables):
        unique, inverse = np.unique(labels[:, table.bulk], axis=0, return_inverse=True)
        s, hats, ok = table.evaluate(unique * step[table.bulk])
        turn = hats - table.hats_ref
        log = np.zeros(len(unique), dtype=complex)
        for t, tri in enumerate(table.topo.triangles):
            if tri in boundary_area:
                log += 1j * boundary_area[tri] * turn[:, t]
        shapes = {}
        for tet in combinations(sorted(cplx.simplices[k]), 4):
            shapes[tet] = table.shape(s, tet)
            if tet in boundary:
                ref, vol = model._ref_boundary_shape[tet]
                p, v = shapes[tet]
                log -= np.sum((p - ref) ** 2, axis=1) / (4.0 * model.alpha * 2.25 * model.gamma * 0.5 * (v + vol))
        simplex_data.append((inverse.reshape(-1), ok, turn, log, shapes))

    total, absolute, excluded = 0.0 + 0.0j, 0.0, 0
    first, second = 0.0 + 0.0j, 0.0 + 0.0j
    for start in range(0, len(labels), chunk):
        part = slice(start, start + chunk)
        area = labels[part] * step
        eps = np.repeat(deficits[None, :], len(area), axis=0)
        log = -0.5 * np.sum(((area / centre - 1.0) / regulator_width) ** 2, axis=1) + 0j
        good = np.ones(len(area), dtype=bool)
        for table, (inverse, ok, turn, simplex_log, _) in zip(tables, simplex_data, strict=True):
            row = inverse[part]
            good &= ok[row]
            log += simplex_log[row]
            for t, i in zip(table.local, (hinge_of[table.topo.triangles[t]] for t in table.local), strict=True):
                eps[:, i] += turn[row, t]
        for i, j in cplx.dual_edges:
            tet = cplx.dual_edge_tetrahedra[(i, j)]
            (pi_, vi), (pj, vj) = simplex_data[i][4][tet], simplex_data[j][4][tet]
            ri, rj = simplex_data[i][0][part], simplex_data[j][0][part]
            sigma2 = model.alpha * 2.25 * model.gamma * 0.5 * (vi[ri] + vj[rj])
            log -= np.sum((pi_[ri] - pj[rj]) ** 2, axis=1) / (4.0 * sigma2)
        log += 1j * (np.sum(area * eps, axis=1) - float(centre @ deficits))
        w = np.where(good, np.exp(log), 0.0)
        value = np.sum(area[:, pick] * eps[:, pick], axis=1) / np.sum(area[:, pick], axis=1)
        total += np.sum(w)
        absolute += float(np.sum(np.abs(w)))
        first += np.sum(w * value)
        second += np.sum(w * value**2)
        excluded += int(np.sum(~good))
    mean = first / total
    propagator = expansion.propagator(model.alpha * model.gamma, regulator)
    v = expansion._deficit_gradient()
    return RegulatedAreaSum(
        len(labels),
        excluded,
        abs(total) / absolute,
        complex(mean),
        complex(expansion.coarse_area * (second / total - mean**2)),
        complex(expansion.coarse_deficit + 1j * v @ propagator @ deficits),
        complex(expansion.coarse_area * (v @ propagator @ v)),
        regulator_width,
    )
