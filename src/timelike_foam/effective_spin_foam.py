"""Lorentzian and Euclidean effective spin foams on finite 4-complexes.

An effective spin foam replaces each vertex amplitude by ``exp(i S_AR / l_P^2)``,
where ``S_AR`` is the Regge action written in triangle areas, and imposes the
gluing (shape-matching) constraints between neighbouring 4-simplices only
weakly, through Gaussian factors whose width is set by the uncertainty
relation of the non-commuting tetrahedral shape variables. See Asante,
Dittrich and Haggard, Phys. Rev. Lett. 125, 231301 (2020) and Asante,
Dittrich and Padua-Arguelles, Class. Quantum Grav. 38, 195002 (2021).

Conventions follow the rest of the package. Units have ``l_P^2 = 8 pi G hbar = 1``.
Edge squares use the repository metric ``g_kappa = diag(-kappa, -1, -1, -1)``,
so ``s = -kappa t^2 - |x|^2``: Euclidean edges (``kappa = +1``) are negative and
timelike Lorentzian edges (``kappa = -1``) are positive. The signed triangle quantity
``Q = (2(s1 s2 + s2 s3 + s3 s1) - s1^2 - s2^2 - s3^2) / 16`` is even in the
overall sign of ``s`` and equals the squared area of spacelike (and Euclidean)
triangles and minus the squared area of timelike triangles.

What is exact and what is model input:

* The per-simplex area-to-length map, the per-simplex Regge dihedral angles
  and the hinge deficits are exact finite geometry. Deficits reuse the
  cancellation-free branch conventions of :mod:`timelike_foam.bulk_geometry`.
* The gluing width ``Sigma_tau^2 = alpha (9/4) gamma (|V_sigma^2| + |V_sigma'^2|) / 2``
  saturates the uncertainty relation of the shape bracket
  ``{p_1, p_2} = +-(9/2) gamma V^2``. The order-one constant ``alpha`` and the
  quadratic form over the six off-diagonal shape entries are a model choice;
  they differ from the published quadratic form by a constant factor.
* Configurations whose simplices change signature, change the causal type of
  any triangle or facet, or flip time orientation are excluded. This is the
  ``Theta_sigma`` factor that removes causally irregular configurations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from math import pi, sqrt

import numpy as np

from .bulk_geometry import (
    BulkDomainError,
    _cancellation_free_dihedral,
    _canonical_triangle_key,
    reconstruct_simplex_orthochronous,
)
from .conventions import EvidenceTier
from .simplicial_complex import SimplicialFourComplex
from .spacetime_four_simplex import SpacetimeFourSimplex
from .spacetime_tetrahedron import FaceCausalType, TetrahedronCausalType

Edge = tuple[int, int]
Triangle = tuple[int, int, int]
Tetrahedron = tuple[int, int, int, int]

__all__ = [
    "AreaLengthError",
    "EffectiveConfiguration",
    "EffectiveSpinFoam",
    "ModeAnalysis",
    "OneHingeGaussian",
    "OneHingeSum",
    "area_spectrum",
    "lengths_from_areas",
    "one_hinge_gaussian",
    "signed_area_square",
    "tetrahedron_shape",
]


class AreaLengthError(BulkDomainError):
    """Raised when ten areas do not determine a nondegenerate simplex on the reference branch."""


def _edge(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def _sorted_labels(sigma: Sequence[int]) -> tuple[int, int, int, int, int]:
    a, b, c, d, e = sorted(int(v) for v in sigma)
    return (a, b, c, d, e)


def signed_area_square(s1: float, s2: float, s3: float) -> float:
    """Heron form in signed edge squares: ``+A^2`` spacelike, ``-A^2`` timelike."""

    return (2.0 * (s1 * s2 + s2 * s3 + s3 * s1) - s1 * s1 - s2 * s2 - s3 * s3) / 16.0


def area_spectrum(causal: FaceCausalType, gamma: float, label: float) -> float:
    """Asymptotic LQG area eigenvalue in units ``l_P^2``.

    Spacelike triangles carry ``a = gamma j`` with ``j`` in ``N/2``. Timelike
    triangles carry ``a = n`` with ``n`` in ``N``, independent of ``gamma``.
    Conrady and Hnybida derive ``n/2``; Asante, Dittrich and Padua-Arguelles
    keep even labels only, and this follows them. The benchmark tests the half-step
    convention separately at fixed area endpoints.
    """

    if causal is FaceCausalType.TIMELIKE:
        return float(label)
    return float(gamma) * float(label)


@dataclass(frozen=True)
class _SimplexTopology:
    labels: tuple[int, int, int, int, int]
    edges: tuple[Edge, ...]
    triangles: tuple[Triangle, ...]
    tri_edge_index: np.ndarray  # (10, 3) indices into edges


def _simplex_topology(labels: Sequence[int]) -> _SimplexTopology:
    lab = tuple(int(v) for v in labels)
    verts = sorted(lab)
    edges = tuple(_edge(a, b) for a, b in combinations(verts, 2))
    tris = tuple(tuple(t) for t in combinations(verts, 3))
    index = {e: i for i, e in enumerate(edges)}
    tri_edge = np.array(
        [[index[_edge(t[0], t[1])], index[_edge(t[1], t[2])], index[_edge(t[0], t[2])]] for t in tris],
        dtype=int,
    )
    return _SimplexTopology(lab, edges, tris, tri_edge)  # type: ignore[arg-type]


def _q_and_jacobian(topo: _SimplexTopology, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.empty(10)
    jac = np.zeros((10, 10))
    for k, (i, j, l) in enumerate(topo.tri_edge_index):
        a, b, c = s[i], s[j], s[l]
        q[k] = signed_area_square(a, b, c)
        jac[k, i] = (b + c - a) / 8.0
        jac[k, j] = (a + c - b) / 8.0
        jac[k, l] = (a + b - c) / 8.0
    return q, jac


def lengths_from_areas(
    topo: _SimplexTopology,
    target_q: np.ndarray,
    start: np.ndarray,
    *,
    tol: float = 1e-13,
    max_iter: int = 60,
    max_substeps: int = 256,
) -> np.ndarray:
    """Numerically follow the local inverse along a straight path in signed Q.

    Equal determinant signs do not identify an inverse. Predict with the
    tangent, correct by Newton and bound the relative Jacobian change on
    each accepted chord. Since J is linear in the edge squares, a bound
    below one keeps the entire chord nonsingular in exact arithmetic.
    This local safeguard is not a proof of global uniqueness. Fail closed
    when continuation stalls or exhausts its step budget.
    """
    current = np.array(start, dtype=float)
    q0, jac = _q_and_jacobian(topo, current)
    delta = np.asarray(target_q, dtype=float) - q0
    if not np.all(np.isfinite(delta)) or not np.all(np.isfinite(current)):
        raise AreaLengthError("non-finite area-length data")
    if max_substeps < 1 or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("positive continuation budget, iteration limit and tolerance required")
    if np.linalg.matrix_rank(jac) < len(current):
        raise AreaLengthError(f"singular reference Jacobian on {topo.labels}")

    def correct(target: np.ndarray, move: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        trial = current + move
        scale = max(float(np.max(np.abs(target))), 1e-300)
        radius = 0.5 * float(np.linalg.norm(move))
        for _ in range(max_iter):
            q, new_jac = _q_and_jacobian(topo, trial)
            residual = q - target
            # In thin simplices the Heron terms can dwarf their sum.
            rounding = 4 * np.finfo(float).eps * float(np.max(np.abs(trial)))**2
            if float(np.max(np.abs(residual))) <= max(tol * scale, min(rounding, 1e-10 * scale)):
                change = np.linalg.solve(jac, new_jac - jac)
                # A norm bound is cheap. For non-normal matrices use the
                # spectral radius itself before rejecting a good step.
                if np.linalg.norm(change) < 0.7 or np.max(np.abs(np.linalg.eigvals(change))) < 0.7:
                    return trial, new_jac
                return None
            trial = trial - np.linalg.solve(new_jac, residual)
            if np.linalg.norm(trial - current - move) > radius:
                return None
        return None

    progress, step = 0.0, 1.0
    for _ in range(max_substeps):
        try:
            tangent = np.linalg.solve(jac, delta)
        except np.linalg.LinAlgError as exc:
            raise AreaLengthError(f"singular area-length Jacobian on {topo.labels}") from exc
        while step >= 2.0**-22:
            end = min(1.0, progress + step)
            target = target_q if end == 1.0 else q0 + end * delta
            try:
                result = correct(target, (end - progress) * tangent)
            except np.linalg.LinAlgError:
                result = None
            if result is not None:
                current, jac = result
                if end == 1.0:
                    return current
                progress = end
                step = min(2.0 * step, 1.0 - progress)
                break
            step *= 0.5
        else:
            break
    raise AreaLengthError(f"could not track the reference inverse on {topo.labels}")


def tetrahedron_shape(edge_squares: Mapping[Edge, float], tet: Sequence[int]) -> tuple[np.ndarray, float]:
    """Return the six off-diagonal shape entries ``p_ab`` and ``V^2`` of a tetrahedron.

    ``p_ab = <N_a, N_b>`` are inner products of the area normals of the faces
    opposite vertices ``a`` and ``b`` (sorted vertex order). With the edge
    Gram ``H`` from the first vertex, ``p = B adj(H) B^T / 4`` and
    ``p_aa = +-A_a^2``. The four areas fix the diagonal; two of the six
    off-diagonal entries are independent shape variables.
    """

    v = sorted(int(x) for x in tet)
    s0 = [edge_squares[_edge(v[0], v[i])] for i in (1, 2, 3)]
    h = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            if i == j:
                h[i, j] = s0[i]
            else:
                h[i, j] = 0.5 * (s0[i] + s0[j] - edge_squares[_edge(v[i + 1], v[j + 1])])
    det_h = float(np.linalg.det(h))
    adj = np.array(
        [
            [h[1, 1] * h[2, 2] - h[1, 2] * h[2, 1], h[0, 2] * h[2, 1] - h[0, 1] * h[2, 2], h[0, 1] * h[1, 2] - h[0, 2] * h[1, 1]],
            [h[1, 2] * h[2, 0] - h[1, 0] * h[2, 2], h[0, 0] * h[2, 2] - h[0, 2] * h[2, 0], h[0, 2] * h[1, 0] - h[0, 0] * h[1, 2]],
            [h[1, 0] * h[2, 1] - h[1, 1] * h[2, 0], h[0, 1] * h[2, 0] - h[0, 0] * h[2, 1], h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0]],
        ]
    )
    b = np.vstack([-np.ones(3), np.eye(3)])
    p = b @ adj @ b.T / 4.0
    off = np.array([p[a, c] for a, c in combinations(range(4), 2)])
    return off, abs(det_h) / 36.0


@dataclass(frozen=True)
class EffectiveConfiguration:
    """One evaluated area configuration of an effective spin foam."""

    bulk_areas: np.ndarray
    simplex_edge_squares: tuple[dict[Edge, float], ...]
    hinge_deficits: np.ndarray
    boundary_turning: np.ndarray
    action: float
    gluing_exponent: float
    constraint_residuals: np.ndarray
    evidence: EvidenceTier = EvidenceTier.MODEL

    @property
    def log_amplitude(self) -> complex:
        """``i S_AR - sum_tau |C_tau|^2 / (4 Sigma_tau^2)`` with ``l_P^2 = 1``."""

        return complex(-self.gluing_exponent, self.action)


@dataclass
class EffectiveSpinFoam:
    """Effective spin foam on a fixed complex with fixed boundary areas and shapes.

    ``reference_edge_squares`` gives one consistent length geometry (possibly
    curved, as on Delta3) that fixes the boundary data, the branch of each
    simplex and its causal types. Bulk triangle areas are the summation
    variables. Boundary tetrahedra are glued to the reference boundary shape
    with the same Gaussian, using the reference volume for the missing side.
    """

    complex: SimplicialFourComplex
    reference_edge_squares: Mapping[Edge, float]
    kappa: float = -1.0
    gamma: float = 0.1
    alpha: float = 1.0
    tolerance: float = 1e-10
    _topos: tuple[_SimplexTopology, ...] = field(init=False, repr=False)
    _refs: tuple[SpacetimeFourSimplex, ...] = field(init=False, repr=False)
    _ref_q: tuple[np.ndarray, ...] = field(init=False, repr=False)
    _ref_s: tuple[np.ndarray, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kappa == 0.0 or not np.isfinite(self.kappa):
            raise ValueError("kappa must be finite and nonzero")
        if not (self.gamma > 0.0 and self.alpha > 0.0):
            raise ValueError("gamma and alpha must be positive")
        es = {_edge(*e): float(v) for e, v in self.reference_edge_squares.items()}
        self.reference_edge_squares = es
        topos, refs, qs, ss = [], [], [], []
        for sigma in self.complex.simplices:
            topo = _simplex_topology(sigma)
            local = {e: es[e] for e in topo.edges}
            ref = SpacetimeFourSimplex.from_edge_squares(
                _sorted_labels(sigma), local, kappa=self.kappa, tolerance=self.tolerance
            )
            s = np.array([es[e] for e in topo.edges])
            q, _ = _q_and_jacobian(topo, s)
            topos.append(topo)
            refs.append(ref)
            qs.append(q)
            ss.append(s)
        self._topos, self._refs, self._ref_q, self._ref_s = tuple(topos), tuple(refs), tuple(qs), tuple(ss)
        tri_sign: dict[Triangle, float] = {}
        tri_area: dict[Triangle, float] = {}
        for topo, q in zip(topos, qs):
            for t, qv in zip(topo.triangles, q):
                tri_sign[t] = 1.0 if qv > 0.0 else -1.0
                tri_area[t] = sqrt(abs(qv))
        self._tri_sign = tri_sign
        self._tri_area = tri_area
        self.bulk_triangles: tuple[Triangle, ...] = tuple(self.complex.interior_triangles)
        self.boundary_triangles: tuple[Triangle, ...] = tuple(self.complex.boundary_triangles)
        self._ref_boundary_shape = {
            tuple(sorted(t)): tetrahedron_shape(es, t) for t in self.complex.boundary_tetrahedra
        }

    # ------------------------------------------------------------------
    def reference_bulk_areas(self) -> np.ndarray:
        return np.array([self._tri_area[t] for t in self.bulk_triangles])

    def bulk_causal_types(self) -> tuple[FaceCausalType, ...]:
        return tuple(
            FaceCausalType.SPACELIKE if self._tri_sign[t] > 0 else FaceCausalType.TIMELIKE for t in self.bulk_triangles
        )

    def scaled(self, factor: float) -> EffectiveSpinFoam:
        """Same shape with every area multiplied by ``factor`` (edge squares by ``factor``)."""

        return EffectiveSpinFoam(
            self.complex,
            {e: factor * v for e, v in self.reference_edge_squares.items()},
            kappa=self.kappa,
            gamma=self.gamma,
            alpha=self.alpha,
            tolerance=self.tolerance,
        )

    def with_parameters(self, *, gamma: float | None = None, alpha: float | None = None) -> EffectiveSpinFoam:
        return EffectiveSpinFoam(
            self.complex,
            self.reference_edge_squares,
            kappa=self.kappa,
            gamma=self.gamma if gamma is None else gamma,
            alpha=self.alpha if alpha is None else alpha,
            tolerance=self.tolerance,
        )

    # ------------------------------------------------------------------
    def _simplex_edge_squares(self, bulk_areas: np.ndarray) -> list[dict[Edge, float]]:
        area = dict(self._tri_area)
        for t, a in zip(self.bulk_triangles, bulk_areas):
            if not a > 0.0:
                raise AreaLengthError(f"bulk area of {t} must be positive")
            area[t] = float(a)
        out = []
        for topo, s_ref in zip(self._topos, self._ref_s):
            target = np.array([self._tri_sign[t] * area[t] ** 2 for t in topo.triangles])
            s = lengths_from_areas(topo, target, s_ref)
            out.append({e: float(v) for e, v in zip(topo.edges, s)})
        return out

    def simplex_geometries(self, bulk_areas: Sequence[float] | np.ndarray) -> tuple[tuple[SpacetimeFourSimplex, ...], list[dict[Edge, float]]]:
        local = self._simplex_edge_squares(np.asarray(bulk_areas, dtype=float))
        sims = []
        for sigma, ref, es in zip(self.complex.simplices, self._refs, local):
            sim = reconstruct_simplex_orthochronous(
                _sorted_labels(sigma), es, ref, kappa=self.kappa, tolerance=self.tolerance
            )
            self._check_regular(ref, sim)
            sims.append(sim)
        return tuple(sims), local

    def _check_regular(self, ref: SpacetimeFourSimplex, sim: SpacetimeFourSimplex) -> None:
        if sim.edge_gram_inertia != ref.edge_gram_inertia:
            raise BulkDomainError(f"simplex {sim.labels} changed signature")
        rt = {_canonical_triangle_key(t.vertices): t.causal_type for t in ref.triangles}
        for t in sim.triangles:
            if t.causal_type is None or t.causal_type is not rt[_canonical_triangle_key(t.vertices)]:
                raise BulkDomainError(f"triangle {t.vertices} changed causal type")
        for rf, f in zip(ref.facets, sim.facets, strict=True):
            if f.causal_type is TetrahedronCausalType.NULL or f.causal_type is not rf.causal_type:
                raise BulkDomainError(f"facet {f.vertices} changed causal type")
            if self.kappa < 0.0 and f.causal_type is TetrahedronCausalType.SPACELIKE:
                assert rf.outward_normal is not None and f.outward_normal is not None
                if float(rf.outward_normal[0]) * float(f.outward_normal[0]) <= 0.0:
                    raise BulkDomainError(f"facet {f.vertices} flipped time orientation")

    def _hats(self, sims: Sequence[SpacetimeFourSimplex]) -> list[dict[Triangle, tuple[float, int, bool]]]:
        s_diag = np.array([sqrt(abs(self.kappa)), 1.0, 1.0, 1.0])
        out = []
        for ref, sim in zip(self._refs, sims):
            per = {}
            for t in combinations(sorted(sim.labels), 3):
                hat, _, branch, ell = _cancellation_free_dihedral(ref, sim, t, kappa=self.kappa, s_diag=s_diag)
                per[t] = (hat, branch, ell)
            out.append(per)
        return out

    def deficits(self, sims: Sequence[SpacetimeFourSimplex]) -> tuple[np.ndarray, np.ndarray]:
        """Hinge deficits and unsubtracted boundary turning angles (Hartle-Sorkin)."""

        hats = self._hats(sims)
        index = {tuple(sorted(s)): i for i, s in enumerate(self.complex.simplices)}
        order = [index[tuple(sorted(s))] for s in self.complex.simplices]
        hats = [hats[i] for i in order]

        def combine(t: Triangle, incident: Sequence[int], base: int) -> float:
            total, n_neg, ell = 0.0, 0, False
            for k in incident:
                hat, branch, e = hats[k][t]
                total += hat
                n_neg += branch < 0
                ell = ell or e
            if ell:
                return (base - len(incident) + n_neg) * pi + total
            return total

        eps = np.array([combine(t, self.complex.hinge_to_simplices[t], 2) for t in self.bulk_triangles])
        psi = np.array(
            [combine(t, self.complex.boundary_triangle_simplices[t], 1) for t in self.boundary_triangles]
        )
        return eps, psi

    def gluing(self, local: Sequence[Mapping[Edge, float]]) -> tuple[float, np.ndarray]:
        """Gaussian exponent ``sum |C|^2 / (4 Sigma^2)`` and the per-tetrahedron residuals ``|C|``."""

        gamma, alpha = self.gamma, self.alpha
        expo = 0.0
        res = []
        for i, j in self.complex.dual_edges:
            tet = self.complex.dual_edge_tetrahedra[(i, j)]
            pl, vl = tetrahedron_shape(local[i], tet)
            pr, vr = tetrahedron_shape(local[j], tet)
            sig2 = alpha * 2.25 * gamma * 0.5 * (vl + vr)
            c2 = float(np.sum((pl - pr) ** 2))
            expo += c2 / (4.0 * sig2)
            res.append(sqrt(c2))
        for k, sigma in enumerate(self.complex.simplices):
            for tet in combinations(sorted(sigma), 4):
                key = tuple(tet)
                if key not in self._ref_boundary_shape:
                    continue
                pb, vb = self._ref_boundary_shape[key]
                ps, vs = tetrahedron_shape(local[k], tet)
                sig2 = alpha * 2.25 * gamma * 0.5 * (vs + vb)
                c2 = float(np.sum((ps - pb) ** 2))
                expo += c2 / (4.0 * sig2)
                res.append(sqrt(c2))
        return expo, np.array(res)

    def evaluate(self, bulk_areas: Sequence[float] | np.ndarray) -> EffectiveConfiguration:
        a = np.asarray(bulk_areas, dtype=float)
        sims, local = self.simplex_geometries(a)
        eps, psi = self.deficits(sims)
        bdry = np.array([self._tri_area[t] for t in self.boundary_triangles])
        action = float(np.dot(a, eps) + np.dot(bdry, psi))
        expo, res = self.gluing(local)
        return EffectiveConfiguration(a, tuple(local), eps, psi, action, expo, res)


@dataclass(frozen=True)
class OneHingeSum:
    """Exact sum over the single bulk area of a one-hinge complex such as Delta3."""

    labels: np.ndarray
    areas: np.ndarray
    weights: np.ndarray
    deficits: np.ndarray
    excluded: int
    classical_area: float
    classical_deficit: float
    gamma: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    @property
    def partition_function(self) -> complex:
        return complex(np.sum(self.weights))

    def expectation(self, values: np.ndarray) -> complex:
        return complex(np.sum(self.weights * values) / np.sum(self.weights))

    @property
    def mean_area(self) -> complex:
        return self.expectation(self.areas)

    @property
    def mean_deficit(self) -> complex:
        return self.expectation(self.deficits)

    @property
    def deficit_spread(self) -> complex:
        mean = self.mean_deficit
        return complex(np.sqrt(self.expectation((self.deficits - mean) ** 2)))


def one_hinge_sum(
    model: EffectiveSpinFoam,
    *,
    half_width: int | None = None,
    widths: float = 8.0,
    measure_power: float = 0.0,
    timelike_step: float = 1.0,
) -> OneHingeSum:
    """Sum ``mu(a) exp(i S_AR - gluing)`` over the admissible values of the only bulk area.

    The summation window is centred on the classical label and extends
    ``widths`` Gaussian widths (estimated from the constraint curvature) on
    each side, or ``half_width`` labels when given. Configurations outside
    the reconstruction domain or causally irregular are excluded and counted.
    Set timelike_step=0.5 to include odd Conrady-Hnybida labels.
    The measure is ``mu(a) = (a / a_c)^measure_power``; the default is trivial.
    """

    if len(model.bulk_triangles) != 1:
        raise ValueError("one_hinge_sum needs exactly one bulk triangle")
    causal = model.bulk_causal_types()[0]
    a_c = float(model.reference_bulk_areas()[0])
    if timelike_step not in (0.5, 1.0):
        raise ValueError("timelike_step must be 0.5 or 1")
    step = timelike_step if causal is FaceCausalType.TIMELIKE else 0.5 * model.gamma
    centre = round(a_c / step)
    classical = model.evaluate([a_c])
    if half_width is None:
        h = 1e-4 * a_c
        g_plus = model.evaluate([a_c + h]).gluing_exponent
        g_minus = model.evaluate([a_c - h]).gluing_exponent
        curv = max((g_plus + g_minus - 2 * classical.gluing_exponent) / h**2, 1e-300)
        sigma_a = 1.0 / sqrt(2.0 * curv)
        half_width = max(4, int(np.ceil(widths * sigma_a / step)))
    labels, areas, weights, defs = [], [], [], []
    excluded = 0
    for n in range(centre - half_width, centre + half_width + 1):
        a = n * step
        if a <= 0.0:
            excluded += 1
            continue
        try:
            cfg = model.evaluate([a])
        except BulkDomainError:
            excluded += 1
            continue
        labels.append(n)
        areas.append(a)
        weights.append((a / a_c) ** measure_power * np.exp(cfg.log_amplitude - classical.log_amplitude))
        defs.append(cfg.hinge_deficits[0])
    return OneHingeSum(
        np.array(labels),
        np.array(areas),
        np.array(weights),
        np.array(defs),
        excluded,
        a_c,
        float(classical.hinge_deficits[0]),
        model.gamma,
    )


@dataclass(frozen=True)
class OneHingeGaussian:
    """Closed form of the one-hinge sum at quadratic order in ``delta = a - a_c``.

    With gluing exponent ``delta^2 / (4 sigma^2)`` and action
    ``S_c + eps_c delta + eps' delta^2 / 2`` (Schlaefli: ``dS/da = eps``), the
    integral over ``delta`` is Gaussian. With ``u = 2 sigma^2 eps'``:

    * coherence ``(1 + u^2)^(-1/4) exp(-eps_c^2 sigma^2 / (1 + u^2))``,
    * ``<eps> = eps_c / (1 - i u)``,
    * ``Delta eps = |eps'| (2 sigma^2)^(1/2) (1 + u^2)^(-1/4)``.

    By scaling, ``sigma^2 = alpha gamma a s`` and ``eps' = k / a`` with shape
    constants ``s`` and ``k`` that do not depend on ``a``, ``gamma`` or
    ``alpha``, so ``u = 2 alpha gamma s k``. The sum over labels agrees with
    this when ``sigma`` spans several spectral steps and no label is excluded.
    """

    classical_area: float
    classical_deficit: float
    sigma2: float
    deficit_slope: float
    alpha: float
    gamma: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    @property
    def u(self) -> float:
        return 2.0 * self.sigma2 * self.deficit_slope

    @property
    def width_constant(self) -> float:
        """``s = sigma^2 / (alpha gamma a_c)``."""

        return self.sigma2 / (self.alpha * self.gamma * self.classical_area)

    @property
    def slope_constant(self) -> float:
        """``k = a_c d eps / d a``."""

        return self.classical_area * self.deficit_slope

    @property
    def coherence(self) -> float:
        u2 = self.u**2
        return float((1.0 + u2) ** -0.25 * np.exp(-(self.classical_deficit**2) * self.sigma2 / (1.0 + u2)))

    @property
    def mean_deficit(self) -> complex:
        return self.classical_deficit / complex(1.0, -self.u)

    @property
    def deficit_spread(self) -> float:
        return abs(self.deficit_slope) * sqrt(2.0 * self.sigma2) * (1.0 + self.u**2) ** -0.25


def one_hinge_gaussian(model: EffectiveSpinFoam, *, rel_step: float = 1e-4) -> OneHingeGaussian:
    """Quadratic expansion of the one-hinge amplitude at the classical area (central differences)."""

    if len(model.bulk_triangles) != 1:
        raise ValueError("one_hinge_gaussian needs exactly one bulk triangle")
    a_c = float(model.reference_bulk_areas()[0])
    h = rel_step * a_c
    c = model.evaluate([a_c])
    p = model.evaluate([a_c + h])
    m = model.evaluate([a_c - h])
    curv = (p.gluing_exponent + m.gluing_exponent - 2.0 * c.gluing_exponent) / h**2
    slope = (p.hinge_deficits[0] - m.hinge_deficits[0]) / (2.0 * h)
    return OneHingeGaussian(
        a_c, float(c.hinge_deficits[0]), 1.0 / (2.0 * curv), float(slope), model.alpha, model.gamma
    )


@dataclass(frozen=True)
class ModeAnalysis:
    """Quadratic analysis of the effective amplitude around a length-metric flat configuration.

    ``hessian`` is the complex Hessian of ``i S_AR - gluing`` in the bulk
    areas. Directions are classified by the eigen-decomposition of the
    (real, positive semidefinite) constraint Hessian ``K``: its kernel holds
    the length-metric directions, on which the dynamics is the Regge Hessian
    ``R`` restricted there; its range holds the non-metric directions.
    """

    regge_hessian: np.ndarray
    constraint_hessian: np.ndarray
    constraint_eigenvalues: np.ndarray
    metric_dimension: int
    metric_regge_eigenvalues: np.ndarray
    nonmetric_suppression: np.ndarray
    pencil_suppression: np.ndarray
    gamma: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def mode_analysis(model: EffectiveSpinFoam, *, rel_step: float = 1e-5, kernel_tol: float = 1e-6) -> ModeAnalysis:
    """Second-order analysis at the reference bulk areas (expected flat, length-metric).

    ``R = d eps / d a`` by central differences (area-Regge Schlaefli identity
    gives ``dS/da_t = eps_t`` exactly on every simplex). ``K = J^T J / (2
    Sigma^2)``-weighted, with ``J`` the Jacobian of the scaled constraint
    residual vector. ``nonmetric_suppression`` is, for each non-metric
    eigen-direction ``v``, the ratio ``v.K.v / |v.R.v|``; large values mean
    the Gaussian dominates the oscillation. ``pencil_suppression`` gives the
    same ratio at the stationary directions of the pencil ``(K, R)`` restricted
    to the range of ``K``: the values ``1 / |mu|`` for the eigenvalues ``mu``
    of ``K_r^(-1/2) R_r K_r^(-1/2)``. Its minimum is the minimum of
    ``v.K.v / |v.R.v|`` over all non-metric ``v``.
    """

    a0 = model.reference_bulk_areas()
    n = len(a0)
    base = model.evaluate(a0)
    if float(np.max(np.abs(base.hinge_deficits))) > 1e-8:
        raise ValueError("mode_analysis expects a flat reference configuration")

    def scaled_residuals(a: np.ndarray) -> np.ndarray:
        _, local = model.simplex_geometries(a)
        out = []
        for i, j in model.complex.dual_edges:
            tet = model.complex.dual_edge_tetrahedra[(i, j)]
            pl, vl = tetrahedron_shape(local[i], tet)
            pr, vr = tetrahedron_shape(local[j], tet)
            sig2 = model.alpha * 2.25 * model.gamma * 0.5 * (vl + vr)
            out.extend((pl - pr) / sqrt(4.0 * sig2))
        for k, sigma in enumerate(model.complex.simplices):
            for tet in combinations(sorted(sigma), 4):
                key = tuple(tet)
                if key not in model._ref_boundary_shape:
                    continue
                pb, vb = model._ref_boundary_shape[key]
                ps, vs = tetrahedron_shape(local[k], tet)
                sig2 = model.alpha * 2.25 * model.gamma * 0.5 * (vs + vb)
                out.extend((ps - pb) / sqrt(4.0 * sig2))
        return np.array(out)

    regge = np.zeros((n, n))
    jac = []
    for k in range(n):
        h = rel_step * a0[k]
        up, dn = a0.copy(), a0.copy()
        up[k] += h
        dn[k] -= h
        eu = model.evaluate(up).hinge_deficits
        ed = model.evaluate(dn).hinge_deficits
        regge[:, k] = (eu - ed) / (2 * h)
        jac.append((scaled_residuals(up) - scaled_residuals(dn)) / (2 * h))
    regge = 0.5 * (regge + regge.T)
    j_mat = np.array(jac).T
    k_mat = 2.0 * j_mat.T @ j_mat  # Hessian of sum r^2 at r = 0
    evals, evecs = np.linalg.eigh(k_mat)
    kern = evals <= kernel_tol * max(float(evals[-1]), 1e-300)
    metric = evecs[:, kern]
    metric_r = np.linalg.eigvalsh(metric.T @ regge @ metric) if metric.size else np.array([])
    supp = []
    for idx in np.flatnonzero(~kern):
        v = evecs[:, idx]
        supp.append(float(evals[idx]) / max(abs(float(v @ regge @ v)), 1e-300))
    rng_vecs = evecs[:, ~kern]
    inv_sqrt = 1.0 / np.sqrt(evals[~kern])
    pencil = (inv_sqrt[:, None] * (rng_vecs.T @ regge @ rng_vecs)) * inv_sqrt[None, :]
    mu = np.abs(np.linalg.eigvalsh(0.5 * (pencil + pencil.T)))
    pencil_supp = np.sort(1.0 / np.maximum(mu, 1e-300))
    return ModeAnalysis(regge, k_mat, evals, int(kern.sum()), metric_r, np.array(supp), pencil_supp, model.gamma)
