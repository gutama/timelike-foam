"""Fixed-boundary Euclidean 1-to-5 Regge benchmark.

The five radial edges are genuinely interior. Geometry uses signed squares
with g=-I (the kappa=+1 convention); spinors use Hermitian Cl(4,0) gamma
matrices. This is a small classical/effective model, not a foam amplitude.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import pi

import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import root_scalar

from .conventions import EvidenceTier
from .curvature import euclidean_gamma_matrices

VERTICES = tuple(range(5))
CENTER = 5
# Child i omits outer vertex i. The dual of every shared tetrahedron is
# one link, reused by each of the three internal hinge loops through it.
CHILDREN = tuple(tuple(j for j in VERTICES if j != i) + (CENTER,) for i in VERTICES)
HINGES = tuple((a, b, CENTER) for a, b in combinations(VERTICES, 2))
BOUNDARY_TRIANGLES = tuple(combinations(VERTICES, 3))
DUAL_EDGES = tuple(combinations(VERTICES, 2))


class BulkDomainError(ValueError):
    """A proposed radial configuration leaves the supported regular patch."""


def regular_bulk_boundary(edge_length: float = 1.0) -> np.ndarray:
    """Five centered vertices of a regular four-simplex (Euclidean coordinates)."""
    if not np.isfinite(edge_length) or edge_length <= 0:
        raise ValueError("edge length must be finite and positive")
    # An oriented orthonormal basis of the hyperplane in R^5 perpendicular
    # to (1,1,1,1,1); pairwise distances in that plane are sqrt(2).
    basis, _ = np.linalg.qr(np.eye(5)[:, :4] - np.ones((5, 4)) / 5)
    return basis * (edge_length / np.sqrt(2.0))


def _boundary(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    if p.shape != (5, 4) or not np.all(np.isfinite(p)):
        raise ValueError("boundary must be a finite (5, 4) array")
    p = p - p.mean(axis=0)
    sv = np.linalg.svd(p[1:] - p[0], compute_uv=False)
    if sv[-1] <= 1e-10 * sv[0]:
        raise BulkDomainError("outer simplex is degenerate")
    return p


def flat_radial_squares(boundary: np.ndarray, barycentric: Sequence[float] | None = None) -> np.ndarray:
    """Negative squared lengths to an interior point of the flat parent."""
    p = _boundary(boundary)
    weights = np.full(5, .2) if barycentric is None else np.asarray(barycentric, dtype=float)
    if weights.shape != (5,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0) or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0):
        raise ValueError("five strictly positive barycentric weights must sum to one")
    return -np.sum((p - weights @ p)**2, axis=1)


def vertex_displacement_jacobian(boundary: np.ndarray, barycentric: Sequence[float] | None = None) -> np.ndarray:
    """ds_i/dx_mu=-2(x-v_i)_mu, at a flat interior vertex."""
    p = _boundary(boundary)
    flat_radial_squares(p, barycentric)  # validate
    w = np.full(5, .2) if barycentric is None else np.asarray(barycentric, dtype=float)
    return 2 * (p - w @ p)


def _area(p: np.ndarray) -> float:
    e = p[1:] - p[0]
    return float(np.sqrt(np.linalg.det(e @ e.T)) / 2)


def _child_embedding(p: np.ndarray, s: np.ndarray, i: int) -> dict[int, np.ndarray]:
    ids = CHILDREN[i][:-1]
    b = p[list(ids)]
    r = -s[list(ids)]
    e = b[1:] - b[0]
    rhs = (np.einsum("ij,ij->i", e, e) + r[0] - r[1:]) / 2
    y = e.T @ np.linalg.solve(e @ e.T, rhs)
    height2 = float(r[0] - y @ y)
    scale = float(np.max(np.sum(e * e, axis=1)))
    if height2 <= 1e-10 * scale:
        raise BulkDomainError(f"child {i} is degenerate or has no Euclidean realization")
    _, _, vh = np.linalg.svd(e, full_matrices=True)
    n = vh[-1]
    if n @ (p[i] - b[0]) < 0:
        n = -n
    result = {j: p[j] for j in ids}
    result[CENTER] = b[0] + y + np.sqrt(height2) * n
    return result


def _facet_normal(embedding: dict[int, np.ndarray], omit: int) -> np.ndarray:
    p = np.array([embedding[j] for j in embedding if j != omit])
    _, _, vh = np.linalg.svd(p[1:] - p[0], full_matrices=True)
    n = vh[-1]
    return -n if n @ (embedding[omit] - p[0]) > 0 else n


def _dihedral(embedding: dict[int, np.ndarray], triangle: tuple[int, ...]) -> float:
    a, b = (j for j in embedding if j not in triangle)
    return float(np.arccos(np.clip(-_facet_normal(embedding, a) @ _facet_normal(embedding, b), -1, 1)))


@dataclass(frozen=True)
class BulkReggeGeometry:
    radial_squares: np.ndarray
    embeddings: tuple[dict[int, np.ndarray], ...]
    areas: np.ndarray
    deficits: np.ndarray
    boundary_turning_angles: np.ndarray
    action: float
    gradient: np.ndarray
    evidence: EvidenceTier = EvidenceTier.EXACT


def evaluate_bulk_regge(boundary: np.ndarray, radial_squares: Sequence[float] | np.ndarray, *, newton_constant: float = .005) -> BulkReggeGeometry:
    """Unsubtracted Hartle-Sorkin action at fixed outer boundary.

    The gradient contains only interior-triangle area derivatives; angle
    terms cancel by Schlaefli. It uses signed squares s_i=-length_i^2.
    """
    if not np.isfinite(newton_constant) or newton_constant <= 0:
        raise ValueError("Newton constant must be finite and positive")
    p = _boundary(boundary)
    s = np.asarray(radial_squares, dtype=float)
    if s.shape != (5,) or not np.all(np.isfinite(s)) or np.any(s >= 0):
        raise ValueError("five finite negative radial squares are required")
    em = tuple(_child_embedding(p, s, i) for i in VERTICES)
    areas = np.zeros(10)
    deficits = np.zeros(10)
    area_gradient = np.zeros((10, 5))
    for k, h in enumerate(HINGES):
        a, b, _ = h
        incident = [i for i in VERTICES if i not in (a, b)]
        areas[k] = _area(np.array([em[incident[0]][j] for j in h]))
        deficits[k] = 2*pi - sum(_dihedral(em[i], h) for i in incident)
        base = -float(np.sum((p[a] - p[b])**2))
        area_gradient[k, a] = (base + s[b] - s[a]) / (16 * areas[k])
        area_gradient[k, b] = (base + s[a] - s[b]) / (16 * areas[k])
    boundary_turning = np.array([
        pi - sum(_dihedral(em[i], h) for i in VERTICES if i not in h)
        for h in BOUNDARY_TRIANGLES
    ])
    boundary_area = np.array([_area(p[list(h)]) for h in BOUNDARY_TRIANGLES])
    c = -1 / (8*pi*newton_constant)
    return BulkReggeGeometry(s.copy(), em, areas, deficits, boundary_turning,
        float(c * (areas @ deficits + boundary_area @ boundary_turning)),
        c * area_gradient.T @ deficits)


def _frame(points: np.ndarray) -> np.ndarray:
    e = (points[1:] - points[0]).T
    q = np.zeros((4, 4))
    for i in range(3):
        v = e[:, i] - q[:, :i] @ (q[:, :i].T @ e[:, i])
        q[:, i] = v / np.linalg.norm(v)
    _, _, vh = np.linalg.svd(q[:, :3].T, full_matrices=True)
    q[:, 3] = vh[-1]
    if np.linalg.det(q) < 0:
        q[:, 3] *= -1
    return q


@dataclass(frozen=True)
class BulkSpinConnection:
    rotations: dict[tuple[int, int], np.ndarray]
    translations: dict[tuple[int, int], np.ndarray]
    links: dict[tuple[int, int], np.ndarray]
    shape_residual: float
    spin_residual: float
    hinge_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def bulk_spin_connection(geometry: BulkReggeGeometry) -> BulkSpinConnection:
    """Single oriented SO(4)/Spin(4) gluing connection on the actual dual K5.

    Link (i,j) maps j to i. Only the near-flat principal spin branch is
    admitted (||R-I||_2<1); all triangular loop holonomies are checked.
    """
    rot: dict[tuple[int, int], np.ndarray] = {}
    trans: dict[tuple[int, int], np.ndarray] = {}
    links: dict[tuple[int, int], np.ndarray] = {}
    shape = spin = hinge = 0.0
    gamma = euclidean_gamma_matrices()
    for i, j in DUAL_EDGES:
        common = [k for k in CHILDREN[i] if k in CHILDREN[j]]
        a = np.array([geometry.embeddings[i][k] for k in common])
        b = np.array([geometry.embeddings[j][k] for k in common])
        R = _frame(a) @ _frame(b).T
        t = a[0] - R @ b[0]
        size = float(np.max(np.linalg.norm(a-a[0], axis=1)))
        shape = max(shape, float(np.max(np.linalg.norm((R @ b.T).T+t-a, axis=1))/size))
        n = _frame(a)[:, 3]
        side1 = n @ (geometry.embeddings[i][j] - a[0])
        side2 = n @ (R @ geometry.embeddings[j][i]+t-a[0])
        if side1 * side2 >= 0 or np.linalg.norm(R-np.eye(4), ord=2) >= 1:
            raise BulkDomainError("gluing is outside the regular near-flat spin patch")
        log = np.real_if_close(logm(R))
        if np.iscomplexobj(log) or np.linalg.norm(log+log.T) > 1e-9:
            raise BulkDomainError("spin logarithm is unresolved")
        omega = (log-log.T)/2
        generator = np.zeros((4, 4), dtype=complex)
        for x in range(4):
            for y in range(4):
                generator += omega[x, y] * (gamma[x] @ gamma[y]) / 4
        U = expm(generator)
        for k in range(4):
            target = sum((R[l, k] * gamma[l] for l in range(4)), np.zeros((4, 4), complex))
            spin = max(spin, float(np.linalg.norm(U @ gamma[k] @ U.conj().T - target)))
        spin = max(spin, float(np.linalg.norm(U.conj().T @ U-np.eye(4))))
        rot[i, j], rot[j, i] = R, R.T
        trans[i, j], trans[j, i] = t, -R.T@t
        links[i, j], links[j, i] = U, U.conj().T
    for k, (va, vb, _) in enumerate(HINGES):
        i, j, l = (q for q in VERTICES if q not in (va, vb))
        R = rot[i, j] @ rot[j, l] @ rot[l, i]
        t = trans[i, j]+rot[i, j]@trans[j, l]+rot[i, j]@rot[j, l]@trans[l, i]
        U = links[i, j] @ links[j, l] @ links[l, i]
        eps = geometry.deficits[k]
        pts = np.array([geometry.embeddings[i][q] for q in (va,vb,CENTER)])
        scale = float(np.max(np.linalg.norm(pts-pts[0], axis=1)))
        hinge = max(hinge, float(np.max(np.linalg.norm((R@pts.T).T+t-pts, axis=1))/scale),
            abs(float(np.trace(R))-2-2*np.cos(eps)),
            abs(complex(np.trace(U))-4*np.cos(eps/2)))
    if max(shape, spin, hinge) > 1e-8:
        raise BulkDomainError("shared shape or hinge holonomy identity failed")
    return BulkSpinConnection(rot, trans, links, shape, spin, hinge)


@dataclass(frozen=True)
class BulkMatterConfig:
    newton_constant: float = .005
    matter_weight: float = .01
    mass: float = 3.0
    hopping: float = .25
    focusing_coupling: float = .5

    def __post_init__(self) -> None:
        if not all(np.isfinite(x) for x in (self.newton_constant, self.matter_weight, self.mass, self.hopping, self.focusing_coupling)):
            raise ValueError("model parameters must be finite")
        if self.newton_constant <= 0 or self.matter_weight < 0 or self.hopping < 0 or self.focusing_coupling < 0 or self.mass <= 4*self.hopping:
            raise ValueError("require G>0, nonnegative couplings, and mass>4*hopping")


@dataclass(frozen=True)
class BulkMatterEvaluation:
    geometry: BulkReggeGeometry
    connection: BulkSpinConnection
    fermion_action: float
    boson_action: float
    focusing_eigenvalues: np.ndarray
    total_action: float
    evidence: EvidenceTier = EvidenceTier.MODEL


def bulk_matter_matrices(geometry: BulkReggeGeometry, links: dict[tuple[int, int], np.ndarray], config: BulkMatterConfig) -> tuple[np.ndarray, np.ndarray]:
    """Permutation-equivariant spin hopping and complex focusing operator.

    D=i(m I + hopping A_U) is a symmetric graph-fermion model, not the
    oriented ring Dirac discretization. Each hinge charge A_h eps_h is
    assigned once, divided equally among its three incident dual sites.
    """
    adjacency = np.zeros((20, 20), dtype=complex)
    for i, j in DUAL_EDGES:
        u = links[i, j]
        if u.shape != (4,4) or np.linalg.norm(u.conj().T@u-np.eye(4)) > 1e-8:
            raise BulkDomainError("matter links must be unitary four-spin transports")
        adjacency[4*i:4*i+4, 4*j:4*j+4] = u
        adjacency[4*j:4*j+4, 4*i:4*i+4] = u.conj().T
    charge = np.zeros(5)
    for (a,b,_), area, eps in zip(HINGES, geometry.areas, geometry.deficits, strict=True):
        for i in VERTICES:
            if i not in (a,b):
                charge[i] += area * eps / 3
    D = 1j*(config.mass*np.eye(20) + config.hopping*adjacency)
    F = (config.mass**2+4)*np.eye(20)-adjacency-config.focusing_coupling*np.diag(np.repeat(charge,4))
    return D, F


def evaluate_bulk_matter(boundary: np.ndarray, radial_squares: Sequence[float] | np.ndarray, config: BulkMatterConfig = BulkMatterConfig()) -> BulkMatterEvaluation:
    geometry = evaluate_bulk_regge(boundary, radial_squares, newton_constant=config.newton_constant)
    connection = bulk_spin_connection(geometry)
    D, F = bulk_matter_matrices(geometry, connection.links, config)
    eigen = np.linalg.eigvalsh(F)
    if eigen[0] <= 1e-10 * eigen[-1]:
        raise BulkDomainError("focusing matrix is not positive definite")
    sf = -float(np.linalg.slogdet(D)[1])
    sb = float(np.log(eigen).sum())
    return BulkMatterEvaluation(geometry, connection, sf, sb, eigen,
        geometry.action + config.matter_weight*(sf+sb))


def bulk_vacuum_hessian(boundary: np.ndarray, radial_squares: Sequence[float] | np.ndarray, *, step: float = 1e-6, newton_constant: float = .005) -> np.ndarray:
    """Central differences of the exact Regge gradient."""
    s = np.asarray(radial_squares, dtype=float)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    columns = [
        (evaluate_bulk_regge(boundary,s+step*v,newton_constant=newton_constant).gradient
        - evaluate_bulk_regge(boundary,s-step*v,newton_constant=newton_constant).gradient)/(2*step)
        for v in np.eye(5)
    ]
    H = np.column_stack(columns)
    return (H+H.T)/2


def bulk_effective_gradient(boundary: np.ndarray, radial_squares: Sequence[float] | np.ndarray, config: BulkMatterConfig = BulkMatterConfig(), *, step: float = 1e-6) -> np.ndarray:
    """Exact gravitational gradient plus centered matter-logdet differences."""
    s = np.asarray(radial_squares, dtype=float)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    g = evaluate_bulk_regge(boundary,s,newton_constant=config.newton_constant).gradient
    if config.matter_weight == 0:
        return g
    for i, v in enumerate(np.eye(5)):
        a = evaluate_bulk_matter(boundary,s+step*v,config)
        b = evaluate_bulk_matter(boundary,s-step*v,config)
        g[i] += config.matter_weight*((a.fermion_action-b.fermion_action)+(a.boson_action-b.boson_action))/(2*step)
    return g


@dataclass(frozen=True)
class SymmetricBulkSolution:
    evaluation: BulkMatterEvaluation
    gradient: np.ndarray
    vacuum_hessian_eigenvalues: np.ndarray
    evidence: EvidenceTier = EvidenceTier.MODEL


def solve_regular_bulk(config: BulkMatterConfig = BulkMatterConfig(), *, bracket: tuple[float,float] = (-.405,-.395)) -> SymmetricBulkSolution:
    """Find regular-boundary symmetric stationary branch, verify all 5 equations.

    No minimization claim: the Euclidean Regge normal mode can be negative.
    The bracket is local, strictly within the tested spin patch.
    """
    boundary = regular_bulk_boundary()
    s0 = flat_radial_squares(boundary)
    def derivative(q: float) -> float:
        return float(bulk_effective_gradient(boundary,np.full(5,q),config).mean())
    root = root_scalar(derivative,bracket=bracket,xtol=1e-12)
    if not root.converged:
        raise BulkDomainError("symmetric stationary root not converged")
    s = np.full(5,root.root)
    grad = bulk_effective_gradient(boundary,s,config)
    if np.linalg.norm(grad) > 1e-7:
        raise BulkDomainError("symmetric root does not satisfy all interior equations")
    return SymmetricBulkSolution(evaluate_bulk_matter(boundary,s,config),grad,
        np.linalg.eigvalsh(bulk_vacuum_hessian(boundary,s0,newton_constant=config.newton_constant)))
