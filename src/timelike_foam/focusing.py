"""Bosonic focusing operator on the matter graph.

Complex bosons are the partners of the complex Grassmann fields of
``matter_graph``. They live in the same fiber, are transported by the same
links, and carry a Hermitian fiber metric ``H_v`` at each vertex. The
quadratic form

    <phi, Delta phi> = sum_e w_e/2 [ |phi_b - U_ab^{-1} phi_a|^2_{H_b}
                                    + |phi_a - U_ab phi_b|^2_{H_a} ]
                       + m^2 sum_v |phi_v|^2_{H_v}

is Hermitian, positive definite for ``m > 0`` and ``H_v > 0``, and covariant
under the joint action

    U_ab -> g_a U_ab g_b^{-1},  phi_v -> g_v phi_v,
    H_v -> g_v^{-dagger} H_v g_v^{-1}

for every ``g_v`` in ``SL(2,C)``, boosts included. ``Delta`` changes by the
congruence ``G^{-dagger} Delta G^{-1}``. The two halves of each edge term agree
when the link is ``H``-isometric (``U^dagger H_a U = H_b``); a boost holonomy
has no such positive metric, so the symmetric average is the default.

The focusing operator is ``F = Delta - K`` with ``K = diag(k_v H_v)``. The
proportionality ``K_v = k_v H_v`` is what makes ``F`` transform by the same
congruence; with any other ``K`` the inertia of ``F`` is frame dependent.

Normalization (complex-boson convention). With the Gaussian density
``exp(-phi^dagger Delta phi)``, covariance ``Sigma = Delta^{-1}`` and
``Delta = L L^dagger``,

    Phi = L^{-1} F L^{-dagger} = I - Sigma^{1/2} K Sigma^{1/2},
    E[exp(phi^dagger K phi)] = det(Delta)/det(F) = det(Phi)^{-1},

finite exactly when ``F > 0``. The real-boson form
``F_R = Sigma_R^{-1}/2 - K_R`` with reading ``det(Phi_R)^{-1/2}`` is the
realification of this one: ``det Phi_R = (det Phi)^2`` and the Morse index
doubles, so the complex reading has exponent ``-1`` and no branch choice.

Evidence: the operator identities are exact finite algebra; the map from
supplied triangle deficits to ``k_v`` is a model choice.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from .conventions import EvidenceTier
from .lorentz import I2, PAULI

if TYPE_CHECKING:
    from .complex import SimplicialTwoVertexComplex
    from .matter_graph import MatterGraph


Vertex = Hashable
Edge = tuple[Vertex, Vertex]
_CONVENTIONS = ("symmetric", "target")


def fiber_metric_from_normal(normal: Sequence[float]) -> np.ndarray:
    """Positive ``SL(2,C)`` fiber metric of a future-timelike normal.

    ``H(N) = N^0 I - N^i sigma_i``. If ``N -> Lambda(g) N`` with
    ``Lambda`` from ``lorentz_from_sl2c`` (``X -> g X g^dagger``), then
    ``H -> g^{-dagger} H g^{-1}``. ``det H = N.N``.
    """

    vector = np.asarray(normal, dtype=float)
    if vector.shape != (4,):
        raise ValueError("a normal must have shape (4,)")
    if not vector[0] > np.linalg.norm(vector[1:]):
        raise ValueError("the fiber metric needs a future-directed timelike normal")
    return vector[0] * I2 - sum(
        (vector[index + 1] * PAULI[index] for index in range(3)),
        start=np.zeros((2, 2), dtype=complex),
    )


def transform_fiber_metric(metric: np.ndarray, gauge: np.ndarray) -> np.ndarray:
    """``H -> g^{-dagger} H g^{-1}``."""

    inverse = np.linalg.inv(np.asarray(gauge, dtype=complex))
    return inverse.conj().T @ np.asarray(metric, dtype=complex) @ inverse


def _validated(
    vertices: Sequence[Vertex],
    edges: Sequence[Edge],
    links: Sequence[np.ndarray],
    fiber_metrics: Sequence[np.ndarray] | None,
    weights: Sequence[float] | None,
) -> tuple[dict[Vertex, int], int, list[np.ndarray], list[np.ndarray], tuple[float, ...]]:
    if not vertices:
        raise ValueError("the graph must contain vertices")
    index = {vertex: position for position, vertex in enumerate(vertices)}
    if len(index) != len(vertices):
        raise ValueError("graph vertices must be unique")
    if len(edges) != len(links):
        raise ValueError("one link matrix is required per edge")
    links = [np.asarray(link, dtype=complex) for link in links]
    dimension = links[0].shape[0] if links else (
        np.asarray(fiber_metrics[0]).shape[0] if fiber_metrics else 2
    )
    if any(link.shape != (dimension, dimension) for link in links):
        raise ValueError("all link matrices must be square with a common dimension")
    if fiber_metrics is None:
        metrics = [np.eye(dimension, dtype=complex) for _ in vertices]
    else:
        if len(fiber_metrics) != len(vertices):
            raise ValueError("one fiber metric is required per vertex")
        metrics = [np.asarray(metric, dtype=complex) for metric in fiber_metrics]
    for metric in metrics:
        if metric.shape != (dimension, dimension):
            raise ValueError("fiber metrics must match the link dimension")
        if np.linalg.norm(metric - metric.conj().T) > 1e-12 * max(1.0, np.linalg.norm(metric)):
            raise ValueError("fiber metrics must be Hermitian")
        if np.linalg.eigvalsh(metric).min() <= 0:
            raise ValueError("fiber metrics must be positive definite")
    if weights is None:
        weights = (1.0,) * len(edges)
    if len(weights) != len(edges):
        raise ValueError("one hopping weight is required per edge")
    if any(weight <= 0 for weight in weights):
        raise ValueError("hopping weights must be positive")
    for source, target in edges:
        if source not in index or target not in index or source == target:
            raise ValueError("edges must join distinct listed vertices")
    return index, dimension, links, metrics, tuple(float(w) for w in weights)


def covariant_laplacian(
    vertices: Sequence[Vertex],
    edges: Sequence[Edge],
    links: Sequence[np.ndarray],
    mass: float,
    *,
    fiber_metrics: Sequence[np.ndarray] | None = None,
    weights: Sequence[float] | None = None,
    convention: str = "symmetric",
) -> np.ndarray:
    """Hermitian ``H_v``-metric covariant boson Laplacian.

    ``U_ab`` transports the fiber at ``b`` to the fiber at ``a`` (the
    ``graph_dirac`` convention). ``convention="target"`` keeps only the
    ``|phi_b - U_ab^{-1} phi_a|^2_{H_b}`` half of each edge term;
    ``"symmetric"`` averages it with the source half and is independent of
    edge orientation. ``mass = 0`` gives a positive semidefinite form whose
    kernel is the covariantly constant sections.
    """

    if convention not in _CONVENTIONS:
        raise ValueError(f"convention must be one of {_CONVENTIONS}")
    if mass < 0:
        raise ValueError("the boson mass must be nonnegative")
    index, dimension, links, metrics, weights = _validated(
        vertices, edges, links, fiber_metrics, weights
    )
    size = len(vertices) * dimension
    result = np.zeros((size, size), dtype=complex)

    def block(row: int, column: int) -> tuple[slice, slice]:
        return (
            slice(row * dimension, (row + 1) * dimension),
            slice(column * dimension, (column + 1) * dimension),
        )

    def add_difference(first: int, second: int, transport: np.ndarray, metric: np.ndarray, scale: float) -> None:
        # scale * |phi_first - transport phi_second|^2_metric
        result[block(first, first)] += scale * metric
        result[block(first, second)] += -scale * metric @ transport
        result[block(second, first)] += -scale * transport.conj().T @ metric
        result[block(second, second)] += scale * transport.conj().T @ metric @ transport

    for (source, target), link, weight in zip(edges, links, weights, strict=True):
        a, b = index[source], index[target]
        inverse = np.linalg.inv(link)
        if convention == "target":
            add_difference(b, a, inverse, metrics[b], weight)
        else:
            add_difference(b, a, inverse, metrics[b], 0.5 * weight)
            add_difference(a, b, link, metrics[a], 0.5 * weight)
    for position, metric in enumerate(metrics):
        result[block(position, position)] += mass**2 * metric
    return 0.5 * (result + result.conj().T)


def vertex_potential(
    fiber_metrics: Sequence[np.ndarray],
    vertex_curvature: Sequence[float],
) -> np.ndarray:
    """Block-diagonal focusing source ``K = diag(k_v H_v)``."""

    if len(fiber_metrics) != len(vertex_curvature):
        raise ValueError("one curvature value is required per fiber metric")
    metrics = [np.asarray(metric, dtype=complex) for metric in fiber_metrics]
    dimension = metrics[0].shape[0]
    result = np.zeros((len(metrics) * dimension,) * 2, dtype=complex)
    for position, (metric, value) in enumerate(zip(metrics, vertex_curvature, strict=True)):
        span = slice(position * dimension, (position + 1) * dimension)
        result[span, span] = float(value) * metric
    return result


def vertex_curvature_from_triangles(
    complex_data: SimplicialTwoVertexComplex,
    triangle_charges: Mapping[tuple[int, int, int], float],
    *,
    coupling: float = 1.0,
) -> dict[int, float]:
    """``k_v = coupling * sum_{t contains v} q_t / 3`` (model map, Tier C).

    The glued pair has no closed interior hinge, so the charges ``q_t``
    (for example ``A_t epsilon_t``) are supplied, not derived.
    """

    triangles = set(complex_data.triangles)
    curvature = {vertex: 0.0 for vertex in complex_data.vertices}
    for triangle, charge in triangle_charges.items():
        key = tuple(sorted(triangle))
        if key not in triangles:
            raise ValueError(f"{triangle} is not a triangle of the complex")
        for vertex in key:
            curvature[vertex] += coupling * float(charge) / 3.0
    return curvature


def realified(matrix: np.ndarray) -> np.ndarray:
    """Real symmetric form of a Hermitian matrix on ``(Re phi, Im phi)``."""

    matrix = np.asarray(matrix, dtype=complex)
    return np.block([[matrix.real, -matrix.imag], [matrix.imag, matrix.real]])


@dataclass(frozen=True)
class FocusingResult:
    laplacian: np.ndarray
    potential: np.ndarray
    focusing_operator: np.ndarray
    normalized_operator: np.ndarray
    eigenvalues: np.ndarray
    morse_index: int
    nullity: int
    admissible: bool
    log_abs_det_phi: float
    sign_det_phi: int
    reading: float
    continued_reading: float
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def log_det_laplacian(self) -> float:
        return float(np.linalg.slogdet(self.laplacian)[1])


def focusing_analysis(
    laplacian: np.ndarray,
    potential: np.ndarray,
    *,
    tolerance: float = 1e-10,
) -> FocusingResult:
    """Admissibility, Morse index and reading of ``F = Delta - K``.

    ``reading`` is the Gaussian moment ``det(Phi)^{-1}`` when ``F > 0`` and
    ``inf`` otherwise. ``continued_reading`` is the same rational expression
    without the positivity requirement; its sign is ``(-1)^{n_-}``.
    """

    laplacian = np.asarray(laplacian, dtype=complex)
    potential = np.asarray(potential, dtype=complex)
    if laplacian.shape != potential.shape or laplacian.shape[0] != laplacian.shape[1]:
        raise ValueError("Laplacian and potential must be square with equal shape")
    lower = cholesky(laplacian, lower=True)
    half = solve_triangular(lower, potential, lower=True)
    whitened = solve_triangular(lower, half.conj().T, lower=True).conj().T
    phi = np.eye(len(laplacian)) - 0.5 * (whitened + whitened.conj().T)
    eigenvalues = np.linalg.eigvalsh(phi)
    morse = int(np.sum(eigenvalues < -tolerance))
    nullity = int(np.sum(np.abs(eigenvalues) <= tolerance))
    log_abs = (
        float(np.sum(np.log(np.abs(eigenvalues)))) if nullity == 0 else float("-inf")
    )
    sign = (-1) ** morse
    admissible = morse == 0 and nullity == 0
    continued = float(sign * np.exp(-log_abs)) if nullity == 0 else float("nan")
    return FocusingResult(
        laplacian=laplacian,
        potential=potential,
        focusing_operator=laplacian - potential,
        normalized_operator=phi,
        eigenvalues=eigenvalues,
        morse_index=morse,
        nullity=nullity,
        admissible=admissible,
        log_abs_det_phi=log_abs,
        sign_det_phi=sign,
        reading=continued if admissible else float("inf"),
        continued_reading=continued,
    )


def critical_couplings(laplacian: np.ndarray, unit_potential: np.ndarray) -> np.ndarray:
    """Couplings ``kappa_j = 1/mu_j`` where ``Delta - kappa K_1`` degenerates.

    ``mu_j`` solve ``K_1 x = mu Delta x``. For ``kappa > 0`` the Morse index
    of ``Delta - kappa K_1`` is the number of ``kappa_j < kappa`` (with
    multiplicity), and ``det Phi(kappa) = prod_j (1 - kappa mu_j)``.
    """

    unit_potential = np.asarray(unit_potential, dtype=complex)
    mu = eigh(0.5 * (unit_potential + unit_potential.conj().T), np.asarray(laplacian, dtype=complex), eigvals_only=True)
    positive = mu[mu > 1e-14]
    return np.sort(1.0 / positive)


def graph_focusing(
    graph: MatterGraph,
    *,
    fiber_metrics: Sequence[np.ndarray] | None = None,
    vertex_curvature: Mapping[Vertex, float] | Sequence[float] | None = None,
    boson_mass: float | None = None,
    convention: str = "symmetric",
    tolerance: float = 1e-10,
) -> FocusingResult:
    """Focusing analysis on a ``MatterGraph`` with its own links and weights."""

    dimension = graph.links[0].shape[0]
    metrics = (
        [np.eye(dimension, dtype=complex) for _ in graph.vertices]
        if fiber_metrics is None
        else list(fiber_metrics)
    )
    if vertex_curvature is None:
        curvature = [0.0] * len(graph.vertices)
    elif isinstance(vertex_curvature, Mapping):
        curvature = [float(vertex_curvature.get(vertex, 0.0)) for vertex in graph.vertices]
    else:
        curvature = [float(value) for value in vertex_curvature]
    mass = graph.mass if boson_mass is None else boson_mass
    laplacian = covariant_laplacian(
        graph.vertices,
        graph.edges,
        graph.links,
        mass,
        fiber_metrics=metrics,
        weights=graph.weights,
        convention=convention,
    )
    result = focusing_analysis(laplacian, vertex_potential(metrics, curvature), tolerance=tolerance)
    return replace(result, evidence=EvidenceTier.MODEL)


@dataclass(frozen=True)
class GradedWeight:
    """``W = det(D) / det(F)`` for one complex fermion and one complex boson.

    ``normalization`` is ``"unnormalized"`` or ``"relative"``. A relative
    weight is ``W/W_ref`` with one reference configuration for both factors:
    ``(det D/det D_ref) (det F_ref/det F)``. With a ``K = 0`` reference on the
    same links this is ``(det D/det D_ref) det(Phi)^{-1}`` only when
    ``D_ref = D``; mixing a fermion reference with the boson's own ``Delta``
    is not a consistent normalization.
    """

    log_abs_weight: float
    phase: complex
    boson_admissible: bool
    normalization: str = "unnormalized"
    evidence: EvidenceTier = EvidenceTier.MODEL

    @property
    def value(self) -> complex:
        return complex(self.phase * np.exp(self.log_abs_weight))


def graded_weight(dirac_matrix: np.ndarray, focusing: FocusingResult) -> GradedWeight:
    sign_d, log_d = np.linalg.slogdet(np.asarray(dirac_matrix, dtype=complex))
    sign_f, log_f = np.linalg.slogdet(focusing.focusing_operator)
    return GradedWeight(
        log_abs_weight=float(log_d - log_f),
        phase=complex(sign_d / sign_f),
        boson_admissible=focusing.admissible,
    )


def relative_graded_weight(weight: GradedWeight, reference: GradedWeight) -> GradedWeight:
    if weight.normalization != "unnormalized" or reference.normalization != "unnormalized":
        raise ValueError("relative weights are formed from two unnormalized weights")
    return GradedWeight(
        log_abs_weight=weight.log_abs_weight - reference.log_abs_weight,
        phase=complex(weight.phase / reference.phase),
        boson_admissible=weight.boson_admissible and reference.boson_admissible,
        normalization="relative",
    )
