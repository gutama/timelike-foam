"""Gauge-covariant graph fermions and the induced finite field equation."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from .complex import SimplicialTwoVertexComplex
from .conventions import EvidenceTier
from .lorentz import I2, PAULI
from .matter import MatterWeightResult

Vertex = Hashable
Edge = tuple[Vertex, Vertex]
SL2C_GENERATORS = tuple(0.5 * sigma for sigma in PAULI) + tuple(
    -0.5j * sigma for sigma in PAULI
)


def graph_dirac(
    vertices: Sequence[Vertex],
    edges: Sequence[Edge],
    links: Sequence[np.ndarray],
    mass: float,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Naive gauge-covariant Dirac operator on an oriented finite graph.

    ``D_aa=iM``, ``D_ab=+w U_ab/2``, and
    ``D_ba=-w U_ab^{-1}/2``. Under ``U_ab -> g_a U_ab g_b^-1`` the full
    operator transforms by block similarity, so its determinant is invariant.
    """

    if len(edges) != len(links):
        raise ValueError("one link matrix is required per edge")
    if not vertices:
        raise ValueError("the graph must contain vertices")
    if weights is None:
        weights = (1.0,) * len(edges)
    if len(weights) != len(edges):
        raise ValueError("one hopping weight is required per edge")
    index = {vertex: position for position, vertex in enumerate(vertices)}
    if len(index) != len(vertices):
        raise ValueError("graph vertices must be unique")
    internal_dimension = np.asarray(links[0]).shape[0] if links else 2
    if any(np.asarray(link).shape != (internal_dimension, internal_dimension) for link in links):
        raise ValueError("all link matrices must be square with a common dimension")
    result = np.zeros(
        (len(vertices) * internal_dimension, len(vertices) * internal_dimension),
        dtype=complex,
    )

    def block(row: int, column: int) -> tuple[slice, slice]:
        return (
            slice(row * internal_dimension, (row + 1) * internal_dimension),
            slice(column * internal_dimension, (column + 1) * internal_dimension),
        )

    for position in range(len(vertices)):
        result[block(position, position)] += 1j * mass * np.eye(internal_dimension)
    for (source, target), link, weight in zip(edges, links, weights, strict=True):
        if source not in index or target not in index or source == target:
            raise ValueError("edges must join distinct listed vertices")
        source_index, target_index = index[source], index[target]
        link = np.asarray(link, dtype=complex)
        result[block(source_index, target_index)] += 0.5 * weight * link
        result[block(target_index, source_index)] += -0.5 * weight * np.linalg.inv(link)
    return result


def covariant_loop_dirac(links: Sequence[np.ndarray], mass: float) -> np.ndarray:
    if len(links) < 2:
        raise ValueError("a loop requires at least two links")
    vertices = tuple(range(len(links)))
    edges = tuple((index, (index + 1) % len(vertices)) for index in vertices)
    return graph_dirac(vertices, edges, links, mass)


def partition_function(dirac: np.ndarray) -> complex:
    dirac = np.asarray(dirac, dtype=complex)
    if dirac.ndim != 2 or dirac.shape[0] != dirac.shape[1]:
        raise ValueError("the Dirac operator must be square")
    return complex(np.linalg.det(dirac))


def log_partition_function(dirac: np.ndarray) -> tuple[float, float]:
    sign, log_absolute = np.linalg.slogdet(np.asarray(dirac, dtype=complex))
    return float(log_absolute), float(np.angle(sign))


def propagator(dirac: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.asarray(dirac, dtype=complex))


def effective_action(dirac: np.ndarray) -> float:
    log_absolute, _ = log_partition_function(dirac)
    return float(-log_absolute)


@dataclass(frozen=True)
class MatterGraph:
    vertices: tuple[Vertex, ...]
    edges: tuple[Edge, ...]
    links: tuple[np.ndarray, ...]
    mass: float
    weights: tuple[float, ...] | None = None
    name: str = "matter-graph"

    def __post_init__(self) -> None:
        links = tuple(np.asarray(link, dtype=complex) for link in self.links)
        object.__setattr__(self, "links", links)
        # Trigger complete validation without retaining a matrix.
        graph_dirac(self.vertices, self.edges, links, self.mass, self.weights)

    @property
    def first_betti_number(self) -> int:
        components = connected_components(self.vertices, self.edges)
        return len(self.edges) - len(self.vertices) + components

    @property
    def dirac_matrix(self) -> np.ndarray:
        return graph_dirac(self.vertices, self.edges, self.links, self.mass, self.weights)

    @property
    def determinant(self) -> complex:
        return partition_function(self.dirac_matrix)

    @classmethod
    def from_two_complex(
        cls,
        complex_data: SimplicialTwoVertexComplex,
        *,
        mass: float,
        links: Mapping[tuple[int, int], np.ndarray] | None = None,
    ) -> MatterGraph:
        edge_links = tuple(
            np.asarray((links or {}).get(edge, I2), dtype=complex)
            for edge in complex_data.edges
        )
        return cls(
            vertices=complex_data.vertices,
            edges=complex_data.edges,
            links=edge_links,
            mass=mass,
            name="two-simplex-primal-matter-graph",
        )


def connected_components(vertices: Sequence[Vertex], edges: Sequence[Edge]) -> int:
    adjacency: dict[Vertex, set[Vertex]] = {vertex: set() for vertex in vertices}
    for source, target in edges:
        adjacency[source].add(target)
        adjacency[target].add(source)
    remaining = set(vertices)
    components = 0
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            vertex = stack.pop()
            discovered = adjacency[vertex] & remaining
            remaining -= discovered
            stack.extend(discovered)
    return components


def spanning_tree_gauge(
    vertices: Sequence[Vertex],
    edges: Sequence[Edge],
    links: Sequence[np.ndarray],
) -> tuple[dict[Vertex, np.ndarray], tuple[int, ...], tuple[int, ...]]:
    """Gauge transform that sends all links in a BFS spanning tree to identity."""

    if not links:
        raise ValueError("spanning-tree gauge requires links")
    adjacency: dict[Vertex, list[tuple[Vertex, int, int]]] = {
        vertex: [] for vertex in vertices
    }
    for edge_index, (source, target) in enumerate(edges):
        adjacency[source].append((target, edge_index, 1))
        adjacency[target].append((source, edge_index, -1))
    dimension = links[0].shape[0]
    root = vertices[0]
    gauge: dict[Vertex, np.ndarray] = {root: np.eye(dimension, dtype=complex)}
    tree: set[int] = set()
    queue: deque[Vertex] = deque([root])
    while queue:
        vertex = queue.popleft()
        for neighbor, edge_index, orientation in adjacency[vertex]:
            if neighbor in gauge:
                continue
            link = links[edge_index]
            gauge[neighbor] = gauge[vertex] @ (
                link if orientation == 1 else np.linalg.inv(link)
            )
            tree.add(edge_index)
            queue.append(neighbor)
    if len(gauge) != len(vertices):
        raise ValueError("spanning-tree gauge requires a connected graph")
    chords = tuple(index for index in range(len(edges)) if index not in tree)
    return gauge, tuple(sorted(tree)), chords


def gauge_transform_links(
    edges: Sequence[Edge],
    links: Sequence[np.ndarray],
    gauge: Mapping[Vertex, np.ndarray],
) -> tuple[np.ndarray, ...]:
    return tuple(
        gauge[source] @ link @ np.linalg.inv(gauge[target])
        for (source, target), link in zip(edges, links, strict=True)
    )


def fundamental_cycle_holonomies(graph: MatterGraph) -> tuple[np.ndarray, ...]:
    gauge, _, chords = spanning_tree_gauge(graph.vertices, graph.edges, graph.links)
    transformed = gauge_transform_links(graph.edges, graph.links, gauge)
    return tuple(transformed[index] for index in chords)


def gauge_covariance_residual(
    graph: MatterGraph,
    gauge: Mapping[Vertex, np.ndarray],
) -> float:
    transformed_links = gauge_transform_links(graph.edges, graph.links, gauge)
    transformed = graph_dirac(
        graph.vertices, graph.edges, transformed_links, graph.mass, graph.weights
    )
    dimension = graph.links[0].shape[0]
    block_gauge = np.zeros_like(transformed)
    for index, vertex in enumerate(graph.vertices):
        block_gauge[
            index * dimension : (index + 1) * dimension,
            index * dimension : (index + 1) * dimension,
        ] = gauge[vertex]
    expected = block_gauge @ graph.dirac_matrix @ np.linalg.inv(block_gauge)
    return float(np.linalg.norm(transformed - expected))


def cycle_current(graph: MatterGraph, edge_index: int) -> np.ndarray:
    """Trace-free current obtained by varying one chord link."""

    if edge_index not in range(len(graph.edges)):
        raise IndexError("edge index out of range")
    inverse_dirac = np.linalg.inv(graph.dirac_matrix)
    dimension = graph.links[0].shape[0]
    index = {vertex: position for position, vertex in enumerate(graph.vertices)}
    source, target = graph.edges[edge_index]
    link = graph.links[edge_index]

    def block(row: int, column: int) -> np.ndarray:
        return inverse_dirac[
            row * dimension : (row + 1) * dimension,
            column * dimension : (column + 1) * dimension,
        ]

    current = 0.5 * (
        block(index[target], index[source]) @ link
        + np.linalg.inv(link) @ block(index[source], index[target])
    )
    return current - np.trace(current) * np.eye(dimension) / dimension


def field_residual(graph: MatterGraph, chord_indices: Sequence[int]) -> np.ndarray:
    if graph.links[0].shape != (2, 2):
        raise ValueError("the built-in SL(2,C) field equation requires 2x2 links")
    values: list[float] = []
    for edge_index in chord_indices:
        current = cycle_current(graph, edge_index)
        values.extend(-np.real(np.trace(generator @ current)) for generator in SL2C_GENERATORS)
    return np.asarray(values, dtype=float)


def links_from_parameters(
    base_links: Sequence[np.ndarray],
    dynamic_edges: Sequence[int],
    parameters: np.ndarray,
) -> tuple[np.ndarray, ...]:
    if parameters.shape != (6 * len(dynamic_edges),):
        raise ValueError("six real sl(2,C) parameters are required per dynamic edge")
    result = [np.asarray(link, dtype=complex).copy() for link in base_links]
    for block, edge_index in enumerate(dynamic_edges):
        generator = sum(
            (
                parameters[6 * block + component] * SL2C_GENERATORS[component]
                for component in range(6)
            ),
            start=np.zeros((2, 2), dtype=complex),
        )
        result[edge_index] = expm(generator)
    return tuple(result)


@dataclass(frozen=True)
class FieldEquationResult:
    parameters: np.ndarray
    residual_norm: float
    evaluations: int
    success: bool
    evidence: EvidenceTier = EvidenceTier.MODEL


def solve_induced_field_equation(
    graph: MatterGraph,
    dynamic_edges: Sequence[int] | None = None,
    initial: np.ndarray | None = None,
    tolerance: float = 1e-10,
    max_evaluations: int = 500,
) -> FieldEquationResult:
    """Solve ``delta[-log|det D|]/delta U_c=0`` on selected chord links."""

    if dynamic_edges is None:
        _, _, dynamic_edges = spanning_tree_gauge(graph.vertices, graph.edges, graph.links)
    dynamic_edges = tuple(dynamic_edges)
    start = np.zeros(6 * len(dynamic_edges)) if initial is None else np.asarray(initial, dtype=float)

    def residual(parameters: np.ndarray) -> np.ndarray:
        links = links_from_parameters(graph.links, dynamic_edges, parameters)
        trial = MatterGraph(
            vertices=graph.vertices,
            edges=graph.edges,
            links=links,
            mass=graph.mass,
            weights=graph.weights,
            name=graph.name,
        )
        return field_residual(trial, dynamic_edges)

    solution = least_squares(
        residual,
        start,
        xtol=tolerance,
        ftol=tolerance,
        gtol=tolerance,
        max_nfev=max_evaluations,
    )
    return FieldEquationResult(
        parameters=solution.x,
        residual_norm=float(np.linalg.norm(solution.fun)),
        evaluations=int(solution.nfev),
        success=bool(solution.success and np.linalg.norm(solution.fun) <= 10 * tolerance),
    )


@dataclass(frozen=True)
class GraphDiracMatterWeight:
    graph: MatterGraph
    flavors: int = 1

    def evaluate(self) -> MatterWeightResult:
        if self.flavors < 1:
            raise ValueError("flavors must be positive")
        sign, log_absolute = np.linalg.slogdet(self.graph.dirac_matrix)
        weight = complex(sign * np.exp(log_absolute)) ** self.flavors
        return MatterWeightResult(
            weight=weight,
            log_abs_determinant=float(self.flavors * log_absolute),
            phase=float(np.angle(weight)),
            backend_name="gauge-covariant-graph-dirac",
            evidence=EvidenceTier.MODEL,
        )

