"""General 4D finite simplicial-complex topology and flat reference coordinates.

Provides combinatorial validation, dual-graph and hinge-link incidence maps,
flat three-geometry edge-square and Jacobian evaluators for metric
``g_kappa = diag(-kappa, -1, -1, -1)``, Pachner ``1-to-5`` refinement, and
deterministic Euclidean, Carroll-connected, and mixed-causal Lorentzian
reference coordinates across ``1-to-5``, ``2-to-4``, and nested subdivisions.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType
from typing import cast

import numpy as np

from .bulk_regge import regular_bulk_boundary

__all__ = [
    "SimplicialFourComplex",
    "asymmetric_one_to_five_coordinates",
    "carroll_connected_coordinates",
    "euclidean_nested_coordinates",
    "mixed_causal_lorentzian_coordinates",
    "nested_subdivision_complex",
    "one_to_five_complex",
    "pachner_two_to_four_complex",
    "refinement_ladder",
    "regular_one_to_five_coordinates",
]

Edge = tuple[int, int]
Triangle = tuple[int, int, int]
Tetrahedron = tuple[int, int, int, int]
FourSimplex = tuple[int, int, int, int, int]


def _normalize_int(value: object, *, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{context} must contain integer vertex labels, got {value!r}")
    return int(value)


def _normalize_four_simplex(raw: Sequence[int]) -> FourSimplex:
    if len(raw) != 5:
        raise ValueError(f"each four-simplex must have exactly 5 vertices, got {len(raw)}")
    verts = sorted(_normalize_int(v, context="four-simplex") for v in raw)
    if len(set(verts)) != 5:
        raise ValueError(f"four-simplex vertices must be distinct, got {raw!r}")
    return (verts[0], verts[1], verts[2], verts[3], verts[4])


def _validate_finite_kappa(kappa: float) -> float:
    if isinstance(kappa, bool):
        raise TypeError("kappa must be a finite float, not bool")
    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError(f"kappa must be finite, got {kappa!r}")
    return k_val


@dataclass(frozen=True)
class SimplicialFourComplex:
    """Validated finite 4D simplicial complex with deterministic incidence maps."""

    simplices: tuple[FourSimplex, ...]
    name: str = "custom"

    _vertices: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _vertex_index: dict[int, int] = field(init=False, repr=False, compare=False)
    _boundary_vertices: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _interior_vertices: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _edges: tuple[Edge, ...] = field(init=False, repr=False, compare=False)
    _boundary_edges: tuple[Edge, ...] = field(init=False, repr=False, compare=False)
    _interior_edges: tuple[Edge, ...] = field(init=False, repr=False, compare=False)
    _triangles: tuple[Triangle, ...] = field(init=False, repr=False, compare=False)
    _boundary_triangles: tuple[Triangle, ...] = field(init=False, repr=False, compare=False)
    _interior_triangles: tuple[Triangle, ...] = field(init=False, repr=False, compare=False)
    _tetrahedra: tuple[Tetrahedron, ...] = field(init=False, repr=False, compare=False)
    _boundary_tetrahedra: tuple[Tetrahedron, ...] = field(init=False, repr=False, compare=False)
    _interior_tetrahedra: tuple[Tetrahedron, ...] = field(init=False, repr=False, compare=False)
    _dual_edges: tuple[tuple[int, int], ...] = field(init=False, repr=False, compare=False)
    _dual_edge_tetrahedra: dict[tuple[int, int], Tetrahedron] = field(
        init=False, repr=False, compare=False
    )
    _hinge_cycles: dict[Triangle, tuple[int, ...]] = field(init=False, repr=False, compare=False)
    _hinge_to_simplices: dict[Triangle, tuple[int, ...]] = field(
        init=False, repr=False, compare=False
    )
    _boundary_triangle_simplices: dict[Triangle, tuple[int, ...]] = field(
        init=False, repr=False, compare=False
    )
    _simplex_to_hinges: tuple[tuple[Triangle, ...], ...] = field(
        init=False, repr=False, compare=False
    )
    _edge_to_hinges: dict[Edge, tuple[Triangle, ...]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        raw_simplices = tuple(self.simplices)
        if not raw_simplices:
            raise ValueError("SimplicialFourComplex requires at least one four-simplex")
        normalized = tuple(_normalize_four_simplex(s) for s in raw_simplices)
        if len(set(normalized)) != len(normalized):
            raise ValueError("duplicate four-simplices are not allowed")
        object.__setattr__(self, "simplices", normalized)

        n_simplices = len(normalized)
        vertices = tuple(sorted({v for s in normalized for v in s}))
        vertex_index = {v: idx for idx, v in enumerate(vertices)}

        tet_to_simplices: dict[Tetrahedron, list[int]] = {}
        tri_to_simplices: dict[Triangle, list[int]] = {}
        edge_set: set[Edge] = set()

        for s_idx, simplex in enumerate(normalized):
            for e in combinations(simplex, 2):
                edge_set.add(cast(Edge, e))
            for tri in combinations(simplex, 3):
                tri_key = cast(Triangle, tri)
                tri_to_simplices.setdefault(tri_key, []).append(s_idx)
            for tet in combinations(simplex, 4):
                tet_key = cast(Tetrahedron, tet)
                tet_to_simplices.setdefault(tet_key, []).append(s_idx)

        edges = tuple(sorted(edge_set))
        triangles = tuple(sorted(tri_to_simplices))
        tetrahedra = tuple(sorted(tet_to_simplices))

        boundary_tets_list: list[Tetrahedron] = []
        interior_tets_list: list[Tetrahedron] = []
        dual_adj: list[list[int]] = [[] for _ in range(n_simplices)]
        dual_edge_tet_map: dict[tuple[int, int], Tetrahedron] = {}
        dual_pairs: list[tuple[int, int]] = []

        for tet in tetrahedra:
            inc = tet_to_simplices[tet]
            if len(inc) == 1:
                boundary_tets_list.append(tet)
            elif len(inc) == 2:
                interior_tets_list.append(tet)
                i, j = (inc[0], inc[1]) if inc[0] < inc[1] else (inc[1], inc[0])
                dual_pairs.append((i, j))
                dual_adj[i].append(j)
                dual_adj[j].append(i)
                dual_edge_tet_map[(i, j)] = tet
                dual_edge_tet_map[(j, i)] = tet
            else:
                raise ValueError(
                    f"tetrahedron {tet} has invalid incidence {len(inc)}; expected 1 or 2"
                )

        dual_pairs.sort()
        dual_edges = tuple(dual_pairs)
        dual_edge_tetrahedra: dict[tuple[int, int], Tetrahedron] = {}
        for i, j in dual_edges:
            tet = dual_edge_tet_map[(i, j)]
            dual_edge_tetrahedra[(i, j)] = tet
            dual_edge_tetrahedra[(j, i)] = tet

        # Verify connected dual graph over simplices.
        visited = {0}
        queue: deque[int] = deque([0])
        while queue:
            cur = queue.popleft()
            for nxt in dual_adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        if len(visited) != n_simplices:
            raise ValueError(
                f"dual graph over simplices is disconnected: visited {len(visited)} of {n_simplices}"
            )

        boundary_tetrahedra = tuple(boundary_tets_list)
        interior_tetrahedra = tuple(interior_tets_list)

        bdry_vertex_set = {v for tet in boundary_tetrahedra for v in tet}
        boundary_vertices = tuple(v for v in vertices if v in bdry_vertex_set)
        interior_vertices = tuple(v for v in vertices if v not in bdry_vertex_set)

        bdry_edge_set = {cast(Edge, e) for tet in boundary_tetrahedra for e in combinations(tet, 2)}
        boundary_edges = tuple(e for e in edges if e in bdry_edge_set)
        interior_edges = tuple(e for e in edges if e not in bdry_edge_set)

        bdry_tri_set = {
            cast(Triangle, t) for tet in boundary_tetrahedra for t in combinations(tet, 3)
        }
        boundary_triangles = tuple(t for t in triangles if t in bdry_tri_set)
        interior_triangles = tuple(t for t in triangles if t not in bdry_tri_set)

        # Build local link adjacency around every triangle across interior tetrahedra.
        tri_interior_tets: dict[Triangle, list[Tetrahedron]] = {t: [] for t in triangles}
        for tet in interior_tetrahedra:
            for tri in combinations(tet, 3):
                tri_interior_tets[cast(Triangle, tri)].append(tet)

        hinge_cycles: dict[Triangle, tuple[int, ...]] = {}
        for h in interior_triangles:
            inc_simplices = sorted(tri_to_simplices[h])
            if len(inc_simplices) < 3:
                raise ValueError(
                    f"interior triangle {h} has only {len(inc_simplices)} incident simplices; "
                    "expected a cycle of length >= 3"
                )
            local_adj: dict[int, list[int]] = {s: [] for s in inc_simplices}
            for tet in tri_interior_tets[h]:
                a, b = tet_to_simplices[tet]
                local_adj[a].append(b)
                local_adj[b].append(a)
            for s in inc_simplices:
                if len(local_adj[s]) != 2:
                    raise ValueError(
                        f"interior triangle {h} link vertex {s} has degree {len(local_adj[s])}; "
                        "expected degree 2"
                    )
            start = inc_simplices[0]
            first_next = min(local_adj[start])
            cycle = [start, first_next]
            prev = start
            cur = first_next
            while True:
                n0, n1 = local_adj[cur]
                nxt = n1 if n0 == prev else n0
                if nxt == start:
                    break
                if nxt in cycle:
                    raise ValueError(f"interior triangle {h} link is not a simple cycle")
                cycle.append(nxt)
                prev, cur = cur, nxt
            if len(cycle) != len(inc_simplices):
                raise ValueError(
                    f"interior triangle {h} link is disconnected: cycle visits {len(cycle)} "
                    f"of {len(inc_simplices)} incident simplices"
                )
            hinge_cycles[h] = tuple(cycle)

        hinge_to_simplices = dict(hinge_cycles)

        boundary_triangle_simplices: dict[Triangle, tuple[int, ...]] = {}
        for b_tri in boundary_triangles:
            inc_simplices = sorted(tri_to_simplices[b_tri])
            local_adj_b: dict[int, list[int]] = {s: [] for s in inc_simplices}
            for tet in tri_interior_tets[b_tri]:
                s_a, s_b = tet_to_simplices[tet]
                local_adj_b[s_a].append(s_b)
                local_adj_b[s_b].append(s_a)
            for s in inc_simplices:
                if len(local_adj_b[s]) > 2:
                    raise ValueError(f"boundary triangle {b_tri} link has branch degree > 2")
            if len(inc_simplices) == 1:
                if local_adj_b[inc_simplices[0]]:
                    raise ValueError(f"boundary triangle {b_tri} single simplex cannot self-loop")
                boundary_triangle_simplices[b_tri] = (inc_simplices[0],)
                continue
            endpoints = [s for s in inc_simplices if len(local_adj_b[s]) == 1]
            if len(endpoints) != 2 or any(len(local_adj_b[s]) == 0 for s in inc_simplices):
                raise ValueError(
                    f"boundary triangle {b_tri} link must form a single simple path, "
                    f"found endpoints={endpoints}"
                )
            start = endpoints[0]
            end = endpoints[1]
            path = [start]
            prev = -1
            cur = start
            while cur != end:
                candidates = [nbr for nbr in local_adj_b[cur] if nbr != prev]
                if len(candidates) != 1 or candidates[0] in path:
                    raise ValueError(f"boundary triangle {b_tri} link is not a single simple path")
                nxt = candidates[0]
                path.append(nxt)
                prev, cur = cur, nxt
            if len(path) != len(inc_simplices):
                raise ValueError(
                    f"boundary triangle {b_tri} link is disconnected: path visits {len(path)} "
                    f"of {len(inc_simplices)} incident simplices"
                )
            boundary_triangle_simplices[b_tri] = tuple(path)

        interior_tri_set = set(interior_triangles)
        simplex_to_hinges = tuple(
            tuple(
                tri
                for tri in sorted(
                    cast(Triangle, t)
                    for t in combinations(simplex, 3)
                    if cast(Triangle, t) in interior_tri_set
                )
            )
            for simplex in normalized
        )

        edge_to_hinges: dict[Edge, tuple[Triangle, ...]] = {
            e: tuple(h for h in interior_triangles if e[0] in h and e[1] in h)
            for e in interior_edges
        }

        object.__setattr__(self, "_vertices", vertices)
        object.__setattr__(self, "_vertex_index", vertex_index)
        object.__setattr__(self, "_boundary_vertices", boundary_vertices)
        object.__setattr__(self, "_interior_vertices", interior_vertices)
        object.__setattr__(self, "_edges", edges)
        object.__setattr__(self, "_boundary_edges", boundary_edges)
        object.__setattr__(self, "_interior_edges", interior_edges)
        object.__setattr__(self, "_triangles", triangles)
        object.__setattr__(self, "_boundary_triangles", boundary_triangles)
        object.__setattr__(self, "_interior_triangles", interior_triangles)
        object.__setattr__(self, "_tetrahedra", tetrahedra)
        object.__setattr__(self, "_boundary_tetrahedra", boundary_tetrahedra)
        object.__setattr__(self, "_interior_tetrahedra", interior_tetrahedra)
        object.__setattr__(self, "_dual_edges", dual_edges)
        object.__setattr__(self, "_dual_edge_tetrahedra", dual_edge_tetrahedra)
        object.__setattr__(self, "_hinge_cycles", hinge_cycles)
        object.__setattr__(self, "_hinge_to_simplices", hinge_to_simplices)
        object.__setattr__(self, "_boundary_triangle_simplices", boundary_triangle_simplices)
        object.__setattr__(self, "_simplex_to_hinges", simplex_to_hinges)
        object.__setattr__(self, "_edge_to_hinges", edge_to_hinges)

    @property
    def vertices(self) -> tuple[int, ...]:
        return self._vertices

    @property
    def vertex_index(self) -> Mapping[int, int]:
        return MappingProxyType(self._vertex_index)

    @property
    def boundary_vertices(self) -> tuple[int, ...]:
        return self._boundary_vertices

    @property
    def interior_vertices(self) -> tuple[int, ...]:
        return self._interior_vertices

    @property
    def edges(self) -> tuple[Edge, ...]:
        return self._edges

    @property
    def boundary_edges(self) -> tuple[Edge, ...]:
        return self._boundary_edges

    @property
    def interior_edges(self) -> tuple[Edge, ...]:
        return self._interior_edges

    @property
    def triangles(self) -> tuple[Triangle, ...]:
        return self._triangles

    @property
    def boundary_triangles(self) -> tuple[Triangle, ...]:
        return self._boundary_triangles

    @property
    def interior_triangles(self) -> tuple[Triangle, ...]:
        return self._interior_triangles

    @property
    def tetrahedra(self) -> tuple[Tetrahedron, ...]:
        return self._tetrahedra

    @property
    def boundary_tetrahedra(self) -> tuple[Tetrahedron, ...]:
        return self._boundary_tetrahedra

    @property
    def interior_tetrahedra(self) -> tuple[Tetrahedron, ...]:
        return self._interior_tetrahedra

    @property
    def dual_edges(self) -> tuple[tuple[int, int], ...]:
        return self._dual_edges

    @property
    def dual_edge_tetrahedra(self) -> Mapping[tuple[int, int], Tetrahedron]:
        return MappingProxyType(self._dual_edge_tetrahedra)

    @property
    def hinge_cycles(self) -> Mapping[Triangle, tuple[int, ...]]:
        return MappingProxyType(self._hinge_cycles)

    @property
    def hinge_to_simplices(self) -> Mapping[Triangle, tuple[int, ...]]:
        return MappingProxyType(self._hinge_to_simplices)

    @property
    def boundary_triangle_simplices(self) -> Mapping[Triangle, tuple[int, ...]]:
        return MappingProxyType(self._boundary_triangle_simplices)

    @property
    def simplex_to_hinges(self) -> tuple[tuple[Triangle, ...], ...]:
        return self._simplex_to_hinges

    @property
    def edge_to_hinges(self) -> Mapping[Edge, tuple[Triangle, ...]]:
        return MappingProxyType(self._edge_to_hinges)

    def coords_array(self, coords: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Validate and return a finite ``(len(vertices), 4)`` coordinate array copy."""
        try:
            arr = np.array(coords, dtype=float, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("coordinates must convert to a finite float array") from exc
        expected_shape = (len(self._vertices), 4)
        if arr.shape != expected_shape or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"coordinates must be finite with shape {expected_shape}, got {arr.shape}"
            )
        return arr

    def flat_edge_squares(
        self,
        coords: Sequence[Sequence[float]] | np.ndarray,
        kappa: float,
    ) -> dict[Edge, float]:
        """Signed squared edge lengths ``dx^T g_kappa dx`` with ``g_kappa = diag(-kappa, -1, -1, -1)``."""
        k_val = _validate_finite_kappa(kappa)
        arr = self.coords_array(coords)
        v_idx = self._vertex_index
        out: dict[Edge, float] = {}
        for u, v in self._edges:
            dx = arr[v_idx[u]] - arr[v_idx[v]]
            out[(u, v)] = float(-k_val * (dx[0] * dx[0]) - np.dot(dx[1:], dx[1:]))
        return out

    def flat_interior_edge_squares(
        self,
        coords: Sequence[Sequence[float]] | np.ndarray,
        kappa: float,
    ) -> np.ndarray:
        """Signed squared edge lengths along ``self.interior_edges``."""
        squares = self.flat_edge_squares(coords, kappa)
        return np.array([squares[e] for e in self._interior_edges], dtype=float)

    def flat_clock_squares(
        self,
        coords: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Clock differences squared ``(c_0(u) - c_0(v))^2`` along ``self.interior_edges``."""
        arr = self.coords_array(coords)
        v_idx = self._vertex_index
        return np.array(
            [
                float((arr[v_idx[u], 0] - arr[v_idx[v], 0]) ** 2)
                for u, v in self._interior_edges
            ],
            dtype=float,
        )

    def edge_squares_from_interior(
        self,
        reference_coords: Sequence[Sequence[float]] | np.ndarray,
        interior_values: Sequence[float] | np.ndarray,
        kappa: float,
        *,
        is_carroll_q: bool = False,
    ) -> dict[Edge, float]:
        """Combine boundary edge squares from ``reference_coords`` with interior edge data."""
        k_val = _validate_finite_kappa(kappa)
        ref = self.coords_array(reference_coords)
        vals = np.asarray(interior_values, dtype=float)
        if vals.shape != (len(self._interior_edges),) or not np.all(np.isfinite(vals)):
            raise ValueError(
                f"interior_values must be finite with shape ({len(self._interior_edges)},), "
                f"got {vals.shape}"
            )
        out = self.flat_edge_squares(ref, k_val)
        v_idx = self._vertex_index
        if is_carroll_q:
            for idx, (u, v) in enumerate(self._interior_edges):
                dx = ref[v_idx[u]] - ref[v_idx[v]]
                s0 = -float(np.dot(dx[1:], dx[1:]))
                out[(u, v)] = s0 - k_val * float(vals[idx])
        else:
            for idx, e in enumerate(self._interior_edges):
                out[e] = float(vals[idx])
        return out

    def vertex_displacement_jacobian(
        self,
        coords: Sequence[Sequence[float]] | np.ndarray,
        kappa: float,
    ) -> np.ndarray:
        """Jacobian ``ds_e / dx_w^mu`` of shape ``(len(interior_edges), 4 * len(interior_vertices))``."""
        k_val = _validate_finite_kappa(kappa)
        arr = self.coords_array(coords)
        v_idx = self._vertex_index
        int_v_idx = {w: idx for idx, w in enumerate(self._interior_vertices)}
        g_diag = np.array([-k_val, -1.0, -1.0, -1.0], dtype=float)
        jac = np.zeros((len(self._interior_edges), 4 * len(self._interior_vertices)), dtype=float)
        for row, (u, v) in enumerate(self._interior_edges):
            dx = arr[v_idx[u]] - arr[v_idx[v]]
            grad_u = 2.0 * g_diag * dx
            if u in int_v_idx:
                col = 4 * int_v_idx[u]
                jac[row, col : col + 4] = grad_u
            if v in int_v_idx:
                col = 4 * int_v_idx[v]
                jac[row, col : col + 4] = -grad_u
        return jac

    def carroll_displacement_jacobian(
        self,
        coords: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Carroll ``q``-sector gauge Jacobian for ``(delta c_0, delta_1 x_sp)`` shifts."""
        arr = self.coords_array(coords)
        v_idx = self._vertex_index
        int_v_idx = {w: idx for idx, w in enumerate(self._interior_vertices)}
        jac = np.zeros((len(self._interior_edges), 4 * len(self._interior_vertices)), dtype=float)
        for row, (u, v) in enumerate(self._interior_edges):
            dx = arr[v_idx[u]] - arr[v_idx[v]]
            grad_u = 2.0 * dx
            if u in int_v_idx:
                col = 4 * int_v_idx[u]
                jac[row, col : col + 4] = grad_u
            if v in int_v_idx:
                col = 4 * int_v_idx[v]
                jac[row, col : col + 4] = -grad_u
        return jac

    def pachner_move_one_to_five(
        self,
        simplex_index: int,
        new_vertex: int | None = None,
    ) -> SimplicialFourComplex:
        """Apply a ``1-to-5`` Pachner stellar subdivision to ``self.simplices[simplex_index]``."""
        idx = _normalize_int(simplex_index, context="simplex_index")
        n_sim = len(self.simplices)
        if idx < 0:
            idx += n_sim
        if not 0 <= idx < n_sim:
            raise ValueError(f"simplex_index {simplex_index} out of range for {n_sim} simplices")
        v_new = (
            max(self._vertices) + 1
            if new_vertex is None
            else _normalize_int(new_vertex, context="new_vertex")
        )
        if v_new in self._vertex_index:
            raise ValueError(f"new_vertex {v_new} already exists in the complex")
        parent = self.simplices[idx]
        children = tuple(
            _normalize_four_simplex([*(parent[j] for j in range(5) if j != k), v_new])
            for k in range(5)
        )
        new_simplices = self.simplices[:idx] + children + self.simplices[idx + 1 :]
        return SimplicialFourComplex(
            new_simplices,
            name=f"1-to-{len(new_simplices)}" if self.name.startswith("1-to-") else self.name,
        )


# ---------------------------------------------------------------------------
# Complex factories
# ---------------------------------------------------------------------------


def one_to_five_complex() -> SimplicialFourComplex:
    """Standard 1-to-5 Pachner complex on vertices ``0..5`` with interior vertex ``5``."""
    parent = SimplicialFourComplex(((0, 1, 2, 3, 4),), name="1-to-1")
    return parent.pachner_move_one_to_five(0, new_vertex=5)


def pachner_two_to_four_complex() -> SimplicialFourComplex:
    """Standard 2-to-4 Pachner complex on vertices ``0..5`` sharing interior edge ``(4, 5)``."""
    return SimplicialFourComplex(
        simplices=(
            (0, 1, 2, 4, 5),
            (0, 1, 3, 4, 5),
            (0, 2, 3, 4, 5),
            (1, 2, 3, 4, 5),
        ),
        name="2-to-4",
    )


def nested_subdivision_complex(subdivide_sequence: Sequence[int] = (0,)) -> SimplicialFourComplex:
    """Subdivide selected base simplices of ``one_to_five_complex()`` via 1-to-5 moves."""
    indices = [_normalize_int(i, context="subdivide_sequence") for i in subdivide_sequence]
    if len(set(indices)) != len(indices):
        raise ValueError("subdivide_sequence must not contain duplicate indices")
    if any(not 0 <= i < 5 for i in indices):
        raise ValueError("subdivide_sequence indices must lie in range(5)")
    base = one_to_five_complex()
    targets = [base.simplices[i] for i in indices]
    current = base
    for target in targets:
        cur_idx = current.simplices.index(target)
        current = current.pachner_move_one_to_five(cur_idx)
    return SimplicialFourComplex(current.simplices, name=f"1-to-{len(current.simplices)}")


def refinement_ladder() -> tuple[SimplicialFourComplex, SimplicialFourComplex, SimplicialFourComplex]:
    """Return ``(1-to-5, 1-to-9, 1-to-13)`` sharing outer boundary vertices ``0..4``."""
    return (
        one_to_five_complex(),
        nested_subdivision_complex((0,)),
        nested_subdivision_complex((0, 1)),
    )


# ---------------------------------------------------------------------------
# Reference flat coordinate constructors
# ---------------------------------------------------------------------------


def regular_one_to_five_coordinates(
    edge_length: float = 1.0,
    barycentric: Sequence[float] | None = None,
) -> np.ndarray:
    """Flat Euclidean coordinates for ``one_to_five_complex()`` matching ``bulk_regge``."""
    outer = regular_bulk_boundary(edge_length)
    weights = (
        np.full(5, 0.2, dtype=float)
        if barycentric is None
        else np.asarray(barycentric, dtype=float)
    )
    if (
        weights.shape != (5,)
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
        or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0)
    ):
        raise ValueError("five strictly positive barycentric weights must sum to one")
    center = (weights @ outer)[None, :]
    return np.vstack([outer, center])


def asymmetric_one_to_five_coordinates() -> np.ndarray:
    """Deterministic asymmetric flat Euclidean 1-to-5 coordinates breaking ``S_5`` symmetry."""
    outer = regular_bulk_boundary(1.0)
    perturbation = np.array(
        [
            [0.06, -0.03, 0.04, -0.02],
            [-0.04, 0.07, -0.02, 0.03],
            [0.02, -0.05, 0.08, -0.04],
            [-0.05, 0.02, -0.06, 0.07],
            [0.01, -0.01, -0.04, -0.04],
        ],
        dtype=float,
    )
    outer = outer + perturbation
    outer = outer - outer.mean(axis=0)
    weights = np.array([0.14, 0.17, 0.20, 0.23, 0.26], dtype=float)
    center = (weights @ outer)[None, :]
    return np.vstack([outer, center])


def euclidean_nested_coordinates(
    complex: SimplicialFourComplex,
    *,
    asymmetric: bool = True,
) -> np.ndarray:
    """Well-shaped flat Euclidean coordinates for ``1-to-5`` and nested ``1-to-5`` subdivisions.

    The outer simplex is that of ``asymmetric_one_to_five_coordinates`` (or the
    regular unit simplex), and each subdivision vertex sits at a strictly
    interior barycentric point of its parent. The weight of parent vertex ``p``
    is proportional to the number of final simplices inside the child opposite
    ``p`` (so all final simplices have comparable volumes), times the shape
    weights ``(0.14, 0.17, 0.20, 0.23, 0.26)`` rolled by the subdivision index
    (uniform when ``asymmetric`` is false). On ``one_to_five_complex()`` with
    ``asymmetric=True`` this reproduces ``asymmetric_one_to_five_coordinates()``.
    Unlike ``carroll_connected_coordinates``, the clock direction is not
    compressed, so the simplices stay well-shaped in Euclidean signature
    along the refinement ladder.
    """
    peeled = _peel_nested_one_to_five(complex)
    if peeled is None:
        raise ValueError(f"complex {complex.name!r} is not a nested 1-to-5 subdivision")
    base, steps = peeled
    outer = (
        asymmetric_one_to_five_coordinates()[:5]
        if asymmetric
        else regular_one_to_five_coordinates()[:5]
    )
    v_idx = complex.vertex_index
    coords = np.zeros((len(complex.vertices), 4), dtype=float)
    for loc_i, v in enumerate(base):
        coords[v_idx[v]] = outer[loc_i]
    subdivided = {frozenset(parent): v_new for v_new, parent in steps}

    def _final_count(simplex: frozenset[int]) -> int:
        v_sub = subdivided.get(simplex)
        if v_sub is None:
            return 1
        return sum(_final_count((simplex - {p}) | {v_sub}) for p in simplex)

    base_weights = np.array([0.14, 0.17, 0.20, 0.23, 0.26], dtype=float)
    for step_idx, (v_new, parent) in enumerate(steps):
        parent_pts = np.vstack([coords[v_idx[u]] for u in parent])
        # The child opposite parent vertex p has volume fraction w_p; weight it
        # by the number of final simplices it will contain (volume balance).
        counts = np.array(
            [_final_count((frozenset(parent) - {p}) | {v_new}) for p in parent], dtype=float
        )
        shape = np.roll(base_weights, step_idx) if asymmetric else np.full(5, 0.2)
        weights = counts * shape
        coords[v_idx[v_new]] = (weights / float(weights.sum())) @ parent_pts
    return coords


def _unit_carroll_outer_simplex(asymmetric: bool) -> np.ndarray:
    # Radon weights r summing to 0 with all |r_i| and |r_i - r_j| well-separated
    # keep every outer and interior facet strictly non-vertical at kappa = 0.
    r = np.array([-2.0, -1.0, 0.5, 1.0, 1.5], dtype=float)
    r = r / float(np.linalg.norm(r))
    u1 = np.ones(5, dtype=float) / float(np.sqrt(5.0))
    q_mat, _ = np.linalg.qr(np.column_stack([u1, r, np.eye(5, dtype=float)[:, :3]]))
    x_sp = q_mat[:, 2:] * 3.5
    outer = np.column_stack([r, x_sp])
    if asymmetric:
        outer = outer + np.array(
            [
                [0.05, 0.09, -0.06, 0.04],
                [-0.04, -0.07, 0.08, -0.05],
                [0.03, 0.05, 0.07, 0.06],
                [-0.06, 0.08, -0.04, -0.07],
                [0.02, -0.15, -0.05, 0.02],
            ],
            dtype=float,
        )
    return outer


def _choose_carroll_barycentric(
    parent_pts: np.ndarray,
    *,
    prefer_uniform: bool,
) -> np.ndarray:
    candidates: list[np.ndarray] = []
    if prefer_uniform:
        candidates.append(np.full(5, 0.2, dtype=float))
    for base in (
        (0.14, 0.17, 0.20, 0.23, 0.26),
        (0.26, 0.23, 0.20, 0.17, 0.14),
        (0.11, 0.16, 0.21, 0.24, 0.28),
    ):
        candidates.append(np.array(base, dtype=float))
    for i in range(5):
        w = np.full(5, 0.12, dtype=float)
        w[i] = 0.52
        candidates.append(w)
    for i, j in combinations(range(5), 2):
        rem = [k for k in range(5) if k not in (i, j)]
        ww = np.zeros(5, dtype=float)
        ww[i], ww[j] = 0.31, 0.33
        ww[rem[0]], ww[rem[1]], ww[rem[2]] = 0.09, 0.12, 0.15
        candidates.append(ww)

    def _max_slope_unit(w: np.ndarray) -> float | None:
        pts6 = np.vstack([parent_pts, (w @ parent_pts)[None, :]])
        max_w = 0.0
        for k in range(5):
            child = [j for j in range(5) if j != k] + [5]
            cpts = pts6[child]
            sv4 = np.linalg.svd(cpts[1:] - cpts[0], compute_uv=False)
            if float(sv4[-1]) <= 1e-10 * float(sv4[0]):
                return None
            for f in combinations(child, 4):
                fpts = pts6[list(f)]
                fe = fpts[1:] - fpts[0]
                sv3 = np.linalg.svd(fe[:, 1:], compute_uv=False)
                if float(sv3[-1]) <= 1e-10 * float(sv3[0]):
                    return None
                wb = np.linalg.solve(fe[:, 1:], -fe[:, 0])
                max_w = max(max_w, float(np.linalg.norm(wb)))
        return max_w

    if prefer_uniform:
        uniform_mw = _max_slope_unit(candidates[0])
        if uniform_mw is not None and uniform_mw < 3.0:
            return candidates[0]

    best_w: np.ndarray | None = None
    best_mw = float("inf")
    for w in candidates:
        mw = _max_slope_unit(w)
        if mw is not None and mw < best_mw:
            best_mw = mw
            best_w = w
    if best_w is None:
        raise ValueError("failed to find nondegenerate Carroll barycentric placement")
    return best_w


def _peel_nested_one_to_five(
    cpx: SimplicialFourComplex,
) -> tuple[FourSimplex, list[tuple[int, FourSimplex]]] | None:
    sim_set = set(cpx.simplices)
    interior_set = set(cpx.interior_vertices)
    steps: list[tuple[int, FourSimplex]] = []
    while len(sim_set) > 1:
        v_to_sims: dict[int, list[FourSimplex]] = {}
        for s in sim_set:
            for v in s:
                if v in interior_set:
                    v_to_sims.setdefault(v, []).append(s)
        peelable: list[tuple[int, FourSimplex, list[FourSimplex]]] = []
        for v, incident in v_to_sims.items():
            if len(incident) != 5:
                continue
            union_verts = sorted({u for s in incident for u in s})
            if len(union_verts) != 6 or v not in union_verts:
                continue
            parent_verts = tuple(u for u in union_verts if u != v)
            if len(parent_verts) != 5:
                continue
            parent = cast(FourSimplex, parent_verts)
            expected_children = {
                _normalize_four_simplex([*(parent[j] for j in range(5) if j != k), v])
                for k in range(5)
            }
            if set(incident) == expected_children:
                peelable.append((v, parent, incident))
        if not peelable:
            return None
        # Peel highest vertex label first so refinement ladders stay nested identically.
        peelable.sort(key=lambda item: item[0], reverse=True)
        v_peel, parent_peel, inc_peel = peelable[0]
        for s in inc_peel:
            sim_set.remove(s)
        sim_set.add(parent_peel)
        steps.append((v_peel, parent_peel))
    base = next(iter(sim_set))
    steps.reverse()
    return base, steps


def carroll_connected_coordinates(
    complex: SimplicialFourComplex,
    *,
    clock_scale: float = 0.25,
    asymmetric: bool = True,
) -> np.ndarray:
    """Flat Carroll-connected coordinates with all facets strictly spacelike across ``kappa in [-1, 1]``."""
    if isinstance(clock_scale, bool):
        raise TypeError("clock_scale must be a finite positive float")
    c_scale = float(clock_scale)
    if not np.isfinite(c_scale) or c_scale <= 0.0:
        raise ValueError(f"clock_scale must be finite and positive, got {clock_scale!r}")

    n_verts = len(complex.vertices)
    v_idx = complex.vertex_index
    coords = np.zeros((n_verts, 4), dtype=float)

    peeled = _peel_nested_one_to_five(complex)
    if peeled is not None:
        base, steps = peeled
        outer = _unit_carroll_outer_simplex(asymmetric)
        for loc_i, v in enumerate(base):
            coords[v_idx[v]] = outer[loc_i]
        for step_idx, (v_new, parent) in enumerate(steps):
            parent_pts = np.vstack([coords[v_idx[u]] for u in parent])
            prefer_uniform = (not asymmetric) and (step_idx == 0)
            w = _choose_carroll_barycentric(parent_pts, prefer_uniform=prefer_uniform)
            coords[v_idx[v_new]] = w @ parent_pts
        coords[:, 0] *= c_scale
        return coords

    # 2-to-4 (with arbitrary vertex relabeling)
    if (
        len(complex.simplices) == 4
        and len(complex.vertices) == 6
        and len(complex.interior_edges) == 1
    ):
        e_u, e_v = complex.interior_edges[0]
        outer_four = tuple(v for v in complex.vertices if v not in (e_u, e_v))
        expected_2to4 = {
            _normalize_four_simplex([*tri, e_u, e_v]) for tri in combinations(outer_four, 3)
        }
        if set(complex.simplices) == expected_2to4:
            scale = 3.0
            v03 = scale * np.array(
                [
                    [0.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, -1.0, -1.0],
                    [0.0, -1.0, 1.0, -1.0],
                    [0.0, -1.0, -1.0, 1.0],
                ],
                dtype=float,
            )
            d_sp = scale * np.array([0.09, 0.21, 0.35], dtype=float)
            v4 = np.array([0.5, *d_sp], dtype=float)
            v5 = np.array([-0.5, *(-d_sp)], dtype=float)
            raw6 = np.vstack([v03, v4, v5])
            if asymmetric:
                raw6 = raw6 + np.array(
                    [
                        [0.04, 0.07, -0.05, 0.03],
                        [-0.05, -0.06, 0.08, -0.04],
                        [0.03, 0.05, 0.06, -0.07],
                        [-0.02, -0.06, -0.09, 0.08],
                        [0.06, 0.04, -0.03, 0.05],
                        [-0.04, -0.03, 0.05, -0.02],
                    ],
                    dtype=float,
                )
            ordered = (*outer_four, e_u, e_v)
            for loc_i, v in enumerate(ordered):
                coords[v_idx[v]] = raw6[loc_i]
            coords[:, 0] *= c_scale
            return coords

    # Two glued four-simplices sharing one interior tetrahedron
    if len(complex.simplices) == 2 and len(complex.interior_tetrahedra) == 1:
        shared = complex.interior_tetrahedra[0]
        s0, s1 = complex.simplices
        apex0 = next(v for v in s0 if v not in shared)
        apex1 = next(v for v in s1 if v not in shared)
        outer = _unit_carroll_outer_simplex(asymmetric)
        for loc_i, v in enumerate(shared):
            coords[v_idx[v]] = outer[loc_i]
        coords[v_idx[apex0]] = outer[4]
        centroid_shared = np.mean(outer[:4], axis=0)
        coords[v_idx[apex1]] = 2.0 * centroid_shared - outer[4]
        if asymmetric:
            coords[v_idx[apex1]] += np.array([0.07, 0.11, -0.09, 0.05], dtype=float)
        coords[:, 0] *= c_scale
        return coords

    raise ValueError(
        f"carroll_connected_coordinates does not support topology {complex.name!r} "
        f"({len(complex.simplices)} simplices, {len(complex.vertices)} vertices)"
    )


def mixed_causal_lorentzian_coordinates(kind: str = "1-to-5") -> np.ndarray:
    """Reference Lorentzian (``kappa = -1.0``) coordinates with mixed causal hinges and tets."""
    if kind == "1-to-5":
        outer = np.array(
            [
                [0.0, 1.2, 1.2, 1.2],
                [0.1, 1.2, -1.2, -1.2],
                [-0.1, -1.2, 1.2, -1.2],
                [0.05, -1.2, -1.2, 1.2],
                [2.2, 0.18, -0.14, 0.11],
            ],
            dtype=float,
        )
        weights = np.array([0.21, 0.19, 0.22, 0.18, 0.20], dtype=float)
        return np.vstack([outer, (weights @ outer)[None, :]])
    if kind == "2-to-4":
        return np.array(
            [
                [0.0, 1.2, 1.2, 1.2],
                [0.05, 1.2, -1.2, -1.2],
                [-0.04, -1.2, 1.2, -1.2],
                [0.03, -1.2, -1.2, 1.2],
                [0.42, 0.07, 0.11, 0.14],
                [-0.40, -0.05, -0.09, -0.12],
            ],
            dtype=float,
        )
    raise ValueError(f"unsupported mixed_causal_lorentzian_coordinates kind {kind!r}; expected '1-to-5' or '2-to-4'")
