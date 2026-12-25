"""Spread of single face areas allowed by the gluing term on one step of a closed universe.

Each frustum between two slices is a tetrahedron times an interval. It is cut
into four 4-simplices by a global order of the vertices, so every timelike
trapezoid becomes two timelike triangles with their own area quanta. The
gluing term of effective_spin_foam.py then lets the areas depart from a common
length geometry.

Dust is either placed on the vertices or spread through the cells as free
particles, see ``path_lengths``. Both ways the homogeneous step solves the
length-Regge equations of every strut and diagonal, not only their sum. Expanding
at that solution for small alpha * gamma gives, for areas a in units of l_P^2,

- a winding k of the area labels costs exp(-2 pi^2 alpha gamma v.G.v), where G
  is the pseudo-inverse of the gluing Hessian K and v is k after the edges have
  responded, so that v does no work on them;
- a solution with effective deficits w costs exp(-alpha gamma w.G.w / 2). For dust
  on the vertices its size depends on how the dust reads strut lengths off the
  4-simplices. A free particle inside a cell leaves no such choice.

All constants are quoted per alpha * gamma * (mean trapezoid triangle area).
See docs/GLUING_SPREAD.md and docs/DUST_COUPLING.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, permutations
from math import acos, pi, sqrt
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq

from .adaptive_cosmology import _cell_600
from .effective_refinement import _dihedral_jacobian
from .effective_spin_foam import EffectiveSpinFoam, _q_and_jacobian, tetrahedron_shape
from .simplicial_complex import SimplicialFourComplex

_CORNERS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / sqrt(8)
_TRIANGLES = tuple(combinations(range(5), 3))


def ordered_600_cell(seed: int | None = None) -> np.ndarray:
    """Tetrahedra of the 600-cell with ordered vertices.

    Without a seed the order follows the five disjoint 24-cells. Every
    tetrahedron meets four of them, so its order is unambiguous. A seed gives a random order instead.
    """
    vertices, cells = _cell_600()
    if seed is not None:
        return np.asarray(np.sort(np.random.default_rng(seed).permutation(120)[cells], axis=1))
    # The cosets q * (binary tetrahedral group) are the 24-cells. The first 24 vertices are that group.
    colour = np.full(120, -1)
    for k in range(5):
        w, x, y, z = vertices[int(np.argmin(colour >= 0))]
        left = np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])
        colour[np.argmax(vertices @ (left @ vertices[:24].T), axis=0)] = k
    if any(len(set(c)) != 4 for c in colour[cells]):
        raise ArithmeticError("the 24-cells do not colour the 600-cell")
    rank = np.argsort(np.argsort(colour, kind="stable"), kind="stable")
    return np.asarray(np.sort(rank[cells], axis=1))


def frustum_edge_squares(l1: float, l2: float, height: float) -> np.ndarray:
    """Signed edge squares (timelike positive) among bottom vertices 0-3 and top vertices 4-7."""
    points = np.vstack([np.c_[np.zeros(4), l1 * _CORNERS], np.c_[np.full(4, height), l2 * _CORNERS]])
    gap = points[:, None] - points[None]
    return np.asarray(gap[:, :, 0] ** 2 - (gap[:, :, 1:] ** 2).sum(axis=2))


def slab_simplices(cells: np.ndarray, vertices: int) -> list[tuple[int, ...]]:
    """Four simplices per tetrahedron; vertex i of the later slice is i + vertices."""
    return [
        (*(int(x) for x in cell[: j + 1]), *(int(x) + vertices for x in cell[j:])) for cell in cells for j in range(4)
    ]


@dataclass(frozen=True)
class _Block:
    """One of the four simplex shapes, differentiated in its ten areas."""

    area: np.ndarray
    sign: np.ndarray
    angles: np.ndarray  # d theta / d a
    to_edges: np.ndarray  # d s / d a
    bends: np.ndarray  # second derivatives of the ten edge squares s in the areas
    shapes: dict[tuple[int, ...], np.ndarray]  # d p / d a of each facet over 2 Sigma, at alpha gamma = 1


def _blocks(l1: float, l2: float, height: float) -> list[_Block]:
    squares = frustum_edge_squares(l1, l2, height)
    cplx = SimplicialFourComplex(tuple(slab_simplices(np.arange(4)[None], 4)))  # type: ignore[arg-type]
    model = EffectiveSpinFoam(cplx, {e: float(squares[e]) for e in cplx.edges})
    out = []
    for sigma in slab_simplices(np.arange(4)[None], 4):
        number = cplx.simplices.index(sigma)  # type: ignore[arg-type]
        topo, s = model._topos[number], model._ref_s[number]
        q, jac = _q_and_jacobian(topo, s)
        sign, area = np.sign(q), np.sqrt(np.abs(q))
        to_edges = np.linalg.solve(jac, np.diag(2 * sign * area))
        # Differentiating Q(s(a)) = +-a^2 twice gives the second derivatives of the edge squares.
        inverse = np.linalg.inv(jac)
        second = np.array([_q_and_jacobian(topo, e)[1] for e in np.eye(10)])  # d jac / d s_e
        curved = np.einsum("ekf,ea,fb->kab", second, to_edges, to_edges)
        bends = np.einsum("ek,kab->eab", inverse, [np.diag(2 * x) for x in np.diag(sign)] - curved)
        shapes: dict[tuple[int, ...], np.ndarray] = {}
        for facet in combinations(range(5), 4):
            tet = [sigma[i] for i in facet]
            step = 0.1 * float(np.max(np.abs(s)))
            # The shape entries are quadratic in s, so central differences are exact.
            columns = []
            for move in step * np.eye(10):
                ends = [tetrahedron_shape(dict(zip(topo.edges, x, strict=True)), tet)[0] for x in (s + move, s - move)]
                columns.append((ends[0] - ends[1]) / (2 * step))
            width = 2.25 * tetrahedron_shape(dict(zip(topo.edges, s, strict=True)), tet)[1]
            shapes[facet] = np.array(columns).T @ to_edges / sqrt(4 * width)
        out.append(
            _Block(
                area,
                sign,
                _dihedral_jacobian(model, number) @ to_edges,
                to_edges,
                bends,
                shapes,
            )
        )
    return out


def path_lengths(squares: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Proper times of free particles through a frustum, with first and second derivatives.

    ``points`` are barycentric rows. A particle goes from a point of the lower tetrahedron to the same
    point of the upper one, on the path of stationary proper time through the four simplices.
    The simplices need not agree on their common tetrahedra: a crossing point is the
    point with the same barycentric coordinates on both sides. The derivatives are in the 40 edge squares,
    ten for each simplex, at the flat frustum with edge squares ``squares``.
    """
    labels = [[*range(j + 1), *range(j + 4, 8)] for j in range(4)]
    # Flat coordinates up to a linear map: vertices 0-3 and 7 span simplex 3 and fix all others.
    gram = (squares[:, :1] + squares[:1] - squares) / 2
    values, axes = np.linalg.eigh(gram)
    keep = np.argsort(np.abs(values))[-4:]
    place = np.c_[axes[:, keep] * np.sqrt(np.abs(values[keep])), np.ones(8)]
    first, second = np.triu_indices(5, 1)
    free = np.vstack([np.eye(3), -np.ones(3)])  # moves of a crossing point, barycentric
    times, slopes = np.zeros(len(points)), np.zeros((len(points), 40))
    bends = np.zeros((len(points), 40, 40))
    for n, point in enumerate(points):
        start, end = point @ place[:4], point @ place[4:]
        path = np.zeros((5, 8))  # start, crossings and end in the barycentric coordinates of the 8 vertices
        path[0, :4], path[4, 4:] = point, point
        for k, j in enumerate((3, 2, 1)):
            here, move = np.linalg.solve(place[labels[j]].T, np.c_[start, end - start]).T
            path[k + 1, labels[j]] = here - here[j] / move[j] * move
            path[k + 1, j] = 0.0
        mixed, inner = np.zeros((40, 9)), np.zeros((9, 9))
        for k, j in enumerate((3, 2, 1, 0)):
            step = (path[k + 1] - path[k])[labels[j]]
            s = squares[np.ix_(labels[j], labels[j])]
            time = sqrt(-(step @ s @ step) / 2)
            pair = -step[first] * step[second]
            own = slice(10 * j, 10 * j + 10)
            times[n] += time
            slopes[n, own] = pair / (2 * time)
            bends[n, own, own] -= np.outer(pair, pair) / (4 * time**3)
            lift = np.zeros((8, 9))  # how the step moves with the three crossing points
            for m, sign in ((k, 1.0), (k - 1, -1.0)):
                if 0 <= m < 3:
                    lift[[*range(3 - m), *range(7 - m, 8)], 3 * m : 3 * m + 3] = sign * free
            lift = lift[labels[j]]
            pull = -(s @ step) @ lift
            turn = -(lift[first] * step[second, None] + step[first, None] * lift[second])
            mixed[own] += turn / (2 * time) - np.outer(pair, pull) / (4 * time**3)
            inner += -(lift.T @ s @ lift) / (2 * time) - np.outer(pull, pull) / (4 * time**3)
        bends[n] -= mixed @ np.linalg.solve(inner, mixed.T)
    return times, slopes, bends


def even_dust(order: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights for dust spread evenly over a cell, symmetric under its 24 symmetries."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    points, shares = [], []
    for x, u in zip(nodes, weights, strict=True):
        for y, v in zip(nodes, weights, strict=True):
            for z, w in zip(nodes, weights, strict=True):
                corner = (
                    x,
                    (1 - x) * y,
                    (1 - x) * (1 - y) * z,
                    (1 - x) * (1 - y) * (1 - z),
                )
                points += list(permutations(corner))
                shares += [6 * u * v * w * (1 - x) ** 2 * (1 - y) / 24] * 24
    return np.array(points), np.array(shares)


CENTRE_DUST = (np.full((1, 4), 0.25), np.ones(1))


class GluedSlab:
    """Quadratic expansion of one step at a homogeneous solution with dust.

    ``dust`` gives barycentric points in a cell and weights that add to one, for
    particles that follow ``path_lengths``. The weights must respect the symmetries of the
    tetrahedron. Without it the dust sits on the vertices, and every strut
    averages its length equally over its simplices.

    ``winding`` lowers every timelike deficit by 2 pi * winding, and the dust
    mass is the one for which the step solves the shifted equations. Winding -1 is the
    slow false solution of the discrete sum. ``mass`` False leaves the dust
    out, which is not a solution and serves to test against ``area_gaussian``.
    """

    def __init__(
        self,
        cells: np.ndarray,
        l1: float,
        l2: float,
        height: float,
        *,
        winding: int = 0,
        mass: bool = True,
        dust: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        blocks = _blocks(l1, l2, height)
        squares = frustum_edge_squares(l1, l2, height)
        nv = int(cells.max()) + 1
        sides = {tuple(sorted(e)) for c in cells for e in combinations(c.tolist(), 2)}
        tilt = (l2 - l1) / height
        valence = 6 * len(cells) / len(sides)
        self.deficit = 2 * pi - valence * acos((8 + tilt**2) / (24 - tilt**2))
        shifted = self.deficit - 2 * pi * winding
        if dust is None and squares[0, 4] <= 0:
            raise ValueError("the struts are not timelike")
        # Mass times this rate balances the equation for the height. A frustum rises by sqrt(1 - tilt^2 / 8).
        force = len(sides) * shifted * (l1 + l2) / 2 / sqrt(1 - tilt**2 / 8)
        self._force, self._squares, self._blocks_used, self._tilt = (
            force,
            squares,
            blocks,
            tilt,
        )
        carriers = nv if dust is None else len(cells)
        points, shares = (np.eye(4)[:1], np.ones(1)) if dust is None else dust
        speeds = tilt**2 * ((points @ _CORNERS) ** 2).sum(axis=1)
        if np.any(speeds >= 1):
            raise ValueError("the dust paths are not timelike")
        self.mass = force / carriers / float(shares @ (1 / np.sqrt(1 - speeds))) if mass else 0.0

        simplices = slab_simplices(cells, nv)
        index: dict[tuple[int, ...], int] = {}
        for x in simplices:
            for t in combinations(x, 3):
                if t[0] < nv <= t[2]:
                    index.setdefault(t, len(index))
        self.triangles = list(index)
        n = len(index)
        self.area, self.sign = np.zeros(n), np.zeros(n)
        self.hessian, self.gluing = np.zeros((n, n)), np.zeros((n, n))
        pull = np.zeros(n)
        # Dust action in the areas of each frustum: gradients for the four simplices, and their second derivatives.
        slopes, bends = np.zeros((4, 10)), np.zeros((4, 10, 4, 10))
        if dust is None:
            strut = sqrt(max(squares[0, 4], 0.0))
            for j, block in enumerate(blocks):
                # The strut at corner j lies in simplex j only. Edge slot of (j, j + 4) in that simplex:
                slot = list(combinations(range(5), 2)).index((j, j + 1))
                share = self.mass * nv / len(cells) / 4  # equal shares of the simplices at a strut
                slopes[j] = share * block.to_edges[slot] / (2 * strut)
                bends[j, :, j] = share * (
                    block.bends[slot] / (2 * strut)
                    - np.outer(block.to_edges[slot], block.to_edges[slot]) / (4 * strut**3)
                )
        elif mass:
            _, first, second = path_lengths(squares, points)
            rate = self.mass * (shares @ first).reshape(4, 10)
            curve = self.mass * np.tensordot(shares, second, axes=1).reshape(4, 10, 4, 10)
            for j, block in enumerate(blocks):
                slopes[j] = rate[j] @ block.to_edges
                bends[j, :, j] = np.tensordot(rate[j], block.bends, axes=1)
                for k, other in enumerate(blocks):
                    bends[j, :, k] += block.to_edges.T @ curve[j, :, k] @ other.to_edges
        # Dust force if one simplex alone carried the strut, for each simplex at each strut.
        self._pulls: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        shared = np.bincount(cells.ravel(), minlength=nv)  # simplices at each strut
        facets: dict[tuple[int, ...], list[tuple[np.ndarray, np.ndarray]]] = {}
        places: list[tuple[np.ndarray, np.ndarray]] = []
        for number, x in enumerate(simplices):
            block = blocks[number % 4]
            keys = [tuple(x[i] for i in t) for t in _TRIANGLES]
            local = np.array([i for i, t in enumerate(keys) if t in index])
            glob = np.array([index[keys[i]] for i in local])
            self.area[glob], self.sign[glob] = block.area[local], block.sign[local]
            self.hessian[np.ix_(glob, glob)] += block.angles[np.ix_(local, local)]
            pull[glob] += slopes[number % 4, local]
            if dust is None:
                corner = x[number % 4]
                self._pulls.setdefault(corner, []).append((glob, shared[corner] * slopes[number % 4, local]))
            places.append((glob, local))
            for facet, slope in block.shapes.items():
                facets.setdefault(tuple(x[i] for i in facet), []).append((glob, slope[:, local]))
        for number, (glob, local) in enumerate(places):
            j, base = number % 4, number - number % 4
            for k in range(4):
                there, slots = places[base + k]
                self.hessian[np.ix_(glob, there)] -= bends[j, :, k][np.ix_(local, slots)]
        self.asymmetry = float(np.abs(self.hessian - self.hessian.T).max() / np.abs(self.hessian).max())
        self.hessian = (self.hessian + self.hessian.T) / 2
        for parts in facets.values():
            where = np.concatenate([g for g, _ in parts])
            jump = np.hstack([sign * slope for sign, (_, slope) in zip((1.0, -1.0), parts, strict=False)])
            np.add.at(self.gluing, np.ix_(where, where), 2 * jump.T @ jump)
        # The slanted triangles over spatial edges are timelike too when the step is tall enough.
        self.timelike = self.sign < 0
        self.trapezoid = np.array([len({v % nv for v in t}) == 2 for t in self.triangles])
        self.source = np.where(self.trapezoid, shifted, 0.0) - pull
        self._shifted, self._places, self._cells = shifted, places, len(cells)
        self.mean_area = float(self.area[self.trapezoid].mean())

        column: dict[tuple[int, ...], int] = {}
        for corners in self.triangles:
            for e in combinations(corners, 2):
                if e[0] < nv <= e[1]:
                    column.setdefault(e, len(column))
        self.edges = list(column)
        self.metric = np.zeros((n, len(column)))
        self.bending = np.zeros((len(column),) * 2)
        for r, corners in enumerate(self.triangles):
            pairs = list(combinations(corners, 2))
            s = np.array(
                [
                    squares[0, 4 if e[1] - e[0] == nv else 5] if e in column else -((l1 if e[1] < nv else l2) ** 2)
                    for e in pairs
                ]
            )
            first = (s.sum() - 2 * s) / 8
            second = self.sign[r] * (1 - 2 * np.eye(3)) / (16 * self.area[r]) - np.outer(first, first) / (
                4 * self.area[r] ** 3
            )
            for i, e in enumerate(pairs):
                if e in column:
                    self.metric[r, column[e]] = self.sign[r] * first[i] / (2 * self.area[r])
                    for k, f in enumerate(pairs):
                        if f in column:
                            self.bending[column[e], column[f]] += self.source[r] * second[i, k]

    @cached_property
    def _factor(self) -> Any:
        # The gluing Hessian vanishes exactly on the metric directions, so filling them
        # in leaves its inverse unchanged on their orthogonal complement.
        fill = self.metric @ self.metric.T
        return cho_factor(self.gluing + fill * np.trace(self.gluing) / np.trace(fill))

    def _cost(self, vectors: np.ndarray) -> np.ndarray:
        return np.asarray(np.einsum("ti,ti->i", vectors, cho_solve(self._factor, vectors)))

    def respond(self, windings: np.ndarray) -> np.ndarray:
        """Windings (columns) after the edges have adjusted to them at linear order.

        The deficits bend the metric surface, which leaves a small part along it.
        That part is removed with the weights 1/a^2 of effective_refinement.py.
        """
        regge = self.metric.T @ self.hessian @ self.metric + self.bending
        moved = np.linalg.solve(regge, self.metric.T @ windings)
        rest = windings - self.hessian @ (self.metric @ moved)
        weighted = self.metric / self.area[:, None] ** 2
        return np.asarray(rest - weighted @ np.linalg.solve(self.metric.T @ weighted, self.metric.T @ rest))

    def free_spread(self) -> np.ndarray:
        """s^2 of each timelike triangle when all other areas and edges adjust."""
        single = np.eye(len(self.area))[:, self.timelike]
        return self._cost(self.respond(single)) / self.mean_area

    def held_spread(self) -> np.ndarray:
        """s^2 of each timelike triangle when all other areas are held fixed."""
        return np.asarray(1 / np.diag(self.gluing)[self.timelike] / self.mean_area)

    def free_winding(self) -> np.ndarray:
        """Costs of the windings +1 (row 0) and -1 (row 1) with everything adjusting, over 2 pi^2 alpha gamma a.

        They are s^2 minus or plus the cross term with the phase already present.
        """
        moved = self.respond(np.eye(len(self.area))[:, self.timelike])
        cross = moved.T @ cho_solve(self._factor, self.source) / pi
        return np.asarray(self._cost(moved) - np.outer([1, -1], cross)) / self.mean_area

    def held_winding(self) -> np.ndarray:
        """The same with all other areas held fixed. The phase per step is then the source of that face."""
        return np.asarray(self.held_spread() * (1 - np.outer([1, -1], self.source[self.timelike]) / pi))

    def corrected_damping(self, alpha_gamma: float) -> float:
        """Estimate of D at finite alpha gamma, from the second derivatives of the action at fixed gluing form.

        The change of the gluing form with the areas enters at the same order and is left out. A
        large difference from ``damping`` signals a soft mode, where the small alpha gamma expansion fails.
        """
        full = self.gluing - 1j * alpha_gamma * self.hessian
        return float((self.source @ np.linalg.solve(full, self.source)).real) / 2 / self.mean_area

    def damping(self) -> float:
        """D in the damping exp(-D alpha gamma a) of this solution by the gluing term.

        The shifted deficits are the same on all trapezoid triangles and lie along the
        metric directions, so D comes entirely from the dust. See ``smallest_damping``.
        """
        scale = np.abs(self.metric).max() * abs(self._shifted)
        if np.abs(self.metric.T @ self.source).max() > 1e-9 * scale:
            raise ValueError("the damping needs a solution of the Regge equations")
        return float(self._cost(self.source[:, None])[0]) / 2 / self.mean_area

    def smallest_damping(self) -> float:
        """Smallest D over all real weights, summing to one, with which a strut averages its simplices.

        The weights change the dust action only away from the length geometries.
        """
        if not self._pulls:
            raise ValueError("only dust on the vertices has these weights")
        moves = []
        for parts in self._pulls.values():
            forces = np.zeros((len(parts), len(self.area)))
            for force_row, (glob, value) in zip(forces, parts, strict=True):
                force_row[glob] = value
            moves += list(forces[1:] - forces.mean(axis=0))
        # Every move is orthogonal to the metric directions, so this is a plain least-squares problem.
        basis = np.array(moves).T
        solved = cho_solve(self._factor, basis)
        normal, force = basis.T @ solved, solved.T @ self.source
        gain = force @ np.linalg.lstsq(normal, force, rcond=1e-10)[0]
        return float(self._cost(self.source[:, None])[0] - gain) / 2 / self.mean_area

    def damping_form(self, points: np.ndarray) -> np.ndarray:
        """Matrix F such that dust in shares x has the damping D = x.F.x.

        Row i of ``points`` stands for a particle at that point and its 24 images. The shares are those
        of the force on the struts and add to one, so any even mixture has x >= 0.
        """
        sources = np.zeros((len(self.area), len(points)))
        for i, point in enumerate(points):
            images = np.unique(np.array(list(permutations(point))), axis=0)
            rate = path_lengths(self._squares, images)[1].mean(axis=0).reshape(4, 10)
            mass = self._force / self._cells * sqrt(1 - self._tilt**2 * float(((point @ _CORNERS) ** 2).sum()))
            sources[self.trapezoid, i] = self._shifted
            for number, (glob, local) in enumerate(self._places):
                block = self._blocks_used[number % 4]
                sources[glob, i] -= mass * (rate[number % 4] @ block.to_edges)[local]
        return np.asarray(sources.T @ cho_solve(self._factor, sources)) / 2 / self.mean_area


def area_needed(costs: np.ndarray, change: float = 0.1) -> float:
    """alpha gamma a at which single windings with these costs have total weight ``change``."""
    if not np.min(costs) > 0:
        raise ValueError("a winding with no cost is never suppressed")

    def excess(y: float) -> float:
        return float(np.exp(-2 * pi**2 * np.exp(y) * costs).sum()) - change

    return float(np.exp(brentq(excess, -20, 40)))


def false_speed(over_onset: float) -> float:
    """dl/dh of the slow false solution on the 600-cell at a mean size ``over_onset`` < 1 times the onset.

    This is for dust at the cell centres, as in effective_dust_cosmology.py. See ``vertex_dust_size``.
    """
    if not 0 < over_onset < 1:
        raise ValueError("the false solution exists only below the onset size")

    def force(v: float) -> float:
        return (4 * pi - 5 * acos((8 + v * v) / (24 - v * v))) / sqrt(1 - v * v / 8)

    return float(brentq(lambda v: force(v) * over_onset - force(0.0), 0.0, sqrt(8) * (1 - 1e-12)))


def true_speed(over_onset: float) -> float:
    """dl/dh of the ordinary solution between the same slices with the same dust mass at the cell centres."""
    if not 0 < over_onset:
        raise ValueError("the size must be positive")
    onset = 4 * pi - 5 * acos(1 / 3)

    def excess(v: float) -> float:
        return (2 * pi - 5 * acos((8 + v * v) / (24 - v * v))) / sqrt(1 - v * v / 8) * over_onset - onset

    return float(brentq(excess, 0.0, sqrt(8) * (1 - 1e-12)))


def vertex_dust_size(speed: float) -> float:
    """Mean size over the onset of the false solution with this dl/dh when dust sits on the vertices.

    The proper time of a strut is shorter than the height, which reverses the
    trend: this false solution exists above the onset, not below it.
    """
    if not 0 <= speed < sqrt(8 / 3):
        raise ValueError("the struts are not timelike")

    def force(v: float) -> float:
        return (4 * pi - 5 * acos((8 + v * v) / (24 - v * v))) * sqrt((1 - 3 * v * v / 8) / (1 - v * v / 8))

    return force(0.0) / force(speed)
