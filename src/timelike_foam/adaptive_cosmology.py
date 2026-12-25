"""Closed effective spin foam universe whose spatial triangulation is refined as it evolves.

Level 0 is the 600-cell. Each further level splits every tetrahedron into eight
and moves the new vertices onto the round three-sphere. Space only changes size:
a slice is the unit triangulation scaled by a, and a is the radius of the round
sphere with the same three-volume at every level.

Between slices a1 and a2 every vertex moves along a strut of the same Lorentzian
length m. This makes the blocks flat and their shared faces agree. A step is described by
q = m^2/(a2 - a1)^2, which may be negative while all trapezoids stay timelike.
Level 0 is exactly the shell model of effective_cosmology.py.

Matter is dust, spread by volume over the blocks, or a cosmological constant.
See docs/ADAPTIVE_COSMOLOGY.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import pairwise, permutations, product
from math import asin, pi, sqrt
from typing import Any

import numpy as np
from scipy.optimize import brentq

from .effective_cosmology import _taper

SPHERE_VOLUME = 2 * pi**2
_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# _OPPOSITE[k] holds the two vertices off edge k, whose opposite faces meet at it.
_OPPOSITE = ((2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1))


def _cell_600() -> tuple[np.ndarray, np.ndarray]:
    """Vertices on the unit sphere and tetrahedra of the 600-cell."""
    golden = (1 + sqrt(5)) / 2
    points = [np.array(p) / 2 for p in product((-1.0, 1.0), repeat=4)]
    points += [sign * np.eye(4)[i] for i in range(4) for sign in (-1.0, 1.0)]
    for order in permutations(range(4)):
        if np.linalg.det(np.eye(4)[list(order)]) > 0:
            for signs in product((-1.0, 1.0), repeat=3):
                values = np.array([golden * signs[0], signs[1], signs[2] / golden, 0.0]) / 2
                points.append(values[list(order)])
    vertices = np.array(points)
    near = np.abs(vertices @ vertices.T - golden / 2) < 1e-9
    cells = []
    for i in range(len(vertices)):
        for j in np.flatnonzero(near[i, i:]) + i:
            for k in np.flatnonzero((near[i] & near[j])[j:]) + j:
                cells += [(i, j, k, n) for n in np.flatnonzero((near[i] & near[j] & near[k])[k:]) + k]
    return vertices, np.array(cells)


def _split(vertices: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split every tetrahedron into eight, cutting the inner octahedron along its shortest diagonal."""
    pairs = np.sort(cells[:, _EDGES].reshape(-1, 2), axis=1)
    edges, where = np.unique(pairs, axis=0, return_inverse=True)
    middle = vertices[edges].sum(axis=1)
    middle /= np.linalg.norm(middle, axis=1, keepdims=True)
    new = where.reshape(-1, 6) + len(vertices)
    vertices = np.vstack([vertices, middle])
    v0, v1, v2, v3 = cells.T
    m01, m02, m03, m12, m13, m23 = new.T
    corners = [(v0, m01, m02, m03), (v1, m01, m12, m13), (v2, m02, m12, m23), (v3, m03, m13, m23)]
    # Each option: a diagonal, then the other four midpoints in cyclic order.
    options = [
        (m01, m23, (m02, m12, m13, m03)),
        (m02, m13, (m01, m12, m23, m03)),
        (m03, m12, (m01, m02, m23, m13)),
    ]
    lengths = np.array([np.linalg.norm(vertices[a] - vertices[b], axis=1) for a, b, _ in options])
    choice = np.argmin(np.round(lengths, 10), axis=0)
    inner = []
    for k in range(4):
        blocks = [np.stack([a, b, ring[k], ring[(k + 1) % 4]]) for a, b, ring in options]
        inner.append(np.choose(choice, blocks).T)
    return vertices, np.vstack([np.stack(c, axis=1) for c in corners] + inner)


@dataclass(frozen=True)
class RefinedSphere:
    """Unit-volume-radius triangulation of S^3, stored by distinct tetrahedron shape."""

    level: int
    cells: int
    edges: int
    edge_length: np.ndarray  # distinct edge lengths
    edge_count: np.ndarray
    cell_count: np.ndarray  # number of tetrahedra of each shape
    share: np.ndarray  # part of the total volume held by all tetrahedra of each shape
    sides: np.ndarray  # shape x 6 edge lengths
    circumradius: np.ndarray
    cosine: np.ndarray  # shape x 6 products of the unit face normals meeting at each edge
    face_area: np.ndarray  # shape x 4
    face_distance: np.ndarray  # shape x 4 signed distances from the circumcentre

    @property
    def mean_edge(self) -> float:
        """Mean edge length on a slice with a = 1."""
        return float(self.edge_length @ self.edge_count / self.edges)

    @property
    def q_min(self) -> float:
        """Lower end of q, where the trapezoid on the shortest edge becomes null."""
        return -float(self.edge_length.min()) ** 2 / 4


@cache
def _mesh(level: int) -> tuple[np.ndarray, np.ndarray]:
    return _cell_600() if level == 0 else _split(*_mesh(level - 1))


@cache
def refined_sphere(level: int) -> RefinedSphere:
    """The 600-cell (level 0) after ``level`` rounds of splitting, with 600 * 8**level tetrahedra."""
    if level < 0:
        raise ValueError("level must not be negative")
    vertices, cells = _mesh(level)
    corner = vertices[cells]
    volume = np.sqrt(np.linalg.det(np.einsum("tik,tjk->tij", corner[:, 1:] - corner[:, :1], corner[:, 1:] - corner[:, :1])))
    scale = (SPHERE_VOLUME * 6 / volume.sum()) ** (1 / 3)
    sides = scale * np.stack([np.linalg.norm(corner[:, i] - corner[:, j], axis=1) for i, j in _EDGES], axis=1)

    pairs = np.unique(np.sort(cells[:, _EDGES].reshape(-1, 2), axis=1), axis=0)
    lengths = scale * np.linalg.norm(vertices[pairs[:, 0]] - vertices[pairs[:, 1]], axis=1)
    edge_length, edge_count = np.unique(np.round(lengths, 10), return_counts=True)

    # One representative per shape: the vertex order with the largest list of sides.
    best = np.round(sides, 10)
    for order in permutations(range(4)):
        index = [_EDGES.index((min(order[i], order[j]), max(order[i], order[j]))) for i, j in _EDGES]
        other = np.round(sides[:, index], 10)
        differs = other != best
        first = np.argmax(differs, axis=1)
        rows = np.arange(len(best))
        larger = differs.any(axis=1) & (other[rows, first] > best[rows, first])
        best[larger] = other[larger]
    shapes, cell_count = np.unique(best, axis=0, return_counts=True)

    square = np.zeros((len(shapes), 4, 4))
    for k, (i, j) in enumerate(_EDGES):
        square[:, i, j] = square[:, j, i] = shapes[:, k] ** 2
    gram = (square[:, 1:, :1] + square[:, :1, 1:] - square[:, 1:, 1:]) / 2
    basis = np.linalg.cholesky(gram)  # rows are the vertices 1, 2, 3 seen from vertex 0
    dual = np.linalg.inv(basis).transpose(0, 2, 1)  # rows are inward normals of faces 1, 2, 3
    normals = -np.concatenate([-dual.sum(axis=1, keepdims=True), dual], axis=1)
    size = np.linalg.norm(normals, axis=2)
    normals /= size[:, :, None]
    cell_volume = np.linalg.det(basis) / 6
    centre = np.linalg.solve(basis, (np.einsum("tii->ti", gram) / 2)[:, :, None])[:, :, 0]
    distance = np.einsum("tfk,tk->tf", normals, -centre)
    distance[:, 0] = np.einsum("tk,tk->t", normals[:, 0], basis[:, 0] - centre)
    share = cell_count * cell_volume
    return RefinedSphere(
        level=level,
        cells=len(cells),
        edges=len(pairs),
        edge_length=edge_length,
        edge_count=edge_count.astype(float),
        cell_count=cell_count.astype(float),
        share=share / share.sum(),
        sides=shapes,
        circumradius=np.linalg.norm(centre, axis=1),
        cosine=np.stack([np.einsum("tk,tk->t", normals[:, i], normals[:, j]) for i, j in _OPPOSITE], axis=1),
        face_area=3 * cell_volume[:, None] * size,
        face_distance=distance,
    )


def _tilt(sphere: RefinedSphere, q: np.ndarray) -> np.ndarray:
    """rho = D / sqrt(q + R^2) for every shape and face; axis 0 runs over q."""
    return sphere.face_distance / np.sqrt(q[:, None] + sphere.circumradius**2)[:, :, None]


def _curvature(sphere: RefinedSphere, q: np.ndarray, power: int, shift: float) -> np.ndarray:
    """Sum over edges of s * (deficit + shift) * (q + s^2/4)^(power/2)."""
    rho = _tilt(sphere, q)
    i, j = np.array(_OPPOSITE).T
    cosine = -(sphere.cosine - rho[:, :, i] * rho[:, :, j]) / np.sqrt((1 - rho[:, :, i] ** 2) * (1 - rho[:, :, j] ** 2))
    root = (q[:, None, None] + sphere.sides**2 / 4) ** (power / 2)
    bent = np.einsum("t,qtk->q", sphere.cell_count, sphere.sides * root * np.arccos(cosine))
    flat = (q[:, None] + sphere.edge_length**2 / 4) ** (power / 2) @ (sphere.edge_count * sphere.edge_length)
    return np.asarray((2 * pi + shift) * flat - bent)


def clock(sphere: RefinedSphere, q: Any) -> np.ndarray:
    """Dust proper time of a step divided by a2 - a1, averaged over the dust."""
    return np.asarray(np.sqrt(np.asarray(q, dtype=float)[..., None] + sphere.circumradius**2) @ sphere.share)


def timelike_area(sphere: RefinedSphere, a1: float, a2: float, q: Any) -> np.ndarray:
    """Total area of all trapezoids in a step."""
    q = np.asarray(q, dtype=float)
    root = np.sqrt(q[..., None] + sphere.edge_length**2 / 4)
    return np.asarray((a2 - a1) * (a1 + a2) / 2 * (root @ (sphere.edge_count * sphere.edge_length)))


def step_action(
    sphere: RefinedSphere, a1: float, a2: float, q: Any, *, mass: float = 0.0, lam: float = 0.0
) -> np.ndarray:
    """8 pi G S of one step, for a2 > a1 and an array of q."""
    q = np.atleast_1d(np.asarray(q, dtype=float))
    rho = _tilt(sphere, q)
    boost = np.einsum("t,tf,qtf->q", sphere.cell_count, sphere.face_area, np.arctanh(rho))
    mean, grow = (a1 + a2) / 2, a2 - a1
    source = mass + lam * SPHERE_VOLUME * mean * (a1 * a1 + a2 * a2) / 2
    return np.asarray(
        grow * mean * _curvature(sphere, q, 1, 0.0)
        - (a2 * a2 - a1 * a1) * boost
        - source * grow * clock(sphere, q)
    )


def energy(sphere: RefinedSphere, q: Any, shift: float = 0.0) -> np.ndarray:
    """E(q) with the height equation a * E(q) = source, where a is the mean of a1 and a2.

    The source is 8 pi G M for dust and Lambda * 2 pi^2 * a * mean(a^2) for a
    cosmological constant. In general relativity E = 6 pi^2 (1 + (da/dtau)^2).
    ``shift`` is added to every deficit.
    """
    q = np.atleast_1d(np.asarray(q, dtype=float))
    return np.asarray(_curvature(sphere, q, -1, shift) / (1 / np.sqrt(q[:, None] + sphere.circumradius**2) @ sphere.share))


def speed(sphere: RefinedSphere, q: Any) -> np.ndarray:
    """Expansion speed da/dtau in dust time."""
    return np.asarray(1 / clock(sphere, q))


def top_speed(sphere: RefinedSphere) -> float:
    """Speed at which the trapezoid on the shortest edge becomes null."""
    return float(speed(sphere, sphere.q_min))


def _solve_q(sphere: RefinedSphere, value: float, function: Any) -> float:
    """q at which a function of q that grows with the speed reaches ``value``."""

    def gap(y: float) -> float:
        return float(np.ravel(function(sphere, sphere.q_min + np.exp(y)))[0]) - value

    if not gap(20.0) < 0 < gap(-30.0):
        raise ValueError("no timelike solution")
    return sphere.q_min + float(np.exp(brentq(gap, -30.0, 20.0, xtol=1e-13)))


def q_from_speed(sphere: RefinedSphere, value: float) -> float:
    return _solve_q(sphere, value, speed)


def q_from_energy(sphere: RefinedSphere, value: float, shift: float = 0.0) -> float:
    return _solve_q(sphere, value, lambda s, q: energy(s, q, shift))


def rest_energy(sphere: RefinedSphere, shift: float = 0.0) -> float:
    """E of a universe at rest. It is 6 pi^2 in general relativity."""
    flat = float(sphere.edge_count @ sphere.edge_length)
    bent = float(sphere.cell_count @ (sphere.sides * np.arccos(-sphere.cosine)).sum(axis=1))
    return (2 * pi + shift) * flat - bent


def deficit_shift(sphere: RefinedSphere, spacing: str) -> float:
    """Smallest false shift of the deficits produced by a discrete total timelike area.

    ``total``: the total area changes in steps of l_P^2 at every level.
    ``trapezoid``: the mean trapezoid area changes in steps of l_P^2 / 720 at
    every level, so the step of the total grows with the number of edges. Single
    trapezoids on a refined mesh change at different rates and get no spectrum.
    Both are the published spacing on the 600-cell.
    """
    if spacing not in ("total", "trapezoid"):
        raise ValueError(f"unknown area spacing: {spacing}")
    return 2 * pi if spacing == "total" else 2 * pi * 720 / sphere.edges


def alias_onset(sphere: RefinedSphere, spacing: str) -> tuple[float, float]:
    """Speed da/dtau of the true solution when the first false one appears, and E there.

    A dust universe with 8 pi G M = 6 pi^2 r has size a = 6 pi^2 r / E there. With
    a cosmological constant, Lambda a^2 = E / (2 pi^2).
    """
    onset = rest_energy(sphere, deficit_shift(sphere, spacing))
    return float(speed(sphere, q_from_energy(sphere, onset))), onset


def solution_speed(sphere: RefinedSphere, value: float, spacing: str = "total", winding: int = 0) -> float | None:
    """Speed at which E = value when every deficit is lowered by winding * shift.

    ``value`` is the source over a. Winding 0 is the true solution and the others are
    false solutions of the discrete sum: slower than the true one when negative, faster when
    positive. None if there is no timelike solution.
    """
    shift = deficit_shift(sphere, spacing)
    try:
        return float(speed(sphere, q_from_energy(sphere, value, -winding * shift)))
    except ValueError:
        return None


def momentum(sphere: RefinedSphere, q: float) -> float:
    """Momentum, dS/da2 at fixed dust time, over a on a classical solution. General relativity gives -12 pi^2 da/dtau."""
    row = np.array([q])
    boost = np.einsum("t,tf,qtf->q", sphere.cell_count, sphere.face_area, np.arctanh(_tilt(sphere, row)))
    return float((_curvature(sphere, row, 1, 0.0) - 2 * boost - energy(sphere, row) * clock(sphere, row))[0])


@dataclass(frozen=True)
class HistoryPoint:
    size: float  # a over the largest radius (dust) or Lambda^(1/2) a
    level: int
    speed: float  # da/dtau
    relativity: float  # the same in general relativity

    @property
    def ratio(self) -> float:
        return self.speed / self.relativity


def evolve(sizes: Any, *, matter: str, limit: float | None = None, levels: int = 3) -> list[HistoryPoint]:
    """Speed at each size in the limit of short steps, with dust or with Lambda.

    With ``limit`` every size uses the coarsest level on which the mean edge
    grows at a speed of at most ``limit`` (light: about 2). Without it
    the 600-cell is kept. The matter content never changes at a switch.

    A level that has no expanding solution at a size, because the universe turns
    around earlier there, is never selected. ValueError if no level is left.
    """
    if matter not in ("dust", "lambda"):
        raise ValueError(f"unknown matter: {matter}")
    out = []
    for size in np.atleast_1d(np.asarray(sizes, dtype=float)):
        value = 6 * pi**2 / size if matter == "dust" else SPHERE_VOLUME * size**2
        square = value / (6 * pi**2) - 1
        if square <= 0:
            raise ValueError("general relativity has no expanding solution at this size")
        for level in range(levels + 1 if limit is not None else 1):
            sphere = refined_sphere(level)
            if value <= rest_energy(sphere):
                if limit is None:
                    raise ValueError(f"the 600-cell has no expanding solution at size {size}")
                continue
            v = float(speed(sphere, q_from_energy(sphere, value)))
            if limit is None or v * sphere.mean_edge <= limit:
                out.append(HistoryPoint(float(size), level, v, sqrt(square)))
                break
        else:
            raise ValueError(f"no level up to {levels} expands within the limit at size {size}")
    return out


def time_ratio(size: float, end: float, *, limit: float | None = None, levels: int = 3, points: int = 64) -> float:
    """Dust time from ``size`` to ``end``, over the time in general relativity.

    The speed jumps where the level changes, so each level is integrated separately
    with ``points`` nodes. ``end`` must lie below the turning point of the 600-cell.
    """
    if not 0 < size < end < 6 * pi**2 / rest_energy(refined_sphere(0)):
        raise ValueError("need 0 < size < end below the turning point of the 600-cell")
    cuts = [size, end]
    if limit is not None:
        for level in range(levels):
            sphere = refined_sphere(level)
            if limit < top_speed(sphere) * sphere.mean_edge:
                q = q_from_speed(sphere, limit / sphere.mean_edge)
                cuts.append(6 * pi**2 / float(energy(sphere, q)[0]))
    cuts = sorted(c for c in cuts if size <= c <= end)
    nodes, weights = np.polynomial.legendre.leggauss(points)
    lattice = 0.0
    for low, high in pairwise(cuts):
        path = evolve(low + (high - low) * (nodes + 1) / 2, matter="dust", limit=limit, levels=levels)
        lattice += (high - low) / 2 * float(weights @ np.array([1 / p.speed for p in path]))

    def exact(x: float) -> float:
        return asin(sqrt(x)) - sqrt(x * (1 - x))

    return lattice / (exact(end) - exact(size))


def dust_step_sum(
    sphere: RefinedSphere,
    a1: float,
    a2: float,
    eps: float,
    spacing: str,
    *,
    cutoff: float,
    refine: int = 1,
    window: tuple[float, float] | None = None,
    weight: Callable[[np.ndarray], np.ndarray] | None = None,
) -> complex:
    """One step of a dust universe summed over the discrete total timelike area.

    Lengths are in units of the largest radius in general relativity, and
    eps = l_P^2 in these units. The measure is sqrt((a1 + a2)/tau) dtau, the
    height measure of effective_cosmology.py. ``refine`` divides the area
    spacing, and large values give the Regge integral. Terms are switched off
    smoothly between 0.4 cutoff and cutoff, counted in area steps. ``window``
    also switches off steps with speeds da/dtau between its two values.
    ``weight`` multiplies the terms by a function of the number of area steps.
    """
    if not (0 <= a1 < a2 and eps > 0 and cutoff > 0 and refine >= 1):
        raise ValueError("need 0 <= a1 < a2, and eps, cutoff and refine positive")
    gap = eps * 2 * pi / deficit_shift(sphere, spacing) / refine
    start = int(timelike_area(sphere, a1, a2, sphere.q_min) / gap) + 1
    n = np.arange(start, int(np.ceil(cutoff * refine)) + 1)
    grow, scale = a2 - a1, (a2 * a2 - a1 * a1) / 2
    wanted = n * gap / scale
    lines = sphere.edge_count * sphere.edge_length
    lowest = sphere.q_min * (1 - 1e-14)
    # Newton in the squared area, which is nearly linear in q.
    q = np.maximum((wanted / lines.sum()) ** 2 - sphere.edge_length.min() ** 2 / 4, lowest)
    for _ in range(60):
        root = np.sqrt(q[:, None] + sphere.edge_length**2 / 4)
        area, slope = root @ lines, (1 / root) @ lines / 2
        change = (wanted**2 - area**2) / (2 * area * slope)
        q = np.maximum(q + change, (q + lowest) / 2)
        if np.all(np.abs(change) < 1e-13 * (q - 2 * sphere.q_min)):
            break
    else:
        raise ArithmeticError("the area could not be inverted")
    time = grow * clock(sphere, q)
    slope = (1 / np.sqrt(q[:, None] + sphere.edge_length**2 / 4)) @ lines / 2
    d_time = grow * (1 / np.sqrt(q[:, None] + sphere.circumradius**2)) @ sphere.share / 2 / (scale * slope) * gap
    total = 0j
    for part in np.array_split(np.arange(len(n)), len(n) * len(sphere.share) // 200000 + 1):
        phase = step_action(sphere, a1, a2, q[part], mass=6 * pi**2) / eps
        density = np.sqrt((a1 + a2) / time[part]) * d_time[part] * _taper(n[part] / refine, 0.4 * cutoff, cutoff)
        if window is not None:
            density = density * _taper(grow / time[part], *window)
        if weight is not None:
            density = density * weight(n[part] / refine)
        total += complex((density * np.exp(1j * phase)).sum())
    return total
