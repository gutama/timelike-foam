"""SU(2) recoupling and K5 tensor-network primitives for EPRL vertices."""

from __future__ import annotations

import itertools
from functools import lru_cache
from math import factorial, sqrt
from typing import Mapping, Sequence

import numpy as np


K5_NODES = (0, 1, 2, 3, 4)
K5_EDGES = tuple(itertools.combinations(K5_NODES, 2))
K5_NODE_EDGES = {
    node: tuple(edge for edge in K5_EDGES if node in edge) for node in K5_NODES
}
K5_TREE = ((0, 1), (0, 2), (0, 3), (0, 4))
K5_CHORDS = tuple(edge for edge in K5_EDGES if edge not in K5_TREE)


def validate_spin(spin: float) -> None:
    if spin < 0 or abs(2.0 * spin - round(2.0 * spin)) > 1e-10:
        raise ValueError(f"spin must be a nonnegative half-integer, got {spin}")


def magnetic_values(spin: float) -> tuple[float, ...]:
    validate_spin(spin)
    doubled = int(round(2.0 * spin))
    return tuple(value / 2.0 for value in range(-doubled, doubled + 1, 2))


def triangle_admissible(left: float, right: float, total: float) -> bool:
    for spin in (left, right, total):
        validate_spin(spin)
    return bool(
        left + right >= total - 1e-12
        and left + total >= right - 1e-12
        and right + total >= left - 1e-12
        and abs(left + right + total - round(left + right + total)) < 1e-10
    )


@lru_cache(maxsize=None)
def wigner_3j(
    j1: float,
    j2: float,
    j3: float,
    m1: float,
    m2: float,
    m3: float,
) -> float:
    """Racah formula in the Condon-Shortley convention."""

    if (
        abs(m1) > j1 + 1e-12
        or abs(m2) > j2 + 1e-12
        or abs(m3) > j3 + 1e-12
        or abs(m1 + m2 + m3) > 1e-10
        or not triangle_admissible(j1, j2, j3)
    ):
        return 0.0
    prefactor = sqrt(
        factorial(round(j1 + j2 - j3))
        * factorial(round(j1 - j2 + j3))
        * factorial(round(-j1 + j2 + j3))
        / factorial(round(j1 + j2 + j3 + 1.0))
    )
    prefactor *= sqrt(
        factorial(round(j1 + m1))
        * factorial(round(j1 - m1))
        * factorial(round(j2 + m2))
        * factorial(round(j2 - m2))
        * factorial(round(j3 + m3))
        * factorial(round(j3 - m3))
    )
    lower = max(0, round(j2 - j3 - m1), round(j1 - j3 + m2))
    upper = min(round(j1 + j2 - j3), round(j1 - m1), round(j2 + m2))
    series = 0.0
    for index in range(lower, upper + 1):
        denominator = (
            factorial(index)
            * factorial(round(j1 + j2 - j3 - index))
            * factorial(round(j1 - m1 - index))
            * factorial(round(j2 + m2 - index))
            * factorial(round(j3 - j2 + m1 + index))
            * factorial(round(j3 - j1 - m2 + index))
        )
        series += (-1) ** index / denominator
    return float((-1) ** round(j1 - j2 - m3) * prefactor * series)


def clebsch_gordan(
    j1: float,
    m1: float,
    j2: float,
    m2: float,
    total: float,
    magnetic: float,
) -> float:
    if abs(m1 + m2 - magnetic) > 1e-10:
        return 0.0
    return float(
        (-1) ** round(j1 - j2 + magnetic)
        * sqrt(2.0 * total + 1.0)
        * wigner_3j(j1, j2, total, m1, m2, -magnetic)
    )


def admissible_intertwiners(spins: Sequence[float]) -> tuple[float, ...]:
    if len(spins) != 4:
        raise ValueError("a four-valent intertwiner requires four spins")
    j1, j2, j3, j4 = (float(value) for value in spins)
    lower = max(abs(j1 - j2), abs(j3 - j4))
    upper = min(j1 + j2, j3 + j4)
    return tuple(
        doubled / 2.0
        for doubled in range(int(round(2 * lower)), int(round(2 * upper)) + 1, 2)
        if triangle_admissible(j1, j2, doubled / 2.0)
        and triangle_admissible(j3, j4, doubled / 2.0)
    )


@lru_cache(maxsize=None)
def four_valent_intertwiner(
    spins: tuple[float, float, float, float],
    channel: float,
    magnetic: tuple[float, float, float, float],
) -> float:
    """Normalized invariant in the ``(12)(34)`` recoupling channel."""

    if channel not in admissible_intertwiners(spins):
        return 0.0
    j1, j2, j3, j4 = spins
    m1, m2, m3, m4 = magnetic
    total = 0.0
    for intermediate_m in magnetic_values(channel):
        total += (
            clebsch_gordan(j1, m1, j2, m2, channel, intermediate_m)
            * clebsch_gordan(j3, m3, j4, m4, channel, -intermediate_m)
            * (-1) ** round(channel - intermediate_m)
            / sqrt(2.0 * channel + 1.0)
        )
    return float(total)


def _orientation_sign(node: int, edge: tuple[int, int]) -> float:
    return 1.0 if node == edge[0] else -1.0


def validate_k5_boundary(
    spins: Mapping[tuple[int, int], float],
    intertwiners: Mapping[int, float],
) -> None:
    if set(spins) != set(K5_EDGES):
        raise ValueError("K5 boundary spins must label all ten canonical edges")
    if set(intertwiners) != set(K5_NODES):
        raise ValueError("K5 boundary intertwiners must label all five nodes")
    for spin in spins.values():
        validate_spin(spin)
    for node in K5_NODES:
        legs = tuple(spins[edge] for edge in K5_NODE_EDGES[node])
        if intertwiners[node] not in admissible_intertwiners(legs):
            raise ValueError(
                f"intertwiner {intertwiners[node]} is inadmissible at node {node}"
            )


def fifteen_j_bruteforce(
    spins: Mapping[tuple[int, int], float],
    intertwiners: Mapping[int, float],
) -> float:
    """K5 spin-network evaluation by all ten magnetic sums."""

    validate_k5_boundary(spins, intertwiners)
    total = 0.0
    for values in itertools.product(*(magnetic_values(spins[e]) for e in K5_EDGES)):
        magnetic = dict(zip(K5_EDGES, values, strict=True))
        phase = np.prod(
            [(-1) ** round(spins[edge] - magnetic[edge]) for edge in K5_EDGES]
        )
        term = float(phase)
        for node in K5_NODES:
            edges = K5_NODE_EDGES[node]
            legs = tuple(spins[edge] for edge in edges)
            mlegs = tuple(_orientation_sign(node, edge) * magnetic[edge] for edge in edges)
            term *= four_valent_intertwiner(legs, intertwiners[node], mlegs)
            if term == 0.0:
                break
        total += term
    return float(total)


def fifteen_j(
    spins: Mapping[tuple[int, int], float],
    intertwiners: Mapping[int, float],
) -> float:
    """Cycle-space K5 contraction with six independent magnetic indices."""

    validate_k5_boundary(spins, intertwiners)
    total = 0.0
    for values in itertools.product(*(magnetic_values(spins[e]) for e in K5_CHORDS)):
        magnetic = dict(zip(K5_CHORDS, values, strict=True))
        valid = True
        for node in (1, 2, 3, 4):
            value = sum(
                _orientation_sign(node, edge) * magnetic[edge]
                for edge in K5_CHORDS
                if node in edge
            )
            tree_edge = (0, node)
            if abs(value) > spins[tree_edge] + 1e-10:
                valid = False
                break
            magnetic[tree_edge] = value
        if not valid:
            continue
        phase = np.prod(
            [(-1) ** round(spins[edge] - magnetic[edge]) for edge in K5_EDGES]
        )
        term = float(phase)
        for node in K5_NODES:
            edges = K5_NODE_EDGES[node]
            legs = tuple(spins[edge] for edge in edges)
            mlegs = tuple(_orientation_sign(node, edge) * magnetic[edge] for edge in edges)
            term *= four_valent_intertwiner(legs, intertwiners[node], mlegs)
            if term == 0.0:
                break
        total += term
    return float(total)


def contract_k5_tensors(
    tensor_0: np.ndarray,
    tensor_1: np.ndarray,
    tensor_2: np.ndarray,
    tensor_3: np.ndarray,
    tensor_4: np.ndarray,
) -> complex:
    """Contract five rank-four node tensors in the canonical K5 edge order."""

    tensors = tuple(np.asarray(tensor, dtype=complex) for tensor in (
        tensor_0, tensor_1, tensor_2, tensor_3, tensor_4
    ))
    if any(tensor.ndim != 4 for tensor in tensors):
        raise ValueError("each K5 node tensor must have rank four")
    # T0[abcd] T1[aefg] T2[behi] T3[cfhj] T4[dgij]
    pair = np.einsum("abcd,aefg->bcdefg", tensors[0], tensors[1])
    triple = np.einsum("bcdefg,behi->cdfghi", pair, tensors[2])
    quadruple = np.einsum("cdfghi,cfhj->dgij", triple, tensors[3])
    return complex(np.einsum("dgij,dgij->", quadruple, tensors[4]))

