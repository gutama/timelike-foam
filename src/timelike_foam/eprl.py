"""Finite-cutoff Lorentzian EPRL booster and four-simplex vertex.

The implementation uses principal-series labels ``(rho,k)=(gamma*j,j)`` and
the canonical SU(2) basis. Booster coefficients include the ``1/(4*pi)`` Haar
normalization and the Speziale phase used by ``sl2cfoam-next`` built with
``RHO_GJ``. One redundant ``SL(2,C)`` integration is gauge-fixed: node 0 carries
no booster, its four incident bulk spins are pinned to the boundary spins, and
the amplitude contains four ``B4`` boosters.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .conventions import EvidenceTier
from .recoupling import (
    K5_EDGES,
    K5_NODE_EDGES,
    K5_NODES,
    admissible_intertwiners,
    fifteen_j,
    four_valent_intertwiner,
    magnetic_values,
    validate_k5_boundary,
    validate_spin,
)


@dataclass(frozen=True)
class YGammaLabel:
    spin: float
    gamma: float
    rho: float
    k: float
    convention: str = "(rho,k)=(gamma*j,j)"
    evidence: EvidenceTier = EvidenceTier.EXACT


def y_gamma(spin: float, gamma: float) -> YGammaLabel:
    validate_spin(spin)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    return YGammaLabel(spin=spin, gamma=gamma, rho=gamma * spin, k=spin)


def area_spectrum(spin: float, gamma: float, planck_area: float = 1.0) -> float:
    validate_spin(spin)
    if gamma <= 0 or planck_area <= 0:
        raise ValueError("gamma and planck_area must be positive")
    return float(8.0 * np.pi * gamma * planck_area * np.sqrt(spin * (spin + 1.0)))


@dataclass(frozen=True)
class PrincipalSeriesGenerators:
    basis: tuple[tuple[float, float], ...]
    j1: np.ndarray
    j2: np.ndarray
    j3: np.ndarray
    k1: np.ndarray
    k2: np.ndarray
    k3: np.ndarray
    rho: float
    k: float
    j_max: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def principal_series_generators(
    k: float,
    rho: float,
    j_max: float,
) -> PrincipalSeriesGenerators:
    """Finite section of an ``SL(2,C)`` unitary principal-series irrep."""

    validate_spin(k)
    if j_max < k or abs(j_max - k - round(j_max - k)) > 1e-10:
        raise ValueError("j_max must equal k plus a nonnegative integer")
    spins = tuple(k + offset for offset in range(round(j_max - k) + 1))
    basis = tuple((spin, m) for spin in spins for m in magnetic_values(spin))
    index = {state: position for position, state in enumerate(basis)}
    dimension = len(basis)
    j3 = np.zeros((dimension, dimension), dtype=complex)
    j_plus = np.zeros_like(j3)
    k3 = np.zeros_like(j3)

    def ladder(spin: float) -> complex:
        if spin == 0:
            return 0.0j
        numerator = (spin**2 - k**2) * (spin**2 + rho**2)
        return 1j * np.sqrt(max(0.0, numerator / (4.0 * spin**2 - 1.0))) / spin

    def diagonal(spin: float) -> float:
        return 0.0 if spin == 0 else k * rho / (spin * (spin + 1.0))

    for (spin, magnetic), column in index.items():
        j3[column, column] = magnetic
        raised = (spin, magnetic + 1.0)
        if raised in index:
            j_plus[index[raised], column] = np.sqrt(
                (spin - magnetic) * (spin + magnetic + 1.0)
            )
        lower_spin = (spin - 1.0, magnetic)
        if lower_spin in index and abs(magnetic) <= spin - 1.0 + 1e-10:
            k3[index[lower_spin], column] += -np.sqrt(spin**2 - magnetic**2) * ladder(
                spin
            )
        upper_spin = (spin + 1.0, magnetic)
        if upper_spin in index:
            k3[index[upper_spin], column] += np.sqrt(
                (spin + 1.0) ** 2 - magnetic**2
            ) * ladder(spin + 1.0)
        k3[column, column] += -magnetic * diagonal(spin)

    j_minus = j_plus.conj().T
    k_plus = k3 @ j_plus - j_plus @ k3
    k_minus = j_minus @ k3 - k3 @ j_minus
    j1 = 0.5 * (j_plus + j_minus)
    j2 = (j_plus - j_minus) / (2j)
    k1 = 0.5 * (k_plus + k_minus)
    k2 = (k_plus - k_minus) / (2j)
    return PrincipalSeriesGenerators(
        basis=basis,
        j1=j1,
        j2=j2,
        j3=j3,
        k1=k1,
        k2=k2,
        k3=k3,
        rho=float(rho),
        k=float(k),
        j_max=float(j_max),
    )


def principal_series_residuals(
    generators: PrincipalSeriesGenerators,
) -> dict[str, float]:
    """Lorentz algebra and Casimir residuals away from the upper cutoff."""

    keep = [
        index
        for index, (spin, _) in enumerate(generators.basis)
        if spin <= generators.j_max - 1.0 + 1e-10
    ]
    if not keep:
        raise ValueError("j_max must include at least one interior spin shell")

    def sub(matrix: np.ndarray) -> np.ndarray:
        return matrix[np.ix_(keep, keep)]

    def commutator(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return left @ right - right @ left

    j1, j2, j3 = generators.j1, generators.j2, generators.j3
    k1, k2, k3 = generators.k1, generators.k2, generators.k3
    j_squared = j1 @ j1 + j2 @ j2 + j3 @ j3
    k_squared = k1 @ k1 + k2 @ k2 + k3 @ k3
    jk = j1 @ k1 + j2 @ k2 + j3 @ k3
    c1 = np.real(np.diag(sub(k_squared - j_squared)))
    c2 = np.real(np.diag(sub(jk)))
    expected_c1 = generators.rho**2 - generators.k**2 + 1.0
    expected_c2 = -generators.k * generators.rho
    return {
        "[K1,K2]+iJ3": float(np.max(np.abs(sub(commutator(k1, k2) + 1j * j3)))),
        "[K2,K3]+iJ1": float(np.max(np.abs(sub(commutator(k2, k3) + 1j * j1)))),
        "[K3,K1]+iJ2": float(np.max(np.abs(sub(commutator(k3, k1) + 1j * j2)))),
        "[J3,K1]-iK2": float(np.max(np.abs(sub(commutator(j3, k1) - 1j * k2)))),
        "K3-Hermitian": float(np.max(np.abs(sub(k3 - k3.conj().T)))),
        "C1-constant": float(np.ptp(c1)),
        "C1-value": float(abs(c1[0] - expected_c1)),
        "C2-constant": float(np.ptp(c2)),
        "C2-value": float(abs(c2[0] - expected_c2)),
    }


class PrincipalSeriesBoost:
    """Per-magnetic-index tridiagonal boost operator ``exp(-i r K3)``."""

    def __init__(self, k: float, rho: float, j_max: float):
        validate_spin(k)
        if j_max < k:
            raise ValueError("j_max must be at least k")
        self.k = float(k)
        self.rho = float(rho)
        self.j_max = float(j_max)
        spins = tuple(k + offset for offset in range(round(j_max - k) + 1))

        def ladder_magnitude(spin: float) -> float:
            if spin == 0:
                return 0.0
            value = ((spin**2 - k**2) * (spin**2 + rho**2)) / (4.0 * spin**2 - 1.0)
            return float(np.sqrt(max(0.0, value)) / spin)

        self.blocks: dict[
            float, tuple[tuple[float, ...], np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        magnetic_set = sorted({m for spin in spins for m in magnetic_values(spin)})
        for magnetic in magnetic_set:
            block_spins = tuple(spin for spin in spins if spin >= abs(magnetic) - 1e-10)
            diagonal = np.array(
                [
                    0.0 if spin == 0 else -magnetic * k * rho / (spin * (spin + 1.0))
                    for spin in block_spins
                ]
            )
            off_diagonal = np.array(
                [
                    np.sqrt(block_spins[index + 1] ** 2 - magnetic**2)
                    * ladder_magnitude(block_spins[index + 1])
                    for index in range(len(block_spins) - 1)
                ]
            )
            eigenvalues, eigenvectors = eigh_tridiagonal(diagonal, -off_diagonal)
            phases = np.array(
                [np.exp(-0.5j * np.pi * spin) for spin in block_spins], dtype=complex
            )
            self.blocks[round(magnetic, 10)] = (
                block_spins,
                eigenvalues,
                eigenvectors,
                phases,
            )

    def d_grid(
        self,
        source_spin: float,
        target_spin: float,
        rapidities: np.ndarray,
        magnetic: float | None = None,
    ) -> np.ndarray:
        if magnetic is None:
            magnetic = self.k
        try:
            block_spins, eigenvalues, eigenvectors, phases = self.blocks[
                round(magnetic, 10)
            ]
            source_index = block_spins.index(source_spin)
            target_index = block_spins.index(target_spin)
        except (KeyError, ValueError):
            return np.zeros_like(np.asarray(rapidities, dtype=float), dtype=complex)
        overlaps = eigenvectors[target_index] * eigenvectors[source_index]
        gauged = (
            overlaps[None, :]
            * np.exp(-1j * np.outer(np.asarray(rapidities, dtype=float), eigenvalues))
        ).sum(axis=1)
        return phases[target_index] * gauged * np.conj(phases[source_index])

    def d(
        self,
        source_spin: float,
        target_spin: float,
        rapidity: float,
        magnetic: float | None = None,
    ) -> complex:
        return complex(
            self.d_grid(source_spin, target_spin, np.array([rapidity]), magnetic)[0]
        )


def radial_quadrature(
    radial_cutoff: float,
    points: int,
    integrator: str = "gauss",
) -> tuple[np.ndarray, np.ndarray]:
    if radial_cutoff <= 0 or points < 2:
        raise ValueError("radial_cutoff must be positive and points >= 2")
    if integrator == "gauss":
        nodes, weights = np.polynomial.legendre.leggauss(points)
        return 0.5 * radial_cutoff * (nodes + 1.0), 0.5 * radial_cutoff * weights
    if integrator == "trapezoid":
        nodes = np.linspace(0.0, radial_cutoff, points)
        step = radial_cutoff / (points - 1)
        weights = np.full(points, step)
        weights[[0, -1]] *= 0.5
        return nodes, weights
    raise ValueError("integrator must be 'gauss' or 'trapezoid'")


@lru_cache(maxsize=128)
def _boost_operator(k: float, rho: float, j_max: float) -> PrincipalSeriesBoost:
    return PrincipalSeriesBoost(k, rho, j_max)


@lru_cache(maxsize=2048)
def _booster_cached(
    gamma: float,
    boundary_spins: tuple[float, float, float, float],
    bulk_spins: tuple[float, float, float, float],
    boundary_intertwiner: float,
    bulk_intertwiner: float,
    j_max: float,
    radial_cutoff: float,
    points: int,
    integrator: str,
) -> complex:
    rapidities, weights = radial_quadrature(radial_cutoff, points, integrator)
    operators = {
        spin: _boost_operator(spin, gamma * spin, j_max) for spin in set(boundary_spins)
    }
    ranges = [
        magnetic_values(min(boundary_spins[index], bulk_spins[index]))
        for index in range(4)
    ]
    integrand = np.zeros(points, dtype=complex)
    for magnetic in itertools.product(*ranges):
        if abs(sum(magnetic)) > 1e-10:
            continue
        boundary_value = four_valent_intertwiner(
            boundary_spins, boundary_intertwiner, magnetic
        )
        bulk_value = four_valent_intertwiner(bulk_spins, bulk_intertwiner, magnetic)
        if boundary_value == 0.0 or bulk_value == 0.0:
            continue
        product = np.ones(points, dtype=complex)
        for face in range(4):
            product *= operators[boundary_spins[face]].d_grid(
                boundary_spins[face],
                bulk_spins[face],
                rapidities,
                magnetic[face],
            )
        integrand += boundary_value * bulk_value * product
    integrand *= np.sinh(rapidities) ** 2 / (4.0 * np.pi)
    excitation = round(sum(bulk_spins) - sum(boundary_spins))
    speziale_phase = (-1j) ** excitation
    return complex(speziale_phase * np.dot(weights, integrand))


def booster_b4(
    gamma: float,
    boundary_spins: Sequence[float],
    bulk_spins: Sequence[float],
    boundary_intertwiner: float,
    bulk_intertwiner: float,
    *,
    j_max: float | None = None,
    radial_cutoff: float = 4.0,
    points: int = 120,
    integrator: str = "gauss",
) -> complex:
    """Intertwiner-contracted Lorentzian EPRL ``B4`` radial integral."""

    boundary_tuple = tuple(float(value) for value in boundary_spins)
    bulk_tuple = tuple(float(value) for value in bulk_spins)
    if len(boundary_tuple) != 4 or len(bulk_tuple) != 4:
        raise ValueError("B4 requires four boundary and four bulk spins")
    for spin in (*boundary_tuple, *bulk_tuple):
        validate_spin(spin)
    for boundary_spin, bulk_spin in zip(boundary_tuple, bulk_tuple, strict=True):
        excitation = bulk_spin - boundary_spin
        if excitation < -1e-10 or abs(excitation - round(excitation)) > 1e-10:
            raise ValueError(
                "each bulk spin must equal its boundary spin plus a nonnegative integer"
            )
    if boundary_intertwiner not in admissible_intertwiners(boundary_tuple):
        raise ValueError("boundary intertwiner is inadmissible")
    if bulk_intertwiner not in admissible_intertwiners(bulk_tuple):
        raise ValueError("bulk intertwiner is inadmissible")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if j_max is None:
        j_max = max(*boundary_tuple, *bulk_tuple) + max(4.0, 4.0 * radial_cutoff)
    if j_max < max(*boundary_tuple, *bulk_tuple):
        raise ValueError("j_max does not include the requested spins")
    return _booster_cached(
        float(gamma),
        boundary_tuple,  # type: ignore[arg-type]
        bulk_tuple,  # type: ignore[arg-type]
        float(boundary_intertwiner),
        float(bulk_intertwiner),
        float(j_max),
        float(radial_cutoff),
        int(points),
        integrator,
    )


@dataclass(frozen=True)
class BoosterConvergenceReport:
    value: complex
    radial_cutoff_relative_change: float
    spin_cutoff_relative_change: float
    quadrature_relative_change: float
    radial_cutoff: float
    j_max: float
    quadrature_points: int
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def estimate_booster_convergence(
    gamma: float,
    boundary_spins: Sequence[float],
    bulk_spins: Sequence[float],
    boundary_intertwiner: float,
    bulk_intertwiner: float,
    *,
    j_max: float,
    radial_cutoff: float,
    points: int,
    integrator: str = "gauss",
) -> BoosterConvergenceReport:
    """Successive-regulator diagnostic for one representative ``B4``."""

    options = {
        "gamma": gamma,
        "boundary_spins": boundary_spins,
        "bulk_spins": bulk_spins,
        "boundary_intertwiner": boundary_intertwiner,
        "bulk_intertwiner": bulk_intertwiner,
        "integrator": integrator,
    }
    value = booster_b4(
        **options,
        j_max=j_max,
        radial_cutoff=radial_cutoff,
        points=points,
    )
    radial_value = booster_b4(
        **options,
        j_max=j_max,
        radial_cutoff=0.8 * radial_cutoff,
        points=points,
    )
    minimum_spin_cutoff = max(*boundary_spins, *bulk_spins)
    lower_j_max = max(minimum_spin_cutoff, j_max - 1.0)
    spin_value = booster_b4(
        **options,
        j_max=lower_j_max,
        radial_cutoff=radial_cutoff,
        points=points,
    )
    lower_points = max(2, points // 2)
    quadrature_value = booster_b4(
        **options,
        j_max=j_max,
        radial_cutoff=radial_cutoff,
        points=lower_points,
    )
    scale = abs(value) + 1e-300
    return BoosterConvergenceReport(
        value=value,
        radial_cutoff_relative_change=float(abs(value - radial_value) / scale),
        spin_cutoff_relative_change=float(abs(value - spin_value) / scale),
        quadrature_relative_change=float(abs(value - quadrature_value) / scale),
        radial_cutoff=radial_cutoff,
        j_max=j_max,
        quadrature_points=points,
    )


@dataclass(frozen=True)
class EPRLConvergence:
    radial_cutoff_change: float | None
    spin_cutoff_change: float | None
    shell_change: float | None
    radial_cutoff: float
    j_max: float
    l_cut: int
    quadrature_points: int


@dataclass(frozen=True)
class EPRLVertexResult:
    amplitude: complex
    l_configurations: int
    recoupling_terms: int
    gauge_fixed_node: int
    boosted_nodes: tuple[int, int, int, int]
    free_bulk_edges: tuple[tuple[int, int], ...]
    convergence: EPRLConvergence
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


@dataclass(frozen=True)
class EPRLVertexTensorResult:
    """Complete vertex tensor in the package's canonical K5 intertwiner bases."""

    amplitudes: np.ndarray
    boundary_channels: tuple[tuple[float, ...], ...]
    l_configurations: int
    recoupling_terms: int
    gauge_fixed_node: int
    boosted_nodes: tuple[int, int, int, int]
    free_bulk_edges: tuple[tuple[int, int], ...]
    convergence: EPRLConvergence
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def __post_init__(self) -> None:
        amplitudes = np.asarray(self.amplitudes, dtype=complex)
        expected = tuple(len(channels) for channels in self.boundary_channels)
        if amplitudes.shape != expected:
            raise ValueError(
                f"vertex tensor shape must be {expected}, got {amplitudes.shape}"
            )
        object.__setattr__(self, "amplitudes", amplitudes)


def compute_eprl_vertex_tensor(
    boundary_spins: Mapping[tuple[int, int], float],
    *,
    gamma: float = 0.274,
    l_cut: int = 0,
    free_edges: Sequence[tuple[int, int]] | None = None,
    gauge_fixed_node: int = 0,
    j_max: float | None = None,
    radial_cutoff: float = 3.0,
    quadrature_points: int = 80,
    integrator: str = "gauss",
) -> EPRLVertexTensorResult:
    """Evaluate every admissible boundary-intertwiner component at once.

    The returned axes follow ``K5_NODES`` and use the package's canonical
    ``K5_NODE_EDGES`` leg order. A production code with another recoupling
    tree must be related by an explicit unitary basis map before comparison.
    """

    if set(boundary_spins) != set(K5_EDGES):
        raise ValueError("K5 boundary spins must label all ten canonical edges")
    for spin in boundary_spins.values():
        validate_spin(spin)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if gauge_fixed_node not in K5_NODES:
        raise ValueError("gauge_fixed_node must be a K5 node")
    if l_cut < 0:
        raise ValueError("l_cut must be nonnegative")

    boundary_channels = tuple(
        admissible_intertwiners(
            tuple(boundary_spins[edge] for edge in K5_NODE_EDGES[node])
        )
        for node in K5_NODES
    )
    if any(not channels for channels in boundary_channels):
        raise ValueError("each boundary tetrahedron must admit an intertwiner")

    boosted_nodes = tuple(node for node in K5_NODES if node != gauge_fixed_node)
    gauge_edges = set(K5_NODE_EDGES[gauge_fixed_node])
    allowable = tuple(edge for edge in K5_EDGES if edge not in gauge_edges)
    free = set(allowable if free_edges is None else free_edges)
    if not free.issubset(allowable):
        raise ValueError(
            "bulk spins incident to the gauge-fixed node must remain pinned"
        )
    if j_max is None:
        j_max = max(boundary_spins.values()) + l_cut + max(4.0, 4.0 * radial_cutoff)

    l_values = {
        edge: tuple(boundary_spins[edge] + offset for offset in range(l_cut + 1))
        if edge in free
        else (boundary_spins[edge],)
        for edge in K5_EDGES
    }
    amplitudes = np.zeros(
        tuple(len(channels) for channels in boundary_channels), dtype=complex
    )
    l_configurations = 0
    recoupling_terms = 0

    for values in itertools.product(*(l_values[edge] for edge in K5_EDGES)):
        bulk_spins = dict(zip(K5_EDGES, values, strict=True))
        bulk_channels = tuple(
            admissible_intertwiners(
                tuple(bulk_spins[edge] for edge in K5_NODE_EDGES[node])
            )
            for node in K5_NODES
        )
        if any(not channels for channels in bulk_channels):
            continue
        l_configurations += 1

        booster_matrices: dict[int, np.ndarray] = {}
        for node in boosted_nodes:
            boundary_legs = tuple(boundary_spins[edge] for edge in K5_NODE_EDGES[node])
            bulk_legs = tuple(bulk_spins[edge] for edge in K5_NODE_EDGES[node])
            booster_matrices[node] = np.array(
                [
                    [
                        booster_b4(
                            gamma,
                            boundary_legs,
                            bulk_legs,
                            boundary_channel,
                            bulk_channel,
                            j_max=j_max,
                            radial_cutoff=radial_cutoff,
                            points=quadrature_points,
                            integrator=integrator,
                        )
                        for bulk_channel in bulk_channels[node]
                    ]
                    for boundary_channel in boundary_channels[node]
                ],
                dtype=complex,
            )

        for channel_values in itertools.product(*bulk_channels):
            bulk_intertwiners = dict(zip(K5_NODES, channel_values, strict=True))
            recoupling = fifteen_j(bulk_spins, bulk_intertwiners)
            if recoupling == 0.0:
                continue

            factors: list[np.ndarray] = []
            for node in K5_NODES:
                if node == gauge_fixed_node:
                    factor = np.zeros(len(boundary_channels[node]), dtype=complex)
                    try:
                        factor[boundary_channels[node].index(channel_values[node])] = (
                            1.0
                        )
                    except ValueError:
                        break
                    factors.append(factor)
                else:
                    column = bulk_channels[node].index(channel_values[node])
                    factors.append(booster_matrices[node][:, column])
            else:
                contribution = factors[0]
                for factor in factors[1:]:
                    contribution = np.multiply.outer(contribution, factor)
                amplitudes += recoupling * contribution
                recoupling_terms += 1

    return EPRLVertexTensorResult(
        amplitudes=amplitudes,
        boundary_channels=boundary_channels,
        l_configurations=l_configurations,
        recoupling_terms=recoupling_terms,
        gauge_fixed_node=gauge_fixed_node,
        boosted_nodes=boosted_nodes,  # type: ignore[arg-type]
        free_bulk_edges=tuple(sorted(free)),
        convergence=EPRLConvergence(
            radial_cutoff_change=None,
            spin_cutoff_change=None,
            shell_change=None,
            radial_cutoff=float(radial_cutoff),
            j_max=float(j_max),
            l_cut=l_cut,
            quadrature_points=quadrature_points,
        ),
    )


def compute_eprl_vertex(
    boundary_spins: Mapping[tuple[int, int], float],
    boundary_intertwiners: Mapping[int, float],
    *,
    gamma: float = 0.274,
    l_cut: int = 0,
    free_edges: Sequence[tuple[int, int]] | None = None,
    gauge_fixed_node: int = 0,
    j_max: float | None = None,
    radial_cutoff: float = 3.0,
    quadrature_points: int = 80,
    integrator: str = "gauss",
) -> EPRLVertexResult:
    """Gauge-fixed finite-cutoff Lorentzian EPRL four-simplex amplitude.

    The gauge-fixed node has no booster. Its incident ``l`` labels remain equal
    to the boundary spins and its bulk intertwiner equals the boundary
    intertwiner. Consequently the standard decomposition contains exactly four
    boosters and six potentially excited bulk-face labels.
    """

    validate_k5_boundary(boundary_spins, boundary_intertwiners)
    if gauge_fixed_node not in K5_NODES:
        raise ValueError("gauge_fixed_node must be a K5 node")
    if l_cut < 0:
        raise ValueError("l_cut must be nonnegative")
    boosted_nodes = tuple(node for node in K5_NODES if node != gauge_fixed_node)
    gauge_edges = set(K5_NODE_EDGES[gauge_fixed_node])
    allowable = tuple(edge for edge in K5_EDGES if edge not in gauge_edges)
    free = set(allowable if free_edges is None else free_edges)
    if not free.issubset(allowable):
        raise ValueError(
            "bulk spins incident to the gauge-fixed node must remain pinned"
        )
    if j_max is None:
        j_max = max(boundary_spins.values()) + l_cut + max(4.0, 4.0 * radial_cutoff)
    l_values = {
        edge: tuple(boundary_spins[edge] + offset for offset in range(l_cut + 1))
        if edge in free
        else (boundary_spins[edge],)
        for edge in K5_EDGES
    }
    amplitude = 0.0 + 0.0j
    l_configurations = 0
    recoupling_terms = 0
    for values in itertools.product(*(l_values[edge] for edge in K5_EDGES)):
        bulk_spins = dict(zip(K5_EDGES, values, strict=True))
        channels: dict[int, tuple[float, ...]] = {}
        valid = True
        for node in K5_NODES:
            legs = tuple(bulk_spins[edge] for edge in K5_NODE_EDGES[node])
            if node == gauge_fixed_node:
                fixed = boundary_intertwiners[node]
                if fixed not in admissible_intertwiners(legs):
                    valid = False
                    break
                channels[node] = (fixed,)
            else:
                channels[node] = admissible_intertwiners(legs)
                if not channels[node]:
                    valid = False
                    break
        if not valid:
            continue
        l_configurations += 1
        for channel_values in itertools.product(*(channels[node] for node in K5_NODES)):
            bulk_intertwiners = dict(zip(K5_NODES, channel_values, strict=True))
            recoupling = fifteen_j(bulk_spins, bulk_intertwiners)
            if recoupling == 0.0:
                continue
            product = complex(recoupling)
            for node in boosted_nodes:
                boundary_legs = tuple(
                    boundary_spins[edge] for edge in K5_NODE_EDGES[node]
                )
                bulk_legs = tuple(bulk_spins[edge] for edge in K5_NODE_EDGES[node])
                product *= booster_b4(
                    gamma,
                    boundary_legs,
                    bulk_legs,
                    boundary_intertwiners[node],
                    bulk_intertwiners[node],
                    j_max=j_max,
                    radial_cutoff=radial_cutoff,
                    points=quadrature_points,
                    integrator=integrator,
                )
            amplitude += product
            recoupling_terms += 1
    return EPRLVertexResult(
        amplitude=amplitude,
        l_configurations=l_configurations,
        recoupling_terms=recoupling_terms,
        gauge_fixed_node=gauge_fixed_node,
        boosted_nodes=boosted_nodes,  # type: ignore[arg-type]
        free_bulk_edges=tuple(sorted(free)),
        convergence=EPRLConvergence(
            radial_cutoff_change=None,
            spin_cutoff_change=None,
            shell_change=None,
            radial_cutoff=float(radial_cutoff),
            j_max=float(j_max),
            l_cut=l_cut,
            quadrature_points=quadrature_points,
        ),
    )


def eprl_boundary_coefficients(
    boundary_spins: Mapping[tuple[int, int], float],
    boundary_intertwiners: Mapping[int, float],
    shared_node: int,
    channels: Sequence[float],
    **vertex_options: object,
) -> tuple[np.ndarray, tuple[EPRLVertexResult, ...]]:
    """Evaluate a vertex once per admissible shared-node intertwiner channel."""

    results: list[EPRLVertexResult] = []
    for channel in channels:
        data = dict(boundary_intertwiners)
        data[shared_node] = channel
        results.append(
            compute_eprl_vertex(boundary_spins, data, **vertex_options)  # type: ignore[arg-type]
        )
    return np.array([result.amplitude for result in results], dtype=complex), tuple(
        results
    )
