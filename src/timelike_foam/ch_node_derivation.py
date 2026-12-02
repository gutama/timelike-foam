"""Derived timelike-node intertwiner channels from the regulated stabilizer integral.

The paired direct/crossed channels of :class:`TimelikeIntertwinerBasis` were
previously supplied by explicit construction. This module derives them from the
group structure of the shared timelike tetrahedron's ``SU(1,1)`` stabilizer
inside ``SL(2,C)`` along two independent paths:

1. the joint kernel of the retained total generators on the four-face finite
   section (an algebraic derivation with no channel ansatz), and
2. a regulated group average: the compact direction is integrated exactly
   (weight-zero projection) and the noncompact KAK boost slice ``|t| <= S`` is
   averaged with the uniform Cesaro weight, whose eigenvalue-one eigenspace is
   the derived channel space.

The Cartan Haar density ``sinh(t)`` on the boost slice is retained as a third,
deliberately negative diagnostic: in a finite unitary section, boost matrix
elements are almost periodic rather than decaying (Howe-Moore decay is a
strictly infinite-dimensional phenomenon), so the sinh-weighted shell average
cannot converge. Its non-convergence is measured, not hidden.

Scope boundary: this derives the equal-``k`` paired-discrete shared-node
intertwiner structure used by the two-vertex gluing pipeline. The per-vertex K5
CH node tensors, including transverse ``SL(2,C)`` boost directions and generic
four-label recoupling, remain supplied finite tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm

from .conventions import CHSeries, EvidenceTier
from .geometry import SharedTimelikeTetrahedron
from .intertwiners import TimelikeIntertwinerBasis
from .representations import SU11Generators, discrete_series_generators

_PAIRED_ORDER: tuple[CHSeries, CHSeries, CHSeries, CHSeries] = (
    CHSeries.DISCRETE_PLUS,
    CHSeries.DISCRETE_MINUS,
    CHSeries.DISCRETE_PLUS,
    CHSeries.DISCRETE_MINUS,
)


@dataclass(frozen=True)
class WeightZeroSection:
    """Exact kernel of the total compact generator on the four-face section."""

    k: float
    cutoff: int
    series_order: tuple[CHSeries, CHSeries, CHSeries, CHSeries]
    indices: np.ndarray
    generators: tuple[SU11Generators, SU11Generators, SU11Generators, SU11Generators]
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def dimension(self) -> int:
        return int(self.indices.shape[0])

    @property
    def ambient_dimension(self) -> int:
        return int(self.cutoff**4)

    def ambient_rows(self) -> np.ndarray:
        """Flat ambient positions of the weight-zero basis states."""

        shape = (self.cutoff,) * 4
        return np.ravel_multi_index(
            (
                self.indices[:, 0],
                self.indices[:, 1],
                self.indices[:, 2],
                self.indices[:, 3],
            ),
            shape,
        )

    def embed(self, vectors: np.ndarray) -> np.ndarray:
        """Lift weight-zero coordinate vectors to ambient four-face vectors."""

        coords = np.asarray(vectors, dtype=np.complex128)
        if coords.ndim == 1:
            coords = coords[:, np.newaxis]
        if coords.shape[0] != self.dimension:
            raise ValueError("weight-zero coordinate dimension mismatch")
        ambient = np.zeros(
            (self.ambient_dimension, coords.shape[1]), dtype=np.complex128
        )
        ambient[self.ambient_rows(), :] = coords
        return ambient


def weight_zero_section(
    k: float,
    cutoff: int,
    series_order: tuple[CHSeries, CHSeries, CHSeries, CHSeries] = _PAIRED_ORDER,
) -> WeightZeroSection:
    """Integrate the compact stabilizer direction exactly.

    The average of ``exp(-i theta K0_total)`` over the compact period is the
    projector onto the kernel of the diagonal total weight operator; on the
    paired discrete sections all total weights are integers, so the projector
    is an exact index selection rather than a quadrature.
    """

    if len(series_order) != 4:
        raise ValueError("a timelike-tetrahedron node has exactly four faces")
    plus = sum(1 for s in series_order if s is CHSeries.DISCRETE_PLUS)
    minus = sum(1 for s in series_order if s is CHSeries.DISCRETE_MINUS)
    if (plus, minus) != (2, 2):
        raise NotImplementedError(
            "the derived paired node requires two D+ and two D- faces"
        )
    generators = tuple(
        discrete_series_generators(k, cutoff, series) for series in series_order
    )
    weights = [np.real(np.diag(rep.k0)) for rep in generators]
    grids = np.meshgrid(*([np.arange(cutoff)] * 4), indexing="ij")
    total = sum(weight[grid] for weight, grid in zip(weights, grids))
    indices = np.argwhere(np.abs(np.asarray(total)) < 1e-9)
    if indices.shape[0] == 0:
        raise ValueError("the weight-zero subspace of this section is empty")
    return WeightZeroSection(
        k=k,
        cutoff=cutoff,
        series_order=series_order,
        indices=indices,
        generators=generators,  # type: ignore[arg-type]
    )


def _supplied_channels(section: WeightZeroSection, gamma: float) -> np.ndarray:
    """Supplied paired channels restricted to weight-zero coordinates."""

    tetrahedron = SharedTimelikeTetrahedron.paired_discrete(
        k=section.k, gamma=gamma
    )
    basis = TimelikeIntertwinerBasis.paired_discrete_series(
        tetrahedron, section.cutoff
    )
    restricted = basis.vectors[section.ambient_rows(), :]
    ambient_norms = np.linalg.norm(basis.vectors, axis=0)
    restricted_norms = np.linalg.norm(restricted, axis=0)
    if np.max(np.abs(ambient_norms - restricted_norms)) > 1e-12:
        raise AssertionError(
            "supplied channels are not supported on the weight-zero subspace"
        )
    return restricted


def _span_residual(candidate: np.ndarray, reference: np.ndarray) -> float:
    """Norm of the candidate component orthogonal to the reference span."""

    q, _ = np.linalg.qr(np.asarray(reference, dtype=np.complex128))
    projected = q @ (q.conj().T @ candidate)
    return float(np.linalg.norm(candidate - projected))


@dataclass(frozen=True)
class AlgebraicChannelDerivation:
    """Joint kernel of the retained total ``su(1,1)`` generators."""

    section: WeightZeroSection
    kernel: np.ndarray
    dimension: int
    kernel_singular_value: float
    kernel_gap: float
    supplied_span_residual: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def ambient_vectors(self) -> np.ndarray:
        return self.section.embed(self.kernel)


def derive_channels_algebraic(
    k: float,
    cutoff: int,
    *,
    gamma: float = 1.2,
    kernel_tolerance: float = 1e-10,
) -> AlgebraicChannelDerivation:
    """Derive the node channels as the joint total-generator kernel.

    ``K0`` is handled exactly by the weight-zero restriction; the kernel of the
    stacked ``K1`` and ``K2`` actions inside that subspace is then the complete
    invariant space, because ``K2 = -i[K0, K1]`` closes the algebra.
    """

    section = weight_zero_section(k, cutoff)
    dimension = section.dimension
    cutoff_shape = (cutoff,) * 4
    one_hot = np.zeros((*cutoff_shape, dimension))
    one_hot[
        section.indices[:, 0],
        section.indices[:, 1],
        section.indices[:, 2],
        section.indices[:, 3],
        np.arange(dimension),
    ] = 1.0

    def apply_total(name: str) -> np.ndarray:
        acted_total = np.zeros((*cutoff_shape, dimension), dtype=np.complex128)
        for axis, rep in enumerate(section.generators):
            acted = np.tensordot(
                getattr(rep, name), one_hot, axes=([1], [axis])
            )
            acted_total += np.moveaxis(acted, 0, axis)
        return acted_total.reshape(section.ambient_dimension, dimension)

    stacked = np.vstack([apply_total("k1"), apply_total("k2")])
    _, singular_values, vh = np.linalg.svd(stacked)
    kernel_dimension = int(np.sum(singular_values < kernel_tolerance))
    if kernel_dimension == 0:
        raise ValueError("no invariant channel found below the kernel tolerance")
    kernel = vh[dimension - kernel_dimension :, :].conj().T
    supplied = _supplied_channels(section, gamma)
    return AlgebraicChannelDerivation(
        section=section,
        kernel=kernel,
        dimension=kernel_dimension,
        kernel_singular_value=float(singular_values[-1]),
        kernel_gap=float(singular_values[dimension - kernel_dimension - 1]),
        supplied_span_residual=_span_residual(kernel, supplied),
    )


def _restricted_boost_matrix(
    section: WeightZeroSection, rapidity: float
) -> np.ndarray:
    """Weight-zero matrix elements of the tensor-product boost flow."""

    face_indices = [section.indices[:, face] for face in range(4)]
    matrix = np.ones((section.dimension, section.dimension), dtype=np.complex128)
    for face, rep in enumerate(section.generators):
        flow = expm(-1j * rapidity * rep.k1)
        matrix *= flow[np.ix_(face_indices[face], face_indices[face])]
    return matrix


def _cesaro_average(
    section: WeightZeroSection, boost_cutoff: float, points: int
) -> np.ndarray:
    nodes, weights = leggauss(points)
    average = np.zeros((section.dimension, section.dimension), dtype=np.complex128)
    for node, weight in zip(nodes, weights):
        average += 0.5 * weight * _restricted_boost_matrix(
            section, boost_cutoff * float(node)
        )
    return average


@dataclass(frozen=True)
class GroupAverageChannelDerivation:
    """Eigenvalue-one eigenspace of the Cesaro-regulated group average."""

    section: WeightZeroSection
    boost_cutoff: float
    quadrature_points: int
    channels: np.ndarray
    dimension: int
    spectral_gap: float
    fixed_point_residual: float
    quadrature_refinement_residual: float
    supplied_span_residual: float
    algebraic_span_residual: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def ambient_vectors(self) -> np.ndarray:
        return self.section.embed(self.channels)


def derive_channels_group_average(
    k: float,
    cutoff: int,
    *,
    boost_cutoff: float = 12.0,
    quadrature_points: int = 240,
    gamma: float = 1.2,
    eigenvalue_tolerance: float = 1e-8,
) -> GroupAverageChannelDerivation:
    """Derive the node channels from the regulated group average.

    The compact direction is exact; the boost slice ``|t| <= boost_cutoff`` is
    averaged with the symmetric uniform weight, giving a Hermitian operator
    whose eigenvalue-one eigenspace consists exactly of the section invariants.
    The spectral gap to the complement and the quadrature refinement residual
    are reported as the regulator diagnostics of this derivation.
    """

    if boost_cutoff <= 0.0:
        raise ValueError("boost_cutoff must be positive")
    if quadrature_points < 16 or quadrature_points % 2 != 0:
        raise ValueError("quadrature_points must be an even integer >= 16")
    section = weight_zero_section(k, cutoff)
    average = _cesaro_average(section, boost_cutoff, quadrature_points)
    coarse = _cesaro_average(section, boost_cutoff, quadrature_points // 2)
    refinement = float(np.linalg.norm(average - coarse))
    hermitian_defect = float(np.linalg.norm(average - average.conj().T))
    if hermitian_defect > 1e-10:
        raise FloatingPointError(
            f"regulated average lost hermiticity: defect={hermitian_defect}"
        )
    eigenvalues, eigenvectors = np.linalg.eigh(
        0.5 * (average + average.conj().T)
    )
    invariant = int(np.sum(eigenvalues > 1.0 - eigenvalue_tolerance))
    if invariant == 0:
        raise ValueError("the regulated group average has no fixed subspace")
    channels = eigenvectors[:, section.dimension - invariant :]
    spectral_gap = float(
        1.0 - eigenvalues[section.dimension - invariant - 1]
    )
    supplied = _supplied_channels(section, gamma)
    fixed_point = float(
        np.max(np.linalg.norm(average @ supplied - supplied, axis=0))
    )
    algebraic = derive_channels_algebraic(k, cutoff, gamma=gamma)
    return GroupAverageChannelDerivation(
        section=section,
        boost_cutoff=boost_cutoff,
        quadrature_points=quadrature_points,
        channels=channels,
        dimension=invariant,
        spectral_gap=spectral_gap,
        fixed_point_residual=fixed_point,
        quadrature_refinement_residual=refinement,
        supplied_span_residual=_span_residual(channels, supplied),
        algebraic_span_residual=_span_residual(channels, algebraic.kernel),
    )


@dataclass(frozen=True)
class CartanWeightedDiagnostic:
    """Deliberate negative control: the sinh-weighted shell average.

    The Cartan decomposition carries the Haar density ``sinh(t)`` on the boost
    parameter of this section (the defining-representation boost has singular
    values ``exp(+-t/2)``). That density concentrates the average on the shell
    ``t ~ S`` where finite-section matrix elements are almost periodic, so the
    operator cannot converge as the cutoff grows. The measured operator changes
    and complement suppressions quantify this obstruction.
    """

    boost_cutoffs: tuple[float, ...]
    complement_suppressions: tuple[float, ...]
    operator_changes: tuple[float, ...]
    quadrature_points: int
    converged: bool
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def cartan_weighted_diagnostic(
    k: float,
    cutoff: int,
    *,
    boost_cutoffs: tuple[float, ...] = (4.0, 8.0, 16.0),
    quadrature_points: int = 480,
    convergence_tolerance: float = 1e-2,
) -> CartanWeightedDiagnostic:
    """Measure the non-convergence of the Haar-density shell average."""

    if (
        len(boost_cutoffs) < 2
        or boost_cutoffs[0] <= 0
        or any(
            right <= left
            for left, right in pairwise(boost_cutoffs)
        )
    ):
        raise ValueError("boost_cutoffs must be positive and strictly increasing")
    section = weight_zero_section(k, cutoff)
    supplied = _supplied_channels(section, gamma=1.2)
    q, _ = np.linalg.qr(supplied)
    complement = (
        np.eye(section.dimension, dtype=np.complex128) - q @ q.conj().T
    )
    nodes, weights = leggauss(quadrature_points)
    suppressions: list[float] = []
    changes: list[float] = []
    previous: np.ndarray | None = None
    for boost_cutoff in boost_cutoffs:
        rapidities = 0.5 * boost_cutoff * (nodes + 1.0)
        densities = 0.5 * boost_cutoff * weights * np.sinh(rapidities)
        normalization = float(np.sum(densities))
        average = np.zeros(
            (section.dimension, section.dimension), dtype=np.complex128
        )
        for rapidity, density in zip(rapidities, densities):
            average += (density / normalization) * _restricted_boost_matrix(
                section, float(rapidity)
            )
        restricted = complement @ average @ complement
        suppressions.append(float(np.linalg.norm(restricted, ord=2)))
        if previous is not None:
            changes.append(float(np.linalg.norm(average - previous)))
        previous = average
    converged = bool(changes and changes[-1] < convergence_tolerance)
    return CartanWeightedDiagnostic(
        boost_cutoffs=tuple(float(b) for b in boost_cutoffs),
        complement_suppressions=tuple(suppressions),
        operator_changes=tuple(changes),
        quadrature_points=quadrature_points,
        converged=converged,
    )


@dataclass(frozen=True)
class DerivedNodeTensor:
    """Complete derivation report for the shared timelike-node channels."""

    algebraic: AlgebraicChannelDerivation
    group_average: GroupAverageChannelDerivation
    cartan_diagnostic: CartanWeightedDiagnostic
    scope: str = (
        "equal-k paired-discrete shared node; per-vertex K5 CH tensors with "
        "transverse SL(2,C) boosts remain supplied"
    )
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def derive_node_tensor(
    k: float,
    cutoff: int,
    *,
    gamma: float = 1.2,
    boost_cutoff: float = 12.0,
    quadrature_points: int = 240,
) -> DerivedNodeTensor:
    """Run both derivations and the negative control on one node."""

    group_average = derive_channels_group_average(
        k,
        cutoff,
        boost_cutoff=boost_cutoff,
        quadrature_points=quadrature_points,
        gamma=gamma,
    )
    algebraic = derive_channels_algebraic(k, cutoff, gamma=gamma)
    diagnostic = cartan_weighted_diagnostic(k, cutoff)
    return DerivedNodeTensor(
        algebraic=algebraic,
        group_average=group_average,
        cartan_diagnostic=diagnostic,
    )


def derived_intertwiner_basis(
    derivation: GroupAverageChannelDerivation,
    *,
    gamma: float = 1.2,
) -> TimelikeIntertwinerBasis:
    """Package the derived channels as a gluing-compatible intertwiner basis.

    The derived channels are orthonormal, so their Gram matrix is the identity.
    Because the two-vertex gluing is exactly basis independent, a covariant
    boundary source (one whose coefficients are projections of a fixed ambient
    state, e.g. unit ``channel_source``) must give the same amplitude with this
    derived basis as with the supplied paired basis; that equality is the
    decisive downstream check. A non-unit per-channel source weighting is
    anchored to the supplied channel labels and deliberately breaks this
    equality.
    """

    section = derivation.section
    tetrahedron = SharedTimelikeTetrahedron.paired_discrete(
        k=section.k, gamma=gamma
    )
    tetrahedron.validate_paired_discrete_backend()
    vectors = derivation.ambient_vectors()
    gram = vectors.conj().T @ vectors
    return TimelikeIntertwinerBasis(
        vectors=vectors,
        gram=gram,
        gram_inverse=np.linalg.inv(gram),
        channel_names=tuple(
            f"derived:{index}" for index in range(derivation.dimension)
        ),
        series_order=section.series_order,
        cutoff=section.cutoff,
        k=section.k,
    )
