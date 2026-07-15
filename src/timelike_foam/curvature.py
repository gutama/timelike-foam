"""Regge hinges, spin holonomies, and finite curvature diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.linalg import expm

from .conventions import EvidenceTier, SpacetimeSignature
from .lorentz import I2, PAULI, MINKOWSKI_METRIC
from .matter_graph import covariant_loop_dirac


def euclidean_gamma_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hermitian 4x4 representation of ``Cl(4,0)``."""

    sigma1, sigma2, sigma3 = PAULI
    return (
        np.kron(sigma1, I2),
        np.kron(sigma2, I2),
        np.kron(sigma3, sigma1),
        np.kron(sigma3, sigma2),
    )


def lorentzian_gamma_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dirac representation satisfying ``{gamma_mu,gamma_nu}=2 diag(+---)``."""

    euclidean = euclidean_gamma_matrices()
    return (euclidean[0], *(1j * gamma for gamma in euclidean[1:]))


def gamma_residual(signature: SpacetimeSignature) -> float:
    gamma = (
        lorentzian_gamma_matrices()
        if signature is SpacetimeSignature.LORENTZIAN_PLUS_MINUS
        else euclidean_gamma_matrices()
    )
    metric = MINKOWSKI_METRIC if signature is SpacetimeSignature.LORENTZIAN_PLUS_MINUS else np.eye(4)
    residual = 0.0
    for left in range(4):
        for right in range(4):
            anticommutator = gamma[left] @ gamma[right] + gamma[right] @ gamma[left]
            target = 2.0 * metric[left, right] * np.eye(4)
            residual = max(residual, float(np.linalg.norm(anticommutator - target)))
    return residual


def clifford_slash(
    vector: Sequence[float],
    signature: SpacetimeSignature = SpacetimeSignature.LORENTZIAN_PLUS_MINUS,
) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (4,):
        raise ValueError("a normal vector must have shape (4,)")
    gamma = (
        lorentzian_gamma_matrices()
        if signature is SpacetimeSignature.LORENTZIAN_PLUS_MINUS
        else euclidean_gamma_matrices()
    )
    return sum(
        (vector[index] * gamma[index] for index in range(4)),
        start=np.zeros((4, 4), dtype=complex),
    )


def spin_plane_generator(
    normal_1: Sequence[float],
    normal_2: Sequence[float],
    signature: SpacetimeSignature = SpacetimeSignature.LORENTZIAN_PLUS_MINUS,
) -> np.ndarray:
    first = clifford_slash(normal_1, signature)
    second = clifford_slash(normal_2, signature)
    return 0.25 * (first @ second - second @ first)


def spin_holonomy(
    deficit: float,
    normal_1: Sequence[float],
    normal_2: Sequence[float],
    signature: SpacetimeSignature = SpacetimeSignature.LORENTZIAN_PLUS_MINUS,
) -> np.ndarray:
    return expm(deficit * spin_plane_generator(normal_1, normal_2, signature))


def spin_holonomy_obstruction(holonomy: np.ndarray) -> complex:
    holonomy = np.asarray(holonomy, dtype=complex)
    if holonomy.shape != (4, 4):
        raise ValueError("the built-in spin holonomy must have shape (4,4)")
    return complex(np.linalg.det(np.eye(4, dtype=complex) - holonomy))


def elliptic_obstruction_formula(deficit: float) -> float:
    """``det(I-U_spin)=16 sin^4(deficit/4)`` for a Dirac spinor rotation."""

    return float(16.0 * np.sin(deficit / 4.0) ** 4)


@dataclass(frozen=True)
class ReggeHinge:
    label: tuple[int, int, int] | str
    area: float
    dihedral_angles: tuple[float, ...]
    kind: str = "elliptic"
    orientation: int = 1
    evidence: EvidenceTier = EvidenceTier.MODEL

    def __post_init__(self) -> None:
        if self.area <= 0:
            raise ValueError("hinge area must be positive")
        if not self.dihedral_angles:
            raise ValueError("a hinge must have incident dihedral angles")
        if self.kind not in ("elliptic", "hyperbolic"):
            raise ValueError("hinge kind must be elliptic or hyperbolic")
        if self.orientation not in (-1, 1):
            raise ValueError("hinge orientation must be +/-1")

    @property
    def flat_reference(self) -> float:
        return 2.0 * np.pi if self.kind == "elliptic" else 0.0

    @property
    def deficit(self) -> float:
        return float(self.orientation * (self.flat_reference - sum(self.dihedral_angles)))


def regge_action(
    hinges: Sequence[ReggeHinge],
    newton_constant: float = 1.0,
) -> float:
    """Four-dimensional Regge action ``sum_h A_h epsilon_h/(8 pi G)``."""

    if newton_constant <= 0:
        raise ValueError("Newton's constant must be positive")
    return float(
        sum(hinge.area * hinge.deficit for hinge in hinges)
        / (8.0 * np.pi * newton_constant)
    )


def schlafli_residual(areas: Sequence[float], angle_variations: Sequence[float]) -> float:
    """The four-dimensional Schlaefli combination ``sum_h A_h dTheta_h``."""

    areas = np.asarray(areas, dtype=float)
    variations = np.asarray(angle_variations, dtype=float)
    if areas.shape != variations.shape:
        raise ValueError("area and angle-variation arrays must have equal shape")
    return float(areas @ variations)


@dataclass(frozen=True)
class HingeLinkResult:
    dirac_matrix: np.ndarray
    determinant: complex
    log_abs_determinant: float
    spectral_gap: float
    obstruction: complex
    evidence: EvidenceTier = EvidenceTier.MODEL


def hinge_link_dirac(
    deficit: float,
    *,
    sites: int = 4,
    mass: float = 0.3,
    normal_1: Sequence[float] = (0.0, 1.0, 0.0, 0.0),
    normal_2: Sequence[float] = (0.0, 0.0, 1.0, 0.0),
    signature: SpacetimeSignature = SpacetimeSignature.LORENTZIAN_PLUS_MINUS,
) -> HingeLinkResult:
    """Graph Dirac operator on a ring linking one Regge hinge."""

    if sites < 3:
        raise ValueError("a hinge link requires at least three sites")
    holonomy = spin_holonomy(deficit, normal_1, normal_2, signature)
    links = [np.eye(4, dtype=complex) for _ in range(sites)]
    links[-1] = holonomy
    dirac = covariant_loop_dirac(links, mass)
    determinant = complex(np.linalg.det(dirac))
    singular_values = np.linalg.svd(dirac, compute_uv=False)
    return HingeLinkResult(
        dirac_matrix=dirac,
        determinant=determinant,
        log_abs_determinant=float(np.log(abs(determinant))),
        spectral_gap=float(np.min(singular_values)),
        obstruction=spin_holonomy_obstruction(holonomy),
    )


def chirality_matrix(
    signature: SpacetimeSignature = SpacetimeSignature.EUCLIDEAN,
) -> np.ndarray:
    gamma = (
        lorentzian_gamma_matrices()
        if signature is SpacetimeSignature.LORENTZIAN_PLUS_MINUS
        else euclidean_gamma_matrices()
    )
    product = gamma[0] @ gamma[1] @ gamma[2] @ gamma[3]
    return 1j * product if signature is SpacetimeSignature.LORENTZIAN_PLUS_MINUS else product


def pontryagin_pairing(
    first_plane: tuple[Sequence[float], Sequence[float]],
    second_plane: tuple[Sequence[float], Sequence[float]],
    signature: SpacetimeSignature = SpacetimeSignature.EUCLIDEAN,
) -> complex:
    """Finite parity-odd probe ``tr(gamma5 Sigma_1 Sigma_2)``."""

    first = spin_plane_generator(*first_plane, signature)
    second = spin_plane_generator(*second_plane, signature)
    return complex(np.trace(chirality_matrix(signature) @ first @ second))

