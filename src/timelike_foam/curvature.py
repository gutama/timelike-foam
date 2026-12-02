"""Regge hinges, spin holonomies, and finite curvature diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .conventions import EvidenceTier, SpacetimeSignature
from .focusing import covariant_laplacian
from .lorentz import I2, MINKOWSKI_METRIC, PAULI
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


def hyperbolic_obstruction_formula(deficit: float) -> float:
    """``det(I-U_spin)=16 sinh^4(deficit/4)`` for a Dirac spinor boost."""

    return float(16.0 * np.sinh(deficit / 4.0) ** 4)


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



# ---------------------------------------------------------------------------
# Null (parabolic) hinges and non-spectral detectors
# ---------------------------------------------------------------------------

_ROOT_HALF = 1.0 / np.sqrt(2.0)
NULL_DIRECTION = (_ROOT_HALF, 0.0, 0.0, _ROOT_HALF)
"""``n_+ = (gamma_0 + gamma_3)/sqrt 2``: ``n_+^2 = 0`` and ``{n_+, n_-} = 2``."""
CONJUGATE_NULL_DIRECTION = (_ROOT_HALF, 0.0, 0.0, -_ROOT_HALF)
TRANSVERSE_DIRECTION = (0.0, 1.0, 0.0, 0.0)

HINGE_PLANES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "elliptic": ((0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    "hyperbolic": ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)),
    "parabolic": (NULL_DIRECTION, TRANSVERSE_DIRECTION),
}
"""Reference generator planes; ``parabolic`` is ``n_+ wedge e_1``."""


def _minkowski(left: Sequence[float], right: Sequence[float]) -> float:
    return float(np.asarray(left, dtype=float) @ MINKOWSKI_METRIC @ np.asarray(right, dtype=float))


def dirac_fiber_metric(normal: Sequence[float] = (1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """Positive Dirac-spinor fiber metric ``H(N) = gamma_0 N-slash``.

    Hermitian with eigenvalues ``N^0 +/- |N|`` for a future-timelike ``N``.
    For a spinor transformation ``S`` with ``S N-slash S^{-1} = (Lambda N)-slash``
    it obeys ``H(Lambda N) = S^{-dagger} H(N) S^{-1}``. The invariant Dirac
    adjoint ``gamma_0`` is indefinite; ``H(N)`` trades invariance for
    positivity by carrying an observer.
    """

    vector = np.asarray(normal, dtype=float)
    if vector.shape != (4,) or not vector[0] > np.linalg.norm(vector[1:]):
        raise ValueError("the fiber metric needs a future-directed timelike normal")
    gamma = lorentzian_gamma_matrices()
    return gamma[0] @ clifford_slash(vector)


def holonomy_metric_defect(holonomy: np.ndarray, fiber_metric: np.ndarray) -> float:
    """Non-spectral detector ``tr(H^{-1} (U-I)^dagger H (U-I))``.

    Nonnegative, zero exactly when ``U = I``, and invariant under the joint
    action ``U -> g U g^{-1}``, ``H -> g^{-dagger} H g^{-1}``. It is not a class
    function of ``U``: it reads the holonomy relative to the observer in ``H``.
    """

    holonomy = np.asarray(holonomy, dtype=complex)
    metric = np.asarray(fiber_metric, dtype=complex)
    if holonomy.shape != metric.shape or holonomy.shape[0] != holonomy.shape[1]:
        raise ValueError("holonomy and fiber metric must be square with equal shape")
    defect = holonomy - np.eye(len(holonomy))
    value = np.trace(np.linalg.solve(metric, defect.conj().T @ metric @ defect))
    return float(value.real)


def directed_two_site_determinant(
    holonomy: np.ndarray,
    first_hopping: np.ndarray,
    second_hopping: np.ndarray,
    diagonal: float = 2.0,
) -> complex:
    """``det [[d I, C_1 U], [C_2, d I]] = det(d^2 I - C_1 U C_2)``.

    Invariant when ``U`` and the vector-valued hoppings ``C_i`` are
    transformed together; not a function of the conjugacy class of ``U``.
    """

    holonomy = np.asarray(holonomy, dtype=complex)
    size = len(holonomy)
    identity = np.eye(size, dtype=complex)
    block = np.block(
        [
            [diagonal * identity, np.asarray(first_hopping, dtype=complex) @ holonomy],
            [np.asarray(second_hopping, dtype=complex), diagonal * identity],
        ]
    )
    return complex(np.linalg.det(block))


def null_two_site_formula(strength: float) -> float:
    """Closed form in ``(+---)``: ``(25 + 4 s)^2`` for ``U = exp(s n_+ e_1 / 2)``.

    With ``tau = s/2`` this is ``(25 + 8 tau)^2``. The same Clifford vectors
    in the ``(3,1)`` convention of the Shear Clocks paper give
    ``(9 - 8 tau)^2``; the two differ because ``gamma_1^2 = -1`` here.
    """

    return float((25.0 + 4.0 * strength) ** 2)


@dataclass(frozen=True)
class NullHinge:
    """A parabolic hinge: its holonomy is a null rotation ``exp(s/2 l e)``.

    ``ReggeHinge`` requires a positive area and contributes ``A epsilon`` to
    the Regge action; a null triangle has zero area, so it is kept separate.
    The strength ``s`` is frame dependent: a boost along ``l`` rescales it,
    and every ``s != 0`` gives a conjugate holonomy. Hence
    ``det(I - U) = 0`` for all ``s`` and only frame-carrying detectors see it.
    """

    label: tuple[int, int, int] | str
    strength: float
    null_direction: tuple[float, float, float, float] = NULL_DIRECTION
    transverse: tuple[float, float, float, float] = TRANSVERSE_DIRECTION
    conjugate_direction: tuple[float, float, float, float] = CONJUGATE_NULL_DIRECTION
    kind: str = "parabolic"
    evidence: EvidenceTier = EvidenceTier.MODEL

    def __post_init__(self) -> None:
        if self.kind != "parabolic":
            raise ValueError("a null hinge has parabolic kind")
        null, transverse, conjugate = self.null_direction, self.transverse, self.conjugate_direction
        checks = (
            abs(_minkowski(null, null)) < 1e-12,
            abs(_minkowski(conjugate, conjugate)) < 1e-12,
            abs(_minkowski(null, conjugate) - 1.0) < 1e-12,
            abs(_minkowski(transverse, transverse) + 1.0) < 1e-12,
            abs(_minkowski(null, transverse)) < 1e-12,
            abs(_minkowski(conjugate, transverse)) < 1e-12,
        )
        if not all(checks):
            raise ValueError(
                "need null l, n with l.n = 1 and a unit spacelike transverse vector orthogonal to both"
            )

    @property
    def generator(self) -> np.ndarray:
        return spin_plane_generator(self.null_direction, self.transverse)

    @property
    def holonomy(self) -> np.ndarray:
        return expm(self.strength * self.generator)

    @property
    def spectral_obstruction(self) -> complex:
        return spin_holonomy_obstruction(self.holonomy)

    def metric_defect(self, observer: Sequence[float] = (1.0, 0.0, 0.0, 0.0)) -> float:
        return holonomy_metric_defect(self.holonomy, dirac_fiber_metric(observer))

    def two_site_determinant(self, diagonal: float = 2.0) -> complex:
        transverse = clifford_slash(self.transverse)
        return directed_two_site_determinant(
            self.holonomy,
            transverse + clifford_slash(self.conjugate_direction),
            transverse,
            diagonal,
        )


# ---------------------------------------------------------------------------
# Boson companion of the hinge-link ring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BosonHingeRingResult:
    kind: str
    holonomy: np.ndarray
    laplacian: np.ndarray
    log_determinant: float
    spectral_gap: float
    holonomy_metric_defect: float
    fermion: HingeLinkResult
    evidence: EvidenceTier = EvidenceTier.MODEL


def boson_hinge_ring(
    deficit: float,
    *,
    kind: str = "elliptic",
    sites: int = 4,
    mass: float = 0.3,
    observer: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
) -> BosonHingeRingResult:
    """``H``-metric boson Laplacian on the ring of ``hinge_link_dirac``.

    Same sites, same Dirac-spinor holonomy on the closing link, fiber metric
    ``dirac_fiber_metric(observer)`` at every site. The fermion ring result for
    the same plane is attached for comparison.
    """

    if kind not in HINGE_PLANES:
        raise ValueError(f"kind must be one of {tuple(HINGE_PLANES)}")
    if sites < 3:
        raise ValueError("a hinge link requires at least three sites")
    normal_1, normal_2 = HINGE_PLANES[kind]
    holonomy = spin_holonomy(deficit, normal_1, normal_2)
    links = [np.eye(4, dtype=complex) for _ in range(sites)]
    links[-1] = holonomy
    vertices = tuple(range(sites))
    edges = tuple((index, (index + 1) % sites) for index in vertices)
    metric = dirac_fiber_metric(observer)
    laplacian = covariant_laplacian(
        vertices, edges, links, mass, fiber_metrics=[metric] * sites
    )
    eigenvalues = np.linalg.eigvalsh(laplacian)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_determinant = float(np.sum(np.log(np.clip(eigenvalues, 0.0, None))))
    return BosonHingeRingResult(
        kind=kind,
        holonomy=holonomy,
        laplacian=laplacian,
        log_determinant=log_determinant,
        spectral_gap=float(eigenvalues[0]),
        holonomy_metric_defect=holonomy_metric_defect(holonomy, metric),
        fermion=hinge_link_dirac(
            deficit, sites=sites, mass=mass, normal_1=normal_1, normal_2=normal_2
        ),
    )


def elliptic_boson_ring_determinant(deficit: float, *, sites: int = 4, mass: float = 0.3) -> float:
    """Closed form ``(2 cosh(n a) - 2 cos(deficit/2))^4`` with ``cosh a = 1 + m^2/2``.

    Valid for an elliptic holonomy and an observer it preserves. At ``m = 0``
    it equals ``det(I - U)^2``, the square of the fermion obstruction.
    """

    alpha = np.arccosh(1.0 + 0.5 * mass**2)
    return float((2.0 * np.cosh(sites * alpha) - 2.0 * np.cos(deficit / 2.0)) ** 4)
