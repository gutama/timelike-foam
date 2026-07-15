"""Cutoff-explicit SU(1,1) discrete-series representations."""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma

import numpy as np
from scipy.linalg import expm

from .conventions import CHSeries, EvidenceTier


@dataclass(frozen=True)
class SU11Generators:
    k0: np.ndarray
    k1: np.ndarray
    k2: np.ndarray
    k_plus: np.ndarray
    k_minus: np.ndarray
    k: float
    series: CHSeries
    cutoff: int
    evidence: EvidenceTier = EvidenceTier.TRUNCATED
    continuous_parity: float | None = None

    @property
    def dimension(self) -> int:
        return self.cutoff

    def casimir(self) -> np.ndarray:
        return self.k0 @ self.k0 - self.k1 @ self.k1 - self.k2 @ self.k2

    def boost(self, rapidity: float, axis: int = 1) -> np.ndarray:
        generator = self.k1 if axis == 1 else self.k2
        return expm(-1j * float(rapidity) * generator)


def discrete_series_generators(k: float, cutoff: int, series: CHSeries) -> SU11Generators:
    """Return a finite section of D_k^+ or its contragredient D_k^-.

    The top-state commutator defect is an unavoidable cutoff effect. Algebra and
    Casimir checks should therefore be evaluated on the interior projector.
    """

    if cutoff < 2:
        raise ValueError("cutoff must be at least 2")
    if k < 0.5 or abs(2.0 * k - round(2.0 * k)) > 1e-12:
        raise ValueError("k must be a half-integer >= 1/2")
    if series not in (CHSeries.DISCRETE_PLUS, CHSeries.DISCRETE_MINUS):
        raise NotImplementedError("only D+ and D- are implemented")

    n = np.arange(cutoff, dtype=float)
    k0 = np.diag(k + n).astype(complex)
    k_plus = np.zeros((cutoff, cutoff), dtype=complex)
    for level in range(cutoff - 1):
        k_plus[level + 1, level] = np.sqrt((level + 1.0) * (2.0 * k + level))
    k_minus = k_plus.conj().T
    k1 = 0.5 * (k_plus + k_minus)
    k2 = (k_plus - k_minus) / (2j)

    if series is CHSeries.DISCRETE_MINUS:
        # Contragredient realization: the canonical pair sum is exactly
        # invariant at every finite cutoff.
        k0, k1, k2 = (-k0.T, -k1.T, -k2.T)
        k_plus = k1 + 1j * k2
        k_minus = k1 - 1j * k2

    return SU11Generators(k0, k1, k2, k_plus, k_minus, k, series, cutoff)


def continuous_series_generators(
    s: float,
    cutoff: int,
    parity: float = 0.0,
) -> SU11Generators:
    """Symmetric finite section of an SU(1,1) principal continuous series.

    The basis is ``|m>`` with ``m=n+parity`` and ``n=-cutoff,...,+cutoff``.
    With ``K+|m> = sqrt((m+1/2)^2+s^2)|m+1>``, the interior Casimir is
    ``-(s^2+1/4)``. Boundary commutator defects are explicit cutoff effects.
    """

    if s < 0:
        raise ValueError("continuous label s must be nonnegative")
    if cutoff < 1:
        raise ValueError("continuous cutoff must be at least 1")
    if parity not in (0.0, 0.5):
        raise ValueError("continuous parity must be 0 or 1/2")
    m = np.arange(-cutoff, cutoff + 1, dtype=float) + parity
    dimension = len(m)
    k0 = np.diag(m).astype(complex)
    k_plus = np.zeros((dimension, dimension), dtype=complex)
    for index in range(dimension - 1):
        coefficient = np.sqrt((m[index] + 0.5) ** 2 + s**2)
        k_plus[index + 1, index] = coefficient
    k_minus = k_plus.conj().T
    k1 = 0.5 * (k_plus + k_minus)
    k2 = (k_plus - k_minus) / (2j)
    return SU11Generators(
        k0=k0,
        k1=k1,
        k2=k2,
        k_plus=k_plus,
        k_minus=k_minus,
        k=s,
        series=CHSeries.CONTINUOUS,
        cutoff=dimension,
        continuous_parity=parity,
    )


def continuous_algebra_residuals(
    generators: SU11Generators,
    margin: int = 1,
) -> dict[str, float]:
    """Interior algebra and Casimir residuals for a continuous finite section."""

    if generators.series is not CHSeries.CONTINUOUS:
        raise ValueError("continuous residuals require a continuous-series section")
    if 2 * margin >= generators.cutoff:
        raise ValueError("continuous margin removes the entire finite section")
    p = np.zeros((generators.cutoff, generators.cutoff), dtype=complex)
    p[margin:-margin, margin:-margin] = np.eye(generators.cutoff - 2 * margin)

    def restricted_norm(matrix: np.ndarray) -> float:
        return float(np.linalg.norm(p @ matrix @ p))

    k0, k1, k2 = generators.k0, generators.k1, generators.k2
    target = -(generators.k**2 + 0.25) * np.eye(generators.cutoff)
    return {
        "[K0,K1]-iK2": restricted_norm(k0 @ k1 - k1 @ k0 - 1j * k2),
        "[K0,K2]+iK1": restricted_norm(k0 @ k2 - k2 @ k0 + 1j * k1),
        "[K1,K2]+iK0": restricted_norm(k1 @ k2 - k2 @ k1 + 1j * k0),
        "Casimir+s^2+1/4": restricted_norm(generators.casimir() - target),
    }


def continuous_plancherel_density(s: float, parity: float = 0.0) -> float:
    """SU(1,1) principal-series density in the package normalization.

    The overall constant is conventional. The even sector uses ``s*tanh(pi*s)``
    and the odd sector ``s*coth(pi*s)``; the removable ``s=0`` limit is handled
    explicitly.
    """

    if s < 0:
        raise ValueError("s must be nonnegative")
    if parity == 0.0:
        return float(s * np.tanh(np.pi * s))
    if parity == 0.5:
        if s == 0:
            return float(1.0 / np.pi)
        return float(s / np.tanh(np.pi * s))
    raise ValueError("continuous parity must be 0 or 1/2")


def continuous_quadrature(
    s_max: float,
    points: int,
    parity: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and Plancherel-weighted weights on ``[0,s_max]``."""

    if s_max <= 0 or points < 2:
        raise ValueError("s_max must be positive and points must be at least 2")
    x, w = np.polynomial.legendre.leggauss(points)
    nodes = 0.5 * s_max * (x + 1.0)
    weights = 0.5 * s_max * w
    density = np.array([continuous_plancherel_density(s, parity) for s in nodes])
    return nodes, weights * density


def interior_projector(cutoff: int, margin: int = 1) -> np.ndarray:
    if margin < 1 or margin >= cutoff:
        raise ValueError("margin must lie between 1 and cutoff-1")
    projector = np.zeros((cutoff, cutoff), dtype=complex)
    projector[: cutoff - margin, : cutoff - margin] = np.eye(cutoff - margin)
    return projector


def algebra_residuals(generators: SU11Generators, margin: int = 1) -> dict[str, float]:
    p = interior_projector(generators.cutoff, margin)

    def restricted_norm(matrix: np.ndarray) -> float:
        return float(np.linalg.norm(p @ matrix @ p))

    k0, k1, k2 = generators.k0, generators.k1, generators.k2
    target = generators.k * (generators.k - 1.0) * np.eye(generators.cutoff)
    return {
        "[K0,K1]-iK2": restricted_norm(k0 @ k1 - k1 @ k0 - 1j * k2),
        "[K0,K2]+iK1": restricted_norm(k0 @ k2 - k2 @ k0 + 1j * k1),
        "[K1,K2]+iK0": restricted_norm(k1 @ k2 - k2 @ k1 + 1j * k0),
        "Casimir-k(k-1)": restricted_norm(generators.casimir() - target),
    }


def perelomov_coherent_state(
    k: float,
    zeta: complex,
    cutoff: int,
    series: CHSeries,
) -> np.ndarray:
    """Normalized finite section of a Perelomov D_k^+ packet.

    D_k^- is represented by the conjugate dual packet. The returned state is
    normalized after truncation; its omitted tail is reported separately by
    :func:`coherent_tail_bound`.
    """

    if abs(zeta) >= 1.0:
        raise ValueError("SU(1,1) disk coordinate zeta must satisfy |zeta| < 1")
    if series not in (CHSeries.DISCRETE_PLUS, CHSeries.DISCRETE_MINUS):
        raise NotImplementedError("continuous-series coherent packets are not implemented")
    coeff = np.empty(cutoff, dtype=complex)
    prefactor = (1.0 - abs(zeta) ** 2) ** k
    for n in range(cutoff):
        log_binomial = lgamma(2.0 * k + n) - lgamma(2.0 * k) - lgamma(n + 1.0)
        coeff[n] = prefactor * np.exp(0.5 * log_binomial) * zeta**n
    if series is CHSeries.DISCRETE_MINUS:
        coeff = coeff.conj()
    norm = np.linalg.norm(coeff)
    if norm == 0:
        raise FloatingPointError("coherent packet underflowed at this cutoff")
    return coeff / norm


def coherent_tail_bound(k: float, zeta: complex, cutoff: int) -> float:
    """Exact omitted probability mass of the normalized infinite D_k^+ packet.

    The finite sum is stable for the small and moderate cutoffs targeted here.
    """

    retained = 0.0
    radius2 = abs(zeta) ** 2
    prefactor2 = (1.0 - radius2) ** (2.0 * k)
    for n in range(cutoff):
        log_binomial = lgamma(2.0 * k + n) - lgamma(2.0 * k) - lgamma(n + 1.0)
        retained += prefactor2 * np.exp(log_binomial) * radius2**n
    return float(max(0.0, 1.0 - retained))
