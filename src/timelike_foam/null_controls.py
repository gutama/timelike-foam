"""Null controls for changes of integrated SL(2,C) coordinates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .conventions import EvidenceTier

ComplexIntegrand = Callable[[np.ndarray], complex]


def random_su2(rng: np.random.Generator) -> np.ndarray:
    quaternion = rng.standard_normal(4)
    quaternion /= np.linalg.norm(quaternion)
    a, b, c, d = quaternion
    return np.array(
        [[a - 1j * d, -c - 1j * b], [c - 1j * b, a + 1j * d]],
        dtype=complex,
    )


def cartan_element(u: np.ndarray, rapidity: float, v: np.ndarray) -> np.ndarray:
    radial = np.diag([np.exp(rapidity / 2.0), np.exp(-rapidity / 2.0)])
    return u @ radial @ v.conj().T


def cartan_inverse_element(u: np.ndarray, rapidity: float, v: np.ndarray) -> np.ndarray:
    """Inversion expressed with the same nonnegative Cartan rapidity."""

    rotation = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)
    return cartan_element(v @ rotation, rapidity, u @ rotation)


def default_test_integrand(group_element: np.ndarray) -> complex:
    gram = group_element @ group_element.conj().T
    damping = np.exp(-0.5 * np.trace(gram).real)
    return complex(
        damping
        * (
            1.0
            + 0.23 * group_element[0, 1]
            - 0.17j * group_element[1, 0]
        )
    )


@dataclass(frozen=True)
class CoordinateInversionNullResult:
    algebraic_max_residual: float
    forward_integral: complex
    inverted_integral: complex
    integral_difference: float
    base_samples: int
    radial_cutoff: float
    map_category: str = "integrated-coordinate-reparametrization"
    evidence: EvidenceTier = EvidenceTier.EXACT


def coordinate_inversion_null_control(
    *,
    base_samples: int = 256,
    radial_cutoff: float = 3.0,
    seed: int = 17,
    integrand: ComplexIntegrand = default_test_integrand,
) -> CoordinateInversionNullResult:
    """Evaluate an inversion-closed quadrature for the Cartan Haar measure.

    SU(2) factors are sampled with Haar-distributed unit quaternions. The radial
    proposal is uniform and each sample is paired with its exact inverse at the
    same ``sinh(r)^2`` Haar weight. Equality is therefore an exact finite
    change-of-variable control, independent of Monte Carlo convergence.
    """

    if base_samples < 1:
        raise ValueError("base_samples must be positive")
    if radial_cutoff <= 0:
        raise ValueError("radial_cutoff must be positive")
    rng = np.random.default_rng(seed)
    elements: list[np.ndarray] = []
    weights: list[float] = []
    algebraic_residual = 0.0
    for _ in range(base_samples):
        u, v = random_su2(rng), random_su2(rng)
        rapidity = float(rng.uniform(0.0, radial_cutoff))
        group = cartan_element(u, rapidity, v)
        inverse = cartan_inverse_element(u, rapidity, v)
        algebraic_residual = max(
            algebraic_residual,
            float(np.linalg.norm(inverse - np.linalg.inv(group))),
        )
        weight = float(np.sinh(rapidity) ** 2)
        elements.extend((group, inverse))
        weights.extend((weight, weight))

    normalization = sum(weights)
    forward = sum(
        weight * integrand(group) for group, weight in zip(elements, weights, strict=True)
    ) / normalization
    inverted = sum(
        weight * integrand(np.linalg.inv(group))
        for group, weight in zip(elements, weights, strict=True)
    ) / normalization
    return CoordinateInversionNullResult(
        algebraic_max_residual=algebraic_residual,
        forward_integral=complex(forward),
        inverted_integral=complex(inverted),
        integral_difference=float(abs(forward - inverted)),
        base_samples=base_samples,
        radial_cutoff=radial_cutoff,
    )

