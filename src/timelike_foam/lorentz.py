"""Lorentz, holonomy, and spacetime-algebra backend.

Conceptual layer
----------------
The algebra is real ``Cl(1,3)`` with signature ``(+---)``. Lorentz spin
holonomies are normalized even versors, tetrad legs are vectors, elementary
areas are simple grade-two blades, and integrated curvature uses
``R = exp(-Omega/2)``.

Implementation layer
--------------------
Multivectors are dense 16-component NumPy arrays indexed by blade bitmasks.
The independent 2x2 Hermitian-matrix realization of ``SL(2,C)`` is retained as
an invariant cross-check; it is not conflated with the Clifford object.
"""

from __future__ import annotations

import cmath
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .conventions import EvidenceTier

MINKOWSKI_METRIC = np.diag([1.0, -1.0, -1.0, -1.0])
I2 = np.eye(2, dtype=complex)
PAULI = (
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    np.array([[0.0, -1j], [1j, 0.0]], dtype=complex),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
)
SIGMA_MU = (I2, *PAULI)

_METRIC = (1.0, -1.0, -1.0, -1.0)
_DIMENSION = 16
_GRADES = tuple(mask.bit_count() for mask in range(_DIMENSION))
_PSEUDOSCALAR = 15


def _blade_product(left: int, right: int) -> tuple[float, int]:
    result = left
    sign = 1.0
    bit = 0
    remainder = right
    while remainder:
        if remainder & 1:
            higher = (result & ~((1 << (bit + 1)) - 1)).bit_count()
            if higher & 1:
                sign = -sign
            if result & (1 << bit):
                result ^= 1 << bit
                sign *= _METRIC[bit]
            else:
                result |= 1 << bit
        remainder >>= 1
        bit += 1
    return sign, result


_PRODUCT_SIGN = np.zeros((_DIMENSION, _DIMENSION))
_PRODUCT_MASK = np.zeros((_DIMENSION, _DIMENSION), dtype=int)
for _left in range(_DIMENSION):
    for _right in range(_DIMENSION):
        _sign, _mask = _blade_product(_left, _right)
        _PRODUCT_SIGN[_left, _right] = _sign
        _PRODUCT_MASK[_left, _right] = _mask


def geometric_product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Geometric product of two dense ``Cl(1,3)`` multivectors."""

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != (_DIMENSION,) or right.shape != (_DIMENSION,):
        raise ValueError("Cl(1,3) multivectors must have shape (16,)")
    result = np.zeros(_DIMENSION)
    for i in np.flatnonzero(left):
        for j in np.flatnonzero(right):
            result[_PRODUCT_MASK[i, j]] += (
                _PRODUCT_SIGN[i, j] * left[i] * right[j]
            )
    return result


def outer_product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Exterior product, retaining only disjoint basis blades."""

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    result = np.zeros(_DIMENSION)
    for i in np.flatnonzero(left):
        for j in np.flatnonzero(right):
            if i & j:
                continue
            result[_PRODUCT_MASK[i, j]] += (
                _PRODUCT_SIGN[i, j] * left[i] * right[j]
            )
    return result


def reverse(multivector: np.ndarray) -> np.ndarray:
    """Clifford reverse ``~A``."""

    result = np.asarray(multivector, dtype=float).copy()
    if result.shape != (_DIMENSION,):
        raise ValueError("Cl(1,3) multivectors must have shape (16,)")
    for mask, blade_grade in enumerate(_GRADES):
        if (blade_grade * (blade_grade - 1) // 2) & 1:
            result[mask] *= -1.0
    return result


def grade(multivector: np.ndarray, blade_grade: int) -> np.ndarray:
    result = np.zeros(_DIMENSION)
    for mask, value in enumerate(np.asarray(multivector, dtype=float)):
        if _GRADES[mask] == blade_grade:
            result[mask] = value
    return result


def basis_vector(index: int) -> np.ndarray:
    if index not in range(4):
        raise ValueError("basis-vector index must be 0, 1, 2, or 3")
    result = np.zeros(_DIMENSION)
    result[1 << index] = 1.0
    return result


def vector_multivector(components: Sequence[float]) -> np.ndarray:
    components = np.asarray(components, dtype=float)
    if components.shape != (4,):
        raise ValueError("a spacetime vector must have four components")
    return sum(
        (components[index] * basis_vector(index) for index in range(4)),
        start=np.zeros(_DIMENSION),
    )


ONE = np.zeros(_DIMENSION)
ONE[0] = 1.0
BOOST_BLADES = tuple(
    geometric_product(basis_vector(index), basis_vector(0)) for index in range(4)
)
PSEUDOSCALAR = geometric_product(
    geometric_product(BOOST_BLADES[1], BOOST_BLADES[2]), BOOST_BLADES[3]
)


def sl2c_from_coefficients(coefficients: Sequence[complex]) -> np.ndarray:
    """Return ``A=a0 I+a_i sigma_i`` and require ``det(A)=1`` numerically."""

    values = np.asarray(coefficients, dtype=complex)
    if values.shape != (4,):
        raise ValueError("SL(2,C) coefficients must have shape (4,)")
    return values[0] * I2 + sum(
        (values[index] * PAULI[index - 1] for index in range(1, 4)),
        start=np.zeros((2, 2), dtype=complex),
    )


def sl2c_coefficients(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.shape != (2, 2):
        raise ValueError("an SL(2,C) matrix must have shape (2,2)")
    return np.array(
        [0.5 * np.trace(matrix)]
        + [0.5 * np.trace(sigma @ matrix) for sigma in PAULI],
        dtype=complex,
    )


def normalize_sl2c(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=complex)
    determinant = np.linalg.det(matrix)
    if abs(determinant) < 1e-14:
        raise ValueError("cannot normalize a singular matrix to SL(2,C)")
    return matrix / np.sqrt(determinant)


def random_sl2c(rng: np.random.Generator) -> np.ndarray:
    for _ in range(100):
        matrix = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        if abs(np.linalg.det(matrix)) > 1e-12:
            return normalize_sl2c(matrix)
    raise RuntimeError("failed to sample a nonsingular SL(2,C) element")


def lorentz_from_sl2c(matrix: np.ndarray) -> np.ndarray:
    """Induced proper Lorentz matrix from ``X -> A X A^dagger``."""

    matrix = np.asarray(matrix, dtype=complex)
    if matrix.shape != (2, 2):
        raise ValueError("an SL(2,C) matrix must have shape (2,2)")
    result = np.zeros((4, 4))
    for column, sigma in enumerate(SIGMA_MU):
        transformed = matrix @ sigma @ matrix.conj().T
        for row, probe in enumerate(SIGMA_MU):
            result[row, column] = (0.5 * np.trace(probe @ transformed)).real
    return result


def versor_from_sl2c(matrix: np.ndarray) -> np.ndarray:
    """Map the 2x2 substrate to its normalized even ``Cl(1,3)`` versor."""

    coefficients = sl2c_coefficients(matrix)
    result = coefficients[0].real * ONE + coefficients[0].imag * PSEUDOSCALAR
    for index in range(1, 4):
        result = (
            result
            + coefficients[index].real * BOOST_BLADES[index]
            + coefficients[index].imag
            * geometric_product(PSEUDOSCALAR, BOOST_BLADES[index])
        )
    return result


def sandwich(versor: np.ndarray, multivector: np.ndarray) -> np.ndarray:
    return geometric_product(
        geometric_product(versor, multivector), reverse(versor)
    )


def lorentz_from_versor(versor: np.ndarray) -> np.ndarray:
    result = np.zeros((4, 4))
    for column in range(4):
        transformed = sandwich(versor, basis_vector(column))
        for row in range(4):
            result[row, column] = transformed[1 << row]
    return result


def bivector_from_vectors(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    return outer_product(vector_multivector(left), vector_multivector(right))


def bivector_invariants(bivector: np.ndarray) -> tuple[float, float]:
    square = geometric_product(bivector, bivector)
    return float(square[0]), float(square[_PSEUDOSCALAR])


def classify_bivector(
    bivector: np.ndarray,
    tolerance: float = 1e-9,
) -> tuple[str, float, float]:
    scalar, pseudoscalar = bivector_invariants(bivector)
    if abs(pseudoscalar) > tolerance:
        kind = "loxodromic"
    elif scalar < -tolerance:
        kind = "elliptic"
    elif scalar > tolerance:
        kind = "hyperbolic"
    else:
        kind = "parabolic"
    return kind, scalar, pseudoscalar


def _center_to_complex(multivector: np.ndarray) -> complex:
    return complex(multivector[0], multivector[_PSEUDOSCALAR])


def _complex_to_center(value: complex) -> np.ndarray:
    result = np.zeros(_DIMENSION)
    result[0] = value.real
    result[_PSEUDOSCALAR] = value.imag
    return result


def _center_multiply(value: complex, multivector: np.ndarray) -> np.ndarray:
    return geometric_product(_complex_to_center(value), multivector)


def bivector_exp(bivector: np.ndarray) -> np.ndarray:
    """Exponential of an arbitrary Lorentz bivector, including loxodromic ones."""

    scalar, pseudoscalar = bivector_invariants(bivector)
    zeta_squared = -complex(scalar, pseudoscalar)
    if abs(zeta_squared) < 1e-18:
        return ONE + bivector
    zeta = cmath.sqrt(zeta_squared)
    unit_blade = _center_multiply(1.0 / zeta, bivector)
    return _complex_to_center(cmath.cos(zeta)) + _center_multiply(
        cmath.sin(zeta), unit_blade
    )


def bivector_log(versor: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Validated principal logarithm of a proper even Lorentz versor."""

    alpha = _center_to_complex(grade(versor, 0) + grade(versor, 4))
    bivector_part = grade(versor, 2)
    scalar, pseudoscalar = bivector_invariants(bivector_part)
    sigma = complex(scalar, pseudoscalar)
    if abs(sigma) < 1e-18:
        if np.linalg.norm(versor - ONE) < tolerance:
            return np.zeros(_DIMENSION)
        raise ValueError("the principal bivector logarithm is singular at this central versor")
    for sign in (1.0, -1.0):
        sine = sign * cmath.sqrt(-sigma)
        unit_blade = _center_multiply(1.0 / sine, bivector_part)
        zeta = -1j * cmath.log(alpha + 1j * sine)
        candidate = _center_multiply(zeta, unit_blade)
        if np.linalg.norm(bivector_exp(candidate) - versor) < tolerance * max(
            1.0, np.linalg.norm(versor)
        ):
            return candidate
    raise RuntimeError("no logarithm branch reconstructed the supplied versor")


def bivector_split(bivector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Commuting elliptic and hyperbolic parts of a Lorentz bivector."""

    scalar, pseudoscalar = bivector_invariants(bivector)
    zeta_squared = -complex(scalar, pseudoscalar)
    if abs(zeta_squared) < 1e-18:
        return bivector.copy(), np.zeros(_DIMENSION)
    zeta = cmath.sqrt(zeta_squared)
    unit_blade = _center_multiply(1.0 / zeta, bivector)
    elliptic = zeta.real * unit_blade
    hyperbolic = _center_multiply(1j * zeta.imag, unit_blade)
    return elliptic, hyperbolic


def curvature_from_versor(versor: np.ndarray) -> np.ndarray:
    """Integrated curvature ``Omega`` in the convention ``R=exp(-Omega/2)``."""

    return -2.0 * bivector_log(versor)


def versor_from_curvature(curvature: np.ndarray) -> np.ndarray:
    return bivector_exp(-0.5 * np.asarray(curvature, dtype=float))


def ordered_holonomy(links: Iterable[np.ndarray]) -> np.ndarray:
    """Ordered matrix holonomy with links multiplied in iteration order."""

    result = I2.copy()
    count = 0
    for link in links:
        result = result @ np.asarray(link, dtype=complex)
        count += 1
    if count == 0:
        raise ValueError("a holonomy requires at least one link")
    return result


def transport_tetrad(
    matrix: np.ndarray,
    seed_tetrad: np.ndarray | None = None,
) -> np.ndarray:
    """Transport a seed tetrad with the Lorentz matrix induced by ``SL(2,C)``."""

    seed = np.eye(4) if seed_tetrad is None else np.asarray(seed_tetrad, dtype=float)
    if seed.shape != (4, 4):
        raise ValueError("a tetrad must have shape (4,4), with legs as columns")
    return lorentz_from_sl2c(matrix) @ seed


def tetrad_area_blades(tetrad: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    tetrad = np.asarray(tetrad, dtype=float)
    if tetrad.shape != (4, 4):
        raise ValueError("a tetrad must have shape (4,4), with legs as columns")
    return {
        (left, right): 0.5
        * bivector_from_vectors(tetrad[:, left], tetrad[:, right])
        for left in range(4)
        for right in range(left + 1, 4)
    }


def simplicity_invariant_ray(gamma: float, rotation_norm_squared: float = 1.0) -> tuple[float, float]:
    """Classical invariant ray from ``K=gamma L`` in the paper convention.

    Returns ``(s,p)=((gamma^2-1)L^2, 2 gamma L^2)``. This is a
    convention-sensitive classical bridge, not the weak quantum simplicity
    condition itself.
    """

    if gamma == 0:
        raise ValueError("gamma must be nonzero")
    return (
        float((gamma**2 - 1.0) * rotation_norm_squared),
        float(2.0 * gamma * rotation_norm_squared),
    )


@dataclass(frozen=True)
class LorentzValidation:
    determinant_residual: float
    versor_norm_residual: float
    matrix_versor_residual: float
    metric_residual: float
    determinant_lorentz_residual: float
    time_orientation_margin: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def validate_sl2c_lorentz(matrix: np.ndarray) -> LorentzValidation:
    matrix = np.asarray(matrix, dtype=complex)
    versor = versor_from_sl2c(matrix)
    lorentz_matrix = lorentz_from_sl2c(matrix)
    versor_norm = geometric_product(versor, reverse(versor))
    return LorentzValidation(
        determinant_residual=float(abs(np.linalg.det(matrix) - 1.0)),
        versor_norm_residual=float(np.linalg.norm(versor_norm - ONE)),
        matrix_versor_residual=float(
            np.linalg.norm(lorentz_matrix - lorentz_from_versor(versor))
        ),
        metric_residual=float(
            np.linalg.norm(lorentz_matrix.T @ MINKOWSKI_METRIC @ lorentz_matrix - MINKOWSKI_METRIC)
        ),
        determinant_lorentz_residual=float(abs(np.linalg.det(lorentz_matrix) - 1.0)),
        time_orientation_margin=float(lorentz_matrix[0, 0] - 1.0),
    )

