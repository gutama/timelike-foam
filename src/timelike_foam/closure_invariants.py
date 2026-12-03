"""Invariant states of the four-face closure constraints ``G_a^tot |Psi> = 0``.

``TetrahedronFourFaceCW`` gives each face ``f`` a Weyl algebra
``(q_{f,a}, p_{f,a})`` with ``a = 0, 1, 2``, together with the stabilizer
generators

    L_1 = q_0 p_1 - kappa q_1 p_0,   L_2 = q_0 p_2 - kappa q_2 p_0,   L_3 = q_1 p_2 - q_2 p_1.

These close on ``g_kappa``: ``so(3)`` for ``kappa > 0``, ``iso(2)`` for
``kappa = 0`` and ``so(1, 2)`` for ``kappa < 0``. The closure constraints are
``G_a^tot = sum_f L_a^(f)``. This module represents the algebra by Schrodinger
operators (``q -> x``, ``p -> -i d/dx``) on polynomials in each face's flux
variables ``x = (x_0, x_1, x_2)`` and computes their invariant spaces.

**Per-face carriers.** The ``L_a`` preserve ``Q_kappa(x) = x_0^2 + kappa (x_1^2 + x_2^2)``,
which is the face-area form of ``spacetime_tetrahedron``. They also commute
with the dual Laplacian ``kappa d_0^2 + d_1^2 + d_2^2``. The degree-``l``
harmonic polynomials ``V_l(kappa)`` therefore form a ``g_kappa`` module of
dimension ``2l + 1`` for every ``kappa``, with weights ``-l .. l``. Its
Casimir ``L_1^2 + L_2^2 + kappa L_3^2`` equals ``kappa l (l + 1)`` for every
``kappa`` (vanishing identically on ``V_l(0)``, where ``L_1, L_2`` are
nilpotent).

**One family across the three geometries.** For ``kappa != 0`` the substitution
``x_0 -> x_0 / sqrt(kappa)`` turns ``g_kappa`` into ``g_1``, so

    Inv_kappa(l_1, ..., l_4) = D(kappa) Inv_1(l_1, ..., l_4),
    D(kappa): x_0^a -> kappa^(-a/2) x_0^a.

For ``kappa > 0`` these are the ``SO(3)`` intertwiners. For ``kappa < 0`` the
square root is imaginary: this is Weyl's unitarian trick, and the spaces are
finite-dimensional, non-unitary ``SO(1, 2)`` intertwiners. As ``kappa -> 0``
from either side the family converges, at rate ``O(kappa)``, to the
associated graded of ``Inv_1`` for the ``x_0``-degree filtration. That limit
lies inside the null invariant space ``Inv_0``, which can be larger:
at ``kappa = 0`` every carrier contains the invariant ``x_0^l``, because the
null normal lies inside the tetrahedron and its ``ISO(2)`` stabilizer fixes
it.

**Hilbert-space boundary.** For ``kappa > 0``, ``P(x) exp(-sum_f Q_kappa(x^f)/2)``
is a normalizable invariant state for every invariant polynomial ``P``. For
``kappa <= 0`` the form is indefinite or degenerate, the orbits are
noncompact, and no nonzero invariant state is normalizable in the ambient
Lebesgue Schrodinger Hilbert space. The invariant
polynomials there are not the unitary Conrady-Hnybida intertwiners. Those
need the distributional, regulated constructions that remain the repository's
open gate.

Evidence: the representation and similarity identities are exact (Tier A).
The null chiral kernel is computed over the rationals; Cartesian and compact
kernel coordinates are floating-point with rank and residual validation.
Reading the ``kappa <= 0`` spaces as intertwiners is a continuation, not a
unitary construction.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import comb, fsum, prod

import numpy as np

from .clifford_weyl import CWElement
from .conventions import EvidenceTier
from .spacetime_tetrahedron import TetrahedronFourFaceCW

Monomial = tuple[int, int, int]
_Key = tuple[tuple[int, ...], ...]
_Weight = tuple[int, ...]
_GENERATOR_NAME = re.compile(r"^([qp])(\d+)_([012])$")


def _nonnegative_integer(value: int, name: str) -> int:
    try:
        # Reject bool without calling numpy's deprecated bool __index__.
        parsed = -1 if isinstance(value, (bool, np.bool_)) else operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return parsed


def _validated_spins(spins: Sequence[int]) -> tuple[int, ...]:
    parsed = tuple(_nonnegative_integer(value, "spin") for value in spins)
    if not 1 <= len(parsed) <= 4:
        raise ValueError("between one and four faces are supported")
    return parsed


def _validated_tolerance(tolerance: float) -> float:
    if not np.isfinite(tolerance) or not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must be finite and strictly between zero and one")
    return float(tolerance)


def face_monomials(degree: int) -> tuple[Monomial, ...]:
    """Exponents ``(a_0, a_1, a_2)`` of degree ``degree``, by descending ``a_0`` then ``a_1``."""

    degree = _nonnegative_integer(degree, "degree")
    return tuple(
        (a0, a1, degree - a0 - a1) for a0 in range(degree, -1, -1) for a1 in range(degree - a0, -1, -1)
    )


# ---------------------------------------------------------------------------
# Schrodinger representation of the four-face Clifford-Weyl algebra
# ---------------------------------------------------------------------------


def schrodinger_matrix(element: CWElement, degrees: Mapping[int, int]) -> np.ndarray:
    """Matrix of a four-face ``CW`` element on ``tensor_f Poly_{degrees[f]}``.

    ``q_{f,a}`` acts as multiplication by ``x^(f)_a`` and ``p_{f,a}`` as
    ``-i d/dx^(f)_a`` (requiring canonical ``[q_{f,a}, p_{f',b}] = i delta_{ff'} delta_{ab}``
    on the listed faces). Each normal-ordered word acts right to left. The basis
    is the product of ``face_monomials`` over the listed faces in increasing
    order. The element must involve only listed faces and preserve every
    face degree.
    """

    data = element.algebra.data
    names = data.names
    faces = sorted(_nonnegative_integer(face, "face") for face in degrees)
    position = {face: slot for slot, face in enumerate(faces)}
    generators: list[tuple[str, int, int] | None] = []
    active_indices: list[tuple[int, str, int, int]] = []
    for idx, name in enumerate(names):
        match = _GENERATOR_NAME.match(name)
        if match is None:
            generators.append(None)
        else:
            spec = (match.group(1), int(match.group(2)), int(match.group(3)))
            generators.append(spec)
            if spec[1] in position:
                active_indices.append((idx, *spec))
    for idx, kind, face, axis in active_indices:
        if data.parities[idx] != 0:
            raise ValueError(f"generator {names[idx]} must be bosonic (parity 0)")
        for idx2, kind2, face2, axis2 in active_indices:
            expected = 0.0j
            if face == face2 and axis == axis2 and kind != kind2:
                expected = 1j if kind == "q" else -1j
            if abs(complex(data.form[idx, idx2]) - expected) > 1e-12:
                raise ValueError(
                    "schrodinger_matrix requires canonical [q_{f,a}, p_{f',b}] = i delta_{ff'} delta_{ab}"
                )
    per_face = [face_monomials(degrees[face]) for face in faces]
    basis: list[_Key] = [tuple(m) for m in product(*per_face)]
    index: dict[_Key, int] = {monomial: column for column, monomial in enumerate(basis)}
    result = np.zeros((len(basis), len(basis)), dtype=complex)

    for column, monomial in enumerate(basis):
        start: dict[_Key, complex] = {monomial: 1.0 + 0.0j}
        contributions: dict[_Key, list[complex]] = {}
        for word, coefficient in element.terms.items():
            state = {key: coefficient * value for key, value in start.items()}
            for generator in reversed(word):
                spec_opt = generators[generator]
                if spec_opt is None:
                    raise ValueError(f"generator {names[generator]} is not a face Weyl generator")
                kind, face, axis = spec_opt
                if face not in position:
                    raise ValueError(f"element involves face {face}, which is not in degrees")
                slot = position[face]
                updated: dict[_Key, complex] = {}
                for key, value in state.items():
                    exponents = list(key[slot])
                    if kind == "q":
                        exponents[axis] += 1
                        factor = 1.0 + 0.0j
                    else:
                        if exponents[axis] == 0:
                            continue
                        factor = -1j * exponents[axis]
                        exponents[axis] -= 1
                    new_key = (*key[:slot], tuple(exponents), *key[slot + 1 :])
                    updated[new_key] = updated.get(new_key, 0.0j) + factor * value
                state = updated
            for key, value in state.items():
                contributions.setdefault(key, []).append(value)
        # Degree preservation is a property of the full operator, not of each
        # PBW word. E.g. x_0(Euler-l) annihilates fixed degree l.
        for key, values in contributions.items():
            value = complex(fsum(v.real for v in values), fsum(v.imag for v in values))
            row = index.get(key)
            if row is None:
                if value != 0:
                    raise ValueError("element does not preserve the face degrees")
                continue
            result[row, column] = value
    return result


def _harmonic_operator(kappa: float, degree: int) -> np.ndarray:
    """``kappa d_0^2 + d_1^2 + d_2^2`` from ``Poly_degree`` to ``Poly_{degree-2}``."""

    source = face_monomials(degree)
    if degree < 2:
        return np.zeros((0, len(source)))
    target = {m: row for row, m in enumerate(face_monomials(degree - 2))}
    matrix = np.zeros((len(target), len(source)))
    for column, monomial in enumerate(source):
        for axis, weight in ((0, kappa), (1, 1.0), (2, 1.0)):
            exponent = monomial[axis]
            if exponent >= 2:
                lowered = list(monomial)
                lowered[axis] -= 2
                matrix[target[tuple(lowered)], column] += weight * exponent * (exponent - 1)  # type: ignore[index]
    return matrix


def _null_space(matrix: np.ndarray, tolerance: float) -> np.ndarray:
    if matrix.shape[0] == 0:
        return np.eye(matrix.shape[1], dtype=complex)
    _, singular, rows = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < matrix.shape[1])
    rank = int(np.sum(singular > tolerance * max(1.0, float(singular.max(initial=0.0)))))
    return np.asarray(rows[rank:].conj().T, dtype=complex)


def orthonormal_span(vectors: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the column span (scale-invariant rank-revealing SVD)."""

    tolerance = _validated_tolerance(tolerance)
    arr = np.asarray(vectors, dtype=complex)
    if arr.ndim != 2:
        raise ValueError("vectors must be a 2D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vectors must be finite")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 0), dtype=complex)
    left, singular, _ = np.linalg.svd(arr, full_matrices=False)
    max_sv = float(singular.max(initial=0.0))
    if max_sv == 0.0:
        return np.zeros((arr.shape[0], 0), dtype=complex)
    rank = int(np.sum(singular > tolerance * max_sv))
    return np.asarray(left[:, :rank], dtype=complex)


def subspace_residual(vectors: np.ndarray, target: np.ndarray) -> float:
    """Largest distance from a unit vector of ``span(vectors)`` to ``span(target)``."""

    source = orthonormal_span(vectors)
    basis = orthonormal_span(target)
    if source.shape[0] != basis.shape[0]:
        raise ValueError("vectors and target must have the same ambient dimension")
    if source.shape[1] == 0:
        return 0.0
    return float(np.linalg.norm(source - basis @ (basis.conj().T @ source), 2))


# ---------------------------------------------------------------------------
# Per-face spin carriers V_l(kappa)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaceSpinCarrier:
    """``V_l(kappa)``: degree-``l`` harmonic polynomials in one face's flux variables."""

    kappa: float
    spin: int
    monomials: tuple[Monomial, ...]
    basis: np.ndarray
    weights: tuple[int, ...]
    generators: tuple[np.ndarray, np.ndarray, np.ndarray]
    casimir: np.ndarray
    invariance_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT
    chiral_norms: tuple[float, ...] = ()
    chiral_scale_powers: tuple[int, ...] = ()

    @property
    def dimension(self) -> int:
        return len(self.weights)

    @property
    def casimir_value(self) -> float:
        """``kappa l (l + 1)``, holding as a scalar for every ``kappa`` (including ``0`` on ``V_l(0)``)."""

        return self.kappa * self.spin * (self.spin + 1)


def _chiral_harmonics(kappa: float, spin: int) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Weight-m harmonics with leading term w^(l-|m|) z^|m| (or conjugate).

    With w=x_0 and z=x_1+i*x_2 the harmonic equation is
    kappa*d_w^2+4*d_z*d_zbar=0. The coefficient of
    w^(n-2j) z^|m| (z*zbar)^j is c_j*kappa^j, starting at c_0=1.
    At large |kappa| divide each column by |kappa|^floor(n/2) before
    normalizing. This avoids both a numerical harmonic kernel and a singular
    change of basis at kappa=0.
    """

    monomials = face_monomials(spin)
    index = {monomial: i for i, monomial in enumerate(monomials)}
    basis = np.zeros((len(monomials), 2 * spin + 1), dtype=complex)
    powers = tuple((spin - abs(m)) // 2 if abs(kappa) > 1.0 else 0 for m in range(-spin, spin + 1))
    magnitude = abs(kappa)
    sign = -1.0 if kappa < 0.0 else 1.0
    for column, m in enumerate(range(-spin, spin + 1)):
        r = abs(m)
        n = spin - r
        coeff = 1.0
        phase = 1j if m >= 0 else -1j
        for j in range(n // 2 + 1):
            factor = coeff * sign**j * magnitude ** (j - powers[column])
            if factor != 0.0:
                # Expand z^r * (x_1^2+x_2^2)^j into Cartesian monomials.
                for a in range(r + 1):
                    for b in range(j + 1):
                        exponent = (n - 2 * j, r - a + 2 * (j - b), a + 2 * b)
                        basis[index[exponent], column] += factor * comb(r, a) * phase**a * comb(j, b)
            coeff *= -(n - 2 * j) * (n - 2 * j - 1) / (4 * (j + 1) * (r + j + 1))
    norms = np.linalg.norm(basis, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
        raise ValueError("harmonic carrier exceeds numerical coefficient range")
    return basis / norms, norms, powers


def _chiral_ladders(
    kappa: float, spin: int, norms: np.ndarray, powers: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic normalized L_a matrices, derived from the leading chiral terms."""

    ladders = []
    magnitude = abs(kappa)
    sign = -1.0 if kappa < 0.0 else 1.0
    for direction in (1, -1):
        ladder = np.zeros((2 * spin + 1, 2 * spin + 1), dtype=complex)
        for m in range(-spin, spin + 1):
            target = m + direction
            if abs(target) > spin:
                continue
            source_index, target_index = m + spin, target + spin
            inward = m * direction < 0
            r = abs(m)
            # L_+ = -i(2 w d_zbar - kappa z d_w), and vice versa.
            # Inward steps are independent of kappa; outward ones are linear
            # in kappa. Combine scale powers before evaluating magnitudes.
            if inward:
                coefficient = -2j * r
                exponent = 0
            else:
                coefficient = 1j * sign * (spin - r) * (spin + r + 1) / (2 * (r + 1))
                exponent = 1
            exponent += powers[target_index] - powers[source_index]
            ladder[target_index, source_index] = (
                coefficient * magnitude**exponent * (norms[target_index] / norms[source_index])
            )
        ladders.append(ladder)
    plus, minus = ladders
    return (0.5 * (plus + minus), (plus - minus) / (2j), np.diag(np.arange(-spin, spin + 1)).astype(complex))


def face_spin_carrier(
    kappa: float,
    spin: int,
    *,
    four_face: TetrahedronFourFaceCW | None = None,
    face: int = 0,
    tolerance: float = 1e-10,
) -> FaceSpinCarrier:
    """Build ``V_l(kappa)`` with an ``L_3`` weight basis from the ``CW`` face generators."""

    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    spin = _nonnegative_integer(spin, "spin")
    tolerance = _validated_tolerance(tolerance)
    algebra = TetrahedronFourFaceCW.create(k_val) if four_face is None else four_face
    if algebra.kappa != k_val:
        raise ValueError("four_face kappa does not match")
    face = _nonnegative_integer(face, "face")
    if not 0 <= face < len(algebra.face_generators):
        raise ValueError(f"face index must be in 0..{len(algebra.face_generators) - 1}")
    full = [schrodinger_matrix(generator, {face: spin}) for generator in algebra.face_generators[face]]
    monomials = face_monomials(spin)
    basis, norms, powers = _chiral_harmonics(k_val, spin)
    weights = tuple(range(-spin, spin + 1))
    generators = _chiral_ladders(k_val, spin, norms, powers)
    residual = 0.0
    for matrix, part in zip(full, generators, strict=True):
        scale = max(1.0, float(np.max(np.abs(matrix))), float(np.max(np.abs(part))))
        residual = max(residual, float(np.linalg.norm((matrix / scale) @ basis - basis @ (part / scale))))
    harmonic = _harmonic_operator(k_val, spin)
    if harmonic.size:
        scale = max(1.0, float(np.max(np.abs(harmonic))))
        residual = max(residual, float(np.linalg.norm((harmonic / scale) @ basis)))
    if not np.isfinite(residual) or residual > tolerance:
        raise RuntimeError(f"chiral carrier failed independent CW/harmonic validation: {residual:.3g}")
    l1, l2, l3 = generators
    return FaceSpinCarrier(
        kappa=k_val,
        spin=int(spin),
        monomials=monomials,
        basis=basis,
        weights=weights,
        generators=(l1, l2, l3),
        casimir=l1 @ l1 + l2 @ l2 + k_val * (l3 @ l3),
        invariance_residual=residual,
        chiral_norms=tuple(float(n) for n in norms),
        chiral_scale_powers=powers,
    )


# ---------------------------------------------------------------------------
# Invariant spaces of the closure constraints
# ---------------------------------------------------------------------------


def compact_coupling_count(spins: Sequence[int]) -> int:
    """Number of ``SO(3)`` invariants in ``V_l1 (x) ... (x) V_ln`` for ``n <= 4`` faces."""

    parsed = _validated_spins(spins)
    if len(parsed) == 1:
        return int(parsed[0] == 0)
    if len(parsed) == 2:
        return int(parsed[0] == parsed[1])
    if len(parsed) == 3:
        a, b, c = parsed
        return int(abs(a - b) <= c <= a + b)
    if len(parsed) == 4:
        a, b, c, d = parsed
        return sum(
            1 for k in range(a + b + 1) if abs(a - b) <= k <= a + b and abs(c - d) <= k <= c + d
        )
    raise ValueError("between one and four faces are supported")


@dataclass(frozen=True)
class ClosureInvariantSpace:
    """Solutions of ``G_a^tot |Psi> = 0`` in ``tensor_f V_{l_f}(kappa)``."""

    kappa: float
    spins: tuple[int, ...]
    carriers: tuple[FaceSpinCarrier, ...]
    basis: np.ndarray
    monomial_basis: np.ndarray
    constraint_residual: float
    smallest_kept_singular_value: float
    largest_dropped_singular_value: float
    evidence: EvidenceTier = EvidenceTier.EXACT
    relative_constraint_residual: float = 0.0
    solver: str = "direct"

    @property
    def dimension(self) -> int:
        return int(self.basis.shape[1])

    @property
    def compact_dimension(self) -> int:
        """``SO(3)`` coupling count, which every ``kappa != 0`` space matches."""

        return compact_coupling_count(self.spins)


def _weight_zero(spins: tuple[int, ...]) -> tuple[_Weight, ...]:
    """Lexicographic zero-weight tuples without forming the full tensor grid."""

    return tuple(
        (*prefix, -sum(prefix))
        for prefix in product(*(range(-l, l + 1) for l in spins[:-1]))
        if abs(sum(prefix)) <= spins[-1]
    )


@dataclass(frozen=True)
class NullChiralInvariantSpace:
    """Exact sparse kernel at kappa=0 in the *unnormalized* chiral basis.

    Each sparse vector is a tuple of (weight-zero column index, rational
    coefficient) pairs; ``weights[index]`` identifies its tensor monomial.
    No Cartesian tensor product or floating-point rank cutoff is required.
    """

    spins: tuple[int, ...]
    weights: tuple[_Weight, ...]
    vectors: tuple[tuple[tuple[int, Fraction], ...], ...]
    constraint_rank: int
    constraint_rows: int
    constraint_nnz: int
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def dimension(self) -> int:
        return len(self.vectors)


def _null_chiral_rows(weights: tuple[_Weight, ...]) -> dict[tuple[int, _Weight], dict[int, Fraction]]:
    # L_+ acts only on negative m and L_- only on positive m, moving
    # inward with coefficient -2i|m|. Common factors do not affect kernels.
    rows: dict[tuple[int, _Weight], dict[int, Fraction]] = {}
    for column, weight in enumerate(weights):
        for face, m in enumerate(weight):
            if m == 0:
                continue
            direction = 1 if m < 0 else -1
            target = (*weight[:face], m + direction, *weight[face + 1 :])
            row = rows.setdefault((direction, target), {})
            row[column] = row.get(column, Fraction(0)) + abs(m)
    return rows


def null_chiral_invariant_space(spins: Sequence[int]) -> NullChiralInvariantSpace:
    """Exact rational sparse elimination for the joint ISO(2) kernel.

    At kappa=0, use ``w^(l-|m|) z^m`` for m>=0 and its antiholomorphic
    counterpart for m<0. Restrict to total weight zero; the two translation
    constraints are sparse integer matrices. Row elimination and backward
    substitution over Q certify rank and produce a complete kernel basis.
    """

    parsed = _validated_spins(spins)
    weights = _weight_zero(parsed)
    rows = _null_chiral_rows(weights)
    pivots: dict[int, dict[int, Fraction]] = {}
    for original in rows.values():
        row = original.copy()
        while row:
            pivot = min(row)
            coefficient = row[pivot]
            if pivot not in pivots:
                pivots[pivot] = {i: value / coefficient for i, value in row.items()}
                break
            for i, value in pivots[pivot].items():
                remainder = row.get(i, Fraction(0)) - coefficient * value
                if remainder:
                    row[i] = remainder
                else:
                    row.pop(i, None)
    descending = sorted(pivots, reverse=True)
    kernel = []
    for free in range(len(weights)):
        if free in pivots:
            continue
        vector = {free: Fraction(1)}
        for pivot in descending:
            value = -sum((entry * vector.get(i, Fraction(0)) for i, entry in pivots[pivot].items() if i != pivot), Fraction(0))
            if value:
                vector[pivot] = value
        # Independent exact certificate against the original rows, not the
        # row-reduced matrix. Free coordinates certify independence.
        if any(sum((entry * vector.get(i, Fraction(0)) for i, entry in row.items()), Fraction(0)) for row in rows.values()):
            raise RuntimeError("rational null-kernel certificate failed")
        kernel.append(tuple(sorted(vector.items())))
    return NullChiralInvariantSpace(
        parsed, weights, tuple(kernel), len(pivots), len(rows), sum(len(row) for row in rows.values())
    )


def _tensor_transform(matrices: Sequence[np.ndarray], vectors: np.ndarray) -> np.ndarray:
    """Apply tensor factors to a set of columns without materializing a Kronecker matrix."""

    rank = vectors.shape[1]
    dims = [matrix.shape[1] for matrix in matrices]
    tensor = vectors.reshape((*dims, rank))
    for axis, matrix in enumerate(matrices):
        tensor = np.moveaxis(np.tensordot(matrix, tensor, axes=(1, axis)), 0, axis)
    return tensor.reshape((prod(matrix.shape[0] for matrix in matrices), rank))


def _constraint_residuals(carriers: Sequence[FaceSpinCarrier], basis: np.ndarray) -> tuple[float, float]:
    """Absolute and scale-normalized closure residuals, via tensor actions."""

    if basis.shape[1] == 0:
        return 0.0, 0.0
    tensor = basis.reshape((*(carrier.dimension for carrier in carriers), basis.shape[1]))
    absolute = relative = 0.0
    for axis in range(3):
        matrices = [carrier.generators[axis] for carrier in carriers]
        scale = max(float(np.max(np.abs(matrix))) for matrix in matrices)
        if scale == 0.0:
            continue
        if not np.isfinite(scale):
            raise RuntimeError("nonfinite closure generator")
        action = np.zeros_like(tensor)
        for face, matrix in enumerate(matrices):
            action += np.moveaxis(np.tensordot(matrix / scale, tensor, axes=(1, face)), 0, face)
        residual = float(np.linalg.norm(action))
        absolute = max(absolute, residual * scale)
        relative = max(relative, float(np.max(np.linalg.norm(action.reshape(basis.shape), axis=0))) / len(carriers))
    return absolute, relative


def _compact_kernel(
    carriers: tuple[FaceSpinCarrier, ...], weights: tuple[_Weight, ...], expected: int, tolerance: float
) -> tuple[np.ndarray, float, float]:
    """Well-conditioned compact weight-zero kernel; check the known coupling count."""

    rows: dict[tuple[int, _Weight], dict[int, complex]] = {}
    for column, weight in enumerate(weights):
        for face, (m, carrier) in enumerate(zip(weight, carriers, strict=True)):
            for direction in (1, -1):
                target_m = m + direction
                if abs(target_m) > carrier.spin:
                    continue
                target = (*weight[:face], target_m, *weight[face + 1 :])
                idx = (target_m + carrier.spin, m + carrier.spin)
                coefficient = complex(carrier.generators[0][idx] + direction * 1j * carrier.generators[1][idx])
                row = rows.setdefault((direction, target), {})
                row[column] = row.get(column, 0.0j) + coefficient
    if not rows:
        local = np.eye(len(weights), dtype=complex)
        kept = dropped = float("nan")
    else:
        matrix = np.zeros((len(rows), len(weights)), dtype=complex)
        for i, row in enumerate(rows.values()):
            for j, value in row.items():
                matrix[i, j] = value
        _, singular, vh = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < matrix.shape[1])
        rank = int(np.sum(singular > tolerance * float(singular.max(initial=0.0))))
        local = vh[rank:].conj().T
        kept = float(singular[rank - 1]) if rank else float("nan")
        dropped = float(singular[rank]) if rank < len(singular) else 0.0
    if local.shape[1] != expected:
        raise RuntimeError(f"compact kernel dimension {local.shape[1]} does not match coupling count {expected}")
    return local, kept, dropped


def _filtered_transport(
    vectors: np.ndarray, grading: np.ndarray, magnitude: float, multipliers: np.ndarray, tolerance: float
) -> np.ndarray:
    """Evaluate a diagonal family without losing rank to extreme scale ratios."""

    space = orthonormal_span(vectors, tolerance)
    if space.shape[1] == 0:
        return space
    descending = magnitude > 1.0
    ordered = sorted({int(g) for g in grading}, reverse=descending)
    scale_base = magnitude ** (-0.5 if descending else 0.5)
    cols = []
    for degree in ordered:
        excluded = (grading < degree) if descending else (grading > degree)
        subspace = space @ _null_space(space[excluded], tolerance) if excluded.any() else space
        if subspace.shape[1] == 0:
            continue
        at_degree = subspace[grading == degree]
        _, singular, vh = np.linalg.svd(at_degree, full_matrices=False)
        rank = int(np.sum(singular > tolerance))
        if not rank:
            continue
        chosen = subspace @ vh[:rank].conj().T
        exponents = np.where(excluded, 0, grading - degree if descending else degree - grading)
        factors = np.where(excluded, 0.0, scale_base**exponents) * multipliers
        scaled = factors[:, None] * chosen
        norms = np.linalg.norm(scaled, axis=0)
        if np.any(norms == 0) or not np.all(np.isfinite(norms)):
            raise RuntimeError("diagonal transport lost a filtration component")
        cols.append(scaled / norms)
    if not cols:
        return np.zeros((space.shape[0], 0), dtype=complex)
    return orthonormal_span(np.hstack(cols), tolerance)


def closure_invariant_space(
    kappa: float,
    spins: Sequence[int],
    *,
    tolerance: float = 1e-9,
) -> ClosureInvariantSpace:
    """Joint closure kernel on one to four faces, with sign-exact dispatch.

    For nonzero kappa, solve only at the compact reference kappa=1 and
    transport its known-dimensional kernel by a filtration-adapted diagonal
    similarity. Singular values describe that compact reference. At exactly
    kappa=0 use the rational chiral kernel (singular values are undefined).
    Returned normalized coordinates are floating point and checked against
    the actual generators. Neither branch is a unitary noncompact intertwiner.
    """

    spins = _validated_spins(spins)
    tolerance = _validated_tolerance(tolerance)
    kappa = float(kappa)
    if not np.isfinite(kappa):
        raise ValueError("kappa must be finite")
    four_face = TetrahedronFourFaceCW.create(kappa)
    carriers = tuple(
        face_spin_carrier(kappa, spin, four_face=four_face, face=face) for face, spin in enumerate(spins)
    )
    weights = _weight_zero(spins)
    if kappa == 0.0:
        exact = null_chiral_invariant_space(spins)
        expected = exact.dimension
        local = np.zeros((len(weights), expected), dtype=complex)
        for column, vector in enumerate(exact.vectors):
            coefficient_scale = max(abs(value) for _, value in vector)
            for row, coefficient in vector:
                # Convert the unnormalized chiral monomial to normalized
                # carrier coordinates only after exact elimination.
                factor = prod(
                    carrier.chiral_norms[m + carrier.spin] / max(carrier.chiral_norms)
                    for carrier, m in zip(carriers, weights[row], strict=True)
                )
                local[row, column] = float(coefficient / coefficient_scale) * factor
        local = orthonormal_span(local, tolerance)
        kept = dropped = float("nan")
        solver = "exact-null-chiral"
    else:
        expected = compact_coupling_count(spins)
        reference = carriers if kappa == 1.0 else tuple(face_spin_carrier(1.0, spin) for spin in spins)
        local, kept, dropped = _compact_kernel(reference, weights, expected, tolerance)
        solver = "compact-reference"
        if kappa != 1.0 and expected:
            grades = []
            multipliers = []
            for weight in weights:
                total_n = sum(spin - abs(m) for spin, m in zip(spins, weight, strict=True))
                powers = sum(carrier.chiral_scale_powers[m + carrier.spin] for carrier, m in zip(carriers, weight, strict=True))
                grades.append(total_n - 2 * powers)
                ratio = prod(
                    carrier.chiral_norms[m + carrier.spin] / ref.chiral_norms[m + ref.spin]
                    for carrier, ref, m in zip(carriers, reference, weight, strict=True)
                )
                multipliers.append(ratio * ((-1j)**total_n if kappa < 0.0 else 1.0))
            local = _filtered_transport(local, np.asarray(grades), abs(kappa), np.asarray(multipliers), tolerance)
            solver = "compact-transport"
    if local.shape[1] != expected:
        raise RuntimeError(f"closure kernel dimension {local.shape[1]} does not match certified dimension {expected}")
    dims = tuple(carrier.dimension for carrier in carriers)
    zero = [int(np.ravel_multi_index(tuple(m + s for m, s in zip(weight, spins, strict=True)), dims)) for weight in weights]
    basis = np.zeros((prod(dims), expected), dtype=complex)
    basis[zero] = local
    residual, relative = _constraint_residuals(carriers, basis)
    if not np.isfinite(relative) or relative > tolerance:
        raise RuntimeError(f"closure kernel failed generator validation: relative residual {relative:.3g}")
    monomial = _tensor_transform([carrier.basis for carrier in carriers], basis)
    if expected:
        singular = np.linalg.svd(monomial, compute_uv=False)
        if int(np.sum(singular > tolerance * singular[0])) != expected:
            raise RuntimeError("Cartesian invariant basis lost numerical rank; use the sparse chiral kernel at kappa=0")
    return ClosureInvariantSpace(
        kappa=float(kappa),
        spins=spins,
        carriers=carriers,
        basis=basis,
        monomial_basis=monomial,
        constraint_residual=residual,
        smallest_kept_singular_value=kept,
        largest_dropped_singular_value=dropped,
        relative_constraint_residual=relative,
        solver=solver,
    )


# ---------------------------------------------------------------------------
# One family across kappa: rescaling, Wick map and the null limit
# ---------------------------------------------------------------------------


def x0_degree_grading(spins: Sequence[int]) -> np.ndarray:
    """Total ``x_0`` degree of each tensor monomial, in ``monomial_basis`` order."""

    spins = _validated_spins(spins)
    degrees = np.array([monomial[0] for monomial in face_monomials(spins[0])])
    for spin in spins[1:]:
        degrees = np.add.outer(degrees, np.array([m[0] for m in face_monomials(spin)])).reshape(-1)
    return degrees


def kappa_rescaling(spins: Sequence[int], kappa: float) -> np.ndarray:
    """Raw diagonal of D(kappa); use rescaled_invariant_space for extreme scales."""

    k_val = float(kappa)
    if not np.isfinite(k_val) or k_val == 0.0:
        raise ValueError("the rescaling requires a finite nonzero kappa; use null_limit at kappa = 0")
    grading = x0_degree_grading(spins)
    try:
        with np.errstate(over="raise", invalid="raise"):
            phase = (-1j)**grading if k_val < 0 else np.ones_like(grading)
            return np.asarray(phase * abs(k_val) ** (-0.5 * grading), dtype=complex)
    except FloatingPointError as exc:
        raise ValueError("raw rescaling exceeds coefficient range; use rescaled_invariant_space") from exc


def wick_map(spins: Sequence[int]) -> np.ndarray:
    """Diagonal of ``x_0 -> i x_0``; it maps ``Inv_kappa`` onto ``Inv_{-kappa}``."""

    return np.asarray(1j, dtype=complex) ** x0_degree_grading(spins)


def rescaled_invariant_space(
    spins: Sequence[int],
    kappa: float,
    *,
    compact_basis: np.ndarray | None = None,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """``D(kappa) Inv_1`` in monomial coordinates: well-conditioned at every ``kappa != 0``.

    Adapts the basis of ``Inv_1`` to the ascending ``x_0``-degree filtration
    (``|kappa| <= 1``) or descending filtration (``|kappa| > 1``) and scales
    each adapted column by ``kappa^(d/2)`` before applying ``D(kappa)``, so
    conditioning stays ``O(1)`` across all finite nonzero ``kappa``.
    """

    k_val = float(kappa)
    if not np.isfinite(k_val) or k_val == 0.0:
        raise ValueError("the rescaling requires a finite nonzero kappa; use null_limit at kappa = 0")
    spins = _validated_spins(spins)
    tolerance = _validated_tolerance(tolerance)
    if compact_basis is None:
        space = closure_invariant_space(k_val, spins, tolerance=tolerance).monomial_basis
        result = orthonormal_span(space, tolerance)
        if result.shape[1] != compact_coupling_count(spins):
            raise RuntimeError("Cartesian invariant basis lost rank")
        return result
    space = orthonormal_span(np.asarray(compact_basis, dtype=complex), tolerance)
    grading = x0_degree_grading(spins)
    if grading.shape[0] != space.shape[0]:
        raise ValueError("compact_basis row count does not match spins monomial dimension")
    expected = compact_coupling_count(spins)
    if space.shape[1] != expected:
        raise ValueError("compact_basis does not have the full compact coupling dimension")
    phase = (-1j)**grading if k_val < 0.0 else np.ones_like(grading)
    result = _filtered_transport(space, grading, abs(k_val), phase, tolerance)
    if result.shape[1] != expected:
        raise RuntimeError("Cartesian diagonal transport lost rank")
    return result


def associated_graded(vectors: np.ndarray, grading: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Span of top-degree parts of ``span(vectors)`` for the grading filtration.

    This is the limit of ``diag(t^(-grading)) span(vectors)`` as ``t -> 0+``.
    """

    tolerance = _validated_tolerance(tolerance)
    space = orthonormal_span(vectors, tolerance)
    grading = np.asarray(grading)
    if grading.shape != (space.shape[0],) or not np.all(np.isfinite(grading)) or np.any(grading != np.floor(grading)):
        raise ValueError("grading must contain one finite integer degree per row")
    if space.shape[1] == 0:
        return np.zeros((space.shape[0], 0), dtype=complex)
    pieces: list[np.ndarray] = []
    for degree in sorted({int(g) for g in grading}, reverse=True):
        higher = grading > degree
        subspace = space @ _null_space(space[higher], tolerance) if higher.any() else space
        if subspace.shape[1] == 0:
            continue
        at_degree = subspace[grading == degree]
        if at_degree.shape[0] == 0:
            continue
        left, singular, _ = np.linalg.svd(at_degree, full_matrices=False)
        rank = int(np.sum(singular > tolerance))
        if rank == 0:
            continue
        piece = np.zeros((space.shape[0], rank), dtype=complex)
        piece[grading == degree] = left[:, :rank]
        pieces.append(piece)
    if not pieces:
        return np.zeros((space.shape[0], 0), dtype=complex)
    return orthonormal_span(np.hstack(pieces), tolerance)


@dataclass(frozen=True)
class NullLimitReport:
    """How the spacelike/timelike family meets the null invariant space."""

    spins: tuple[int, ...]
    generic_dimension: int
    null_dimension: int
    limit_basis: np.ndarray
    limit_in_null_residual: float
    limit_wick_residual: float
    convergence: tuple[tuple[float, float], ...]
    """``(kappa, distance from D(kappa) Inv_1 to the limit)`` for each probe, both signs."""
    normal_contracted_rank: int
    limit_plus_normal_rank: int
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def null_excess(self) -> int:
        """Null invariants not reached by the ``kappa -> 0`` limit."""

        return self.null_dimension - self.generic_dimension

    @property
    def unexplained_null_dimension(self) -> int:
        """Null invariants outside the limit plus the normal-contracted family."""

        return self.null_dimension - self.limit_plus_normal_rank


def _embed_face_factor(rest: np.ndarray, rest_spins: Sequence[int], factor: np.ndarray, face: int) -> np.ndarray:
    shape = [len(face_monomials(spin)) for spin in rest_spins]
    columns = []
    for column in range(rest.shape[1]):
        tensor = np.multiply.outer(rest[:, column].reshape(shape), factor)
        columns.append(np.moveaxis(tensor, len(shape), face).reshape(-1))
    return np.array(columns, dtype=complex).T if columns else np.zeros((int(np.prod(shape)) * len(factor), 0), dtype=complex)


def normal_contracted_invariants(spins: Sequence[int]) -> np.ndarray:
    """``x_0^{l_f}`` on one face times a null invariant of the remaining faces."""

    spins = _validated_spins(spins)
    if len(spins) == 1:
        spin = spins[0]
        single_normal = np.zeros((len(face_monomials(spin)), 1), dtype=complex)
        single_normal[face_monomials(spin).index((spin, 0, 0)), 0] = 1.0
        return single_normal
    columns = []
    for face, spin in enumerate(spins):
        rest_spins = spins[:face] + spins[face + 1 :]
        rest = closure_invariant_space(0.0, rest_spins).monomial_basis
        normal_power = np.zeros(len(face_monomials(spin)), dtype=complex)
        normal_power[face_monomials(spin).index((spin, 0, 0))] = 1.0
        columns.append(_embed_face_factor(rest, rest_spins, normal_power, face))
    return np.hstack(columns)


def null_limit(
    spins: Sequence[int],
    *,
    probe_kappas: Sequence[float] = (1e-1, 1e-2, 1e-3),
) -> NullLimitReport:
    """Associated-graded limit of ``Inv_kappa`` and its place in ``Inv_0``."""

    spins = _validated_spins(spins)
    probes = [float(value) for value in probe_kappas]
    if any(not np.isfinite(value) or value <= 0.0 for value in probes):
        raise ValueError("probe_kappas must contain finite positive values")
    compact = closure_invariant_space(1.0, spins)
    grading = x0_degree_grading(spins)
    limit = associated_graded(compact.monomial_basis, grading)
    null = closure_invariant_space(0.0, spins).monomial_basis
    convergence = tuple(
        (
            sign * kappa,
            subspace_residual(
                rescaled_invariant_space(spins, sign * kappa, compact_basis=compact.monomial_basis),
                limit,
            ),
        )
        for kappa in probes
        for sign in (1.0, -1.0)
    )
    normal = normal_contracted_invariants(spins)
    return NullLimitReport(
        spins=spins,
        generic_dimension=compact.dimension,
        null_dimension=null.shape[1],
        limit_basis=limit,
        limit_in_null_residual=subspace_residual(limit, null),
        limit_wick_residual=subspace_residual(wick_map(spins)[:, None] * limit, limit),
        convergence=convergence,
        normal_contracted_rank=orthonormal_span(normal).shape[1] if normal.size else 0,
        limit_plus_normal_rank=orthonormal_span(np.hstack([limit, normal]) if normal.size else limit).shape[1],
    )
