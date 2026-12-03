"""Invariant states of the four-face closure constraints ``G_a^tot |Psi> = 0``.

``TetrahedronFourFaceCW`` gives each face ``f`` a Weyl algebra
``(q_{f,a}, p_{f,a})`` with ``a = 0, 1, 2``, together with the stabilizer
generators

    L_1 = q_0 p_1 - kappa q_1 p_0,   L_2 = q_0 p_2 - kappa q_2 p_0,   L_3 = q_1 p_2 - q_2 p_1.

These close on ``g_kappa``: ``so(3)`` for ``kappa > 0``, ``iso(2)`` for
``kappa = 0`` and ``so(1, 2)`` for ``kappa < 0``. The closure constraints are
``G_a^tot = sum_f L_a^(f)``. This module represents the algebra by Schrodinger
operators (``q -> x``, ``p -> -i d/dx``) on polynomials in each face's flux
variables ``x = (x_0, x_1, x_2)`` and computes the invariant spaces exactly.

**Per-face carriers.** The ``L_a`` preserve ``Q_kappa(x) = x_0^2 + kappa (x_1^2 + x_2^2)``,
which is the face-area form of ``spacetime_tetrahedron``. They also commute
with the dual Laplacian ``kappa d_0^2 + d_1^2 + d_2^2``. The degree-``l``
harmonic polynomials ``V_l(kappa)`` therefore form a ``g_kappa`` module of
dimension ``2l + 1`` for every ``kappa``, with weights ``-l .. l``. Its
Casimir ``L_1^2 + L_2^2 + kappa L_3^2`` equals ``kappa l (l + 1)``, and it is
nilpotent at ``kappa = 0``.

**One family across the three geometries.** For ``kappa != 0`` the substitution
``x_0 -> x_0 / sqrt(kappa)`` turns ``g_kappa`` into ``g_1``, so

    Inv_kappa(l_1, ..., l_4) = D(kappa) Inv_1(l_1, ..., l_4),
    D(kappa): x_0^a -> kappa^(-a/2) x_0^a.

For ``kappa > 0`` these are the ``SO(3)`` intertwiners. For ``kappa < 0`` the
square root is imaginary: this is Weyl's unitarian trick, and the spaces are
finite-dimensional, non-unitary ``SO(1, 2)`` intertwiners. As ``kappa -> 0``
from either side the family converges, at rate ``O(kappa)``, to the
associated graded of ``Inv_1`` for the ``x_0``-degree filtration. That limit
lies inside the null invariant space ``Inv_0``, which is strictly larger:
at ``kappa = 0`` every carrier contains the invariant ``x_0^l``, because the
null normal lies inside the tetrahedron and its ``ISO(2)`` stabilizer fixes
it.

**Hilbert-space boundary.** For ``kappa > 0``, ``P(x) exp(-sum_f Q_kappa(x^f)/2)``
is a normalizable invariant state for every invariant polynomial ``P``. For
``kappa <= 0`` the form is indefinite or degenerate, the orbits are
noncompact, and no nonzero invariant state is normalizable. The invariant
polynomials there are not the unitary Conrady-Hnybida intertwiners. Those
need the distributional, regulated constructions that remain the repository's
open gate.

Evidence: the representation, carriers and invariant spaces are exact finite
linear algebra (Tier A). Reading the ``kappa <= 0`` spaces as intertwiners is
a continuation, not a unitary construction.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import sparse

from .clifford_weyl import CWElement
from .conventions import EvidenceTier
from .spacetime_tetrahedron import TetrahedronFourFaceCW

Monomial = tuple[int, int, int]
_Key = tuple[tuple[int, ...], ...]
_GENERATOR_NAME = re.compile(r"^([qp])(\d+)_([012])$")


def face_monomials(degree: int) -> tuple[Monomial, ...]:
    """Exponents ``(a_0, a_1, a_2)`` of degree ``degree``, by descending ``a_0`` then ``a_1``."""

    if degree < 0:
        raise ValueError("degree must be nonnegative")
    return tuple(
        (a0, a1, degree - a0 - a1) for a0 in range(degree, -1, -1) for a1 in range(degree - a0, -1, -1)
    )


# ---------------------------------------------------------------------------
# Schrodinger representation of the four-face Clifford-Weyl algebra
# ---------------------------------------------------------------------------


def schrodinger_matrix(element: CWElement, degrees: Mapping[int, int]) -> np.ndarray:
    """Matrix of a four-face ``CW`` element on ``tensor_f Poly_{degrees[f]}``.

    ``q_{f,a}`` acts as multiplication by ``x^(f)_a`` and ``p_{f,a}`` as
    ``-i d/dx^(f)_a``. Each normal-ordered word acts right to left. The basis
    is the product of ``face_monomials`` over the listed faces in increasing
    order. The element must involve only listed faces and preserve every
    face degree.
    """

    names = element.algebra.data.names
    faces = sorted(degrees)
    position = {face: slot for slot, face in enumerate(faces)}
    generators: list[tuple[str, int, int] | None] = []
    for name in names:
        match = _GENERATOR_NAME.match(name)
        generators.append(None if match is None else (match.group(1), int(match.group(2)), int(match.group(3))))
    per_face = [face_monomials(degrees[face]) for face in faces]
    basis: list[_Key] = [tuple(m) for m in product(*per_face)]
    index: dict[_Key, int] = {monomial: column for column, monomial in enumerate(basis)}
    result = np.zeros((len(basis), len(basis)), dtype=complex)

    for column, monomial in enumerate(basis):
        start: dict[_Key, complex] = {monomial: 1.0 + 0.0j}
        for word, coefficient in element.terms.items():
            state = {key: coefficient * value for key, value in start.items()}
            for generator in reversed(word):
                spec = generators[generator]
                if spec is None:
                    raise ValueError(f"generator {names[generator]} is not a face Weyl generator")
                kind, face, axis = spec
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
                row = index.get(key)
                if row is None:
                    if value != 0:
                        raise ValueError("element does not preserve the face degrees")
                    continue
                result[row, column] += value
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
    _, singular, rows = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.sum(singular > tolerance * max(1.0, float(singular.max(initial=0.0)))))
    return np.asarray(rows[rank:].conj().T, dtype=complex)


def orthonormal_span(vectors: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the column span (rank-revealing SVD)."""

    vectors = np.asarray(vectors, dtype=complex)
    if vectors.shape[1] == 0:
        return vectors
    left, singular, _ = np.linalg.svd(vectors, full_matrices=False)
    rank = int(np.sum(singular > tolerance * max(1.0, float(singular.max()))))
    return np.asarray(left[:, :rank])


def subspace_residual(vectors: np.ndarray, target: np.ndarray) -> float:
    """Largest distance from a unit vector of ``span(vectors)`` to ``span(target)``."""

    source = orthonormal_span(vectors)
    basis = orthonormal_span(target)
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

    @property
    def dimension(self) -> int:
        return len(self.weights)

    @property
    def casimir_value(self) -> float:
        """``kappa l (l + 1)``; the Casimir is nilpotent rather than scalar at ``kappa = 0``."""

        return self.kappa * self.spin * (self.spin + 1)


def face_spin_carrier(
    kappa: float,
    spin: int,
    *,
    four_face: TetrahedronFourFaceCW | None = None,
    face: int = 0,
    tolerance: float = 1e-10,
) -> FaceSpinCarrier:
    """Build ``V_l(kappa)`` with an ``L_3`` weight basis from the ``CW`` face generators."""

    if spin < 0:
        raise ValueError("spin must be a nonnegative integer")
    algebra = TetrahedronFourFaceCW.create(kappa) if four_face is None else four_face
    if abs(algebra.kappa - float(kappa)) > 1e-15:
        raise ValueError("four_face kappa does not match")
    full = [schrodinger_matrix(generator, {face: spin}) for generator in algebra.face_generators[face]]
    harmonic = _null_space(_harmonic_operator(float(kappa), spin), tolerance)
    lift = np.linalg.pinv(harmonic)
    restricted = [lift @ matrix @ harmonic for matrix in full]
    residual = max(
        float(np.linalg.norm(matrix @ harmonic - harmonic @ part))
        for matrix, part in zip(full, restricted, strict=True)
    )
    eigenvalues, vectors = np.linalg.eig(restricted[2])
    order = np.argsort(eigenvalues.real)
    vectors = vectors[:, order]
    weights = tuple(round(float(value)) for value in eigenvalues.real[order])
    if weights != tuple(range(-spin, spin + 1)):
        raise RuntimeError(f"unexpected L_3 weights {weights} for spin {spin}")
    basis = harmonic @ vectors
    basis = basis / np.linalg.norm(basis, axis=0)
    inverse = np.linalg.pinv(basis)
    generators = tuple(inverse @ matrix @ basis for matrix in full)
    l1, l2, l3 = generators
    return FaceSpinCarrier(
        kappa=float(kappa),
        spin=int(spin),
        monomials=face_monomials(spin),
        basis=basis,
        weights=weights,
        generators=(l1, l2, l3),
        casimir=l1 @ l1 + l2 @ l2 + float(kappa) * (l3 @ l3),
        invariance_residual=residual,
    )


# ---------------------------------------------------------------------------
# Invariant spaces of the closure constraints
# ---------------------------------------------------------------------------


def compact_coupling_count(spins: Sequence[int]) -> int:
    """Number of ``SO(3)`` invariants in ``V_l1 (x) ... (x) V_ln`` for ``n <= 4`` faces."""

    spins = [int(value) for value in spins]
    if len(spins) == 1:
        return int(spins[0] == 0)
    if len(spins) == 2:
        return int(spins[0] == spins[1])
    if len(spins) == 3:
        a, b, c = spins
        return int(abs(a - b) <= c <= a + b)
    if len(spins) == 4:
        a, b, c, d = spins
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

    @property
    def dimension(self) -> int:
        return int(self.basis.shape[1])

    @property
    def compact_dimension(self) -> int:
        """``SO(3)`` coupling count, which every ``kappa != 0`` space matches."""

        return compact_coupling_count(self.spins)


def _kronecker_sum(carriers: Sequence[FaceSpinCarrier], axis: int) -> sparse.csr_matrix:
    dims = [carrier.dimension for carrier in carriers]
    total: sparse.csr_matrix | None = None
    for face, carrier in enumerate(carriers):
        factors = [sparse.identity(dim, format="csr", dtype=complex) for dim in dims]
        factors[face] = sparse.csr_matrix(carrier.generators[axis])
        term = factors[0]
        for factor in factors[1:]:
            term = sparse.kron(term, factor, format="csr")
        total = term if total is None else total + term
    assert total is not None
    return total


def closure_invariant_space(
    kappa: float,
    spins: Sequence[int],
    *,
    tolerance: float = 1e-9,
) -> ClosureInvariantSpace:
    """Exact kernel of ``G_1, G_2, G_3`` on ``tensor_f V_{l_f}(kappa)`` for one to four faces.

    ``G_3`` is diagonal in the weight basis, so the kernel lies in total weight
    zero. There it is the common kernel of the raising and lowering operators
    ``G_1 +/- i G_2``, found by SVD with relative ``tolerance``. Near
    ``kappa = 0`` the extra null invariants have singular values of order
    ``kappa`` or ``kappa^2``; ``rescaled_invariant_space`` is exact at any
    ``kappa != 0``.
    """

    spins = tuple(int(value) for value in spins)
    if not 1 <= len(spins) <= 4:
        raise ValueError("between one and four faces are supported")
    four_face = TetrahedronFourFaceCW.create(kappa)
    carriers = tuple(
        face_spin_carrier(kappa, spin, four_face=four_face, face=face) for face, spin in enumerate(spins)
    )
    g1, g2, g3 = (_kronecker_sum(carriers, axis) for axis in range(3))
    weights = np.array([sum(combo) for combo in product(*(carrier.weights for carrier in carriers))])
    zero = np.flatnonzero(weights == 0)
    shifted = np.flatnonzero(np.abs(weights) == 1)
    kept = dropped = float("nan")
    if len(shifted) == 0:
        local = np.eye(len(zero), dtype=complex)
    else:
        stacked = np.vstack(
            [
                (g1 + 1j * g2)[shifted][:, zero].toarray(),
                (g1 - 1j * g2)[shifted][:, zero].toarray(),
            ]
        )
        _, singular, rows = np.linalg.svd(stacked, full_matrices=stacked.shape[0] < stacked.shape[1])
        threshold = tolerance * max(1.0, float(singular.max(initial=0.0)))
        rank = int(np.sum(singular > threshold))
        local = rows[rank:].conj().T
        kept = float(singular[rank - 1]) if rank else float("nan")
        dropped = float(singular[rank]) if rank < len(singular) else 0.0
    basis = np.zeros((len(weights), local.shape[1]), dtype=complex)
    basis[zero] = local
    residual = max((float(np.linalg.norm(g @ basis)) for g in (g1, g2, g3)), default=0.0)
    monomial = carriers[0].basis
    for carrier in carriers[1:]:
        monomial = np.kron(monomial, carrier.basis)
    return ClosureInvariantSpace(
        kappa=float(kappa),
        spins=spins,
        carriers=carriers,
        basis=basis,
        monomial_basis=monomial @ basis,
        constraint_residual=residual,
        smallest_kept_singular_value=kept,
        largest_dropped_singular_value=dropped,
    )


# ---------------------------------------------------------------------------
# One family across kappa: rescaling, Wick map and the null limit
# ---------------------------------------------------------------------------


def x0_degree_grading(spins: Sequence[int]) -> np.ndarray:
    """Total ``x_0`` degree of each tensor monomial, in ``monomial_basis`` order."""

    degrees = np.array([monomial[0] for monomial in face_monomials(int(spins[0]))])
    for spin in spins[1:]:
        degrees = np.add.outer(degrees, np.array([m[0] for m in face_monomials(int(spin))])).reshape(-1)
    return degrees


def kappa_rescaling(spins: Sequence[int], kappa: float) -> np.ndarray:
    """Diagonal of ``D(kappa)``: ``x_0^a -> kappa^(-a/2) x_0^a`` (principal root for ``kappa < 0``)."""

    if kappa == 0:
        raise ValueError("the rescaling is singular at kappa = 0; use null_limit")
    return np.asarray(complex(kappa) ** -0.5, dtype=complex) ** x0_degree_grading(spins)


def wick_map(spins: Sequence[int]) -> np.ndarray:
    """Diagonal of ``x_0 -> i x_0``; it maps ``Inv_kappa`` onto ``Inv_{-kappa}``."""

    return np.asarray(1j, dtype=complex) ** x0_degree_grading(spins)


def rescaled_invariant_space(spins: Sequence[int], kappa: float) -> np.ndarray:
    """``D(kappa) Inv_1`` in monomial coordinates: exact at every ``kappa != 0``."""

    compact = closure_invariant_space(1.0, spins).monomial_basis
    return orthonormal_span(kappa_rescaling(spins, kappa)[:, None] * compact)


def associated_graded(vectors: np.ndarray, grading: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Span of top-degree parts of ``span(vectors)`` for the grading filtration.

    This is the limit of ``diag(t^(-grading)) span(vectors)`` as ``t -> 0+``.
    """

    space = orthonormal_span(vectors, tolerance)
    pieces = []
    for degree in sorted({int(g) for g in grading}, reverse=True):
        higher = grading > degree
        if higher.any():
            subspace = space @ _null_space(space[higher], tolerance)
        else:
            subspace = space
        top = np.zeros_like(subspace)
        top[grading == degree] = subspace[grading == degree]
        pieces.append(orthonormal_span(top, tolerance))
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
    return np.array(columns).T if columns else np.zeros((int(np.prod(shape)) * len(factor), 0))


def normal_contracted_invariants(spins: Sequence[int]) -> np.ndarray:
    """``x_0^{l_f}`` on one face times a null invariant of the remaining faces."""

    spins = tuple(int(value) for value in spins)
    columns = []
    for face, spin in enumerate(spins):
        rest_spins = spins[:face] + spins[face + 1 :]
        if not rest_spins:
            continue
        rest = closure_invariant_space(0.0, rest_spins).monomial_basis
        normal_power = np.zeros(len(face_monomials(spin)), dtype=complex)
        normal_power[face_monomials(spin).index((spin, 0, 0))] = 1.0
        columns.append(_embed_face_factor(rest, rest_spins, normal_power, face))
    return np.hstack(columns) if columns else np.zeros((0, 0), dtype=complex)


def null_limit(
    spins: Sequence[int],
    *,
    probe_kappas: Sequence[float] = (1e-1, 1e-2, 1e-3),
) -> NullLimitReport:
    """Associated-graded limit of ``Inv_kappa`` and its place in ``Inv_0``."""

    spins = tuple(int(value) for value in spins)
    compact = closure_invariant_space(1.0, spins)
    grading = x0_degree_grading(spins)
    limit = associated_graded(compact.monomial_basis, grading)
    null = closure_invariant_space(0.0, spins).monomial_basis
    convergence = tuple(
        (sign * float(kappa), subspace_residual(rescaled_invariant_space(spins, sign * kappa), limit))
        for kappa in probe_kappas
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
