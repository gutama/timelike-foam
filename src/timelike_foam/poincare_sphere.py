"""Binary polyhedral holonomies and twisted matter on the Poincare sphere.

The Poincare homology sphere is ``Sigma(2,3,5) = S^3 / 2I``, where ``2I`` is
the binary icosahedral group of order 120 acting on ``S^3 = SU(2)`` by left
multiplication. Its flat ``SU(2)`` connections are, up to gauge, the
homomorphisms ``2I -> SU(2)`` up to conjugacy. There are exactly three: the
trivial one and two irreducible ones exchanged by the Galois automorphism
``sqrt(5) -> -sqrt(5)``.

This module scaffolds three experiments.

Experiment 1, the binary polyhedral holonomy benchmark (Tier A):

- build ``2T``, ``2O`` and ``2I`` in ``SU(2)`` by closure from quaternion
  generators and check the presentation ``s^2 = t^3 = u^n = s t u = -1``
  with ``n = 3, 4, 5``;
- compute each character table from class-algebra structure constants
  (Burnside's method) and check orthonormality and ``sum dim^2 = |G|``;
- enumerate the flat ``SU(2)`` sectors of ``S^3/G`` as the two-dimensional
  unitary representations with determinant one;
- for ``Sigma(2,3,5)`` evaluate the Fintushel-Stern Chern-Simons invariant
  ``CS = -e^2 / 120 mod 1`` from the rotation numbers and compare with the
  literature values ``0, -1/120, -49/120``.

Experiments 2 and 3, twisted matter determinants (Tier A for the identities,
Tier C for the reading as matter on ``Sigma(2,3,5)``):

- a ``2I``-equivariant graph on ``S^3`` (the 600-cell or the 120-cell) is
  stored as a voltage graph on its quotient, which is a graph on
  ``Sigma(2,3,5)`` with group-element labels on its edges;
- in every flat sector the twisted boson operator ``Delta_rho + m^2`` and the
  twisted naive Dirac operator (``graph_dirac`` conventions) are built on the
  quotient;
- the determinant on the cover factorizes exactly over all irreducible
  representations, ``det_cover = prod_pi det_pi^{dim pi}``;
- the two irreducible sectors have Galois-conjugate determinants;
- the sector results are combined with the Chern-Simons phases into a
  sector-resolved partition function, which is a model choice.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property

import numpy as np

from .conventions import EvidenceTier

GOLDEN = (1.0 + np.sqrt(5.0)) / 2.0
_ROUND = 9
_SU2_TOL = 1e-10

FLAT_SECTOR_EVIDENCE = EvidenceTier.EXACT
TWISTED_MATTER_EVIDENCE = EvidenceTier.MODEL


# ---------------------------------------------------------------------------
# Quaternions and SU(2)
# ---------------------------------------------------------------------------


def quaternion_to_su2(quaternion: Sequence[float]) -> np.ndarray:
    """``a + b i + c j + d k -> [[a + b i, c + d i], [-c + d i, a - b i]]``."""

    a, b, c, d = (float(value) for value in quaternion)
    return np.array([[a + 1j * b, c + 1j * d], [-c + 1j * d, a - 1j * b]], dtype=complex)


def su2_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """Inverse of :func:`quaternion_to_su2`."""

    m = np.asarray(matrix, dtype=complex)
    return np.array([m[0, 0].real, m[0, 0].imag, m[0, 1].real, m[0, 1].imag])


def _key(matrix: np.ndarray) -> tuple[float, ...]:
    return tuple(np.round(su2_to_quaternion(matrix), _ROUND) + 0.0)


def symmetric_power(matrix: np.ndarray, degree: int) -> np.ndarray:
    """Matrix of ``Sym^degree`` of a ``2 x 2`` matrix in the monomial basis.

    Column ``k`` is ``(g e_1)^{degree-k} (g e_2)^k`` expanded in
    ``e_1^{degree-r} e_2^r``. The map is a homomorphism, it is the spin
    ``degree/2`` representation of ``SU(2)``, and it is not unitary in this
    basis; determinants and characters do not depend on the basis.
    """

    if degree < 0:
        raise ValueError("degree must be non-negative")
    g = np.asarray(matrix, dtype=complex)
    first = np.array([g[0, 0], g[1, 0]])  # coefficients of g e_1 in (e_1, e_2)
    second = np.array([g[0, 1], g[1, 1]])
    result = np.zeros((degree + 1, degree + 1), dtype=complex)
    for k in range(degree + 1):
        poly = np.array([1.0 + 0.0j])
        for _ in range(degree - k):
            poly = np.convolve(poly, first)
        for _ in range(k):
            poly = np.convolve(poly, second)
        result[:, k] = poly
    return result


# ---------------------------------------------------------------------------
# Binary polyhedral groups
# ---------------------------------------------------------------------------

_GENERATORS: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    "2T": ((0.5, 0.5, 0.5, 0.5), (0.0, 1.0, 0.0, 0.0)),
    "2O": ((0.5, 0.5, 0.5, 0.5), (1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0, 0.0)),
    "2I": ((0.5, 0.5, 0.5, 0.5), (GOLDEN / 2.0, 0.5 / GOLDEN, 0.5, 0.0)),
}
_ORDERS = {"2T": 24, "2O": 48, "2I": 120}
_PRESENTATION_N = {"2T": 3, "2O": 4, "2I": 5}


@dataclass(frozen=True)
class CharacterTable:
    """Irreducible characters indexed ``[irrep, class]``."""

    characters: np.ndarray
    dimensions: tuple[int, ...]
    orthonormality_residual: float


@dataclass
class BinaryPolyhedralGroup:
    """A finite subgroup of ``SU(2)`` with its multiplication table."""

    name: str
    elements: tuple[np.ndarray, ...]
    multiplication: np.ndarray
    inverse: np.ndarray
    identity: int
    minus_identity: int
    _index: dict[tuple[float, ...], int] = field(repr=False, default_factory=dict)

    @classmethod
    def build(cls, name: str) -> BinaryPolyhedralGroup:
        if name not in _GENERATORS:
            raise ValueError(f"unknown binary polyhedral group {name!r}")
        generators = [quaternion_to_su2(q) for q in _GENERATORS[name]]
        elements: list[np.ndarray] = [np.eye(2, dtype=complex)]
        index: dict[tuple[float, ...], int] = {_key(elements[0]): 0}
        frontier = [0]
        while frontier:
            new_frontier: list[int] = []
            for position in frontier:
                for generator in generators:
                    product = elements[position] @ generator
                    key = _key(product)
                    if key not in index:
                        index[key] = len(elements)
                        elements.append(product)
                        new_frontier.append(index[key])
            frontier = new_frontier
            if len(elements) > 1000:
                raise RuntimeError("closure did not terminate")
        order = len(elements)
        if order != _ORDERS[name]:
            raise RuntimeError(f"{name} closed on {order} elements, expected {_ORDERS[name]}")
        table = np.empty((order, order), dtype=int)
        for a, left in enumerate(elements):
            for b, right in enumerate(elements):
                table[a, b] = index[_key(left @ right)]
        identity = index[_key(np.eye(2))]
        inverse = np.array([int(np.flatnonzero(table[a] == identity)[0]) for a in range(order)])
        minus = index[_key(-np.eye(2))]
        return cls(name, tuple(elements), table, inverse, identity, minus, index)

    @property
    def order(self) -> int:
        return len(self.elements)

    def index_of(self, matrix: np.ndarray) -> int:
        return self._index[_key(matrix)]

    def traces(self) -> np.ndarray:
        return np.array([float(np.trace(g).real) for g in self.elements])

    def element_order(self, a: int) -> int:
        power, count = a, 1
        while power != self.identity:
            power = int(self.multiplication[power, a])
            count += 1
        return count

    def power(self, a: int, exponent: int) -> int:
        result = self.identity
        for _ in range(exponent):
            result = int(self.multiplication[result, a])
        return result

    @cached_property
    def conjugacy_classes(self) -> tuple[tuple[int, ...], ...]:
        seen: set[int] = set()
        classes: list[tuple[int, ...]] = []
        for a in range(self.order):
            if a in seen:
                continue
            members = sorted(
                {
                    int(self.multiplication[self.multiplication[g, a], self.inverse[g]])
                    for g in range(self.order)
                }
            )
            seen.update(members)
            classes.append(tuple(members))
        return tuple(classes)

    @cached_property
    def class_of(self) -> np.ndarray:
        result = np.empty(self.order, dtype=int)
        for position, members in enumerate(self.conjugacy_classes):
            result[list(members)] = position
        return result

    @cached_property
    def character_table(self) -> CharacterTable:
        """Burnside's algorithm: common eigenvectors of the class-sum algebra."""

        classes = self.conjugacy_classes
        count = len(classes)
        sizes = np.array([len(c) for c in classes], dtype=float)
        structure = np.zeros((count, count, count))
        for r, cr in enumerate(classes):
            for s, cs in enumerate(classes):
                for x in cr:
                    for y in cs:
                        structure[r, s, self.class_of[self.multiplication[x, y]]] += 1
        # structure[r, s, t] counts pairs landing anywhere in class t; divide by
        # |C_t| to get the structure constant c_{rs}^t for a fixed z in C_t.
        structure /= sizes[None, None, :]
        rng = np.random.default_rng(1729)
        weights = rng.normal(size=count)
        combined = np.einsum("r,rst->st", weights, structure)
        _, vectors = np.linalg.eig(combined)
        identity_class = int(self.class_of[self.identity])
        characters = []
        for column in range(count):
            w = vectors[:, column] / vectors[identity_class, column]
            dimension_sq = self.order / float(np.sum(np.abs(w) ** 2 / sizes))
            dimension = float(np.sqrt(dimension_sq))
            characters.append(dimension * w / sizes)
        table = np.array(characters)
        order = np.lexsort((np.round(table[:, self.class_of[self.minus_identity]].real, 6),
                            np.round(table[:, identity_class].real, 6)))
        table = table[order]
        dims = tuple(round(float(value.real)) for value in table[:, identity_class])
        gram = (table * sizes[None, :]) @ table.conj().T / self.order
        residual = float(np.max(np.abs(gram - np.eye(count))))
        return CharacterTable(table, dims, residual)

    def presentation_generators(self) -> tuple[int, int, int]:
        """``(s, t, u)`` with ``s^2 = t^3 = u^n = s t u = -1`` generating ``G``."""

        n = _PRESENTATION_N[self.name]
        minus = self.minus_identity
        order_four = [a for a in range(self.order) if self.power(a, 2) == minus]
        order_six = [a for a in range(self.order) if self.power(a, 3) == minus]
        for s in order_four:
            for t in order_six:
                st = int(self.multiplication[s, t])
                u = int(self.multiplication[minus, self.inverse[st]])
                if self.power(u, n) == minus and len(self.generated_by((s, t))) == self.order:
                    return s, t, u
        raise RuntimeError("no presentation generators found")

    def generated_by(self, generators: Sequence[int]) -> set[int]:
        found = {self.identity}
        frontier = [self.identity]
        while frontier:
            new: list[int] = []
            for a in frontier:
                for g in generators:
                    b = int(self.multiplication[a, g])
                    if b not in found:
                        found.add(b)
                        new.append(b)
            frontier = new
        return found


# ---------------------------------------------------------------------------
# Representations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupRepresentation:
    """Matrices ``rho(g)`` for every element, in group-element order."""

    name: str
    matrices: tuple[np.ndarray, ...]

    @property
    def dimension(self) -> int:
        return int(self.matrices[0].shape[0])

    def character(self) -> np.ndarray:
        return np.array([complex(np.trace(m)) for m in self.matrices])

    def homomorphism_residual(self, group: BinaryPolyhedralGroup) -> float:
        worst = 0.0
        for a in range(group.order):
            for b in range(group.order):
                product = self.matrices[a] @ self.matrices[b]
                worst = max(worst, float(np.max(np.abs(product - self.matrices[group.multiplication[a, b]]))))
        return worst

    def conjugated(self, matrix: np.ndarray) -> GroupRepresentation:
        inverse = np.linalg.inv(matrix)
        return GroupRepresentation(self.name, tuple(matrix @ m @ inverse for m in self.matrices))


def galois_automorphism(group: BinaryPolyhedralGroup) -> np.ndarray:
    """Index permutation of ``2I`` realising ``sqrt(5) -> -sqrt(5)`` on characters.

    Coordinatewise Galois conjugation maps ``2I`` onto a different copy of the
    binary icosahedral group inside ``SU(2)``. Composing with the conjugation
    that brings it back gives an outer automorphism of ``2I``. It is built
    here directly from the presentation: ``s -> s'``, ``t -> t'`` with
    ``s'^2 = t'^3 = u'^5 = s' t' u' = -1`` and ``tr u' = -1/phi`` where
    ``tr u = phi``. The result is checked to be a bijective homomorphism.
    """

    if group.name != "2I":
        raise ValueError("the Galois automorphism is defined here for 2I only")
    s, t, u = group.presentation_generators()
    traces = group.traces()
    target_trace = -1.0 / GOLDEN if abs(traces[u] - GOLDEN) < 1e-9 else GOLDEN
    mult, inv, minus = group.multiplication, group.inverse, group.minus_identity
    for s_image in range(group.order):
        if group.power(s_image, 2) != minus:
            continue
        for t_image in range(group.order):
            if group.power(t_image, 3) != minus:
                continue
            u_image = int(mult[minus, inv[mult[s_image, t_image]]])
            if group.power(u_image, 5) != minus or abs(traces[u_image] - target_trace) > 1e-9:
                continue
            image = _extend_homomorphism(group, (s, t), (s_image, t_image))
            if image is not None:
                return image
    raise RuntimeError("no Galois automorphism found")


def _extend_homomorphism(
    group: BinaryPolyhedralGroup, generators: Sequence[int], images: Sequence[int]
) -> np.ndarray | None:
    mult = group.multiplication
    image = -np.ones(group.order, dtype=int)
    image[group.identity] = group.identity
    frontier = [group.identity]
    while frontier:
        new: list[int] = []
        for a in frontier:
            for g, g_image in zip(generators, images, strict=True):
                b = int(mult[a, g])
                value = int(mult[image[a], g_image])
                if image[b] < 0:
                    image[b] = value
                    new.append(b)
                elif image[b] != value:
                    return None
        frontier = new
    if np.any(image < 0) or len(set(image.tolist())) != group.order:
        return None
    return image


def defining_representation(group: BinaryPolyhedralGroup) -> GroupRepresentation:
    return GroupRepresentation("defining", tuple(np.array(g) for g in group.elements))


def spin_representation(group: BinaryPolyhedralGroup, degree: int) -> GroupRepresentation:
    return GroupRepresentation(
        f"Sym^{degree}", tuple(symmetric_power(g, degree) for g in group.elements)
    )


def galois_twisted(
    group: BinaryPolyhedralGroup, representation: GroupRepresentation
) -> GroupRepresentation:
    sigma = galois_automorphism(group)
    return GroupRepresentation(
        representation.name + "'", tuple(representation.matrices[int(sigma[a])] for a in range(group.order))
    )


def binary_icosahedral_irreps(group: BinaryPolyhedralGroup) -> tuple[GroupRepresentation, ...]:
    """All nine irreducible representations of ``2I``.

    ``Sym^0 .. Sym^5`` (dimensions 1 to 6), the Galois twists ``Sym^1'`` and
    ``Sym^2'``, and the four-dimensional ``Sym^1 (x) Sym^1'``, which factors
    through ``A_5``. ``Sym^3`` has a rational character, so its Galois twist
    is equivalent to it and does not give a new irrep.
    """

    if group.name != "2I":
        raise ValueError("expected 2I")
    spins = tuple(spin_representation(group, degree) for degree in range(6))
    primes = tuple(galois_twisted(group, spins[degree]) for degree in (1, 2))
    product = GroupRepresentation(
        "Sym^1(x)Sym^1'",
        tuple(np.kron(a, b) for a, b in zip(spins[1].matrices, primes[0].matrices, strict=True)),
    )
    return spins + primes + (product,)


def regular_representation(group: BinaryPolyhedralGroup) -> GroupRepresentation:
    """Right regular representation ``(P_g)_{h, h g} = 1``."""

    matrices = []
    for g in range(group.order):
        p = np.zeros((group.order, group.order))
        for h in range(group.order):
            p[h, group.multiplication[h, g]] = 1.0
        matrices.append(p.astype(complex))
    return GroupRepresentation("regular", tuple(matrices))


def trivial_representation(group: BinaryPolyhedralGroup, dimension: int = 1) -> GroupRepresentation:
    return GroupRepresentation(
        f"trivial^{dimension}", tuple(np.eye(dimension, dtype=complex) for _ in range(group.order))
    )


# ---------------------------------------------------------------------------
# Experiment 1: flat SU(2) sectors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlatSU2Sector:
    """One conjugacy class of homomorphisms ``G -> SU(2)``.

    ``content`` lists the character-table rows whose sum is the sector:
    two one-dimensional rows for a reducible sector, one row otherwise.
    """

    label: str
    content: tuple[int, ...]
    irreducible: bool
    character: np.ndarray


def flat_su2_sectors(group: BinaryPolyhedralGroup) -> tuple[FlatSU2Sector, ...]:
    """Two-dimensional unitary representations with determinant one."""

    table = group.character_table
    chars = table.characters
    squares = np.array([group.class_of[group.multiplication[c[0], c[0]]] for c in group.conjugacy_classes])
    one_dim = [r for r, d in enumerate(table.dimensions) if d == 1]
    two_dim = [r for r, d in enumerate(table.dimensions) if d == 2]
    sectors: list[FlatSU2Sector] = []
    for a, b in itertools.combinations_with_replacement(one_dim, 2):
        if np.allclose(chars[a] * chars[b], 1.0, atol=1e-8):
            label = "trivial" if np.allclose(chars[a], 1.0, atol=1e-8) else f"abelian({a},{b})"
            sectors.append(FlatSU2Sector(label, (a, b), False, chars[a] + chars[b]))
    for r in two_dim:
        determinant = 0.5 * (chars[r] ** 2 - chars[r][squares])
        if np.allclose(determinant, 1.0, atol=1e-8):
            sectors.append(FlatSU2Sector(f"irreducible({r})", (r,), True, chars[r]))
    return tuple(sectors)


def rotation_number(matrix: np.ndarray, period: int) -> int:
    """``l`` with ``matrix`` conjugate to ``exp(i pi l / period) sigma_3``-type, ``0 <= l <= period``."""

    trace = float(np.clip(np.trace(matrix).real / 2.0, -1.0, 1.0))
    value = np.arccos(trace) * period / np.pi
    rounded = round(float(value))
    if abs(value - rounded) > 1e-8:
        raise ValueError("holonomy is not of the expected finite order")
    return rounded


def fintushel_stern_chern_simons(
    rotation_numbers: Sequence[int], periods: Sequence[int] = (2, 3, 5)
) -> Fraction:
    """``CS = -e^2 / (4 a_1 a_2 a_3) mod 1`` with ``e = sum_i +-l_i a / a_i``.

    The value must not depend on the signs; this is checked and a mismatch
    raises. Literature values for ``Sigma(2,3,5)`` are ``-1/120`` and
    ``-49/120`` (Fintushel-Stern 1990; Kirk-Klassen 1990).
    """

    a = int(np.prod(periods))
    values = set()
    for signs in itertools.product((1, -1), repeat=len(periods)):
        e = sum(s * l * (a // p) for s, l, p in zip(signs, rotation_numbers, periods, strict=True))
        values.add(Fraction(-(e * e), 4 * a) % 1)
    if len(values) != 1:
        raise ValueError(f"sign-dependent Chern-Simons values {sorted(values)}")
    return values.pop()


@dataclass(frozen=True)
class PoincareSectorHolonomy:
    label: str
    representation: GroupRepresentation
    generator_holonomies: tuple[np.ndarray, np.ndarray, np.ndarray]
    rotation_numbers: tuple[int, int, int]
    irreducible: bool
    commutant_dimension: int
    chern_simons: Fraction | None


@dataclass(frozen=True)
class HolonomyBenchmark:
    group: str
    order: int
    class_count: int
    dimensions: tuple[int, ...]
    character_residual: float
    presentation_residual: float
    sector_labels: tuple[str, ...]
    evidence: EvidenceTier = FLAT_SECTOR_EVIDENCE


def _commutant_dimension(representation: GroupRepresentation) -> int:
    """Dimension of matrices commuting with every ``rho(g)`` (1 iff irreducible)."""

    d = representation.dimension
    rows = [np.kron(m, np.eye(d)) - np.kron(np.eye(d), m.T) for m in representation.matrices]
    stacked = np.vstack(rows)
    singular = np.linalg.svd(stacked, compute_uv=False)
    return int(np.sum(singular < 1e-8 * max(1.0, float(singular[0]))))


def binary_polyhedral_benchmark(name: str) -> HolonomyBenchmark:
    group = BinaryPolyhedralGroup.build(name)
    s, t, u = group.presentation_generators()
    n = _PRESENTATION_N[name]
    g = group.elements
    minus = -np.eye(2)
    residual = max(
        float(np.max(np.abs(g[s] @ g[s] - minus))),
        float(np.max(np.abs(np.linalg.matrix_power(g[t], 3) - minus))),
        float(np.max(np.abs(np.linalg.matrix_power(g[u], n) - minus))),
        float(np.max(np.abs(g[s] @ g[t] @ g[u] - minus))),
    )
    table = group.character_table
    sectors = flat_su2_sectors(group)
    return HolonomyBenchmark(
        group=name,
        order=group.order,
        class_count=len(group.conjugacy_classes),
        dimensions=table.dimensions,
        character_residual=table.orthonormality_residual,
        presentation_residual=residual,
        sector_labels=tuple(sector.label for sector in sectors),
    )


def poincare_flat_sectors(
    group: BinaryPolyhedralGroup | None = None,
) -> tuple[PoincareSectorHolonomy, ...]:
    """The three flat ``SU(2)`` sectors of ``Sigma(2,3,5)`` with explicit holonomies.

    The irreducible sectors are the defining embedding ``rho`` and its Galois
    twist ``rho'``. Holonomies are given on the presentation generators
    ``(s, t, u)``, which play the role of the Seifert fibre generators
    ``x_1, x_2, x_3`` with ``a = (2, 3, 5)``.
    """

    group = group or BinaryPolyhedralGroup.build("2I")
    if group.name != "2I":
        raise ValueError("expected 2I")
    generators = group.presentation_generators()
    reps = (
        ("trivial", trivial_representation(group, 2)),
        ("rho", defining_representation(group)),
        ("rho_galois", galois_twisted(group, defining_representation(group))),
    )
    result = []
    for label, rep in reps:
        holonomies = tuple(rep.matrices[a] for a in generators)
        rotations = tuple(
            rotation_number(h, p) for h, p in zip(holonomies, (2, 3, 5), strict=True)
        )
        commutant = _commutant_dimension(rep)
        irreducible = commutant == 1
        cs = fintushel_stern_chern_simons(rotations) if irreducible else Fraction(0)
        result.append(
            PoincareSectorHolonomy(
                label=label,
                representation=rep,
                generator_holonomies=(holonomies[0], holonomies[1], holonomies[2]),
                rotation_numbers=(rotations[0], rotations[1], rotations[2]),
                irreducible=irreducible,
                commutant_dimension=commutant,
                chern_simons=cs,
            )
        )
    return tuple(result)


# ---------------------------------------------------------------------------
# Equivariant graphs as voltage graphs on the quotient
# ---------------------------------------------------------------------------

VoltageEdge = tuple[int, int, int]


@dataclass(frozen=True)
class VoltageGraph:
    """Quotient graph with group-element labels.

    Edge ``(i, j, g)`` lifts to the cover edges ``(i, h) -> (j, h g)`` for all
    ``h``. Loops ``i = j`` are allowed on the quotient; they lift to ordinary
    edges whenever ``g`` is not the identity.

    Orientation: ``(i, j, g)`` and ``(j, i, g^{-1})`` describe the same
    unoriented edge. The boson operator does not depend on which one is
    stored. The naive Dirac operator does: reversing an edge flips the sign
    of its antisymmetric hopping, which is not a gauge transformation and can
    change the sector determinants (see :meth:`with_edge_reversed`).
    """

    name: str
    group: BinaryPolyhedralGroup
    vertex_count: int
    edges: tuple[VoltageEdge, ...]

    def degrees(self) -> np.ndarray:
        degree = np.zeros(self.vertex_count, dtype=int)
        for i, j, _ in self.edges:
            degree[i] += 1
            degree[j] += 1
        return degree

    def gauge_transformed(self, vertex_elements: Sequence[int]) -> VoltageGraph:
        """``g_e -> k_i^{-1} g_e k_j``: an isomorphic cover, the same physics."""

        mult, inv = self.group.multiplication, self.group.inverse
        edges = tuple(
            (i, j, int(mult[mult[inv[vertex_elements[i]], g], vertex_elements[j]]))
            for i, j, g in self.edges
        )
        return VoltageGraph(self.name + "-gauged", self.group, self.vertex_count, edges)

    def with_edge_reversed(self, position: int) -> VoltageGraph:
        """Store edge ``position`` as ``(j, i, g^{-1})`` instead of ``(i, j, g)``."""

        edges = list(self.edges)
        i, j, g = edges[position]
        edges[position] = (j, i, int(self.group.inverse[g]))
        return VoltageGraph(
            self.name + f"-reversed{position}", self.group, self.vertex_count, tuple(edges)
        )

    def cover(self) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[tuple[int, int], tuple[int, int]], ...]]:
        """Derived graph vertices ``(i, h)`` and edges, for independent checks."""

        vertices = tuple((i, h) for i in range(self.vertex_count) for h in range(self.group.order))
        edges = tuple(
            ((i, h), (j, int(self.group.multiplication[h, g])))
            for i, j, g in self.edges
            for h in range(self.group.order)
        )
        return vertices, edges

    def cycle_voltages(self) -> tuple[int, ...]:
        """Voltages of the fundamental cycles after a spanning-tree gauge."""

        mult, inv = self.group.multiplication, self.group.inverse
        potential: dict[int, int] = {0: self.group.identity}
        tree: set[int] = set()
        changed = True
        while changed:
            changed = False
            for position, (i, j, g) in enumerate(self.edges):
                if i in potential and j not in potential:
                    potential[j] = int(mult[potential[i], g])
                    tree.add(position)
                    changed = True
                elif j in potential and i not in potential:
                    potential[i] = int(mult[potential[j], inv[g]])
                    tree.add(position)
                    changed = True
        if len(potential) != self.vertex_count:
            raise ValueError("quotient graph is disconnected")
        return tuple(
            int(mult[mult[potential[i], g], inv[potential[j]]])
            for position, (i, j, g) in enumerate(self.edges)
            if position not in tree
        )

    def holonomy_group_order(self) -> int:
        """Order of the group generated by cycle holonomies (``|G|`` iff the cover is connected)."""

        return len(self.group.generated_by(self.cycle_voltages()))


def six_hundred_cell_quotient(group: BinaryPolyhedralGroup | None = None) -> VoltageGraph:
    """600-cell / 2I: one vertex with six loops labelled by order-10 elements.

    The 600-cell vertices are the elements of ``2I``; ``x ~ y`` iff
    ``x^{-1} y`` has real part ``phi/2``.

    Orientation: loops are visited in increasing element index and each
    inverse pair keeps the element met first. The Dirac sector determinants
    depend on this choice (see :class:`VoltageGraph`).
    """

    group = group or BinaryPolyhedralGroup.build("2I")
    near = [a for a, tr in enumerate(group.traces()) if abs(tr - GOLDEN) < 1e-9]
    edges: list[VoltageEdge] = []
    used: set[int] = set()
    for a in near:
        if a in used:
            continue
        used.update({a, int(group.inverse[a])})
        edges.append((0, 0, a))
    return VoltageGraph("600-cell/2I", group, 1, tuple(edges))


def _six_hundred_cell_cells(group: BinaryPolyhedralGroup) -> list[frozenset[int]]:
    near = {a for a, tr in enumerate(group.traces()) if abs(tr - GOLDEN) < 1e-9}
    mult, inv = group.multiplication, group.inverse
    adjacency = [
        {b for b in range(group.order) if int(mult[inv[a], b]) in near} for a in range(group.order)
    ]
    cells: set[frozenset[int]] = set()
    for a in range(group.order):
        for b in adjacency[a]:
            if b <= a:
                continue
            for c in adjacency[a] & adjacency[b]:
                if c <= b:
                    continue
                for d in adjacency[a] & adjacency[b] & adjacency[c]:
                    if d <= c:
                        continue
                    cells.add(frozenset((a, b, c, d)))
    return sorted(cells, key=sorted)


def one_hundred_twenty_cell_quotient(group: BinaryPolyhedralGroup | None = None) -> VoltageGraph:
    """120-cell / 2I: five vertices, ten edges (the dodecahedral space 1-skeleton).

    120-cell vertices are the 600 tetrahedral cells of the 600-cell; two are
    adjacent iff they share a triangle. Left multiplication by ``2I`` acts
    freely, with five orbits.

    Orientation: orbit representatives are the first cells in sorted order,
    and each quotient edge keeps the direction in which it is first found
    from a representative. The Dirac sector determinants depend on this
    choice (see :class:`VoltageGraph`).
    """

    group = group or BinaryPolyhedralGroup.build("2I")
    cells = _six_hundred_cell_cells(group)
    if len(cells) != 600:
        raise RuntimeError(f"expected 600 cells, found {len(cells)}")
    lookup = {cell: position for position, cell in enumerate(cells)}
    mult = group.multiplication

    def act(g: int, cell: frozenset[int]) -> frozenset[int]:
        return frozenset(int(mult[g, x]) for x in cell)

    orbit_of: dict[frozenset[int], tuple[int, int]] = {}
    representatives: list[frozenset[int]] = []
    for cell in cells:
        if cell in orbit_of:
            continue
        rep_index = len(representatives)
        representatives.append(cell)
        for g in range(group.order):
            image = act(g, cell)
            if image in orbit_of:
                raise RuntimeError("left action is not free on cells")
            orbit_of[image] = (rep_index, g)
    if len(representatives) != 5:
        raise RuntimeError(f"expected 5 orbits, found {len(representatives)}")
    by_face: dict[frozenset[int], list[frozenset[int]]] = {}
    for cell in cells:
        for x in cell:
            by_face.setdefault(cell - {x}, []).append(cell)
    edges: set[VoltageEdge] = set()
    inv = group.inverse
    for i, cell in enumerate(representatives):
        for x in cell:
            for neighbour in by_face[cell - {x}]:
                if neighbour == cell:
                    continue
                j, g = orbit_of[neighbour]
                forward = (i, j, g)
                backward = (j, i, int(inv[g]))
                if backward not in edges:
                    edges.add(forward)
    _ = lookup
    return VoltageGraph("120-cell/2I", group, 5, tuple(sorted(edges)))


# ---------------------------------------------------------------------------
# Experiments 2 and 3: twisted operators
# ---------------------------------------------------------------------------


def _blocks(graph: VoltageGraph, representation: GroupRepresentation) -> tuple[int, int]:
    d = representation.dimension
    return d, graph.vertex_count * d


def twisted_boson_operator(
    graph: VoltageGraph, representation: GroupRepresentation, mass: float
) -> np.ndarray:
    """``(m^2 + deg_i) delta - sum_e (rho(g) on i->j, rho(g)^{-1} on j->i)``."""

    d, size = _blocks(graph, representation)
    operator = np.zeros((size, size), dtype=complex)
    degree = graph.degrees()
    for i in range(graph.vertex_count):
        operator[i * d : (i + 1) * d, i * d : (i + 1) * d] += (mass**2 + degree[i]) * np.eye(d)
    inv = graph.group.inverse
    for i, j, g in graph.edges:
        operator[i * d : (i + 1) * d, j * d : (j + 1) * d] -= representation.matrices[g]
        operator[j * d : (j + 1) * d, i * d : (i + 1) * d] -= representation.matrices[inv[g]]
    return operator


def twisted_dirac_operator(
    graph: VoltageGraph, representation: GroupRepresentation, mass: float
) -> np.ndarray:
    """Naive graph Dirac operator with ``graph_dirac`` conventions, loops allowed.

    ``D_ii = i m``, ``D_ij += rho(g)/2`` and ``D_ji -= rho(g)^{-1}/2``.
    The result depends on the stored edge orientations, not only on the
    unoriented graph and the flat connection.
    """

    d, size = _blocks(graph, representation)
    operator = np.zeros((size, size), dtype=complex)
    for i in range(graph.vertex_count):
        operator[i * d : (i + 1) * d, i * d : (i + 1) * d] += 1j * mass * np.eye(d)
    inv = graph.group.inverse
    for i, j, g in graph.edges:
        operator[i * d : (i + 1) * d, j * d : (j + 1) * d] += 0.5 * representation.matrices[g]
        operator[j * d : (j + 1) * d, i * d : (i + 1) * d] -= 0.5 * representation.matrices[inv[g]]
    return operator


SINGULAR_RTOL = 1e-10


class SingularOperatorError(ValueError):
    """Raised when a log determinant is requested for a singular operator."""


def is_singular(matrix: np.ndarray, rtol: float = SINGULAR_RTOL) -> bool:
    """``sigma_min <= rtol * max(1, sigma_max)``.

    Flat zero modes (the trivial sector at ``m = 0``) give exact zeros that
    roundoff turns into ``sigma_min`` of order ``1e-15 sigma_max``; a genuine
    gap is many orders larger at every size used here.
    """

    singular = np.linalg.svd(np.asarray(matrix, dtype=complex), compute_uv=False)
    return bool(singular[-1] <= rtol * max(1.0, float(singular[0])))


def log_determinant(matrix: np.ndarray) -> complex:
    """``log det`` as ``log|det| + i arg det``; raises on a singular operator."""

    if is_singular(matrix):
        raise SingularOperatorError("operator is singular; log det is undefined")
    sign, log_abs = np.linalg.slogdet(np.asarray(matrix, dtype=complex))
    return complex(float(log_abs), float(np.angle(sign)))


def _optional_log_determinant(matrix: np.ndarray) -> complex | None:
    return None if is_singular(matrix) else log_determinant(matrix)


@dataclass(frozen=True)
class SectorDeterminants:
    """Log determinants per sector; ``None`` marks a singular operator (zero mode)."""

    label: str
    mass: float
    boson_log_det: complex | None
    fermion_log_det: complex | None
    boson_lowest_eigenvalue: float

    @property
    def boson_singular(self) -> bool:
        return self.boson_log_det is None

    @property
    def fermion_singular(self) -> bool:
        return self.fermion_log_det is None


@dataclass(frozen=True)
class CoverFactorization:
    """``log det`` on the cover versus ``sum_pi dim(pi) log det_pi``."""

    operator: str
    cover_log_det: complex
    factorized_log_det: complex
    residual: float


def _wrap_phase(value: complex) -> complex:
    phase = (value.imag + np.pi) % (2.0 * np.pi) - np.pi
    return complex(value.real, phase)


def cover_factorization(
    graph: VoltageGraph,
    irreps: Sequence[GroupRepresentation],
    mass: float,
    operator: str = "boson",
) -> CoverFactorization:
    """Compare log determinants on the cover and over the irreps.

    The comparison is defined only for nonsingular operators. If any irrep
    block or the cover operator is singular (for example the trivial block at
    ``m = 0``), :class:`SingularOperatorError` is raised instead of comparing
    roundoff-dominated log determinants. Massless factorization of nullities
    and pseudodeterminants is not implemented.
    """

    if operator not in ("boson", "dirac"):
        raise ValueError("operator must be 'boson' or 'dirac'")
    builder = twisted_boson_operator if operator == "boson" else twisted_dirac_operator
    blocks = [builder(graph, rep, mass) for rep in irreps]
    singular = [rep.name for rep, block in zip(irreps, blocks, strict=True) if is_singular(block)]
    if singular:
        raise SingularOperatorError(
            f"{operator} operator on {graph.name} is singular at m={mass} in {singular}"
        )
    cover = log_determinant(builder(graph, regular_representation(graph.group), mass))
    factor = sum(
        (rep.dimension * log_determinant(block) for rep, block in zip(irreps, blocks, strict=True)),
        start=0.0 + 0.0j,
    )
    difference = _wrap_phase(cover - factor)
    return CoverFactorization(operator, cover, factor, float(abs(difference)))


def sector_determinants(
    graph: VoltageGraph,
    sectors: Sequence[PoincareSectorHolonomy],
    mass: float,
) -> tuple[SectorDeterminants, ...]:
    result = []
    for sector in sectors:
        boson = twisted_boson_operator(graph, sector.representation, mass)
        fermion = twisted_dirac_operator(graph, sector.representation, mass)
        lowest = float(np.min(np.linalg.eigvalsh(0.5 * (boson + boson.conj().T))))
        result.append(
            SectorDeterminants(
                label=sector.label,
                mass=float(mass),
                boson_log_det=_optional_log_determinant(boson),
                fermion_log_det=_optional_log_determinant(fermion),
                boson_lowest_eigenvalue=lowest,
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class SectorSum:
    """``Z_k = sum_rho w_rho exp(2 pi i k CS(rho)) det(D_rho)^{N_f} det(Delta_rho + m^2)^{-N_b}``.

    The weights ``w_rho`` (here 1 for every sector), the flavour numbers and
    the use of the Chern-Simons phase are model choices (Tier C), not derived.

    Zero modes: a factor with zero flavours is omitted. A singular fermion
    numerator with ``N_f > 0`` makes its term exactly zero. A singular boson
    denominator with ``N_b > 0`` raises :class:`SingularOperatorError`, since
    no regularization is specified.
    """

    level: int
    mass: float
    fermion_flavours: int
    boson_flavours: int
    terms: tuple[complex, ...]
    total: complex
    evidence: EvidenceTier = TWISTED_MATTER_EVIDENCE


def sector_sum(
    graph: VoltageGraph,
    sectors: Sequence[PoincareSectorHolonomy],
    *,
    level: int,
    mass: float,
    fermion_flavours: int = 1,
    boson_flavours: int = 1,
) -> SectorSum:
    if fermion_flavours < 0 or boson_flavours < 0:
        raise ValueError("flavour numbers must be non-negative")
    determinants = sector_determinants(graph, sectors, mass)
    terms = []
    for sector, det in zip(sectors, determinants, strict=True):
        if boson_flavours and det.boson_log_det is None:
            raise SingularOperatorError(
                f"boson operator in sector {sector.label} is singular at m={mass}; "
                "the sector sum needs a regularization"
            )
        if fermion_flavours and det.fermion_log_det is None:
            terms.append(0.0 + 0.0j)
            continue
        cs = float(sector.chern_simons or 0)
        log_term = 2j * np.pi * level * cs
        if fermion_flavours:
            assert det.fermion_log_det is not None
            log_term += fermion_flavours * det.fermion_log_det
        if boson_flavours:
            assert det.boson_log_det is not None
            log_term -= boson_flavours * det.boson_log_det
        terms.append(complex(np.exp(log_term)))
    return SectorSum(
        level, float(mass), fermion_flavours, boson_flavours, tuple(terms), complex(sum(terms))
    )


def galois_split(value_rho: float, value_galois: float) -> tuple[float, float]:
    """Write ``(x, x')`` as ``p +- q sqrt(5)`` and return ``(p, q)``."""

    return 0.5 * (value_rho + value_galois), 0.5 * (value_rho - value_galois) / np.sqrt(5.0)
