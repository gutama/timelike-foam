"""The Turaev-Viro spin foam on the Poincare sphere and its flat sectors.

This module couples the ``Sigma(2,3,5)`` work of :mod:`poincare_sphere` to a
spin-foam amplitude. The amplitude is the three-dimensional Euclidean spin
foam of ``SU(2)`` BF theory, regularized at a root of unity: the Turaev-Viro
state sum, the quantum-group version of the Ponzano-Regge model. It is the
spin foam in which the flat ``SU(2)`` sectors enter directly, because BF
theory localizes on flat connections.

What is computed:

1. ``TV_r`` as an exact finite state sum on a 5-tetrahedron, one-vertex
   triangulation of ``Sigma(2,3,5)``. The triangulation is the quotient of
   the 600 cells of the 600-cell by the free left action of ``2I``.
2. The Reshetikhin-Turaev invariant ``tau_r`` by surgery, from two different
   plumbing presentations of ``Sigma(2,3,5)``: the ``E8`` tree with framings
   ``-2`` and the Seifert star with centre ``-1`` and legs ``-2, -3, -5``.
   The Turaev-Walker theorem gives ``TV_r(M) / TV_r(S^3) = |tau_r(M)|^2``,
   so the two computations check each other.
3. The large-``r`` asymptotics of ``tau_r``: a least-squares fit to
   ``r^{3/2} sum_c A_c exp(2 pi i r c)`` over all phases ``c = m/120``. The weights
   land on ``c = CS(rho) = -1/120, -49/120`` (up to orientation), the
   Chern-Simons values of the two irreducible flat sectors from
   :func:`poincare_sphere.poincare_flat_sectors`. This is how the spin-foam
   amplitude resolves into the sectors.
4. A matter-coupled sector sum ``Z_r = sum_rho A_rho(r) det_matter(rho)``,
   with ``A_rho`` the fitted spin-foam sector amplitudes. This coupling is a
   model choice (Tier C): it assumes the matter determinant enters each
   flat sector multiplicatively, as it does for a BF spin foam whose
   connection is frozen to the flat sector.

Conventions: ``q = exp(i pi / r)``, quantum integers
``[n] = sin(n pi / r) / sin(pi / r)``, spins stored doubled as
``a = 2j in {0, ..., r-2}``, twists ``theta_n = exp(i pi (n^2 - 1) / (2 r))``
for the ``n``-dimensional colour.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .conventions import EvidenceTier
from .poincare_sphere import (
    GOLDEN,
    BinaryPolyhedralGroup,
    PoincareSectorHolonomy,
    SingularOperatorError,
    VoltageGraph,
    _six_hundred_cell_cells,
    sector_determinants,
)

STATE_SUM_EVIDENCE = EvidenceTier.EXACT
ASYMPTOTIC_EVIDENCE = EvidenceTier.TRUNCATED
MATTER_COUPLING_EVIDENCE = EvidenceTier.MODEL

# Tetrahedron edge order used by every state sum here: for vertices 1234,
# (j12, j23, j13, j34, j14, j24), i.e. the 6j symbol {a b c; d e f} with
# triangles (a, b, c), (a, e, f), (d, b, f), (d, e, c).
TetrahedronEdges = tuple[int, int, int, int, int, int]


# ---------------------------------------------------------------------------
# Quantum integers and the quantum 6j symbol
# ---------------------------------------------------------------------------


def quantum_integer(n: int | np.ndarray, r: int) -> np.ndarray:
    return np.sin(np.asarray(n) * np.pi / r) / np.sin(np.pi / r)


def _quantum_factorials(r: int, size: int) -> np.ndarray:
    values = np.ones(size + 1)
    for n in range(1, size + 1):
        values[n] = values[n - 1] * float(quantum_integer(n, r))
    return values


def _admissible(a: np.ndarray, b: np.ndarray, c: np.ndarray, r: int) -> np.ndarray:
    return (
        ((a + b + c) % 2 == 0)
        & (a <= b + c)
        & (b <= a + c)
        & (c <= a + b)
        & (a + b + c <= 2 * (r - 2))
    )


def quantum_six_j(r: int) -> np.ndarray:
    """Symmetric (Racah-Wigner) quantum 6j symbols for all doubled spins.

    Returns an array of shape ``(r - 1,) * 6`` indexed by
    ``(a, b, c, d, e, f) = 2 (j_1, ..., j_6)``; non-admissible entries are 0.
    The values are real. Terms with ``[z + 1]!`` containing ``[r] = 0``
    vanish, which is the root-of-unity truncation.
    """

    if r < 3:
        raise ValueError("r must be at least 3")
    labels = np.arange(r - 1)
    grids = np.meshgrid(*([labels] * 6), indexing="ij")
    a, b, c, d, e, f = (g.ravel() for g in grids)
    mask = (
        _admissible(a, b, c, r)
        & _admissible(a, e, f, r)
        & _admissible(d, b, f, r)
        & _admissible(d, e, c, r)
    )
    a, b, c, d, e, f = (x[mask] for x in (a, b, c, d, e, f))
    fact = _quantum_factorials(r, 4 * r)

    def delta(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        # Every factorial argument is at most r - 1 on admissible triangles,
        # so Delta^2 is positive.
        return np.sqrt(
            fact[(x + y - z) // 2]
            * fact[(x - y + z) // 2]
            * fact[(-x + y + z) // 2]
            / fact[(x + y + z) // 2 + 1]
        )

    prefactor = delta(a, b, c) * delta(a, e, f) * delta(d, b, f) * delta(d, e, c)
    t1, t2, t3, t4 = (a + b + c) // 2, (a + e + f) // 2, (d + b + f) // 2, (d + e + c) // 2
    q1, q2, q3 = (a + b + d + e) // 2, (a + c + d + f) // 2, (b + c + e + f) // 2
    low = np.maximum.reduce([t1, t2, t3, t4])
    high = np.minimum.reduce([q1, q2, q3])
    total = np.zeros(a.shape)
    for z in range(int(low.min()) if low.size else 0, int(high.max()) + 1 if high.size else 0):
        active = (z >= low) & (z <= high)
        if not np.any(active):
            continue
        numerator = fact[z + 1]
        denominator = (
            fact[np.clip(z - t1, 0, None)]
            * fact[np.clip(z - t2, 0, None)]
            * fact[np.clip(z - t3, 0, None)]
            * fact[np.clip(z - t4, 0, None)]
            * fact[np.clip(q1 - z, 0, None)]
            * fact[np.clip(q2 - z, 0, None)]
            * fact[np.clip(q3 - z, 0, None)]
        )
        term = np.where(active, (-1.0) ** z * numerator / denominator, 0.0)
        total += term
    table = np.zeros(mask.shape)
    table[mask] = prefactor * total
    return table.reshape((r - 1,) * 6)


# ---------------------------------------------------------------------------
# Triangulations and the Turaev-Viro state sum
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Triangulation:
    """A closed 3D (pseudo-)triangulation given by edge labels.

    ``tetrahedra`` lists the six edge labels of each tetrahedron in the order
    ``(j12, j23, j13, j34, j14, j24)``; ``triangles`` lists the three edge
    labels of each triangle, once per triangle.
    """

    name: str
    vertex_count: int
    edge_count: int
    triangles: tuple[tuple[int, int, int], ...]
    tetrahedra: tuple[TetrahedronEdges, ...]

    @property
    def euler_characteristic(self) -> int:
        return self.vertex_count - self.edge_count + len(self.triangles) - len(self.tetrahedra)


def poincare_triangulation(group: BinaryPolyhedralGroup | None = None) -> Triangulation:
    """600-cell / 2I: one vertex, six edges, ten triangles, five tetrahedra.

    Edge orbits of the 600-cell under left multiplication are labelled by the
    pair ``{x^{-1} y, y^{-1} x}`` of order-10 elements with trace ``phi``.
    """

    group = group or BinaryPolyhedralGroup.build("2I")
    if group.name != "2I":
        raise ValueError("expected 2I")
    mult, inv = group.multiplication, group.inverse
    near = [a for a, tr in enumerate(group.traces()) if abs(tr - GOLDEN) < 1e-9]
    label: dict[int, int] = {}
    count = 0
    for a in near:
        if a not in label:
            label[a] = label[int(inv[a])] = count
            count += 1
    def pair_label(x: int, y: int) -> int:
        return label[int(mult[inv[x], y])]

    triangle_seen: set[frozenset[int]] = set()
    triangles: list[tuple[int, int, int]] = []
    seen: set[frozenset[int]] = set()
    tetrahedra: list[TetrahedronEdges] = []
    for cell in _six_hundred_cell_cells(group):
        for omitted in cell:
            face = cell - {omitted}
            if face in triangle_seen:
                continue
            for g in range(group.order):
                triangle_seen.add(frozenset(int(mult[g, x]) for x in face))
            x, y, z = sorted(face)
            triangles.append((pair_label(x, y), pair_label(y, z), pair_label(x, z)))
    for cell in _six_hundred_cell_cells(group):
        if cell in seen:
            continue
        for g in range(group.order):
            seen.add(frozenset(int(mult[g, x]) for x in cell))
        v = sorted(cell)

        def edge(i: int, j: int, v: list[int] = v) -> int:
            return label[int(mult[inv[v[i]], v[j]])]

        tetrahedra.append((edge(0, 1), edge(1, 2), edge(0, 2), edge(2, 3), edge(0, 3), edge(1, 3)))
    return Triangulation("600-cell/2I", 1, count, tuple(triangles), tuple(tetrahedra))


def boundary_four_simplex() -> Triangulation:
    """``S^3`` as the boundary of a 4-simplex: 5 vertices, 10 edges, 5 tetrahedra."""

    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    index = {pair: n for n, pair in enumerate(pairs)}

    def e(i: int, j: int) -> int:
        return index[(min(i, j), max(i, j))]

    triangles = tuple(
        (e(i, j), e(j, k), e(i, k))
        for i in range(5)
        for j in range(i + 1, 5)
        for k in range(j + 1, 5)
    )
    tetrahedra = []
    for missing in range(5):
        v = [x for x in range(5) if x != missing]
        tetrahedra.append((e(v[0], v[1]), e(v[1], v[2]), e(v[0], v[2]), e(v[2], v[3]), e(v[0], v[3]), e(v[1], v[3])))
    return Triangulation("boundary-4-simplex", 5, 10, triangles, tuple(tetrahedra))


def turaev_viro_weight(r: int) -> float:
    """``w^2 = sum_j [2j+1]^2 = r / (2 sin^2(pi/r))``."""

    return float(np.sum(quantum_integer(np.arange(1, r), r) ** 2))


def turaev_viro(triangulation: Triangulation, r: int, six_j: np.ndarray | None = None) -> float:
    """``TV_r = w^{-2V} sum prod_e (-1)^{2j_e} [2j_e+1] prod_f (-1)^{j_1+j_2+j_3} prod_t {6j}_t``.

    With the Racah-Wigner normalization of the 6j symbol these signs make the
    weights satisfy the 2-3 Pachner move (checked in the tests). The sum is
    evaluated as a tensor contraction over the edge labels.
    """

    table = quantum_six_j(r) if six_j is None else six_j
    labels = np.arange(r - 1)
    dims = quantum_integer(labels + 1, r) * (-1.0) ** labels
    face_sign = (-1.0) ** ((labels[:, None, None] + labels[None, :, None] + labels[None, None, :]) // 2)
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if triangulation.edge_count > len(letters):
        raise ValueError("too many edges for the einsum contraction")
    operands: list[np.ndarray] = []
    subscripts: list[str] = []
    for edge in range(triangulation.edge_count):
        operands.append(dims)
        subscripts.append(letters[edge])
    for triangle in triangulation.triangles:
        operands.append(face_sign)
        subscripts.append("".join(letters[e] for e in triangle))
    for tet in triangulation.tetrahedra:
        operands.append(table)
        subscripts.append("".join(letters[e] for e in tet))
    value = np.einsum(",".join(subscripts) + "->", *operands, optimize="greedy")
    return float(value) / turaev_viro_weight(r) ** triangulation.vertex_count


# ---------------------------------------------------------------------------
# Reshetikhin-Turaev invariant by plumbing surgery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Plumbing:
    """A tree of framed unknots, linked once along every edge."""

    name: str
    framings: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]

    def linking_matrix(self) -> np.ndarray:
        matrix = np.diag(np.array(self.framings, dtype=float))
        for u, v in self.edges:
            matrix[u, v] = matrix[v, u] = 1.0
        return matrix


def e8_plumbing() -> Plumbing:
    """``E8``: a chain of seven ``-2`` vertices with an eighth on the third."""

    chain = tuple((i, i + 1) for i in range(6))
    return Plumbing("E8(-2)", (-2,) * 8, chain + ((2, 7),))


def seifert_star_plumbing() -> Plumbing:
    """Centre ``-1`` with legs ``-2, -3, -5``: Seifert invariants of ``Sigma(2,3,5)``."""

    return Plumbing("star(-1; -2,-3,-5)", (-1, -2, -3, -5), ((0, 1), (0, 2), (0, 3)))


def _twist(n: np.ndarray, r: int) -> np.ndarray:
    return np.exp(1j * np.pi * (n.astype(float) ** 2 - 1.0) / (2.0 * r))


def reshetikhin_turaev(plumbing: Plumbing, r: int) -> complex:
    """``tau_r = sum_c prod_v [c_v] theta_{c_v}^{e_v} <L_c> / (G_+^{b+} G_-^{b-})``.

    For a tree of unknots ``<L_c> = prod_edges [c_u c_v] prod_v [c_v]^{1 - deg v}``.
    ``G_+- = sum_n [n]^2 theta_n^{+-1}``, so ``tau_r(S^3) = 1``. The sum over
    colourings is contracted along the tree.
    """

    colours = np.arange(1, r)
    dims = quantum_integer(colours, r)
    count = len(plumbing.framings)
    degree = [0] * count
    neighbours: list[list[int]] = [[] for _ in range(count)]
    for u, v in plumbing.edges:
        degree[u] += 1
        degree[v] += 1
        neighbours[u].append(v)
        neighbours[v].append(u)
    if len(plumbing.edges) != count - 1:
        raise ValueError("plumbing must be a tree")
    vertex_weight = [
        dims ** (2 - degree[v]) * _twist(colours, r) ** plumbing.framings[v] for v in range(count)
    ]
    hopf = quantum_integer(np.outer(colours, colours), r)

    def message(v: int, parent: int) -> np.ndarray:
        weight = vertex_weight[v].astype(complex)
        for child in neighbours[v]:
            if child != parent:
                weight = weight * (hopf @ message(child, v))
        return weight

    total = complex(np.sum(message(0, -1)))
    eigenvalues = np.linalg.eigvalsh(plumbing.linking_matrix())
    if np.any(np.abs(eigenvalues) < 1e-9):
        raise ValueError("linking matrix is degenerate")
    positive = int(np.sum(eigenvalues > 0))
    negative = count - positive
    gauss = {
        sign: complex(np.sum(dims**2 * _twist(colours, r) ** sign)) for sign in (1, -1)
    }
    return total / (gauss[1] ** positive * gauss[-1] ** negative)


# ---------------------------------------------------------------------------
# Sector decomposition of the spin-foam amplitude
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SectorFit:
    """Fit of ``r^{-3/2} tau_r ~ sum_c (A_c + C_c / r) exp(2 pi i r c) + B r^{-3/2}``.

    ``tau_r(S^3) = 1`` normalization makes an irreducible flat sector grow as
    ``r^{3/2}`` (``Z_r(S^3)`` itself decays as ``r^{-3/2}``), and the trivial
    sector stay of order one. ``amplitudes`` holds ``A_c`` for every phase
    ``c = m/120`` from the first, unrestricted pass. ``refined`` holds ``A_c``
    for the dominant phases after a second pass that adds ``C_c / r``.
    """

    levels: tuple[int, ...]
    amplitudes: dict[Fraction, complex]
    refined: dict[Fraction, complex]
    corrections: dict[Fraction, complex]
    trivial_amplitude: complex
    relative_residual: float
    refined_residual: float
    evidence: EvidenceTier = ASYMPTOTIC_EVIDENCE

    def dominant_phases(self) -> tuple[Fraction, ...]:
        return tuple(sorted(self.refined))


def fit_sector_phases(
    plumbing: Plumbing,
    levels: Sequence[int],
    period: int = 120,
    threshold: float = 0.1,
) -> SectorFit:
    """Fit ``tau_r`` against every phase ``m/period``, then refine the dominant ones.

    The first pass is not restricted to the Chern-Simons values: which phases
    carry weight (above ``threshold`` of the largest) is an output.
    """

    rs = np.array(levels, dtype=float)
    values = np.array([reshetikhin_turaev(plumbing, int(r)) for r in levels]) * rs**-1.5
    phases = [Fraction(m, period) for m in range(period)]
    waves = {c: np.exp(2j * np.pi * rs * float(c)) for c in phases}
    trivial = rs**-1.5

    def solve(columns: list[np.ndarray]) -> tuple[np.ndarray, float]:
        design = np.column_stack(columns)
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        residual = float(np.linalg.norm(design @ coefficients - values) / np.linalg.norm(values))
        return coefficients, residual

    first, residual = solve([waves[c] for c in phases] + [trivial])
    amplitudes = {c: complex(first[m]) for m, c in enumerate(phases)}
    scale = max(abs(v) for v in amplitudes.values())
    dominant = [c for c in phases if abs(amplitudes[c]) > threshold * scale]
    second, refined_residual = solve(
        [waves[c] for c in dominant] + [waves[c] / rs for c in dominant] + [trivial]
    )
    refined = {c: complex(second[k]) for k, c in enumerate(dominant)}
    corrections = {c: complex(second[len(dominant) + k]) for k, c in enumerate(dominant)}
    return SectorFit(
        tuple(int(r) for r in levels),
        amplitudes,
        refined,
        corrections,
        complex(second[-1]),
        residual,
        refined_residual,
    )


def sine_product_amplitude(rotation_numbers: Sequence[int], periods: Sequence[int] = (2, 3, 5)) -> float:
    """``(sqrt(8 / prod a_i) / pi) prod_i |sin(pi l_i / a_i)|``.

    This product-of-sines form is compared with the fitted ``|A_rho|``. It is
    an observed match on the levels fitted, not a derivation here.
    """

    a = float(np.prod(periods))
    product = float(np.prod([abs(np.sin(np.pi * l / p)) for l, p in zip(rotation_numbers, periods, strict=True)]))
    return float(np.sqrt(8.0 / a) / np.pi * product)


def match_sector_phases(
    fit: SectorFit, sectors: Sequence[PoincareSectorHolonomy]
) -> dict[str, tuple[Fraction, complex]]:
    """Pair each irreducible sector with its fitted phase ``+-CS(rho) mod 1``.

    The sign is the orientation of the surgery presentation. Both signs are
    tried and the one whose phases are all among the dominant fitted phases
    is used; if neither or both qualify a ``ValueError`` is raised.
    """

    irreducible = [s for s in sectors if s.irreducible and s.chern_simons is not None]
    candidates = []
    for sign in (1, -1):
        phases = {s.label: (sign * (s.chern_simons or Fraction(0))) % 1 for s in irreducible}
        if all(p in fit.refined for p in phases.values()):
            candidates.append({label: (p, fit.refined[p]) for label, p in phases.items()})
    if len(candidates) != 1:
        raise ValueError("fitted phases do not single out the Chern-Simons values")
    return candidates[0]


# ---------------------------------------------------------------------------
# Matter coupled to the spin-foam sectors (Tier C)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledSectorSum:
    r: int
    mass: float
    terms: dict[str, complex]
    total: complex
    pure_spin_foam: complex
    evidence: EvidenceTier = MATTER_COUPLING_EVIDENCE


def coupled_sector_sum(
    fit: SectorFit,
    sectors: Sequence[PoincareSectorHolonomy],
    graph: VoltageGraph,
    *,
    r: int,
    mass: float,
    fermion_flavours: int = 1,
    boson_flavours: int = 1,
) -> CoupledSectorSum:
    """``Z_r = sum_rho A_rho e^{2 pi i r c_rho} det(D_rho)^{N_f} det(Delta_rho + m^2)^{-N_b}``.

    Sector amplitudes are ``(A_rho + C_rho / r) r^{3/2}`` from
    :func:`fit_sector_phases`;
    the trivial sector uses the fitted ``B``, which is poorly determined
    (it moves by tens of percent with the fitted range). The multiplicative coupling is a
    model choice. A singular determinant raises, as in
    :func:`poincare_sphere.sector_sum`.
    """

    matched = match_sector_phases(fit, sectors)
    dets = {d.label: d for d in sector_determinants(graph, sectors, mass)}
    terms: dict[str, complex] = {}
    pure = 0.0 + 0.0j
    for sector in sectors:
        if sector.label in matched:
            phase, amplitude = matched[sector.label]
            correction = fit.corrections[phase] / r
            gravity = (amplitude + correction) * r**1.5 * np.exp(2j * np.pi * r * float(phase))
        else:
            gravity = fit.trivial_amplitude
        pure += gravity
        det = dets[sector.label]
        if boson_flavours and det.boson_log_det is None:
            raise SingularOperatorError(
                f"boson operator singular in sector {sector.label}; needs a regularization"
            )
        log_matter = 0.0 + 0.0j
        if fermion_flavours:
            if det.fermion_log_det is None:
                terms[sector.label] = 0.0 + 0.0j
                continue
            log_matter += fermion_flavours * det.fermion_log_det
        if boson_flavours:
            assert det.boson_log_det is not None
            log_matter -= boson_flavours * det.boson_log_det
        terms[sector.label] = complex(gravity * np.exp(log_matter))
    return CoupledSectorSum(r, float(mass), terms, complex(sum(terms.values())), complex(pure))
