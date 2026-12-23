"""Full internal-spin sum of the coherent EPRL amplitude on Δ₃.

Two independent parts are compared.

* ``spin_series`` evaluates Z_s by exact recoupling for every orientation
  triple over the internal-spin lattice s = 0, 4, ..., 3J.
* ``saddle`` predicts Σ_s Z_s / Z_J from the complex critical point of the
  same integral once s is integrated as well. The prediction has no fitted
  input and includes the one-loop prefactor.

Curved boundary data have no real critical point in s. The sum is then
exponentially small in J, and the complex critical point gives the rate.
See docs/DELTA3_SPIN_SUM.md.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import ceil, pi, sqrt
from multiprocessing import get_context
from pathlib import Path

import numpy as np

if __package__:
    from . import delta3_tilt as t
else:
    import delta3_tilt as t

o, p, d, base = t.o, t.p, t.d, t.base
LEDGER = Path(__file__).with_suffix(".json")
PRECISION = p.PRECISION
# Coprime (p, m) with one internal step moving the chiral spins by p and m.
# Then γ = (p - m)/(p + m) and the step in s is p + m. See delta3_gamma.py.
SPLIT = (3, 1)

# Each family has two rim squares 2 ± r with one common rational rim area
# ratio q, since 3q² + r² = 4. J must be a multiple of the unit.
FAMILIES = {
    "wide": {"rims": (12 / 7, 16 / 7), "ratio": (8, 7), "unit": 28},
    "narrow": {"rims": (25 / 13, 27 / 13), "ratio": (15, 13), "unit": 52},
}
# Rim types (0 = L, 1 = U) in the radial order 34, 45, 53.
SHAPES = {"A": (0, 0, 1), "B": (1, 0, 1), "LLL": (0, 0, 0), "UUU": (1, 1, 1)}
# Committed runs. The value says whether all spins 0..3J are evaluated.
RUNS = {
    "wide": {28: True, 56: True, 84: True, 112: True, 140: False},
    "narrow": {52: True, 104: False, 156: False},
}
GRAVITATIONAL = (0, 0, 0)


def rim_lengths(family, shape):
    return tuple(FAMILIES[family]["rims"][i] for i in SHAPES[shape])


def deficit(rim):
    return float(2 * pi - np.arccos(1 - 0.75 * np.array(rim)).sum())


def wrap(angle):
    return np.angle(np.exp(1j * np.asarray(angle)))


def signs(triple):
    """Signs of the (self-dual, anti-self-dual) phases of each cell."""
    return np.array([[1 if c == "+" else -1 for c in o.LABELS[i]] for i in triple])


def hinge_phase(rim, triple, split=SPLIT):
    """Hinge phase of a triple per internal step, modulo 2π.

    Each cell adds the exterior angle with the signs of its two chiralities,
    and a common phase π(p + m). For the gravitational triple this is
    (p - m)ε = (p + m)γε with ε the deficit.
    """
    common = 3 * pi * sum(split)
    turn = signs(triple) @ np.array(split) @ o.exterior_angles(rim)
    return float(wrap(turn + common))


# --- prediction: complex critical point of the summed integral ---------------

NU = slice(t.NX, t.NX + 3)  # rim offsets n / J of the three cells
SIGMA = t.NX + 3  # internal spin (s - J) / J
SIZE = t.NX + 4
STEPS = 2  # continuation steps in the phase and the mismatch
CHUNK = 6  # offsets contracted together
FREE = np.array([i for i in range(SIZE) if i not in t.GAUGE])
EPS = np.array([[0, 1], [-1, 0]])


def exponential(m):
    """exp of a traceless complex 2x2 matrix."""
    r = np.sqrt(np.linalg.det(m) + 0j)
    return np.cos(r) * np.eye(2) + np.sinc(r / pi) * m


class NoConvergence(ArithmeticError):
    """Newton continuation left the basin of the critical point."""


class ComplexPoint:
    """A point of the complexified integration domain, moved by Newton steps.

    SU(2) elements become SL(2,C) elements. A unit ray ξ and its dual Jξ
    become two independent spinors with unit symplectic product. All
    brackets are holomorphic in these variables and derivatives are taken
    in exponential coordinates at the current point.
    """

    def __init__(self, rim, triple, split=SPLIT):
        edges = base.lengths(rim)
        vertices = [base.solve_vertex(c, edges) for c in base.CELLS]
        charts = base.shared_charts(vertices)
        self.rays = {k: np.array([x, base.dual(x)]) for k, x in charts.items()}
        self.groups = np.array(
            [
                [v[2][sol] for sol in t.BRANCH[orientation]]
                for v, orientation in zip(vertices, triple, strict=True)
            ]
        )
        self.normals = [v[0] for v in vertices]
        self.wedges = [
            (
                (v, chirality, a, b),
                power * area / base.CENTRAL_AREA,
                power * p.SHIFT.get((a, b), 0),
                power * (f == base.HINGE),
            )
            for v, vertex in enumerate(vertices)
            for chirality, power in enumerate(2 * np.array(split) / sum(split))
            for (a, b), (f, area, _) in zip(base.PAIRS, vertex[1], strict=True)
        ]
        self.z = np.zeros(SIZE, complex)
        # Brackets relative to the real critical point, with continuous logs.
        self.last = np.array([self.bracket(w[0])[1] for w in self.wedges])
        self.logs = np.zeros(len(self.wedges), complex)

    def leg(self, v, chirality, a, b):
        """Indices, value, first and second derivatives of one spinor."""
        index, tangents = [], np.zeros((0, 2), complex)
        if a < 3:
            value = base.spinor(self.normals[v][a, b])
        else:
            cell = base.CELLS[v]
            rim, opposite = cell[7 - a], cell[b]
            x, y = self.rays[rim, opposite]
            start = 72 + 8 * (rim - 3) + 2 * min(opposite, 3)
            index = [start, start + 1]
            value, tangents = (x, [y, 1j * y]) if a == 4 else (y, [-x, 1j * x])
            tangents = np.array(tangents)
        r = len(index)
        if a:
            start = 24 * v + 12 * chirality + 3 * (a - 1)
            index = index + [start, start + 1, start + 2]
        first = np.zeros((len(index), 2), complex)
        second = np.zeros((len(index), len(index), 2), complex)
        first[:r] = tangents
        second[range(r), range(r)] = -value
        if a:
            g = range(r, r + 3)
            first[g] = base.TAU @ value
            second[g, g] = -value / 4
            mixed = np.einsum("kxy,iy->ikx", base.TAU, tangents)
            second[:r, r:], second[r:, :r] = mixed, mixed.swapaxes(0, 1)
        rotate = self.groups[v, chirality, a].T
        return index, value @ rotate, first @ rotate, second @ rotate

    def bracket(self, wedge):
        """Indices, value, log gradient and log Hessian of one wedge."""
        v, chirality, a, b = wedge
        ia, x, dx, ddx = self.leg(v, chirality, a, b)
        ib, y, dy, ddy = self.leg(v, chirality, b, a)
        right, left = EPS @ y, x @ EPS
        z, m = x @ right, len(ia)
        grad = np.concatenate((dx @ right, dy @ left)) / z
        hess = np.zeros((len(grad),) * 2, complex)
        hess[:m, :m], hess[m:, m:] = ddx @ right / z, ddy @ left / z
        cross = dx @ EPS @ dy.T / z
        hess[:m, m:], hess[m:, :m] = cross, cross.T
        return np.array(ia + ib), z, grad, hess - np.outer(grad, grad)

    def action(self, hinge, mismatch, precision):
        """Exponent per J with its gradient and Hessian in (x, ν, σ).

        ``hinge`` is the hinge phase per unit of s at the real point and
        ``mismatch`` the residual boundary phase per unit offset.
        """
        nu, sigma = self.z[NU], self.z[SIGMA]
        value, grad = 0j, np.zeros(SIZE, complex)
        hess = np.zeros((SIZE, SIZE), complex)
        for k, (wedge, weight, shift, lever) in enumerate(self.wedges):
            v = wedge[0]
            idx, z, w1, w2 = self.bracket(wedge)
            self.logs[k] += np.log(z / self.last[k])
            self.last[k] = z
            power = weight + shift * nu[v] + lever * sigma
            value += power * self.logs[k]
            grad[idx] += power * w1
            hess[np.ix_(idx, idx)] += power * w2
            for factor, i in ((shift, t.NX + v), (lever, SIGMA)):
                if factor:
                    grad[i] += factor * self.logs[k]
                    hess[idx, i] += factor * w1
                    hess[i, idx] += factor * w1
        source = 1j * np.append(mismatch, hinge)
        value += source @ self.z[t.NX :] - precision**2 * (nu @ nu) / 2
        grad[t.NX :] += source
        grad[NU] -= precision**2 * nu
        hess[range(t.NX, SIGMA), range(t.NX, SIGMA)] -= precision**2
        return value, grad, hess

    def move(self, step):
        self.z += step
        for v, chirality, a in np.ndindex(3, 2, 4):
            i = 24 * v + 12 * chirality + 3 * a
            turn = exponential(np.einsum("k,kxy->xy", step[i : i + 3], base.TAU))
            self.groups[v, chirality, a + 1] = self.groups[v, chirality, a + 1] @ turn
        for (rim, opposite), pair in self.rays.items():
            i = 72 + 8 * (rim - 3) + 2 * min(opposite, 3)
            u, w = step[i], step[i + 1]
            turn = np.array([[0, u + 1j * w], [-u + 1j * w, 0]])
            self.rays[rim, opposite] = exponential(turn) @ pair


def saddle(rim, triple, **options):
    """``continued_saddle`` with more continuation steps where Newton fails."""
    for steps in (STEPS, 8, 32):
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                return continued_saddle(rim, triple, steps=steps, **options)
        except NoConvergence:
            continue
    raise ArithmeticError("Complex critical point not found")


def continued_saddle(
    rim,
    triple,
    *,
    mismatch=(0, 0, 0),
    summed=True,
    precision=PRECISION,
    split=SPLIT,
    steps=STEPS,
):
    """One-loop value of one orientation triple relative to its matched Z_J.

    With ``summed`` the internal spin is a variable and the result stands for
    Σ_s Z_s / Z_J, else for Z_J read with the mismatched packet. Both have the
    form prefactor · J^(1/2 or 0) · exp(J · action), see ``evaluate``.

    The critical point is continued from zero hinge phase and mismatch, where
    it is real. This also fixes the branch of the square root of the
    determinant. The absolute phase and size of Z_J are returned as well, for
    adding different triples. The offset unit is a shift of the rim spins by
    two for every ``split``.
    """
    point = ComplexPoint(rim, triple, split)
    phase, mismatch = hinge_phase(rim, triple, split), np.array(mismatch, float)
    width = sum(split)
    free = FREE if summed else FREE[:-1]
    block, inner = np.ix_(free, free), np.ix_(FREE[:-1], FREE[:-1])
    # Unimodular brackets at the real critical point. Their exponents are twice
    # the integer chiral spins, so any branch of the angles gives e^(iJ turns).
    turns = sum(
        w[1] * np.angle(z) for w, z in zip(point.wedges, point.last, strict=True)
    )
    _, grad, hess = point.action(0, 0 * mismatch, precision)
    if abs(grad).max() > 1e-10:
        raise ArithmeticError("Not a critical point")
    # The real part is positive definite, so principal roots multiply.
    central = np.log(np.linalg.eigvals(-hess[inner])).sum()
    unit = np.linalg.slogdet(-hess[inner])[0]
    last = np.linalg.slogdet(-hess[block])[0]
    # At zero phase the quotient is one or minus the hinge variance.
    argument = np.angle(last / unit)
    for k in range(1, steps + 1):
        for _ in range(40):
            value, grad, hess = point.action(
                phase / width * k / steps, mismatch * k / steps, precision
            )
            if not np.isfinite(hess[block]).all():
                raise NoConvergence
            if abs(grad[free]).max() < 1e-12:
                break
            step = np.zeros(SIZE, complex)
            step[free] = -np.linalg.solve(hess[block], grad[free])
            point.move(step)
        else:
            raise NoConvergence
        unit, log_full = np.linalg.slogdet(-hess[block])
        argument += np.angle(unit / last)
        last = unit
    sigma = point.z[SIGMA]
    prefactor = np.exp((central.real - log_full - 1j * argument) / 2)
    if summed:
        prefactor *= sqrt(2 * pi) / width * (1 + sigma) ** t.MEASURE
    return {
        "phase": phase,
        "action": complex(value),
        "prefactor": complex(prefactor),
        "sigma": complex(sigma),
        "summed": summed,
        "turns": float(turns),
        "log_central": complex(central),
    }


def evaluate(record, j):
    """Predicted Σ_s Z_s / Z_J, or Z_J(mismatched) / Z_J, of one triple."""
    power = sqrt(j) if record["summed"] else 1.0
    return power * record["prefactor"] * np.exp(j * record["action"])


def predicted_total(rim, j_values, records=None):
    """Σ_s Z_s / Z_J of the full amplitude, coherently over all 64 triples."""
    records = records or shared_records(rim)
    out = []
    for j in j_values:
        sums = [
            sum(
                evaluate(r, j) * np.exp(1j * j * r["turns"] - r["log_central"] / 2)
                for r in rows
            )
            for rows in records
        ]
        out.append(complex(sums[0] / sums[1]))
    return out


def shared_records(rim, split=SPLIT):
    """Critical points of every triple under the gravitational packet."""
    return [
        [
            saddle(
                rim,
                x,
                mismatch=packet_mismatch(rim, x, split),
                summed=summed,
                split=split,
            )
            for x in o.TRIPLES
        ]
        for summed in (True, False)
    ]


def packet_mismatch(rim, triple, split=SPLIT):
    """Residual boundary slopes of a triple read with the gravitational packet.

    One lattice offset moves the chiral rim spins by p/2 and m/2, hence the
    rim spins by (p + m)/2. The result refers to a rim shift of two.
    """
    psi = np.array([p.geometry(r)[0].real for r in rim])
    slope = (signs(triple) @ np.array(split) - (split[0] - split[1])) / 2
    return wrap(slope * psi) * 4 / sum(split)


# --- exact finite-spin series ------------------------------------------------


def rim_spin(family, j):
    """Boundary spin of the rim triangles, checking that j is admissible."""
    top, bottom = FAMILIES[family]["ratio"]
    if type(j) is not int or j <= 0 or j % FAMILIES[family]["unit"]:
        raise ValueError(f"J must be a positive multiple of {FAMILIES[family]['unit']}")
    return j * top // bottom


def offsets(j):
    radius = ceil(1.25 * sqrt(j))
    return np.arange(-radius, radius + 1)


def spin_lattice(j, complete=True):
    """All admissible internal spins, or those within √(45 J) of the center.

    |Z_s / Z_J| falls roughly like exp(-(s - J)² / J).
    """
    radius = 4 * ceil(sqrt(45 * j) / 4)
    return tuple(s for s in range(0, 3 * j + 1, 4) if complete or abs(s - j) <= radius)


# Read-only inputs of the forked workers, set just before each pool starts.
_SHARED: dict = {}


def _chiral_offset(task):
    """Chiral open matrices of both rim types at one offset, for every spin."""
    g, n = task
    j, k, outs, table = [_SHARED[key] for key in ("j", "k", "outs", "table")]
    width = _SHARED["width"]
    a = g * j // width
    up, down = g * k / width + g * n / 2, g * k / width - g * n / 2
    sizes = [p.channels(a, s).stop - p.channels(a, s).start for s in outs]
    result = [np.zeros((2, m, m), complex) for m in sizes]
    for rim, normals in enumerate(_SHARED["frames"]):
        packs = {
            i: p.packet(i, *p.links(a, up, down, 3 * a), normals) for i in (2, 3, 4)
        }
        for x, mat in enumerate(p.chain(a, up, down, packs)):
            for r, entry in zip(result, table[x], strict=True):
                if entry is not None:
                    dest, lo, hi, column = entry
                    r[rim, dest, dest] += mat[lo:hi, lo:hi] * column
    d.column.cache_clear()
    return result


def support(parts, tol=1e-14):
    """Contiguous channel range carrying all but ``tol`` of the amplitude."""
    weight = sum((abs(x) ** 2).sum(axis=0) for x in parts)
    weight = weight.sum(axis=0) + weight.sum(axis=1)
    keep = np.flatnonzero(weight > tol**2 * weight.max())
    if not keep.size:
        return slice(0, 0)
    return slice(keep[0], keep[-1] + 1)


# (slot, packet twist, self-dual sign) for each anti-self-dual sign. Slots 0-3
# are the matched orientations +-, -+, ++, --. Slots 4-6 are -+, ++, -- read
# with the gravitational packet, for which slot 0 is already the +- entry.

CONTRACTIONS = {
    1: ((0, 0, 0), (3, 3, 1), (6, 0, 1)),
    0: ((1, 1, 1), (2, 2, 0), (4, 0, 1), (5, 0, 0)),
}


def _fused_spin(i):
    """Matched and shared-packet traces of all 64 triples and four shapes."""
    j, s, weights = _SHARED["j"], _SHARED["spins"][i], _SHARED["weights"]
    plus, minus = _SHARED["chiral"][0][i], _SHARED["chiral"][1][i]
    sl = p.channels(j, s)
    fusion = d.fusion(j, s)[sl, 3 * sl.start // 4 :, sl.start // 4 :]
    transform = p.alignment(j, s)[sl, sl]
    cells = np.zeros((7, 2, len(fusion), len(fusion)), complex)
    for rim in (0, 1):
        left, right = o.split(plus[:, rim]), o.split(minus[:, rim])
        a, b = support(left), support(right)
        left, right = [x[:, a, a] for x in left], [x[:, b, b] for x in right]
        f = fusion[:, a, b]
        ni, na, nb = f.shape
        for sign, entries in CONTRACTIONS.items():
            sums = np.zeros((len(entries), ni, nb, na), complex)
            # A few offsets at a time, to bound the memory of each worker.
            for start in range(0, len(plus), CHUNK):
                n = slice(start, start + CHUNK)
                q = right[sign][n].transpose(1, 0, 2)
                count = q.shape[1]
                x = (f.reshape(ni * na, nb) @ q.reshape(nb, -1)).reshape(
                    ni, na, count, nb
                )
                x = x.transpose(0, 3, 2, 1).reshape(ni * nb, count * na)
                for total, (_, twist, branch) in zip(sums, entries, strict=True):
                    y = weights[twist, n, rim, None, None] * left[branch][n]
                    total += (x @ y.reshape(count * na, na)).reshape(total.shape)
            for total, (slot, _, _) in zip(sums, entries, strict=True):
                y = total.transpose(0, 2, 1).reshape(ni, -1)
                cells[slot, rim] = y @ f.reshape(ni, -1).T @ transform
    stacks = cells[[0, 1, 2, 3]], cells[[0, 4, 5, 6]]
    return np.array(
        [
            [o.triple_traces([c[:, r] for r in rims]) for c in stacks]
            for rims in SHAPES.values()
        ]
    )


def _pool(function, tasks, jobs):
    if jobs == 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(jobs, mp_context=get_context("fork")) as pool:
        return list(pool.map(function, tasks))


def chiral_matrices(split, spins, ns, phases, jobs):
    """Compensated open matrices, per chirality a list over spins of (n, rim, D, D)."""
    width, chiral = sum(split), []
    _SHARED["width"] = width
    for g in split:
        outs = tuple(g * s // width for s in spins)
        _SHARED.update(outs=outs, table=o._table(g * _SHARED["j"] // width, outs))
        rows = _pool(_chiral_offset, [(g, int(n)) for n in ns], jobs)
        # Remove the common spinor convention as in the packet experiment.
        common = phases[None, :, None, None] ** (-g * ns[:, None, None, None])
        matrices = []
        for i in range(len(outs)):
            matrices.append(np.array([row[i] for row in rows]) * common)
            for row in rows:
                row[i] = None
        chiral.append(matrices)
        _SHARED["table"] = None
        o._TABLES.clear()
    return chiral


def spin_series(family, j, spins, jobs=1, batch=None):
    """Z_s for all triples, indexed [shape, packet, spin, triple...].

    Packet 0 is matched to each orientation, packet 1 is the gravitational
    one. For packet 1 the sum over triples is the full amplitude. ``batch``
    limits how many spins are held in memory at once.
    """
    if batch and len(spins) > batch:
        parts = [spins[i : i + batch] for i in range(0, len(spins), batch)]
        return np.concatenate(
            [spin_series(family, j, part, jobs) for part in parts], axis=2
        )
    k, ns, rims = rim_spin(family, j), offsets(j), FAMILIES[family]["rims"]
    angles, phases = np.array([p.geometry(r) for r in rims]).T
    twist = o.TWIST[:, None, None] * ns[None, :, None] * angles.real
    _SHARED.update(
        j=j,
        k=k,
        spins=spins,
        frames=[base.data(base.CELLS[0], base.lengths([r] * 3))[0] for r in rims],
        weights=np.exp(-0.5 * (PRECISION * ns[None, :, None]) ** 2 / j - 1j * twist),
    )
    try:
        _SHARED["chiral"] = chiral_matrices(SPLIT, spins, ns, phases, jobs)
        d.overlaps(j, j)  # cached once, inherited by the workers
        values = np.array(_pool(_fused_spin, range(len(spins)), jobs))
    finally:
        _SHARED.clear()
    return values.transpose(1, 2, 0, 3, 4, 5)


# --- comparison --------------------------------------------------------------


def analyze(family, j, spins, values, records):
    """Summed amplitudes of every shape next to their predictions.

    ``records`` holds, per shape, the shared-packet critical points and the
    matched ones, as returned by ``predictions``.
    """
    center, rows = spins.index(j), {}
    for (shape, _), (matched, shared) in zip(SHAPES.items(), values, strict=True):
        rim = rim_lengths(family, shape)
        full = shared.sum(axis=(1, 2, 3))
        ratios = full / full[center]
        summed = (matched.sum(axis=0) / matched[center]).ravel()
        points, own = records[shape]
        # Largest term at either end of the evaluated spins, any triple.
        edges = abs(matched[[0, -1]]) / abs(matched[center])
        rows[shape] = {
            "deficit": deficit(rim),
            "edge": float(edges.max()),
            "coherence": p.coherence(full),
            "sum": d.complex_pair(ratios.sum()),
            "predicted_sum": d.complex_pair(predicted_total(rim, [j], points)[0]),
            "ratios": [d.complex_pair(z) for z in ratios],
            # measured re, im and predicted re, im for each matched triple
            "matched": [
                [*d.complex_pair(z), *d.complex_pair(evaluate(r, j))]
                for z, r in zip(summed, own, strict=True)
            ],
        }
    return {"complete": spins == spin_lattice(j), "spins": list(spins), "shapes": rows}


def _shape_records(task):
    rim = rim_lengths(*task)
    return shared_records(rim), [saddle(rim, x) for x in o.TRIPLES]


def predictions(family, jobs=1):
    rows = _pool(_shape_records, [(family, shape) for shape in SHAPES], jobs)
    return dict(zip(SHAPES, rows, strict=True))


def rates(family, records):
    """Decay data of the gravitational triple and its main competitors."""
    out = {}
    for shape, ((summed, _), _) in records.items():
        rim = rim_lengths(family, shape)
        variance = t.one_loop(t.shape_jets(rim), GRAVITATIONAL)[1]
        own, order = summed[0], np.argsort([-r["action"].real for r in summed])
        if order[0]:
            raise ArithmeticError("The gravitational triple should decay slowest")
        out[shape] = {
            "deficit": deficit(rim),
            "hinge_phase": own["phase"],
            "action": d.complex_pair(own["action"]),
            "quadratic_action": d.complex_pair(
                own["phase"] ** 2 / (2 * d.base.STEP**2 * variance)
            ),
            "prefactor": d.complex_pair(own["prefactor"]),
            "sigma": d.complex_pair(own["sigma"]),
            "competitors": [
                {
                    "triple": o.label(o.TRIPLES[i]),
                    "hinge_phase": summed[i]["phase"],
                    "rate": -summed[i]["action"].real,
                    "prefactor": abs(summed[i]["prefactor"])
                    * float(
                        np.exp((own["log_central"] - summed[i]["log_central"]).real / 2)
                    ),
                }
                for i in order[1:4]
            ],
        }
    return out


def verify(expected, actual, path="ledger"):
    """Recursive comparison, relative 1e-7 and absolute 1e-9."""
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"Keys differ at {path}")
        for key, item in expected.items():
            verify(item, actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and expected and isinstance(expected[0], dict):
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            verify(a, b, f"{path}[{i}]")
    elif isinstance(expected, str):
        # Competitors related by symmetry are degenerate and may be reordered.
        if sorted(expected.split(",")) != sorted(actual.split(",")):
            raise ValueError(f"Mismatch at {path}")
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9, err_msg=path)


def summary(ledger):
    """Markdown tables of docs/DELTA3_SPIN_SUM.md."""
    lines = [
        "| Shape | deficit | hinge phase per step | decay rate c | quadratic c | c/ε² |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family, rows in ledger["rates"].items():
        for shape, row in rows.items():
            c, quadratic = -row["action"][0], -row["quadratic_action"][0]
            lines.append(
                f"| {shape}, {family} | {row['deficit']:+.4f} | {row['hinge_phase']:+.4f} "
                f"| {c:.6f} | {quadratic:.6f} | {c / row['deficit'] ** 2:.4f} |"
            )
    lines += [
        "",
        "| Shape | J | spins | exact sum / Z_J | predicted | size ratio | phase gap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family, runs in ledger["runs"].items():
        for shape in SHAPES:
            for j, run in runs.items():
                row = run["shapes"][shape]
                a, b = complex(*row["sum"]), complex(*row["predicted_sum"])
                lines.append(
                    f"| {shape}, {family} | {j} | {len(run['spins'])} | {a:.4f} "
                    f"| {b:.4f} | {abs(a / b):.3f} | {np.angle(a / b):+.3f} |"
                )
    return "\n".join(lines).replace("j |", "i |")


def check_spins(requested, planned):
    """Reject requested spins that no selected run would evaluate."""
    unknown = set(requested or ()) - {j for runs in planned for j in runs}
    if unknown:
        raise SystemExit(f"No planned run at J = {sorted(unknown)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, help="default: both")
    parser.add_argument("--spin", type=int, action="append")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--batch", type=int, help="internal spins held in memory")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--summary", action="store_true", help="print the doc tables")
    opts = parser.parse_args()
    ledger = (
        json.loads(LEDGER.read_text()) if LEDGER.exists() else {"rates": {}, "runs": {}}
    )
    if opts.summary:
        print(summary(ledger))
        return
    families = [opts.family] if opts.family else list(FAMILIES)
    check_spins(opts.spin, [RUNS[family] for family in families])
    for family in families:
        records = predictions(family, opts.jobs)
        rate = rates(family, records)
        runs = dict(ledger["runs"].get(family, {}))
        if opts.verify:
            verify(ledger["rates"][family], rate)
        for j, complete in RUNS[family].items():
            if opts.spin and j not in opts.spin:
                continue
            spins = spin_lattice(j, complete)
            values = spin_series(family, j, spins, opts.jobs, opts.batch)
            row = analyze(family, j, spins, values, records)
            if opts.verify:
                verify(runs[str(j)], row)
                print(f"{family} J={j} verified, {len(spins)} spins", flush=True)
            runs[str(j)] = row
        ledger["rates"][family] = rate
        ledger["runs"][family] = {k: runs[k] for k in sorted(runs, key=int)}
    if not opts.verify:
        LEDGER.write_text(
            o.compact(json.dumps(ledger, indent=1, allow_nan=False)) + "\n"
        )
        print(f"wrote {LEDGER.name}")


if __name__ == "__main__":
    main()
