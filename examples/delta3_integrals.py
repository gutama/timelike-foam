"""Finite-spin coherent Euclidean EPRL integrals on Delta3 (integer sectors only)."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from math import comb, factorial, sqrt
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

if __package__:
    from . import delta3_stationary_phase as base
else:
    import delta3_stationary_phase as base

# Cycle positions 0,2 are shared tetrahedra. The central edge skips position 1.
ORDER = (3, 0, 4, 1, 2)


def legs(i):
    return tuple(ORDER[(i + k) % 5] for k in (-1, -2, 1, 2))


def coherent(z, j):
    # Ascending m. The highest weight spinor is (1,0).
    twice = int(2 * j)
    return np.array(
        [
            sqrt(comb(twice, k)) * z[0] ** k * z[1] ** (twice - k)
            for k in range(twice + 1)
        ]
    )


def coupled(diag, off, spins):
    """Column eigenvectors with Condon-Shortley sign at the upper endpoint."""
    eigen, vec = eigh_tridiagonal(diag, off, lapack_driver="auto")
    target = spins * (spins + 1.0)
    if np.max(abs(eigen - target)) > 1e-7:
        raise ArithmeticError("Unexpected angular momentum")
    signs = np.sign(vec[-1])
    # At a tiny endpoint backward errors could corrupt the sign. Propagate
    # the last-row Jacobi recurrence from +1 to a large component instead.
    tiny = np.flatnonzero(abs(vec[-1]) < 1e-7)
    if tiny.size:
        piv = np.argmax(abs(vec[:, tiny]), axis=0)
        current = np.ones(len(tiny))
        upper = np.zeros(len(tiny))
        for i in range(len(diag) - 1, min(piv) - 1, -1):
            hit = piv == i
            signs[tiny[hit]] = np.sign(vec[i, tiny[hit]] * current[hit])
            if i == 0:
                break
            lower = ((target[tiny] - diag[i]) * current - upper) / off[i - 1]
            divisor = np.maximum(abs(lower), abs(current))
            upper, current = off[i - 1] * current / divisor, lower / divisor
    if not np.all(abs(signs) == 1):
        raise ArithmeticError("Unresolved recoupling phase")
    return vec * signs


def cg_block(a, b, m):
    u = np.arange(max(-a, m - b), min(a, m + b) + 1)
    v = m - u
    diag = a * (a + 1.0) + b * (b + 1.0) + 2.0 * u * v
    off = np.sqrt((a - u[:-1]) * (a + u[:-1] + 1.0) * (b + v[:-1]) * (b - v[:-1] + 1.0))
    k0 = max(abs(a - b), abs(m))
    return u + a, v + b, k0, coupled(diag, off, np.arange(k0, a + b + 1))


@lru_cache(maxsize=12)
def cg_table(a, b):
    rows = []
    for m in np.arange(-a - b, a + b + 1):
        i, j, k0, table = cg_block(a, b, m)
        rows.append(
            (i.astype(int), j.astype(int), np.pad(table.T, ((int(k0), 0), (0, 0))))
        )
    return rows


@lru_cache(maxsize=64)
def extremal(a, b):
    ab = factorial(2 * a) * factorial(2 * b)
    return np.array(
        [
            sqrt((2 * i + 1) * ab / (factorial(a + b - i) * factorial(a + b + i + 1)))
            for i in range(a + b + 1)
        ]
    )


@lru_cache(maxsize=3, typed=True)
def overlaps(a, b):
    """Pair overlap with stretched EPRL rows, restricted by the opposite (a,a) pair.

    Evaluate on m_a=a, m_b=-b. Both chiral magnetic numbers are then
    fixed and division by the unsplit CG gives the unitary 9j coefficient.
    """
    if any(type(j) is not int or j < 0 or j % 4 for j in (a, b)):
        raise ValueError("Expected nonnegative integer spins divisible by four")
    ap, am = 3 * a // 4, a // 4
    bp, bm = 3 * b // 4, b // 4
    result = np.zeros(
        (min(2 * a, a + b) + 1, min(2 * ap, ap + bp) + 1, min(2 * am, am + bm) + 1)
    )
    plus = extremal(ap, bp)
    minus = extremal(am, bm)
    direct = extremal(a, b)
    for p in range(abs(ap - bp), result.shape[1]):
        for m in range(abs(am - bm), result.shape[2]):
            idx, _, i0, table = cg_block(p, m, a - b)
            row = p + ap - bp - idx[0]
            result[i0 : p + m + 1, p, m] = (
                plus[p] * minus[m] * table[row] / direct[i0 : p + m + 1]
            )
    return result


@lru_cache(maxsize=1500)
def column(a, b, r, x, top_left, top_right):
    """Racah block {p a x; u b r}. Diagonalize (X+B)^2 in the (A+X)^2 basis.

    The top p row is a one-term Racah sum with sign (-1)^(a+b+x+r).
    The external caps are applied *after* solving the entire block.
    On half-integer grids index i denotes i+1/2 and caps are indices.
    """
    arr = np.zeros((top_left + 1, top_right + 1))
    p = np.arange(max(abs(a - x), abs(b - r)), min(a + x, b + r) + 1, dtype=float)
    u = np.arange(max(abs(b - x), abs(a - r)), min(b + x, a + r) + 1, dtype=float)
    if not len(p) or int(p[0]) > top_left or int(u[0]) > top_right:
        return arr
    P = p * (p + 1)
    A, B, X, R = [z * (z + 1) for z in [a, b, x, r]]
    diag = X + B - (P + X - A) * (P + B - R) / (2 * np.where(P == 0, 1, P))
    y = p[1:]
    off = np.sqrt(
        (y * y - (a - x) ** 2)
        * ((a + x + 1) ** 2 - y * y)
        * (y * y - (b - r) ** 2)
        * ((b + r + 1) ** 2 - y * y)
        / (4 * y * y * (4 * y * y - 1))
    )

    M = coupled(diag, off, u) * ((-1) ** (a + b + r + x))
    M /= np.sqrt((2 * p[:, None] + 1) * (2 * u + 1))
    arr[int(p[0]) : int(p[-1]) + 1, int(u[0]) : int(u[-1]) + 1] = M[
        : max(0, top_left - int(p[0]) + 1), : max(0, top_right - int(u[0]) + 1)
    ]
    return arr


def pair_packet(a, b, x, y):
    u, v = coherent(x, a), coherent(y, b)
    return np.stack([c @ (u[i] * v[j]) for i, j, c in cg_table(a, b)], axis=1)


def packet(spins, spinors):
    a, b, c, d = spins
    x, y, z, w = spinors
    p = pair_packet(a, b, x, y)
    q = pair_packet(c, d, z, w)
    j = min(a + b, c + d)
    m = np.arange(-j, j + 1)
    k = np.arange(j % 1, j + 1)
    return np.sum(
        p[: len(k), (a + b + m).astype(int)]
        * q[: len(k), (c + d - m).astype(int)]
        * (-1.0) ** (k[:, None] - m),
        axis=1,
    ) / np.sqrt(2 * k + 1)


def network(j, k, internal, packets):
    """One chiral K5 matrix with spoke j, rim k and central label internal."""

    def link(i, h):
        a, b = ORDER[i % 5], ORDER[h % 5]
        return internal if min(a, b) >= 3 else (k if max(a, b) < 3 else j)

    r = [link(i - 1, i) for i in range(5)]
    s = [link(i, i + 2) for i in range(5)]
    tops = [min(r[i] + s[i - 2], r[(i + 1) % 5] + s[i]) for i in range(5)]
    weights = [np.sqrt(2 * np.arange(m + 1) + 1) for m in tops]
    for i in (1, 3, 4):
        weights[i] = weights[i] * packets[i][: tops[i] + 1]
    result = np.zeros((tops[0] + 1, tops[2] + 1), complex)
    # A cyclic 15j sum splits into two chains at the open nodes 0 and 2.
    # The dummy spin x couples each channel to its crossing s edge.
    for x in range(min(tops[i] + s[i - 1] for i in range(5)) + 1):
        t = [
            column(s[i - 2], s[i - 1], r[i], x, tops[i - 1], tops[i]) for i in range(5)
        ]
        left = (t[1] * weights[1]) @ t[2]
        right = (t[3] * weights[3]) @ (t[4] * weights[4]) @ t[0]
        result += (2 * x + 1) * left * right.T
    return result * weights[0][:, None] * weights[2]


def chiral(j, k, internal, n):
    packets = {}
    for i in (1, 3, 4):
        spins = tuple(k if h < 3 else j for h in legs(i))
        packets[i] = packet(spins, [base.spinor(n[ORDER[i], h]) for h in legs(i)])
    return network(j, k, internal, packets)


def fusion(j, internal):
    """Project the two pairs to normalized singlets in the diagonal and chiral bases."""
    a = overlaps(j, j)
    b = overlaps(j, internal)
    ni, nu, nv = map(min, zip(a.shape, b.shape, strict=True))
    i, p, m = np.ogrid[:ni, :nu, :nv]
    return (
        a[:ni, :nu, :nv]
        * b[:ni, :nu, :nv]
        * np.sqrt((2 * i + 1) / ((2 * p + 1) * (2 * m + 1)))
    )


def vertex(j, k, internal, n, f):
    plus = chiral(3 * j // 4, 3 * k // 4, 3 * internal // 4, n)
    minus = chiral(j // 4, k // 4, internal // 4, n)
    # Node 3 pairs (2,1)(0,hinge), node 4 pairs (0,hinge)(1,2).
    # Swapping the two pairs costs no sign. Reversing (2,1) gives (-1)^i.
    return (-1.0) ** np.arange(len(f))[:, None] * np.einsum(
        "ipm,pq,mn,hqn->ih", f, plus, minus, f, optimize=True
    )


SPINS = (28, 56, 84, 112)
LOW, HIGH = 12 / 7, 16 / 7
SHAPES = {
    "A": (LOW, LOW, HIGH),
    "B": (HIGH, LOW, HIGH),
    "LLL": (LOW, LOW, LOW),
    "UUU": (HIGH, HIGH, HIGH),
}
LEDGER = Path(__file__).with_suffix(".json")


def check_spin(j):
    if type(j) is not int or j not in SPINS:
        raise ValueError(f"Choose a benchmark spin in {SPINS}")


def integrals(j):
    """Return the four complex spin series. Cell-dependent boundary phases cancel in ratios."""
    check_spin(j)
    k = j * 8 // 7
    # Isometric cells in the inherited cyclic order share a transfer matrix.
    frames = [base.data(base.CELLS[0], base.lengths([d] * 3))[0] for d in (LOW, HIGH)]
    values = []
    for internal in range(0, 3 * j + 1, 4):
        f = fusion(j, internal)
        a, b = [vertex(j, k, internal, n, f) for n in frames]
        # In radial order 3 -> 4 -> 5 -> 3, the patterns are LLU and ULU.
        # The glued legs use the invariant bilinear, not a Hermitian trace.
        aa, bb = a @ a, b @ b
        values.append(
            [np.trace(aa @ b), np.trace(bb @ a), np.trace(aa @ a), np.trace(bb @ b)]
        )
    return np.array(values).T


def complex_pair(z):
    return [float(z.real), float(z.imag)]


def summarize(j, values):
    """Normalize to the complex central amplitude before comparing with the one-branch jet."""
    check_spin(j)
    if values.shape != (len(SHAPES), 3 * j // 4 + 1) or not np.isfinite(values).all():
        raise ValueError("Missing or invalid spin sectors")
    rows = {}
    for (name, rim), series in zip(SHAPES.items(), values, strict=True):
        saddle = base.compare(rim, 28, with_fluctuations=True)
        center = j // 4
        if abs(series[center]) <= 1e-10 * max(abs(series)):
            raise ArithmeticError("Central integral too small for a stable ratio")
        ratios = series / series[center]
        alpha = saddle["spin_step_phase"]
        curvature = complex(*saddle["schur"])
        weighted = ratios * (8 * np.arange(len(ratios)) + 1)
        rows[name] = {
            "deficit": saddle["deficit"],
            "dimension_weighted_coherence": float(
                abs(np.sum(weighted)) / np.sum(abs(weighted))
            ),
            "central_magnitude": float(abs(series[center])),
            "sum_magnitude": float(abs(np.sum(series))),
            "sum_of_magnitudes": float(np.sum(abs(series))),
            "peak_spin": int(4 * np.argmax(abs(series))),
            "coherence": float(abs(np.sum(ratios)) / np.sum(abs(ratios))),
            "quadratic_coherence": base.local_sum(saddle, j // 28),
            "quadratic_neighbors": [
                complex_pair(np.exp(1j * m * alpha + 8 * curvature / j))
                for m in (-1, 1)
            ],
            "ratios": [complex_pair(z) for z in ratios],
        }
    return rows


def verify(expected, actual):
    """Compare small amplitudes relatively. Measure total error of negligible tails in L1."""
    if expected.keys() != actual.keys():
        raise ValueError("Unexpected ledger geometry")
    for name, row in expected.items():
        other = actual[name]
        if row.keys() != other.keys() or row["peak_spin"] != other["peak_spin"]:
            raise ValueError(f"Schema or peak mismatch in {name}")
        for key in (
            "deficit",
            "dimension_weighted_coherence",
            "central_magnitude",
            "sum_magnitude",
            "sum_of_magnitudes",
            "coherence",
            "quadratic_coherence",
            "quadratic_neighbors",
        ):
            np.testing.assert_allclose(
                other[key],
                row[key],
                rtol=1e-7,
                atol=0,
                equal_nan=False,
                err_msg=f"{name}.{key}",
            )
        a, b = [np.array(r["ratios"]) for r in (row, other)]
        if (
            a.shape != b.shape
            or a.ndim != 2
            or a.shape[1] != 2
            or len(a) < 4
            or (len(a) - 1) % 3
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("Expected 3k+1 finite complex spin ratios with k >= 1")
        if np.sum(abs(a - b)) > 1e-8 * np.sum(abs(a)):
            raise ValueError(f"{name} spin ratios drifted")
        i = (len(a) - 1) // 3
        np.testing.assert_allclose(
            b[i - 1 : i + 2], a[i - 1 : i + 2], rtol=1e-7, atol=1e-10
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spin",
        type=int,
        choices=SPINS,
        action="append",
        help="repeatable, defaults to all four scales",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    expected = json.loads(LEDGER.read_text()) if args.verify else {}
    results = {}
    for j in args.spin or SPINS:
        results[str(j)] = summarize(j, integrals(j))
        if args.verify:
            verify(expected[str(j)], results[str(j)])
            print(
                f"J={j} verified all four geometries across {3 * j // 4 + 1} sectors",
                flush=True,
            )
    if not args.verify:
        print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
