"""Optional independent Wigner-symbol replay of all J=28 terms.

Use pywigxjpf 1.13.3. The production benchmark only needs NumPy and SciPy.
Run in a separate process because WIGXJPF owns global tables.
"""

import json
from functools import lru_cache
from math import sqrt
from unittest.mock import patch

import numpy as np
import pywigxjpf as wig

if __package__:
    from . import delta3_integrals as d
else:
    import delta3_integrals as d


@lru_cache(maxsize=48)
def cg_table(a, b):
    rows = []
    for m in range(-a - b, a + b + 1):
        u = np.arange(max(-a, m - b), min(a, m + b) + 1)
        table = np.zeros((a + b + 1, len(u)))
        for k in range(max(abs(a - b), abs(m)), a + b + 1):
            factor = (-1) ** (a - b + m) * sqrt(2 * k + 1)
            for idx, mi in enumerate(u.tolist()):
                table[k, idx] = factor * wig.wig3jj(
                    2 * a, 2 * b, 2 * k, 2 * mi, 2 * (m - mi), -2 * m
                )
        rows.append((u + a, m - u + b, table))
    return rows


@lru_cache(maxsize=8192)
def column(a, b, r, x, top_left, top_right):
    # incoming channel p paired with a, outgoing channel u with b
    arr = np.zeros((top_left + 1, top_right + 1))
    for p in range(abs(a - x), min(top_left, a + x) + 1):
        for u in range(abs(b - x), min(top_right, b + x) + 1):
            arr[p, u] = wig.wig6jj(2 * p, 2 * a, 2 * x, 2 * u, 2 * b, 2 * r)
    return arr


@lru_cache(maxsize=24)
def overlaps(a, b):
    ap, am = 3 * a // 4, a // 4
    bp, bm = 3 * b // 4, b // 4
    # Only channels shared with the opposite (a, a) pair enter fusion.
    cap = min(2 * a, a + b)
    result = np.zeros((cap + 1, 3 * cap // 4 + 1, cap // 4 + 1))
    for p in range(abs(ap - bp), result.shape[1]):
        for m in range(abs(am - bm), result.shape[2]):
            factor = sqrt((2 * a + 1) * (2 * b + 1) * (2 * p + 1) * (2 * m + 1))
            for i in range(max(abs(a - b), abs(p - m)), p + m + 1):
                result[i, p, m] = factor * wig.wig9jj(
                    2 * ap, 2 * am, 2 * a, 2 * bp, 2 * bm, 2 * b, 2 * p, 2 * m, 2 * i
                )
    return result


def main():
    wig.wig_table_init(256, 9)
    wig.wig_temp_init(256)
    try:
        with (
            patch.object(d, "cg_table", cg_table),
            patch.object(d, "column", column),
            patch.object(d, "overlaps", overlaps),
        ):
            result = d.summarize(28, d.integrals(28))
        expected = json.loads(d.LEDGER.read_text())["28"]
        d.verify(expected, result)
        for shape, row in result.items():
            actual = np.array(row["ratios"])
            target = np.array(expected[shape]["ratios"])
            norm = np.sum(abs(actual - target)) / np.sum(abs(target))
            print(f"{shape} relative L1 difference {norm:.3g}")
    finally:
        wig.wig_temp_free()
        wig.wig_table_free()


if __name__ == "__main__":
    main()
