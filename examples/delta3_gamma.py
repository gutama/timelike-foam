"""Δ₃ internal-spin sum at several values of the Barbero-Immirzi parameter.

An internal step moves the two chiral spins by coprime integers (p, m), so
γ = (p - m)/(p + m) and s advances in steps of p + m. The exact amplitude and
the complex critical points of ``delta3_spin_sum.py`` are evaluated with the
same boundary packet, of fixed width in the rim spins, for every γ.
See docs/DELTA3_GAMMA.md.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from math import ceil, sqrt
from pathlib import Path

import numpy as np

if __package__:
    from . import delta3_spin_sum as x
else:
    import delta3_spin_sum as x

p, d, base = x.p, x.d, x.base
LEDGER = Path(__file__).with_suffix(".json")
SPLITS = {"1/5": (3, 2), "1/3": (2, 1), "1/2": (3, 1), "3/5": (4, 1)}
# J per γ. The value says whether all spins 0..3J are evaluated. γ = 1/2 at
# larger J is in the ledger of delta3_spin_sum.py.
RUNS = {
    "1/5": {35: True, 70: True, 105: False},
    "1/3": {42: True, 63: True, 84: True, 105: False},
    "1/2": {28: True, 56: True, 84: True},
    "3/5": {35: True, 70: True, 105: False},
}


def offsets(j, split):
    """Rim offsets n. The rim spins move by ±n(p + m)/2."""
    radius = ceil(1.25 * sqrt(j) * 4 / sum(split))
    return np.arange(-radius, radius + 1)


def spin_lattice(j, split, complete=True):
    step = sum(split)
    radius = step * ceil(sqrt(45 * j) / step)
    return tuple(
        s for s in range(0, 3 * j + 1, step) if complete or abs(s - j) <= radius
    )


@lru_cache(maxsize=4)
def overlaps(a, b, split):
    """``delta3_integrals.overlaps`` for chiral spins in the ratio p : m."""
    width = sum(split)
    if any(type(s) is not int or s < 0 or s % width for s in (a, b)):
        raise ValueError("Spins must be nonnegative multiples of p + m")
    (ap, am), (bp, bm) = [[g * j // width for g in split] for j in (a, b)]
    top, tp, tm = min(2 * a, a + b), min(2 * ap, ap + bp), min(2 * am, am + bm)
    result = np.zeros((top + 1, tp + 1, tm + 1))
    plus, minus = d.extremal(ap, bp), d.extremal(am, bm)
    direct = d.extremal(a, b)
    for u in range(abs(ap - bp), tp + 1):
        for v in range(abs(am - bm), tm + 1):
            idx, _, i0, table = d.cg_block(u, v, a - b)
            row = u + ap - bp - idx[0]
            sl = slice(i0, u + v + 1)
            result[sl, u, v] = (plus[u] * minus[v] * table[row] / direct[sl])[
                : max(0, top + 1 - i0)
            ]
    return result


def fusion(j, s, split):
    """Chiral fusion tensor restricted to the triangle-allowed channels."""
    first, second = overlaps(j, j, split), overlaps(j, s, split)
    top = tuple(map(min, zip(first.shape, second.shape, strict=True)))
    low = (abs(j - s), *(g * abs(j - s) // sum(split) for g in split))
    box = tuple(map(slice, low, top))
    i, u, v = np.ogrid[box]
    return first[box] * second[box] * np.sqrt((2 * i + 1) / ((2 * u + 1) * (2 * v + 1)))


def _summed_cells(i):
    """Traces of the full packet amplitude for the four shapes at one spin."""
    shared = x._SHARED
    j, s, split = shared["j"], shared["spins"][i], shared["split"]
    plus, minus = shared["chiral"][0][i], shared["chiral"][1][i]
    sl = p.channels(j, s)
    tensor = fusion(j, s, split)
    transform = p.alignment(j, s)[sl, sl]
    cells = []
    for rim in (0, 1):
        left, right = plus[:, rim], minus[:, rim]
        a, b = x.support([left]), x.support([right])
        left = left[:, a, a] * shared["weights"][:, rim, None, None]
        right, f = right[:, b, b], tensor[:, a, b]
        ni, na, nb = f.shape
        total = np.zeros((ni, nb, na), complex)
        # A few offsets at a time, to bound the memory of each worker.
        for start in range(0, len(left), x.CHUNK):
            n = slice(start, start + x.CHUNK)
            q = right[n].transpose(1, 0, 2)
            count = q.shape[1]
            y = (f.reshape(ni * na, nb) @ q.reshape(nb, -1)).reshape(ni, na, count, nb)
            y = y.transpose(0, 3, 2, 1).reshape(ni * nb, count * na)
            total += (y @ left[n].reshape(count * na, na)).reshape(total.shape)
        half = total.transpose(0, 2, 1).reshape(ni, -1)
        cells.append(half @ f.reshape(ni, -1).T @ transform)
    return p.traces(cells)


def full_series(j, split, spins, jobs=1, batch=None):
    """Z_s of the full amplitude, indexed [shape, spin].

    ``batch`` limits how many spins are held in memory at once.
    """
    if batch and len(spins) > batch:
        parts = [spins[i : i + batch] for i in range(0, len(spins), batch)]
        return np.hstack([full_series(j, split, part, jobs) for part in parts])
    if (
        type(j) is not int
        or j <= 0
        or j % 7
        or j % sum(split)
        or 8 * j // 7 % sum(split)
    ):
        raise ValueError("J and 8J/7 must be positive multiples of p + m")
    ns, rims = offsets(j, split), x.FAMILIES["wide"]["rims"]
    angles, phases = np.array([p.geometry(r) for r in rims]).T
    slope = (split[0] - split[1]) / 2 * ns[:, None] * angles.real
    # The same Gaussian in the rim-spin shift n(p + m)/2 for every γ.
    width = (x.PRECISION * sum(split) / 4 * ns[:, None]) ** 2 / j
    x._SHARED.update(
        j=j,
        k=8 * j // 7,
        spins=spins,
        split=split,
        frames=[base.data(base.CELLS[0], base.lengths([r] * 3))[0] for r in rims],
        weights=np.exp(-width / 2 - 1j * slope),
    )
    try:
        x._SHARED["chiral"] = x.chiral_matrices(split, spins, ns, phases, jobs)
        overlaps(j, j, split)  # cached once, inherited by the workers
        return np.array(x._pool(_summed_cells, range(len(spins)), jobs)).T
    finally:
        x._SHARED.clear()


def analyze(j, split, spins, values, records):
    """Exact sums at one γ and J next to the complex critical-point prediction."""
    center, rows = spins.index(j), {}
    for shape, series in zip(x.SHAPES, values, strict=True):
        rim = x.rim_lengths("wide", shape)
        total = (series / series[center]).sum()
        predicted = x.predicted_total(rim, [j], records[shape])[0]
        rows[shape] = {
            "coherence": p.coherence(series),
            "edge": float(abs(series[[0, -1]] / series[center]).max()),
            "sum": d.complex_pair(total),
            "predicted_sum": d.complex_pair(predicted),
        }
    return {
        "complete": spins == spin_lattice(j, split),
        "count": len(spins),
        "shapes": rows,
    }


def _records(task):
    split, shape = task
    return x.shared_records(x.rim_lengths("wide", shape), split)


def predictions(split, jobs=1):
    rows = x._pool(_records, [(split, shape) for shape in x.SHAPES], jobs)
    return dict(zip(x.SHAPES, rows, strict=True))


def rate_row(shape, split, record):
    """Decay rate c of the gravitational triple and c / (γε)²."""
    gamma = (split[0] - split[1]) / sum(split)
    deficit = x.deficit(x.rim_lengths("wide", shape))
    rate = -record["action"].real
    return {
        "hinge_phase": record["phase"],
        "rate": rate,
        "scaled_rate": rate / (gamma * deficit) ** 2,
        "prefactor": abs(record["prefactor"]),
    }


def summary(ledger):
    """Markdown tables of docs/DELTA3_GAMMA.md."""
    lines = [
        "| γ | " + " | ".join(x.SHAPES) + " |",
        "| ---: |" + " ---: |" * len(x.SHAPES),
    ]
    for key, row in ledger["rates"].items():
        cells = [f"{r['rate']:.6f} ({r['scaled_rate']:.3f})" for r in row.values()]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| γ | J | spins | " + " | ".join(x.SHAPES) + " | largest error × J |",
        "| ---: | ---: | ---: |" + " ---: |" * (len(x.SHAPES) + 1),
    ]
    for key, runs in ledger["runs"].items():
        for j, run in runs.items():
            pairs = [
                [complex(*r[k]) for k in ("sum", "predicted_sum")]
                for r in run["shapes"].values()
            ]
            cells = [f"{abs(a):.4f} / {abs(b):.4f}" for a, b in pairs]
            error = int(j) * max(abs(a / b - 1) for a, b in pairs)
            lines.append(
                f"| {key} | {j} | {run['count']} | "
                + " | ".join(cells)
                + f" | {error:.1f} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", choices=SPLITS, action="append")
    parser.add_argument("--spin", type=int, action="append")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--batch", type=int, default=20, help="spins held in memory")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--summary", action="store_true", help="print the doc tables")
    opts = parser.parse_args()
    ledger = (
        json.loads(LEDGER.read_text()) if LEDGER.exists() else {"rates": {}, "runs": {}}
    )
    if opts.summary:
        print(summary(ledger))
        return
    keys = opts.gamma or list(SPLITS)
    x.check_spins(opts.spin, [RUNS[key] for key in keys])
    for key in keys:
        split = SPLITS[key]
        records = predictions(split, opts.jobs)
        rates = {s: rate_row(s, split, r[0][0]) for s, r in records.items()}
        runs = dict(ledger["runs"].get(key, {}))
        if opts.verify:
            x.verify(ledger["rates"][key], rates)
        for j, complete in RUNS[key].items():
            if opts.spin and j not in opts.spin:
                continue
            spins = spin_lattice(j, split, complete)
            values = full_series(j, split, spins, opts.jobs, opts.batch)
            row = analyze(j, split, spins, values, records)
            if opts.verify:
                x.verify(runs[str(j)], row)
                print(f"γ = {key}, J = {j} verified, {len(spins)} spins", flush=True)
            runs[str(j)] = row
        ledger["rates"][key] = rates
        ledger["runs"][key] = {k: runs[k] for k in sorted(runs, key=int)}
    if not opts.verify:
        ledger = {
            part: {k: ledger[part][k] for k in SPLITS if k in ledger[part]}
            for part in ("rates", "runs")
        }
        text = json.dumps(ledger, indent=1, allow_nan=False)
        LEDGER.write_text(x.o.compact(text) + "\n")
        print(f"wrote {LEDGER.name}")


if __name__ == "__main__":
    main()
