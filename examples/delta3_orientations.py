"""Per-orientation contributions to the Δ₃ amplitude and their growth with J.

Each Euclidean EPRL cell has four critical orientations, labelled by the
signs of its two chiral SU(2) phases. Splitting each chiral open matrix by
the sign of its frequency in the rim-spin offset of ``delta3_packet.py``
separates them. Every one of the 4^3 = 64 orientation triples is then read
with its own matched packet, and its internal-spin phase step and magnitude
are compared with the stationary-phase prediction for J = 28, 56, ..., 196.

Only the internal spins s = J - 4, J, J + 4 are evaluated. The open matrices
are accumulated offset by offset, so memory stays at a few GiB per worker.
See docs/DELTA3_ORIENTATIONS.md.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import ceil, pi, sqrt
from multiprocessing import get_context
from pathlib import Path

import numpy as np

if __package__:
    from . import delta3_packet as p
else:
    import delta3_packet as p

d, base = p.d, p.base
LEDGER = Path(__file__).with_suffix(".json")
SPINS = (28, 56, 84, 112, 140, 168, 196, 224)
PRECISION = p.PRECISION
PAD = 3  # zero padding factor of the offset Fourier split
# Band order (+-, -+, ++, --): signs of the (self-dual, anti-self-dual) phases.
LABELS = ("+-", "-+", "++", "--")
# Boundary phase slope per offset step n, in units of the rim turning angle.
TWIST = np.array([1, -1, 2, -2])
# Hinge phase per internal step of 4, in units of the cell's exterior angle.
# The chiral spins move by (3, 1), so the coefficient is 3a + b.
HINGE = np.array([2, -2, 4, -4])
FLIP = np.array([1, 0, 3, 2])
TRIPLES = tuple(product(range(4), repeat=3))
RIM_INDEX = {d.LOW: 0, d.HIGH: 1}


def check_spin(j):
    if type(j) is not int or j <= 0 or j % 28:
        raise ValueError("J must be a positive multiple of 28")


def offsets(j):
    check_spin(j)
    radius = ceil(1.25 * sqrt(j))
    return np.arange(-radius, radius + 1)


def internal_spins(j):
    return (j - 4, j, j + 4)


def label(triple):
    return ",".join(LABELS[i] for i in triple)


def exterior_angles(rim):
    """Exterior dihedral angles at the hinge 012, checked against Regge."""
    theta = np.arccos(1 - 0.75 * np.array(rim))
    hinge = base.regge(base.lengths(rim))[1][base.HINGE]
    if abs(hinge - (2 * pi - theta.sum())) > 1e-10:
        raise ArithmeticError("Hinge angle disagrees with the Regge reconstruction")
    return pi - theta


def predicted_step(rim, triple):
    """Stationary phase of Z_{s+4}/Z_s for one orientation triple."""
    step = float(HINGE[list(triple)] @ exterior_angles(rim))
    return float(np.angle(np.exp(1j * step)))


def gaussian_neighbors(j, rim):
    """Neighbor ratios of the single-branch packet Gaussian of PR #28.

    That model freezes the prefactor, so its two neighbors have equal
    magnitude. p.quadratic only reads the offset range, which is extended
    here beyond the four spins of the packet benchmark.
    """
    original = p.offsets
    p.offsets = offsets
    try:
        _, model = p.quadratic(j, rim)
    finally:
        p.offsets = original
    center = j // 4
    return model[center - 1] / model[center], model[center + 1] / model[center]


def magnitude_split(j, lower, upper):
    """Symmetric and antisymmetric parts of J ln|R|, the quadratic and the tilt."""
    lo, up = np.log(abs(lower)), np.log(abs(upper))
    return j * (lo + up) / 2, j * (up - lo)


# --- open matrices at three internal spins, streamed over offsets -----------

_TABLES: dict = {}


def _table(a, outs):
    """Closing 6j columns for each auxiliary spin x and output chiral spin."""
    key = (a, outs)
    if key not in _TABLES:
        _TABLES.clear()
        rows = []
        for x in range(3 * a + 1):
            sl = p.channels(a, x)
            row = []
            for t in outs:
                out = p.channels(a, t)
                lo, hi = max(sl.start, out.start), min(sl.stop, out.stop)
                if hi <= lo:
                    row.append(None)
                    continue
                col = d.column(a, a, t, x, 2 * a, 2 * a)[lo:hi, lo:hi].copy()
                row.append((slice(lo - out.start, hi - out.start), lo, hi, col))
            rows.append(row)
        _TABLES[key] = rows
        # The copies above are all that is needed. Free the cached columns.
        d.column.cache_clear()
    return _TABLES[key]


def _one_offset(task):
    """Both rim types at one offset n and one chirality (p.prepare + p.finish)."""
    j, g, n, frames, outs = task
    a, k = g * j // 4, 8 * j // 7
    up, down = g * (k + 2 * n) / 4, g * (k - 2 * n) / 4
    table = _table(a, outs)
    sizes = [p.channels(a, t).stop - p.channels(a, t).start for t in outs]
    res = [np.zeros((2, m, m), complex) for m in sizes]
    for rim, normals in enumerate(frames):
        packs = {
            i: p.packet(i, *p.links(a, up, down, 3 * a), normals) for i in (2, 3, 4)
        }
        for x, mat in enumerate(p.chain(a, up, down, packs)):
            for r, entry in zip(res, table[x], strict=True):
                if entry is not None:
                    dest, lo, hi, col = entry
                    r[rim, dest, dest] += mat[lo:hi, lo:hi] * col
    return res


def chiral_matrices(j, jobs=1, ns=None):
    """Open chiral matrices at s = J-4, J, J+4, keyed by s.

    Each value is (plus, minus) with shape (offset, rim, D, D). The common
    spinor convention is removed with g^(-3n) and g^(-n) as in PR #28.
    """
    ns = offsets(j) if ns is None else ns
    frames = [base.data(base.CELLS[0], base.lengths([r] * 3))[0] for r in p.RIMS]
    phases = np.array([p.geometry(r)[1] for r in p.RIMS])
    chiral = []
    for g in (3, 1):
        outs = tuple(g * s // 4 for s in internal_spins(j))
        tasks = [(j, g, int(n), frames, outs) for n in ns]
        if jobs > 1:
            with ProcessPoolExecutor(jobs, mp_context=get_context("fork")) as pool:
                rows = list(pool.map(_one_offset, tasks))
        else:
            rows = [_one_offset(t) for t in tasks]
        comp = phases[None, :, None, None] ** (-g * ns[:, None, None, None])
        chiral.append(
            [np.array([row[i] for row in rows]) * comp for i in range(len(outs))]
        )
    return {s: pair for s, *pair in zip(internal_spins(j), *chiral, strict=True)}


def split(arr, pad=PAD):
    """Positive and negative offset frequencies along axis 0, zero mode shared."""
    size = len(arr)
    length = pad * size
    if size % 2 == 0 or length % 2 == 0:
        raise ValueError("Use an odd offset range and padding")
    mask = (1 + np.sign(np.fft.fftfreq(length))) / 2
    shape = (length,) + (1,) * (arr.ndim - 1)
    pos = np.fft.ifft(mask.reshape(shape) * np.fft.fft(arr, n=length, axis=0), axis=0)
    pos = pos[:size]
    return pos, arr - pos


_FUSE: dict = {}


def _fuse(idx):
    """Four fused transfer matrices at one (offset, rim) index."""
    f, transform, path, pairs = _FUSE["args"]
    return [
        np.einsum("ipm,pq,mn,hqn->ih", f, left[idx], right[idx], f, optimize=path)
        @ transform
        for left, right in pairs
    ]


def oriented(j, s, plus, minus, jobs=1):
    """Glued-node transfer matrices for the four cell orientations.

    Splitting each chirality by the sign of its offset frequency and
    recombining bilinearly gives V = V(+-) + V(-+) + V(++) + V(--). This is
    p.transfers with the fusion tensor computed once for all four.
    """
    (pp, pm), (mp, mm) = split(plus), split(minus)
    sl = p.channels(j, s)
    f = d.fusion(j, s)[sl, 3 * sl.start // 4 :, sl.start // 4 :]
    transform = p.alignment(j, s)[sl, sl]
    path = np.einsum_path("ipm,pq,mn,hqn->ih", f, pp[0, 0], mp[0, 0], f, optimize=True)
    pairs = ((pp, mm), (pm, mp), (pp, mp), (pm, mm))
    indices = list(np.ndindex(*plus.shape[:2]))
    _FUSE["args"] = (f, transform, path[0], pairs)
    try:
        if jobs > 1:
            # Forked workers share the inputs without copying them.
            with ProcessPoolExecutor(jobs, mp_context=get_context("fork")) as pool:
                rows = list(pool.map(_fuse, indices))
        else:
            rows = [_fuse(idx) for idx in indices]
    finally:
        _FUSE.clear()
    shape = (*plus.shape[:2], f.shape[0], f.shape[0])
    return np.moveaxis(np.array(rows), 1, 0).reshape(4, *shape)


# --- orientation decomposition ----------------------------------------------


def packets(j, ns=None, precision=PRECISION):
    """Packet weights w[twist, n, rim], one twist per orientation."""
    ns = offsets(j) if ns is None else ns
    angles = np.array([p.geometry(r)[0] for r in p.RIMS]).real
    return np.exp(
        -0.5 * precision**2 * ns[None, :, None] ** 2 / j
        - 1j * TWIST[:, None, None] * ns[None, :, None] * angles
    )


def triple_traces(cells):
    """tr(X1[a] X2[b] X3[c]) for all orientations, cells given as (4, D, D) stacks."""
    x, y, z = cells
    pair = np.einsum("aij,bjk->abik", x, y)
    return np.einsum("abik,cki->abc", pair, z)


def decompose(j, chiral, jobs=1):
    """Shared-packet and matched-packet amplitudes for every shape and triple."""
    w = packets(j)
    sums = []
    for s in internal_spins(j):
        v = oriented(j, s, *chiral[s], jobs)
        # m[t, o, rim]: orientation o read with the packet twisted for t.
        sums.append(np.einsum("tnr,onrij->torij", w, v))
    out = {}
    for name, rim in d.SHAPES.items():
        idx = [RIM_INDEX[r] for r in rim]
        shared, matched, full = [], [], []
        for m in sums:
            share = triple_traces([m[0, :, r] for r in idx])
            diag = m[np.arange(4), np.arange(4)]
            match = triple_traces([diag[:, r] for r in idx])
            whole = m[0].sum(axis=0)
            total = np.trace(whole[idx[0]] @ whole[idx[1]] @ whole[idx[2]])
            if abs(share.sum() - total) > 1e-9 * abs(share).sum():
                raise ArithmeticError("Orientation decomposition does not reassemble")
            shared.append(share)
            matched.append(match)
            full.append(total)
        out[name] = (np.array(shared), np.array(matched), np.array(full))
    return out


def analyze(j, chiral, jobs=1):
    rows = {}
    for name, (shared, matched, full) in decompose(j, chiral, jobs).items():
        rim = d.SHAPES[name]
        center = matched[1]
        if np.any(center == 0):
            raise ArithmeticError("Vanishing central amplitude")
        lower, upper = matched[0] / center, matched[2] / center
        steps = np.array([predicted_step(rim, t) for t in TRIPLES])
        grav = center[0, 0, 0]
        table = []
        for t, step in zip(TRIPLES, steps, strict=True):
            lo, up = lower[t], upper[t]
            table.append(
                [
                    float(np.log(abs(center[t]) / abs(grav))),
                    float(lo.real),
                    float(lo.imag),
                    float(up.real),
                    float(up.imag),
                    float(np.angle(lo * np.exp(1j * step))),
                    float(np.angle(up * np.exp(-1j * step))),
                    float(abs(shared[1][t]) / abs(shared[1]).sum()),
                ]
            )
        rows[name] = {
            "deficit": float(2 * pi - np.arccos(1 - 0.75 * np.array(rim)).sum()),
            "log_gravitational": float(np.log(abs(grav))),
            "full_ratios": [
                d.complex_pair(z) for z in (full[0] / full[1], full[2] / full[1])
            ],
            "orientations": table,
        }
    return {"radius": int(offsets(j)[-1]), "shapes": rows}


COLUMNS = (
    "log_relative_magnitude",
    "lower_re",
    "lower_im",
    "upper_re",
    "upper_im",
    "lower_phase_error",
    "upper_phase_error",
    "shared_packet_share",
)


def dumps(results):
    text = json.dumps(
        {"columns": COLUMNS, "triples": [label(t) for t in TRIPLES], "spins": results},
        indent=2,
        allow_nan=False,
    )
    return compact(text)


def compact(text):
    """Keep each list of numbers on one line."""
    return re.sub(
        r"\[\s+([-0-9.eE+,\s]+?)\s+\]",
        lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
        text,
    )


def verify(expected, actual):
    if expected.keys() != actual.keys() or expected["radius"] != actual["radius"]:
        raise ValueError("Orientation ledger mismatch")
    if expected["shapes"].keys() != actual["shapes"].keys():
        raise ValueError("Missing geometry")
    for name, row in actual["shapes"].items():
        ref = expected["shapes"][name]
        if ref.keys() != row.keys():
            raise ValueError("Missing observables")
        for key, item in row.items():
            np.testing.assert_allclose(
                item, ref[key], rtol=1e-7, atol=1e-9, err_msg=f"{name}.{key}"
            )


def summary(ledger):
    """Markdown table of the large-J diagnostics in the ledger."""
    spins = sorted(int(j) for j in ledger)
    header = (
        "| J | (+-)^3 phase error | median, all 64 | max, all 64 "
        "| max relative log magnitude | local exponent | tilt J ln(R+/R-) "
        "| quadratic gap to Gaussian |"
    )
    lines = [
        header,
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    previous = None
    for j in spins:
        shapes = ledger[str(j)]["shapes"].values()
        tables = [np.array(row["orientations"]) for row in shapes]
        errors = np.array([abs(t[:, 5:7]) for t in tables])
        tilt = np.array(
            [
                j * np.log(abs(t[:, 3] + 1j * t[:, 4]) / abs(t[:, 1] + 1j * t[:, 2]))
                for t in tables
            ]
        )
        logs = np.array([row["log_gravitational"] for row in shapes])
        gap = 0.0
        for name, t in zip(ledger[str(j)]["shapes"], tables, strict=True):
            ours = magnitude_split(j, t[0, 1] + 1j * t[0, 2], t[0, 3] + 1j * t[0, 4])
            model = magnitude_split(j, *gaussian_neighbors(j, d.SHAPES[name]))
            gap = max(gap, abs(ours[0] - model[0]))
        slope = (
            ""
            if previous is None
            else f"{np.mean((logs - previous[1]) / np.log(j / previous[0])):.2f}"
        )
        previous = (j, logs)
        lines.append(
            f"| {j} | {errors[:, 0].max():.4f} | {np.median(errors):.4f} "
            f"| {errors.max():.4f} | {max(abs(t[:, 0]).max() for t in tables):.4f} "
            f"| {slope} | {np.median(tilt):.1f} ± {tilt.std():.1f} | {gap:.2f} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spin", type=int, choices=SPINS, action="append")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--summary", action="store_true", help="print the doc table")
    opts = parser.parse_args()
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"spins": {}}
    if opts.summary:
        print(summary(ledger["spins"]))
        return
    results = dict(ledger["spins"])
    for j in opts.spin or SPINS:
        result = analyze(j, chiral_matrices(j, opts.jobs), opts.jobs)
        if opts.verify:
            verify(ledger["spins"][str(j)], result)
            print(f"J={j} orientations verified", flush=True)
        results[str(j)] = result
    if not opts.verify:
        ordered = {str(j): results[str(j)] for j in SPINS if str(j) in results}
        LEDGER.write_text(dumps(ordered) + "\n")
        print(f"wrote {LEDGER.name} for J = {', '.join(ordered)}")


if __name__ == "__main__":
    main()
