"""Extrinsic-curvature packet on three glued Euclidean EPRL vertices."""

from __future__ import annotations

import argparse
import json
from math import ceil, sqrt
from pathlib import Path

import numpy as np

if __package__:
    from . import delta3_integrals as d
else:
    import delta3_integrals as d

base = d.base
LEDGER = Path(__file__).with_suffix(".json")
RIMS = (d.LOW, d.HIGH)
# One independent integer per cell. Keys label omitted vertex pairs.
SHIFT = {(0, 1): 2, (1, 2): 2, (0, 2): -2}
ORDER = (3, 4, 0, 1, 2)
PRECISION = 2.5  # amplitude width in n is sqrt(J) / PRECISION


def offsets(j):
    d.check_spin(j)
    radius = ceil(1.25 * sqrt(j))
    return np.arange(-radius, radius + 1)


def legs(i):
    return tuple(ORDER[(i + k) % 5] for k in (-1, -2, 1, 2))


def links(j, k, h, s):
    # Cycle edges (i-1,i), diagonals (i,i+2). Only edge 1 sees s.
    return [j, s, j, k, k], [j, j, h, j, j]


def spins(i, r, t):
    return r[i], t[i - 2], r[(i + 1) % 5], t[i]


def packet(i, r, t, normals):
    rays = [base.spinor(normals[ORDER[i], a]) for a in legs(i)]
    return d.packet(spins(i, r, t), rays)


def chain(j, k, h, packets):
    """Four of the five 6j factors, independent of the internal spin."""
    r, t = links(j, k, h, 3 * j)
    tops = [min(a + b, c + e) for a, b, c, e in (spins(i, r, t) for i in range(5))]
    weights = [np.sqrt(2 * np.arange(m % 1, m + 1) + 1) for m in tops]
    for i in (2, 3, 4):
        weights[i] = weights[i] * packets[i][: len(weights[i])]
    # In this ordering the oriented bilinears give a minus sign on a
    # half-integral rim loop. Both chiralities have the same parity.
    sign = (-1) ** int(2 * k)
    for x in range(int(min(tops[i] + t[i - 1] for i in range(5))) + 1):
        a, c, e, f = [
            d.column(t[i - 2], t[i - 1], r[i], x, int(tops[i - 1]), int(tops[i]))
            for i in (2, 3, 4, 0)
        ]
        mat = (a * weights[2]) @ (c * weights[3]) @ (e * weights[4]) @ f
        yield sign * (2 * x + 1) * mat.T * weights[0][:, None] * weights[1]


def channels(j, s):
    return slice(abs(j - s), min(2 * j, j + s) + 1)


def prepare(j, factor, frames):
    """Store just the triangle-allowed square for each auxiliary spin x."""
    a = factor * j // 4
    k = 8 * j // 7
    ns = offsets(j)
    blocks = []
    for x in range(3 * a + 1):
        sl = channels(a, x)
        size = sl.stop - sl.start
        blocks.append(np.zeros((len(ns), 2, size, size), complex))
    for index, n in enumerate(ns.tolist()):
        up, down = factor * (k + 2 * n) / 4, factor * (k - 2 * n) / 4
        for rim, normals in enumerate(frames):
            packs = {
                i: packet(i, *links(a, up, down, 3 * a), normals) for i in (2, 3, 4)
            }
            for x, mat in enumerate(chain(a, up, down, packs)):
                sl = channels(a, x)
                blocks[x][index, rim] = mat[sl, sl]
    d.column.cache_clear()
    return blocks


def finish(a, s, blocks):
    """Complete the 15j for every offset and rim type."""
    out = channels(a, s)
    size = out.stop - out.start
    result = np.zeros((*blocks[0].shape[:2], size, size), complex)
    for x, block in enumerate(blocks):
        sl = channels(a, x)
        left, right = max(sl.start, out.start), min(sl.stop, out.stop)
        if right <= left:
            continue
        dest = slice(left - out.start, right - out.start)
        src = slice(left - sl.start, right - sl.start)
        t = d.column(a, a, s, x, 2 * a, 2 * a)[left:right, left:right]
        result[:, :, dest, dest] += block[:, :, src, src] * t
    return result


def alignment(j, s):
    """Change from (hinge,2)(0,1) to (2,1)(hinge,0) on a glued node."""
    i = np.arange(2 * j + 1)
    q = np.sqrt(2 * i + 1) * (-1.0) ** i
    return d.column(j, j, s, j, 2 * j, 2 * j) * q[:, None] * q


def transfers(j, s, plus, minus):
    sl = channels(j, s)
    f = d.fusion(j, s)[sl, 3 * sl.start // 4 :, sl.start // 4 :]
    transform = alignment(j, s)[sl, sl]

    def pair(p, q):
        return np.einsum("ipm,pq,mn,hqn->ih", f, p, q, f, optimize=True) @ transform

    return np.array(
        [
            [pair(p, q) for p, q in zip(left, right, strict=True)]
            for left, right in zip(plus, minus, strict=True)
        ]
    )


def sectors(j):
    """Yield the open matrices and, at s=J, single coherent vertex responses."""
    frames = [base.data(base.CELLS[0], base.lengths([r] * 3))[0] for r in RIMS]
    blocks = {g: prepare(j, g, frames) for g in (3, 1)}
    for s in range(0, 3 * j + 1, 4):
        matrices, signals = [], []
        for g in (3, 1):
            a = g * j // 4
            mat = finish(a, g * s // 4, blocks[g])
            matrices.append(mat)
            if s == j:
                rays = np.array(
                    [[packet(i, *links(a, a, a, a), n) for i in (0, 1)] for n in frames]
                )
                signals.append(np.einsum("nrpq,rp,rq->nr", mat, rays[:, 0], rays[:, 1]))
        yield s, transfers(j, s, *matrices), signals


def geometry(rim):
    """Regge turning angle and the spinor convention for one offset step."""
    edges = base.lengths([rim] * 3)
    psi = base.regge(edges)[1][0, 3, 4]
    n, _, groups, _ = base.solve_vertex(base.CELLS[0], edges)
    raw = np.ones(2, complex)
    for (a, b), shift in SHIFT.items():
        left = groups[:, a] @ base.spinor(n[a, b])
        right = groups[:, b] @ base.spinor(n[b, a])
        raw *= base.bracket(left, right) ** (shift // 2)
    # Remove only the common phase of the two lifts. Check the relative
    # phase independently against the turning angle from the length metric.
    gauge = np.sqrt(raw.prod())
    gauge /= abs(gauge)
    if (raw[0] / gauge).real < 0:
        gauge *= -1
    if not np.allclose(
        raw / gauge, np.exp(0.5j * psi * np.array([1, -1])), rtol=0, atol=1e-10
    ):
        raise ValueError("Inconsistent orientation or boundary conventions")
    return psi, gauge


def split(signal, length):
    """Separate signs of chiral frequency, sharing the zero mode equally."""
    if length < len(signal) or length % 2 == 0:
        raise ValueError("Require an odd transform length covering the signal")
    mask = (1 + np.sign(np.fft.fftfreq(length))) / 2
    pos = np.fft.ifft(mask * np.fft.fft(signal, n=length))[: len(signal)]
    return pos, signal - pos


def bands(left, right, weights, length):
    """Amplitude shares in the four frequency bands, in (+-, -+, ++, --) order."""
    a, b = split(left, length)
    c, e = split(right, length)
    parts = np.array([a * e, b * c, a * c, b * e]) @ weights
    if abs(parts.sum() - (left * right) @ weights) > 1e-11 * sum(abs(parts)):
        raise ArithmeticError("Band reconstruction failed")
    return abs(parts) / sum(abs(parts))


def vertex_probe(j, signals, angles, phases):
    ns = offsets(j)
    rows = {}
    for i, label in enumerate(("L", "U")):
        a, c = [
            sig[:, i] * phases[i] ** (-g * ns)
            for g, sig in zip((3, 1), signals, strict=True)
        ]
        weights = np.exp(-0.5 * PRECISION**2 * ns**2 / j - 1j * angles[i] * ns)
        size = len(ns)
        primary = bands(a, c, weights, size)
        reverse = bands(a, c, weights.conj(), size)
        np.testing.assert_allclose(primary, reverse[[1, 0, 3, 2]], rtol=0, atol=1e-9)
        rows[label] = {
            "turn": float(angles[i]),
            "shares": primary.tolist(),
            "reverse_shares": reverse.tolist(),
            "padded_shares": bands(a, c, weights, 4 * size + 1).tolist(),
        }
    return rows


def quadratic(j, rim):
    """Gaussian group/ray integral, keeping the four spin sums discrete."""
    edges = base.lengths(rim)
    vertices = [base.solve_vertex(c, edges) for c in base.CELLS]
    _, h, mixed, step = base.variations(vertices, rim_shift=SHIFT)
    _, sing, vh = np.linalg.svd(np.vstack((h.real, h.imag)), full_matrices=False)
    if sing[-10] < 1e-7 or max(sing[-9:]) > 1e-8 or np.max(abs(vh[-9:] @ mixed)) > 1e-9:
        raise ArithmeticError("Inconsistent shared-frame gauge modes")
    q = vh[:-9].T
    rhs = q.T @ mixed
    k = -rhs.T @ np.linalg.solve(q.T @ h @ q, rhs)
    k[1:, 1:] -= PRECISION**2 * np.eye(3)
    if np.max(np.linalg.eigvalsh(k.real)) >= 0:
        raise ArithmeticError("Unstable boundary Gaussian")
    ns = offsets(j)
    grid = np.stack(np.meshgrid(ns, ns, ns), axis=-1).reshape(-1, 3)
    envelope = np.einsum("ni,ij,nj->n", grid, k[1:, 1:], grid)
    cross = grid @ k[1:, 0]
    alpha = np.angle(step)

    def term(ds):
        exponent = (envelope + 2 * ds * cross + ds**2 * k[0, 0]) / (2 * j)
        return np.exp(1j * alpha * ds / 4) * np.exp(exponent).sum()

    return alpha, np.array([term(s - j) for s in range(0, 3 * j + 1, 4)])


def traces(matrices):
    a, b = matrices
    aa, bb = a @ a, b @ b
    return np.array(
        [np.trace(aa @ b), np.trace(bb @ a), np.trace(aa @ a), np.trace(bb @ b)]
    )


def coherence(z):
    return float(abs(z.sum()) / abs(z).sum())


def band_windows(angles, weights, padding):
    """Apply the transpose of each Fourier projector to the packet weights.

    The final contraction is bilinear. With FFT convention F the projector
    on amplitudes is inverse(F) mask F, so on weights it is F mask inverse(F).
    """
    size = len(weights)
    length = size * padding
    freq = 2 * np.pi * np.fft.fftfreq(length)
    centers = angles[:, None] * np.array([1, -1, 2, -2])
    distances = abs(np.angle(np.exp(1j * (freq - centers[:, :, None]))))
    nearest = np.isclose(
        distances, distances.min(axis=1, keepdims=True), rtol=0, atol=1e-12
    )
    mask = nearest / nearest.sum(axis=1, keepdims=True)
    dual = np.fft.ifft(weights.T[:, None], n=length, axis=-1)
    return np.fft.fft(mask * dual, axis=-1)[:, :, :size]


def glued_bands(v, windows, full):
    """Resolve the four bands independently at each cell before gluing."""
    a, b = np.einsum("rkn,nrij->rkij", windows, v)
    parts = np.array(
        [
            np.einsum("abik,cki->abc", x[:, None] @ y[None, :], z)
            for x, y, z in ((a, a, b), (b, b, a), (a, a, a), (b, b, b))
        ]
    )
    total = abs(parts).sum(axis=(1, 2, 3))
    if np.any(total == 0) or np.any(
        abs(parts.sum(axis=(1, 2, 3)) - full) > 1e-9 * total
    ):
        raise ArithmeticError("Glued band reconstruction failed")
    return abs(parts[:, 0, 0, 0]) / total


def analyze(j, series):
    ns = offsets(j)
    center = j // 4
    angles, phases = np.array([geometry(r) for r in RIMS]).T
    angles = angles.real

    # The packet coefficients multiply unnormalized projected rays, as in
    # the fixed-spin experiment. A common normalization cancels in ratios.
    def weights(orientation, precision=PRECISION):
        return np.exp(
            -0.5 * precision**2 * ns[:, None] ** 2 / j
            - 1j * orientation * ns[:, None] * angles
        )

    windows = [weights(1), weights(-1), weights(0), weights(1, 1.5), weights(1, 4)]
    bands_main, bands_padded = [band_windows(angles, windows[0], pad) for pad in (1, 3)]
    windows.append(bands_main[:, 0, :].T)
    shares = []
    all_terms = []
    probes = None
    for i, (s, v, signals) in enumerate(series):
        if s != 4 * i or v.shape[:2] != (len(ns), 2) or not np.isfinite(v).all():
            raise ValueError("Missing or invalid spin sector")
        if s == j:
            probes = vertex_probe(j, signals, angles, phases)
        v = v * phases[None, :, None, None] ** (-4 * ns[:, None, None, None])
        terms = [traces(v[len(ns) // 2])]
        for window in windows:
            terms.append(traces(np.einsum("nr,nrij->rij", window, v)))
        if abs(s - j) <= 4:
            shares.append(
                [glued_bands(v, win, terms[1]) for win in (bands_main, bands_padded)]
            )
        all_terms.append(terms)
    if len(all_terms) != 3 * j // 4 + 1 or probes is None:
        raise ValueError("Incomplete spin lattice")
    fixed = json.loads(d.LEDGER.read_text())[str(j)]
    rows = {}
    for (name, rim), data in zip(
        d.SHAPES.items(), np.array(all_terms).transpose(2, 1, 0), strict=True
    ):
        old, selected, reverse, zero, broad, narrow, projected = data
        if not np.isfinite(data).all() or any(
            abs(z[center]) <= 1e-10 * max(abs(z))
            for z in (old, selected, reverse, zero, projected)
        ):
            raise ArithmeticError("Unstable central normalization")
        ratios = selected / selected[center]
        baseline = np.array([complex(*v) for v in fixed[name]["ratios"]])

        def check(actual, ref, name=name):
            if abs(actual - ref).sum() > 1e-8 * abs(ref).sum():
                raise ArithmeticError(f"Control failed at {j} on {name}")

        check(old / old[center], baseline)
        check(reverse / reverse[center], ratios.conj())
        if (
            abs((zero / zero[center]).imag).sum()
            > 1e-8 * abs(zero / zero[center]).sum()
        ):
            raise ArithmeticError("Untwisted packet should have real ratios")
        alpha, model = quadratic(j, rim)
        model /= model[center]
        neighbors = [center - 1, center + 1]
        profile = np.array(shares)[:, :, len(rows)]
        rows[name] = {
            "glued_shares": profile[:, 0].tolist(),
            "padded_glued_shares": profile[:, 1].tolist(),
            "projected": coherence(projected),
            "projected_neighbors": [
                d.complex_pair(z) for z in projected[neighbors] / projected[center]
            ],
            "step": float(alpha),
            "fixed": fixed[name]["coherence"],
            "selected": coherence(selected),
            "quadratic": coherence(model),
            "untwisted": coherence(zero),
            "broad": coherence(broad),
            "narrow": coherence(narrow),
            "dimension_weighted": coherence(
                selected * (8 * np.arange(len(selected)) + 1)
            ),
            "peak_spin": int(4 * np.argmax(abs(selected))),
            "minus_phase_error": float(
                np.angle(ratios[center - 1] * np.exp(1j * alpha))
            ),
            "plus_phase_error": float(
                np.angle(ratios[center + 1] * np.exp(-1j * alpha))
            ),
            "neighbor_error": float(np.mean(abs(ratios[neighbors] - model[neighbors]))),
            "quadratic_neighbors": [d.complex_pair(z) for z in model[neighbors]],
            "ratios": [d.complex_pair(z) for z in ratios],
        }
    return {"radius": int(ns[-1]), "vertex": probes, "shapes": rows}


def verify(expected, actual):
    if expected.keys() != actual.keys() or expected["radius"] != actual["radius"]:
        raise ValueError("Packet ledger mismatch")
    for group in ("vertex", "shapes"):
        if expected[group].keys() != actual[group].keys():
            raise ValueError("Missing geometry")
        for name, row in actual[group].items():
            ref = expected[group][name]
            if ref.keys() != row.keys():
                raise ValueError("Missing observables")
            for key, item in row.items():
                np.testing.assert_allclose(
                    item,
                    ref[key],
                    rtol=1e-7,
                    atol=1e-9,
                    equal_nan=False,
                    err_msg=f"{name}.{key}",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spin", type=int, choices=d.SPINS, action="append")
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    expected = json.loads(LEDGER.read_text()) if opts.verify else {}
    results = {}
    for j in opts.spin or d.SPINS:
        result = analyze(j, sectors(j))
        if opts.verify:
            verify(expected[str(j)], result)
            print(f"J={j} packet and controls verified", flush=True)
        results[str(j)] = result
    if not opts.verify:
        print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
