"""One-loop derivation of the O(1/J) neighbor tilt on Δ₃.

The amplitude of ``delta3_orientations.py`` is an integral whose exponent is
exactly linear in the internal spin s and in the boundary offsets n,

    Z_s = (2s+1)^3 ∫ dμ(x) dn exp[J S(x) + (s-J) G(x) + n·B(x) - λ²n²/(2J)].

Hence T = J ln|Z_{J+4}/Z_{J-4}| tends to 8 Re(3 + g). Here 3 comes from the
three coherent resolutions of the hinge leg and g/J is the one-loop mean of
G - G(x₀). See docs/DELTA3_TILT.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import delta3_orientations as o
else:
    import delta3_orientations as o

p, d, base = o.p, o.d, o.base
LEDGER = Path(__file__).with_suffix(".json")
# Critical rotation used by the (self-dual, anti-self-dual) factor.
BRANCH = ((0, 1), (1, 0), (0, 0), (1, 1))
SPAN = 8  # distance between the two neighbors s = J ± 4
MEASURE = 3  # d ln (2s+1)^3 / d ln s at large s
NX = base.NVAR
# A shared frame rotation acts on both sides and both chiralities. Fixing the
# self-dual group element of local node 3 in every cell removes it exactly,
# with constant Haar Jacobian.
GAUGE = {24 * v + 3 * (3 - 1) + k for v in range(3) for k in range(3)}
FREE = np.array([i for i in range(NX + 3) if i not in GAUGE])


def outer_sym(eye, vec):
    """δ_ij v_k + δ_ik v_j + δ_jk v_i for spinor-valued v."""
    t = np.einsum("ij,k...->ijk...", eye, vec)
    return t + np.moveaxis(t, 2, 1) + np.moveaxis(t, 2, 0)


def leg(cell, n, charts, a, b, group, start):
    """Derivatives up to third order of X exp(t·τ)|ξ(u,v)⟩ in its own variables.

    Returns global variable indices and [value, first, second, third].
    """
    value = base.spinor(n[a, b])
    ray = [value, np.zeros((0, 2)), np.zeros((0, 0, 2)), np.zeros((0, 0, 0, 2))]
    index = []
    if a >= 3:
        rim, opposite = cell[7 - a], cell[b]
        value = charts[rim, opposite]
        tangents = np.array([base.dual(value), 1j * base.dual(value)])
        if a == 3:
            value = base.dual(value)
            tangents = np.array([base.dual(t) for t in tangents])
        i = 72 + 8 * (rim - 3) + 2 * min(opposite, 3)
        index = [i, i + 1]
        # (ξ + (u+iv)Jξ)/sqrt(1+u²+v²) to third order
        eye = np.eye(2)
        ray = [value, tangents, -np.einsum("ij,k->ijk", eye, value)]
        ray.append(-outer_sym(eye, tangents))
    r = len(index)
    if a:
        index += [start + 3 * (a - 1) + k for k in range(3)]
    size = len(index)
    f1, f2, f3 = [np.zeros((size,) * k + (2,), complex) for k in (1, 2, 3)]
    f1[:r], f2[:r, :r], f3[:r, :r, :r] = ray[1:]
    if a:
        tau, eye = base.TAU, np.eye(3)
        g = slice(r, None)
        f1[g] = tau @ value
        f2[g, g] = -np.einsum("ij,k->ijk", eye, value) / 4
        f3[g, g, g] = -outer_sym(eye, tau @ value) / 12
        # mixed blocks: E^(k) acting on the ray derivatives
        m = np.einsum("kxy,iy->ikx", tau, ray[1])
        f2[:r, g], f2[g, :r] = m, m.swapaxes(0, 1)
        m = np.einsum("kxy,ijy->ijkx", tau, ray[2])
        f3[:r, :r, g], f3[:r, g, :r] = m, m.swapaxes(1, 2)
        f3[g, :r, :r] = np.moveaxis(m, 2, 0)
        m = -np.einsum("kl,ix->iklx", eye, ray[1]) / 4
        f3[:r, g, g] = m
        f3[g, :r, g], f3[g, g, :r] = m.swapaxes(0, 1), np.moveaxis(m, 0, 2)
    return index, [t @ group.T for t in (value, f1, f2, f3)]


def symmetrize(t):
    return t + np.moveaxis(t, 2, 0) + np.moveaxis(t, 2, 1)


def log_bracket(left, right):
    """Gradient, Hessian and third derivative of ln[left, right]."""
    (ia, x), (ib, y) = left, right
    # Two legs of one wedge have disjoint variables.
    na, size = len(ia), len(ia) + len(ib)
    eps = np.array([[0, 1], [-1, 0]])
    z = x[0] @ eps @ y[0]
    A, B = slice(None, na), slice(na, None)

    def br(i, k):
        return np.tensordot(x[i] @ eps, y[k], axes=(-1, -1)) / z

    z1 = np.concatenate((br(1, 0), br(0, 1)))
    z2 = np.zeros((size, size), complex)
    z2[A, A], z2[B, B], z2[A, B] = br(2, 0), br(0, 2), br(1, 1)
    z2[B, A] = z2[A, B].T
    z3 = np.zeros((size,) * 3, complex)
    z3[A, A, A], z3[B, B, B] = br(3, 0), br(0, 3)
    t = z3[A, A, B] = br(2, 1)
    z3[A, B, A], z3[B, A, A] = t.swapaxes(1, 2), np.moveaxis(t, 2, 0)
    t = z3[A, B, B] = br(1, 2)
    z3[B, A, B], z3[B, B, A] = t.swapaxes(0, 1), np.moveaxis(t, 0, 2)
    h = z2 - np.multiply.outer(z1, z1)
    third = z3 - symmetrize(np.multiply.outer(z2, z1))
    third = third + 2 * np.einsum("i,j,k->ijk", z1, z1, z1)
    return np.array(ia + ib), z1, h, third


def cell_jets(v, vertex, charts):
    """Wedge jets of one cell, by chirality and critical rotation."""
    n, faces, groups, _ = vertex
    out = {}
    for chirality, sign in enumerate((1, -1)):
        power = 1 + sign * base.GAMMA
        start = 24 * v + 12 * chirality
        for sol in (0, 1):
            g, rows = groups[sol], []
            for (a, b), (f, area, _) in zip(base.PAIRS, faces, strict=True):
                jet = log_bracket(
                    leg(base.CELLS[v], n, charts, a, b, g[a], start),
                    leg(base.CELLS[v], n, charts, b, a, g[b], start),
                )
                rows.append(
                    (
                        power * area / base.CENTRAL_AREA,
                        power * (f == base.HINGE),
                        power * p.SHIFT.get((a, b), 0),
                        jet,
                    )
                )
            out[chirality, sol] = rows
    return out


def shape_jets(rim):
    edges = base.lengths(rim)
    vertices = [base.solve_vertex(c, edges) for c in base.CELLS]
    charts = base.shared_charts(vertices)
    return [cell_jets(v, vertex, charts) for v, vertex in enumerate(vertices)]


def one_loop(jets, triple, precision=p.PRECISION):
    """Return (mean, variance) of J(G - G₀) and J(G - G₀)² at leading order.

    Variables are z = (x, ν) with n = Jν, action Φ(x, ν) = S + ν·B - λ²ν²/2 and
    source G. With C = (-Φ'')⁻¹, the mean is ½ tr(C G'') + ½ C_kl Φ_jkl C_ji G_i.
    The measure adds nothing as its log is stationary in these coordinates.
    """
    size = NX + 3
    grad, g1 = np.zeros((2, size), complex)
    hess, g2 = np.zeros((2, size, size), complex)
    wedges = []
    for v, orientation in enumerate(triple):
        nu = NX + v
        for chirality, sol in enumerate(BRANCH[orientation]):
            for weight, hinge, shift, (idx, w1, w2, w3) in jets[v][chirality, sol]:
                sub = np.ix_(idx, idx)
                grad[idx] += weight * w1
                hess[sub] += weight * w2
                g1[idx] += hinge * w1
                g2[sub] += hinge * w2
                hess[idx, nu] += shift * w1
                hess[nu, idx] += shift * w1
                wedges.append((weight, shift, nu, idx, w2, w3))
        hess[nu, nu] -= precision**2
    if abs(grad).max() > 1e-10:
        raise ArithmeticError("Not a critical point")
    sub = np.ix_(FREE, FREE)
    if np.linalg.eigvalsh(hess[sub].real)[-1] >= 0:
        raise ArithmeticError("Unstable gauge-fixed Gaussian")
    c = np.zeros_like(hess)
    c[sub] = np.linalg.inv(-hess[sub])
    drift = c @ g1  # first-order motion of the complex critical point
    cubic = 0j
    for weight, shift, nu, idx, w2, w3 in wedges:
        local = c[np.ix_(idx, idx)]
        cubic += weight * np.einsum("jkl,j,kl", w3, drift[idx], local)
        if shift:
            cubic += shift * drift[nu] * np.sum(w2 * local)
            cubic += 2 * shift * (drift[idx] @ w2 @ c[idx, nu])
    mean = (np.sum(g2 * c) + cubic) / 2
    return mean, g1 @ drift


def tilt(jets, triple, precision=p.PRECISION):
    """Limit of J ln|Z_{J+4}/Z_{J-4}|."""
    return SPAN * (MEASURE + one_loop(jets, triple, precision)[0].real)


# --- comparison with the finite-spin data ------------------------------------


def measured_tilts(j, name):
    """J ln|R+/R-| of all 64 triples from the committed orientation ledger."""
    ledger = json.loads(o.LEDGER.read_text())["spins"][str(j)]
    rows = np.array(ledger["shapes"][name]["orientations"])
    lower, upper = abs(rows[:, 1] + 1j * rows[:, 2]), abs(rows[:, 3] + 1j * rows[:, 4])
    return j * np.log(upper / lower)


def prediction():
    out = {}
    for name, rim in d.SHAPES.items():
        jets = shape_jets(rim)
        mean, variance = one_loop(jets, (0, 0, 0))
        out[name] = {
            "gravitational_mean": d.complex_pair(mean),
            "gravitational_variance": d.complex_pair(variance),
            "tilt": [float(tilt(jets, t)) for t in o.TRIPLES],
        }
    return out


SCAN_SPINS = (28, 56, 84, 112)
SCAN_PRECISIONS = (1.25, 2.0, 2.5, 3.0)


def wide_offsets(j):
    """Offsets up to 2 sqrt(J), wide enough for the broader packets."""
    radius = int(np.ceil(2 * np.sqrt(j)))
    return np.arange(-radius, radius + 1)


def packet_scan(j, jobs=1):
    """Measured tilts for several packet widths, and spectra at the split edges."""
    chiral = o.chiral_matrices(j, jobs, ns=wide_offsets(j))
    result = {"edges": edge_weights(j, chiral[j]), "tilt": {}}
    v = {s: o.oriented(j, s, *chiral.pop(s), jobs) for s in o.internal_spins(j)}
    for lam in SCAN_PRECISIONS:
        w = o.packets(j, ns=wide_offsets(j), precision=lam)
        sums = [np.einsum("onr,onrij->orij", w, v[s]) for s in o.internal_spins(j)]
        row = {}
        for name, rim in d.SHAPES.items():
            idx = [o.RIM_INDEX[r] for r in rim]
            z = [abs(o.triple_traces([m[:, r] for r in idx])) for m in sums]
            row[name] = (j * np.log(z[2] / z[0])).ravel().tolist()
        result["tilt"][str(lam)] = row
    return result


def edge_weights(j, pair):
    """Single-cell chiral spectrum at frequencies 0 and π relative to its peak.

    The orientation split cuts the spectrum at these two frequencies. The
    cell is closed with its own coherent rays at s = J.
    """
    ns, out = wide_offsets(j), {}
    window = np.cos(np.pi * ns / (2 * (ns[-1] + 1))) ** 2
    for g, label, mat in zip(
        (3, 1), ("self-dual", "anti-self-dual"), pair, strict=True
    ):
        a = g * j // 4
        for r, cell in enumerate(("L", "U")):
            normals = base.data(base.CELLS[0], base.lengths([p.RIMS[r]] * 3))[0]
            left, right = [p.packet(i, *p.links(a, a, a, a), normals) for i in (0, 1)]
            signal = window * np.einsum("npq,p,q->n", mat[:, r], left, right)
            peak = g * p.geometry(p.RIMS[r])[0].real / 2
            freq = np.array([0, np.pi, peak])
            low, high, top = abs(np.exp(-1j * np.outer(freq, ns)) @ signal)
            out[f"{label} {cell}"] = [float(low / top), float(high / top)]
    return out


def edge_model(j):
    """Gaussian estimate of the same weights, with both saddles in phase."""
    out = {}
    for chirality, label in enumerate(("self-dual", "anti-self-dual")):
        for cell, rim in zip(("L", "U"), p.RIMS, strict=True):
            k = slice(12 * chirality, 12 * chirality + 12)
            hess, source = np.zeros((NX, NX), complex), np.zeros(NX, complex)
            for weight, _, shift, (idx, w1, w2, _) in shape_jets([rim] * 3)[0][
                chirality, 0
            ]:
                hess[np.ix_(idx, idx)] += weight * w2
                source[idx] += shift * w1
            kappa = source[k] @ np.linalg.solve(hess[k, k], source[k])
            peak = (3, 1)[chirality] * p.geometry(rim)[0].real / 2
            gaps = np.array([peak, np.pi - peak])
            weight = 2 * np.exp(-j * gaps**2 * (1 / kappa).real / 2)
            out[f"{label} {cell}"] = weight.tolist()
    return out


def summary(ledger):
    """Markdown tables of docs/DELTA3_TILT.md."""
    lines = ["| Shape | derived limit, median (range) | 84 | 112 | 140 | 168 | 196 |"]
    lines.append("| --- | ---: " + "| ---: " * 5 + "|")
    for name, row in ledger["prediction"].items():
        t = np.array(row["tilt"])
        cells = [np.median(measured_tilts(j, name)) for j in (84, 112, 140, 168, 196)]
        lines.append(
            f"| {name} | {np.median(t):.2f} ({t.min():.2f} to {t.max():.2f}) | "
            + " | ".join(f"{c:.2f}" for c in cells)
            + " |"
        )
    lines += ["", "| Shape | λ | derived | " + " | ".join(ledger["scan"]) + " |"]
    lines.append("| --- | ---: | ---: " + "| ---: " * len(ledger["scan"]) + "|")
    for name in ("UUU", "LLL"):
        jets = shape_jets(d.SHAPES[name])
        for lam in SCAN_PRECISIONS:
            t = np.array([tilt(jets, x, lam) for x in o.TRIPLES])
            cells = [
                int(j) * np.median(np.array(row["tilt"][str(lam)][name]) - t)
                for j, row in ledger["scan"].items()
            ]
            lines.append(
                f"| {name} | {lam} | {np.median(t):.2f} | "
                + " | ".join(f"{c:.0f}" for c in cells)
                + " |"
            )
    lines += ["", "| J | factor | at 0, model | at π, model |"]
    lines.append("| ---: | --- | ---: | ---: |")
    for j, row in ledger["scan"].items():
        model = edge_model(int(j))
        for key, (low, high) in row["edges"].items():
            a, b = model[key]
            lines.append(f"| {j} | {key} | {low:.4f}, {a:.4f} | {high:.4f}, {b:.4f} |")
    return "\n".join(lines)


def compact(ledger):
    """JSON with short number lists on one line."""
    return o.compact(json.dumps(ledger, indent=2, allow_nan=False)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=int, choices=SCAN_SPINS, action="append")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--summary", action="store_true", help="print the doc tables")
    opts = parser.parse_args()
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"scan": {}}
    if opts.summary:
        print(summary(ledger))
        return
    scan = dict(ledger["scan"])
    for j in opts.scan or ():
        scan[str(j)] = packet_scan(j, opts.jobs)
    ordered = {str(j): scan[str(j)] for j in SCAN_SPINS if str(j) in scan}
    LEDGER.write_text(compact({"prediction": prediction(), "scan": ordered}))
    print(f"wrote {LEDGER.name} with scans at J = {', '.join(ordered)}")


if __name__ == "__main__":
    main()
