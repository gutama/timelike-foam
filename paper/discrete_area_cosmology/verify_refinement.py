"""Compare the two collective area spacings at identical, admissible dust boundaries."""

import argparse
import itertools
import json
from math import asin, ceil, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from timelike_foam.adaptive_cosmology import (
    deficit_shift,
    dust_step_sum,
    energy,
    evolve,
    q_from_energy,
    refined_sphere,
    rest_energy,
    speed,
    step_action,
    timelike_area,
)

F = 6 * pi**2
HERE = Path(__file__).resolve().parent
FILE = HERE / "refinement_checks.json"
BENCHMARK = json.loads((HERE.parents[1] / "examples/adaptive_cosmology_benchmark.json").read_text())
# Pairs of opposing faces, with the same edge ordering as the six columns of sides.
FACES = ((2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1))


def taper(t):
    t = np.clip(t, 1e-12, 1 - 1e-12)
    return expit(1 / t - 1 / (1 - t))


def integrate(s, a, b, eps, cap, order):
    """Integrate directly in y = sqrt(Q - Qmin), bypassing the area inversion and discrete grid."""
    da = b - a
    lines = s.edge_length * s.edge_count

    def area(y):
        return da * (a + b) / 2 * (np.sqrt(y * y + s.q_min + s.edge_length**2 / 4) @ lines)

    stop = brentq(lambda y: area(y) - cap, 0, 2 * cap / (da * (a + b) / 2 * lines.sum()))
    # Logarithmic panels resolve the fast phase variation near the lower boundary.
    walls = np.r_[0, np.geomspace(stop / 2048, stop, 13)]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    sums = np.zeros(2, dtype=complex)
    for lo, hi in itertools.pairwise(walls):
        trial = np.linspace(lo, hi, 33)
        phase = step_action(s, a, b, s.q_min + trial**2, mass=F)
        panels = max(3, int(np.ceil(32 * np.max(abs(np.diff(phase))) / (2 * pi * eps))))
        width = (hi - lo) / panels
        y = lo + width * (np.arange(panels)[:, None] + 0.5 * (1 + nodes))
        for idx in range(0, panels, 80):
            z = y[idx : idx + 80].ravel()
            q = z * z + s.q_min
            t = np.sqrt(q[:, None] + s.circumradius**2)
            tau = da * (t @ s.share)
            jac = da * z * ((1 / t) @ s.share)
            area_values = (b * b - a * a) / 2 * (np.sqrt(q[:, None] + s.edge_length**2 / 4) @ lines)
            f = (
                np.sqrt((a + b) / tau)
                * jac
                * taper((area_values / cap - 0.4) / 0.6)
                * np.exp(1j * step_action(s, a, b, q, mass=F) / eps)
            )
            g = taper((s.mean_edge * da / tau - 0.45) / 0.05)
            sums += 0.5 * width * (np.stack((f, f * g)).reshape(2, -1, order) @ weights).sum(axis=1)
    return sums


def speed_curves():
    """Check the exact correspondence between dust and vacuum at equal source."""
    x = np.geomspace(0.03, 0.8, 151)
    dust = evolve(x, matter="dust", limit=0.5)
    vacuum = evolve(np.sqrt(3 / x), matter="lambda", limit=0.5)
    fixed = evolve(x, matter="dust")
    np.testing.assert_array_equal([p.level for p in dust], [p.level for p in vacuum])
    np.testing.assert_allclose([p.ratio for p in dust], [p.ratio for p in vacuum], rtol=1e-9)
    return [
        {"x": round(p.size, 10), "level": p.level, "adaptive": round(p.ratio, 9), "fixed": round(f.ratio, 9)}
        for p, f in zip(dust, fixed, strict=True)
    ]


def split_clock(limit, order):
    """Split at each switch, with the analytic GR clock in the denominator."""

    def primitive(x):
        return asin(sqrt(x)) - sqrt(x * (1 - x))

    lo, hi = 0.03, 0.5
    switches = [r["dust_size"] for r in BENCHMARK["switches"] if r["limit"] == limit and lo < r["dust_size"] < hi]
    cuts = [lo, *sorted(switches), hi]
    t = 0
    nodes, w = np.polynomial.legendre.leggauss(order)
    for a, b in itertools.pairwise(cuts):
        paths = evolve((a + b + nodes * (b - a)) * 0.5, matter="dust", limit=limit)
        t += (w @ np.array([1 / p.speed for p in paths])) * (b - a) / 2
    return float(t / (primitive(hi) - primitive(lo)))


def sector_check(s, x):
    """Check limiting dihedral signs and bracket every allowed positive winding at x."""
    i, j = np.array(FACES).T
    tilt = s.face_distance / np.sqrt(s.q_min + s.circumradius[:, None] ** 2)
    cosine = -(s.cosine - tilt[:, i] * tilt[:, j]) / np.sqrt((1 - tilt[:, i] ** 2) * (1 - tilt[:, j] ** 2))
    shortest = s.sides == s.edge_length.min()
    np.testing.assert_allclose(cosine[shortest], 1, rtol=0, atol=1e-12)
    if np.max(abs(tilt)) >= 0.81:
        raise ArithmeticError("face tilt outside the checked range")
    n = ceil(s.edges / 720) - 1
    delta = deficit_shift(s, "trapezoid")
    ordinary = q_from_energy(s, F / x)

    def gap(q, k):
        return float(energy(s, q, -k * delta)[0]) - F / x

    # The smallest edge has positive weight. Check both signs at finite Q.
    low = s.q_min + np.exp(-30)
    speeds = []
    for k in range(1, n + 1):
        if not gap(low, k) > 0 > gap(ordinary, k):
            raise ArithmeticError(f"missing bracket on level {s.level} for k={k}")
        q = brentq(gap, low, ordinary, args=(k,), xtol=1e-18, rtol=1e-14)
        speeds.append(float(speed(s, q)) * s.mean_edge)
    if not np.all(np.diff(speeds) > 0):
        raise ArithmeticError("unordered positive sector roots")
    # At and above the next winding, all shifted deficits are nonpositive.
    if gap(low, n + 1) >= 0:
        raise ArithmeticError("unexpected sign at the null limit")
    return {
        "level": s.level,
        "shortest_edges": int(s.edge_count[0]),
        "max_tilt": float(np.max(abs(tilt))),
        "positive_sectors": n,
        "first_four_speeds": speeds[:4],
        "rest_dust_size": F / rest_energy(s),
        "slow_onset_total": F / rest_energy(s, 2 * pi),
        "slow_onset_scaled": F / rest_energy(s, delta),
    }


def matched(x, eps_values):
    """Compare both spacings at the same physical area cutoff, with and without the speed taper."""
    a, b = 8 * x / 9, 10 * x / 9
    path = evolve([a, x, b], matter="dust", limit=0.5)
    np.testing.assert_array_equal([p.level for p in path], [3, 3, 3])
    s = refined_sphere(3)
    q = q_from_energy(s, F / x)
    area = float(timelike_area(s, a, b, q))
    shift = deficit_shift(s, "trapezoid")
    slow = float(speed(s, q_from_energy(s, F / x, shift))) * s.mean_edge
    rows = []
    for eps in eps_values:
        results = []
        for cut in (8, 12):
            cap = area * cut
            direct = integrate(s, a, b, eps, cap, 12)
            fine = integrate(s, a, b, eps, cap, 20)
            np.testing.assert_allclose(direct, fine, rtol=1e-7, atol=0)
            ratios = {}
            # A separate scaled-spacing check uses smaller eps so all spatial edges exceed one Planck length.
            spacings = {"trapezoid": s.edges / 720}
            if eps >= 0.0005:
                spacings["total"] = 1
            for label, g in spacings.items():
                amps = np.array(
                    [
                        dust_step_sum(s, a, b, eps, label, cutoff=cap / (eps * g), window=w)
                        for w in (None, (0.45 / s.mean_edge, 0.50 / s.mean_edge))
                    ]
                )
                ratios[label] = abs(amps / fine)
            results.append(ratios)
        for label in results[0]:
            np.testing.assert_allclose(results[0][label], results[1][label], rtol=1e-6, atol=0)
        rows.append(
            {
                "eps": eps,
                **{
                    f"{key}_{name}": float(val[i])
                    for key, val in results[0].items()
                    for i, name in enumerate(("all", "tapered"))
                },
            }
        )
    return {
        "mean": x,
        "start": a,
        "end": b,
        "area": area,
        "shortest_initial": a * float(s.edge_length.min()),
        "ordinary": float(speed(s, q)) * s.mean_edge,
        "slow": slow,
        "ratios": rows,
    }


def build():
    clock_rows = []
    for limit in (None, 1.0, 0.5):
        values = [split_clock(limit, n) for n in (32, 64)]
        np.testing.assert_allclose(*values, rtol=1e-10)
        clock_rows.append({"limit": limit, "ratio": values[-1]})
    x = 0.08
    return {
        "clock": clock_rows,
        "sectors": [sector_check(refined_sphere(j), x) for j in range(4)],
        "matched": matched(x, [0.002, 0.001, 0.0005, 0.00002]),
        "curves": speed_curves(),
    }


def compare(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError("ledger fields differ")
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        for i, j in zip(a, b, strict=True):
            compare(i, j)
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=1e-11)
    elif a != b:
        raise AssertionError(f"ledger mismatch {a} != {b}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the refinement ledger")
    args = parser.parse_args()
    data = build()
    if args.write:
        FILE.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
        print("Wrote", FILE)
    else:
        compare(data, json.loads(FILE.read_text()))
        print("Refinement tests passed")
