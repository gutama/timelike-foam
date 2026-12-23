"""Independent one-step quadratures and lifetime, plus a local saddle check.

Run with PYTHONPATH=src. Only the last check uses the production action derivatives.
"""

import json
from math import atan, ceil, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit

from timelike_foam.effective_cosmology import CELL_600, shell

DATA = Path(__file__).resolve().parents[2] / "examples"
DUST = json.loads((DATA / "effective_dust_cosmology_benchmark.json").read_text())
VAC = json.loads((DATA / "effective_cosmology_benchmark.json").read_text())
D0 = 2 * pi - 10 * atan(1 / sqrt(2))
MASS = 720 * D0


def classical_checks():
    def integrand(x):
        u = sin(x)
        d = 2 * pi - 10 * atan(u / sqrt(2))
        return D0 / sqrt(8) * (d + 5 * sqrt(2) * u / (1 + u**2 / 2)) / d**2

    lifetime = 2 * quad(integrand, 0, pi / 2, epsabs=1e-12, epsrel=1e-12)[0]
    print("Lifetime, relative to GR", lifetime, lifetime * 6 * pi / MASS)
    np.testing.assert_allclose(lifetime * 6 * pi / MASS, DUST["spheres"][-1]["lifetime_over_gr"], rtol=1e-8)
    speed = brentq(lambda v: (2 * pi - 10 * atan(sqrt(0.5 - v**2 / 16))) / sqrt(1 - v**2 / 8) - D0 - 2 * pi, 0, 2.82)
    np.testing.assert_allclose(speed, DUST["spheres"][-1]["onset_speed"], rtol=1e-10)
    print("Critical edge speed", speed)
    vacuum = VAC["expansion_rate_over_gr"][-1]["ratio"]
    dust = next(r["speed_over_gr"] for r in DUST["collapse"] if abs(r["size"] - D0 / (D0 + 2 * pi)) < 1e-10)
    nu2 = (24 * pi**2 / (600 * sqrt(2))) ** (2 / 3)
    relative = speed / sqrt(4 * 720 * (D0 + 2 * pi) / (600 * sqrt(2)) - nu2)
    np.testing.assert_allclose([vacuum, dust], relative, rtol=1e-10)
    print("Critical edge speed relative to GR", relative)


def check_ratio(l1, l2, eps, cutoff, dust, reference):
    # Independent half-angle expression, no shell or step_sum calls.
    def kernel(n):
        b = n * eps / 720
        r = 2 * b / (l1 + l2)
        h = np.hypot(r, (l2 - l1) / sqrt(8))
        v = (l2 - l1) / h
        deficit = 2 * pi - 10 * np.arctan(np.sqrt(0.5 - v * v / 16))
        energy = MASS if dust else 600 * sqrt(2) / 48 * (l1 + l2) * (l1**2 + l2**2)
        action = 720 * b * deficit - 600 * sqrt(3) * (l2**2 - l1**2) * np.arctanh(v / sqrt(24)) - energy * h
        t = np.clip((n / cutoff - 0.4) / 0.6, 1e-12, 1 - 1e-12)
        w = expit(1 / t - 1 / (1 - t)) * np.exp(1j * action / eps)
        # Overall factors cancel within each magnitude ratio.
        return np.stack([w * b / (b * b + (l1**4 + l2**4) / 64) ** 0.75, w * r / h**1.5])

    count = ceil(cutoff)
    sampled = kernel(np.arange(1, count + 1)).sum(axis=1)
    estimates = []
    for order in (12, 20):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        integral = np.zeros(2, dtype=complex)
        for i in range(0, count, 4096):
            grid = np.arange(i, min(i + 4096, count))[:, None] + 0.5 * (1 + nodes)
            integral += (kernel(grid) @ (0.5 * weights)).sum(axis=1)
        estimates.append(abs(sampled / integral))
    print("Dust" if dust else "Lambda", l1, l2, "direct", *estimates, "grid", reference)
    np.testing.assert_allclose(*estimates, rtol=2e-7)
    np.testing.assert_allclose(estimates[-1], reference, rtol=2e-5)


def quadratures():
    for square in (60, 62):
        pair = {r["measure"]: r for r in VAC["size_scan"] if r["l1_squared"] == square and r["eps"] == 20}
        check_ratio(
            sqrt(square),
            sqrt(1.15 * square),
            20,
            max(16000, 30 * pair["published"]["quanta"]),
            False,
            [pair[k]["ratio"] for k in ("published", "height")],
        )
    for size in (0.97, 1.03):
        row = next(
            r
            for r in DUST["onset_scan"]
            if r["l1_over_l2"] == 0.8 and r["eps"] == 1e-5 and r["mean_over_onset"] == size
        )
        l2 = 2 * size * D0 / (D0 + 2 * pi) / 1.8
        check_ratio(
            0.8 * l2,
            l2,
            1e-5,
            max(16000, row["quanta"] * (30 if size < 1 else 8)),
            True,
            [row["ratio_published"], row["ratio_height"]],
        )


def local_estimate(x):
    s = 0.5

    def step(y, h):
        return shell(CELL_600, s, y, h, 0, 0, MASS)

    h = brentq(lambda t: step(x, t).d_h, abs(x - s) / sqrt(8) + 1e-9, 100)
    t = 1e-20
    deriv = step(x, h + 1j * t)
    shh = deriv.d_h.imag / t
    sxh = deriv.d_l2.imag / t
    sxx = step(x + 1j * t, h).d_l2.imag / t
    b = step(x, h).timelike_area
    dbdh = ((x + s) / 2) ** 2 * h / b
    published = b / (b * b + (s**4 + x**4) / 64) ** 0.75 * dbdh
    weights = np.array([published**2, (s + x) / h]) / abs(shh)
    return h, 2 * step(x, h).d_l2, 2 * (sxx - sxh**2 / shh), weights


def endpoint():
    peak = brentq(lambda x: local_estimate(x)[1], 1.1, 1.3)
    np.testing.assert_allclose(peak, DUST["recollapse_peak"], rtol=1e-10)
    h0, slope, _, b0 = local_estimate(0.0)
    h1, _, curvature, b1 = local_estimate(peak)
    print("Peak, heights, Y'(0), Y''(peak)", peak, h0, h1, slope, curvature)
    for p, factorial in enumerate((1, 1, 2)):
        c = factorial * b0 / b1 * sqrt(abs(curvature) / (2 * pi)) / (peak**p * abs(slope) ** (p + 1))
        for index, measure in enumerate(("published", "height")):
            ratios = {
                r["eps"]: r["ratio"] for r in DUST["zero_size_edge"] if r["measure"] == measure and r["power"] == p
            }
            leading = c[index] * 0.15 ** (p + 0.5)
            exponent = np.log2(ratios[0.3] / ratios[0.15])
            print(
                measure,
                p,
                "C, leading at 0.15, observed/leading, slope",
                c[index],
                leading,
                ratios[0.15] / leading,
                exponent,
            )
            np.testing.assert_allclose(ratios[0.15], leading, rtol=0.0013)


if __name__ == "__main__":
    classical_checks()
    quadratures()
    endpoint()
