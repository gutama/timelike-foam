"""Step of the total timelike area when every face carries its own area quantum.

The effective spin foam gives each timelike face an independent area n_i l_P^2.
A homogeneous cosmology keeps only the total N = sum n_i. If the action depends
on the total alone, the sum over the single labels leaves a weight for each N,

    C(N) = sum over integers n_i with sum N of exp(-sum (n_i - N/M)^2 / (2 s^2)),

for M faces whose labels spread by s steps around the homogeneous value. C has
period M in N. Its Fourier component m is the weight of the false solutions whose
mean deficit shift is 2 pi m / M:

- s = 0: all faces are locked together, N is a multiple of M and all m count equally.
- s large: C is constant, N moves in single steps and only multiples of M remain.

See docs/AREA_STEP.md.
"""

from __future__ import annotations

from collections.abc import Callable
from math import log, pi, sqrt

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .adaptive_cosmology import RefinedSphere


def log_label_count(faces: int, spread: float, mean: float) -> float:
    """log C(N) at N = faces * mean, by an exact contour integral over the constraint."""
    if faces < 1 or spread < 0.2:
        raise ValueError("need at least one face and a spread of at least 0.2 steps")
    offset = np.arange(-int(12 * spread + 3), int(12 * spread + 4)) - (mean - np.floor(mean))

    def tilted(tilt: float) -> tuple[np.ndarray, float]:
        exponent = -(offset**2) / (2 * spread**2) + tilt * offset
        peak = float(exponent.max())
        chance = np.exp(exponent - peak)
        norm = float(chance.sum())
        return chance / norm, peak + log(norm)

    # Shift the contour so that the mean label is exact. The drift grows with the tilt.
    reach = 2 / spread**2
    tilt = brentq(lambda y: float(tilted(y)[0] @ offset), -reach, reach, xtol=1e-14, rtol=1e-14)
    chance, height = tilted(tilt)
    variance = float(chance @ offset**2)
    width = min(pi, 14 / sqrt(faces * variance))
    angle = np.linspace(-width, width, 2001)
    values = ((chance @ np.exp(1j * np.outer(offset, angle))) ** faces).real
    integral = (values.sum() - (values[0] + values[-1]) / 2) * (angle[1] - angle[0])
    return float(faces * height + log(integral / (2 * pi)))


def label_weight(faces: int, spread: float) -> Callable[[np.ndarray], np.ndarray]:
    """C(N) divided by its mean over one period, as a function of N. ``spread`` 0 locks all faces."""
    if faces < 1:
        raise ValueError("need at least one face")
    if spread == 0:
        return lambda total: np.where(np.asarray(total) % faces == 0, float(faces), 0.0)
    # C is even and periodic in the mean label, so half a period is enough.
    # At small spread the peak at zero is as narrow as a few labels, so the nodes cluster there.
    nodes = np.unique(np.r_[0.0, np.geomspace(0.1 / faces, 0.5, 200), np.linspace(0, 0.5, 129)[1:]])
    values = np.array([log_label_count(faces, spread, x) for x in nodes])
    curve = CubicSpline(nodes, values - values.max(), bc_type="clamped")

    def shape(total: np.ndarray) -> np.ndarray:
        part = np.asarray(total, dtype=float) / faces % 1.0
        return np.asarray(np.exp(curve(np.minimum(part, 1 - part))))

    mean = float(shape(np.arange(faces)).mean())
    return lambda total: shape(total) / mean


def sector_weight(faces: int, spread: float, winding: int) -> float:
    """Weight of the sector with mean deficit shift 2 pi winding / faces, relative to winding 0."""
    total = np.arange(faces)
    return float(label_weight(faces, spread)(total) @ np.cos(2 * pi * winding * total / faces)) / faces


def spread_needed(faces: int, change: float = 0.1) -> float:
    """Spread, in area steps, above which C(N) varies by less than about ``change`` around its mean.

    Uses C(N) ~ exp(2 M exp(-2 pi^2 s^2) cos(2 pi N/M)), valid for large M and s above about 0.5.
    """
    if faces < 1 or not 0 < change < 1:
        raise ValueError("need at least one face and 0 < change < 1")
    return sqrt(log(2 * faces / change) / (2 * pi**2))


def uniform_winding_misfit(sphere: RefinedSphere, q: float) -> float:
    """Squared length of a unit winding on every face, off the direction in which the faces grow.

    Trapezoids over unequal edges change at different rates with q. The part of the
    winding across that direction costs a factor exp(-2 pi^2 s^2 * misfit). It is zero when all edges are equal.
    """
    rate = sphere.edge_length / np.sqrt(q + sphere.edge_length**2 / 4)
    return float(sphere.edges - (sphere.edge_count @ rate) ** 2 / (sphere.edge_count @ rate**2))
