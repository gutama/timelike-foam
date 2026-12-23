"""Dust in the closed effective spin foam universe, with a big bang and a big crunch.

The geometry is the shell model of effective_cosmology.py without a cosmological
constant. Dust of fixed total mass rests at the frustum centres, so its proper
time is the height of a step (Dittrich, Gielen and Schander, arXiv:2109.00875,
Sec. VI). Its action is -M times that time.

Lengths are in units of the largest edge length l_max of the classical universe,
which fixes 8 pi G M = n_e delta_0. The only quantum parameter is
eps = l_P^2 / l_max^2. See docs/EFFECTIVE_DUST_COSMOLOGY.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .effective_cosmology import (
    Measure,
    RegularSphere,
    _hessian,
    _step_weights,
    _taper,
    _uniform_basis,
    _van_vleck,
    shell,
)

__all__ = [
    "DustEvolution",
    "DustOneLoop",
    "alias_size",
    "alias_speed",
    "continuum_radius",
    "dust_mass",
    "edge_contribution",
    "expansion_speed",
    "lifetime",
    "one_loop_dust",
    "solve_dust",
]

LIGHT = sqrt(8)  # dl/dtau at which the trapezoids become null


def dust_mass(sphere: RegularSphere) -> float:
    """8 pi G M of the universe with l_max = 1."""
    return sphere.edges * sphere.rest_deficit


def _inverse_size(sphere: RegularSphere, v: np.ndarray | float, winding: int = 0) -> np.ndarray:
    """1/l on the continuous-time solution at speed v = dl/dtau."""
    v = np.asarray(v, dtype=float)
    deficit = 2 * pi * (1 - winding) - sphere.valence * np.arccos((8 + v * v) / (24 - v * v))
    return np.asarray(deficit / (sphere.rest_deficit * np.sqrt(1 - v * v / 8)))


def expansion_speed(sphere: RegularSphere, size: float, winding: int = 0) -> float:
    """dl/dtau of the continuous-time solution at edge length ``size``."""
    if not 0 < size <= 1 / float(_inverse_size(sphere, 0.0, winding)):
        raise ValueError("size must lie between zero and the turning point")
    return float(brentq(lambda v: float(_inverse_size(sphere, v, winding)) - 1 / size, 0.0, LIGHT * (1 - 1e-15)))


def alias_size(sphere: RegularSphere, winding: int = -1) -> float:
    """Mean edge length of a step below which the discrete sum has a false solution."""
    if winding >= 0:
        raise ValueError("false solutions have negative winding")
    return 1 / float(_inverse_size(sphere, 0.0, winding))


def alias_speed(sphere: RegularSphere) -> float:
    """dl/dtau of the true solution when the first false one appears.

    The constraint is (deficit - 2 pi k) / sqrt(1 - v^2/8) = energy(l) for any
    matter whose energy depends on l only, so this speed is the same for dust
    and for a cosmological constant.
    """
    return expansion_speed(sphere, alias_size(sphere))


def continuum_radius(sphere: RegularSphere) -> float:
    """Largest radius of the general-relativity universe with the same dust mass."""
    return dust_mass(sphere) / (6 * pi**2)


def _clock(sphere: RegularSphere, points: int = 40001) -> tuple[np.ndarray, np.ndarray]:
    """Edge length and proper time since the big bang on the expanding half."""
    # v = LIGHT cos(x) resolves both the turning point and the light-like start.
    x = np.linspace(0.0, pi / 2, points)
    size = np.zeros(points)
    size[1:] = 1 / _inverse_size(sphere, LIGHT * np.cos(x[1:]))
    v = LIGHT * np.cos((x[1:] + x[:-1]) / 2)
    return size, np.concatenate([[0.0], np.cumsum(np.diff(size) / v)])


def lifetime(sphere: RegularSphere) -> float:
    """Proper time from big bang to big crunch in the limit of short steps."""
    return 2 * float(_clock(sphere)[1][-1])


@dataclass(frozen=True)
class DustEvolution:
    heights: np.ndarray
    lengths: np.ndarray
    action: float
    residual: float

    @property
    def time(self) -> float:
        """Total proper time of the dust, equal to -d(8 pi G S)/d(8 pi G M)."""
        return float(self.heights.sum())


def _gradient(sphere: RegularSphere, x: np.ndarray, ends: tuple[float, float], mass: float) -> tuple[float, np.ndarray]:
    steps = (len(x) + 1) // 2
    lengths = np.concatenate([[ends[0]], x[steps:], [ends[1]]])
    out = shell(sphere, lengths[:-1], lengths[1:], x[:steps], 0.0, 0, mass)
    return float(out.action.sum()), np.concatenate([out.d_h, out.d_l2[:-1] + out.d_l1[1:]])


def _check_branch(lengths: np.ndarray, recollapse: bool) -> None:
    jumps = np.diff(lengths)
    if not recollapse:
        if np.any(jumps <= 0):
            raise ArithmeticError("stationary point is not on the expanding branch")
        return
    # An odd number of steps can put two equal slices across the maximum.
    peak = int(np.argmax(lengths))
    if lengths[peak] <= max(lengths[0], lengths[-1]) or np.any(jumps[:peak] < 0) or np.any(jumps[peak:] > 0):
        raise ArithmeticError("grid does not resolve a single recollapse, try more steps")


def _solve(
    sphere: RegularSphere,
    x: np.ndarray,
    ends: tuple[float, float],
    mass: float,
    basis: np.ndarray,
    *,
    recollapse: bool,
) -> tuple[np.ndarray, float]:
    """Newton with small Hessian eigenvalues damped, as in effective_cosmology."""
    steps = (len(x) + 1) // 2
    jumps = np.diff(np.concatenate([[ends[0]], x[steps:], [ends[1]]]))
    if not (np.all(np.isfinite(x)) and np.all(x > 0) and np.all(jumps**2 < 8 * x[:steps] ** 2)):
        raise ArithmeticError("initial dust trajectory must be finite, positive and timelike")
    grad = basis.T @ _gradient(sphere, x, ends, mass)[1]
    for _ in range(300):
        residual = float(np.abs(grad).max())
        if not isfinite(residual):
            raise ArithmeticError("nonfinite dust gradient")
        if residual < 1e-9 * mass:
            _check_branch(np.concatenate([[ends[0]], x[steps:], [ends[1]]]), recollapse)
            return x, residual
        # The dust term is linear in h, so its Hessian vanishes.
        hessian = _hessian(sphere, x, ends, 0.0, 0)
        if not np.all(np.isfinite(hessian)):
            raise ArithmeticError("nonfinite dust Hessian")
        values, vectors = np.linalg.eigh(basis.T @ hessian @ basis)
        if not np.all(np.isfinite(values)):
            raise ArithmeticError("nonfinite dust curvature eigenvalues")
        modes = vectors.T @ grad
        damping = 0.0 if np.all(values != 0) else 1e-12
        smallest = max(float(np.abs(values).min()), 1e-12)
        for _attempt in range(64):
            y = x - basis @ (vectors @ (modes * values / (values**2 + damping**2)))
            jumps = np.diff(np.concatenate([[ends[0]], y[steps:], [ends[1]]]))
            if np.all(np.isfinite(y)) and np.all(y > 0) and np.all(jumps**2 < 8 * y[:steps] ** 2):
                trial = basis.T @ _gradient(sphere, y, ends, mass)[1]
                if np.linalg.norm(trial) < np.linalg.norm(grad):
                    break
            damping = max(3 * damping, 0.1 * smallest)
            if damping > 1e12:
                raise ArithmeticError(f"no descent step (residual {residual:.2e})")
        else:
            raise ArithmeticError("dust damping iteration limit exceeded")
        x, grad = y, trial
    raise ArithmeticError("no stationary point found")


def solve_dust(sphere: RegularSphere, l0: float, l1: float, steps: int, *, recollapse: bool = False) -> DustEvolution:
    """Classical universe between slices l0 and l1, both at most l_max = 1.

    Without ``recollapse`` it expands from l0 to l1 (l0 = 0 is the big bang).
    With it the universe passes through its largest size in between. All steps
    take the same dust proper time, which is the physical clock here.
    """
    if steps < 1 or not (0 <= l0 <= 1 and 0 < l1 <= 1) or (l1 <= l0 and not recollapse):
        raise ValueError("need steps >= 1 and 0 <= l0 < l1 <= 1, or recollapse")
    if recollapse and steps < 2:
        raise ValueError("a recollapse needs at least two steps")
    size, clock = _clock(sphere)
    t0, t1 = float(np.interp(l0, size, clock)), float(np.interp(l1, size, clock))
    if recollapse:
        t1 = 2 * float(clock[-1]) - t1
    if not t1 > t0:
        raise ValueError("the dust trajectory must have positive duration")
    times = np.linspace(t0, t1, steps + 1)
    inside = np.minimum(times[1:-1], 2 * clock[-1] - times[1:-1])
    x = np.concatenate([np.full(steps, times[1] - times[0]), np.interp(inside, clock, size)])
    mean = (l0 + l1) / 2
    if steps == 1:
        # The one-step height equation is the continuous one at the mean size.
        x = np.array([(l1 - l0) / expansion_speed(sphere, mean)])
    basis = _uniform_basis(steps)
    x, residual = _solve(sphere, x, (l0, l1), dust_mass(sphere), basis, recollapse=recollapse)
    lengths = np.concatenate([[l0], x[steps:], [l1]])
    return DustEvolution(x[:steps], lengths, _gradient(sphere, x, (l0, l1), dust_mass(sphere))[0], residual)


@dataclass(frozen=True)
class DustOneLoop:
    """Equal-step one-loop amplitude at fixed dust mass.

    <T> = time + 1j * eps * correction. ``magnitude`` is |Z| up to a constant that
    does not depend on the slices.
    """

    time: float
    correction: float
    magnitude: float


def one_loop_dust(sphere: RegularSphere, l0: float, l1: float, steps: int, *, recollapse: bool = False) -> DustOneLoop:
    """One-loop amplitude with a common height and the measure |d^2 S/dl1 dl2|^(1/2) per step."""
    base = solve_dust(sphere, l0, l1, steps, recollapse=recollapse)
    basis, ends, logs = _uniform_basis(steps), (l0, l1), []
    delta = 1e-4 * dust_mass(sphere)
    for shift in (-delta, 0.0, delta):
        x = np.concatenate([base.heights, base.lengths[1:-1]])
        x, _ = _solve(sphere, x, ends, dust_mass(sphere) + shift, basis, recollapse=recollapse)
        lengths = np.concatenate([[l0], x[steps:], [l1]])
        eigenvalues = np.linalg.eigvalsh(basis.T @ _hessian(sphere, x, ends, 0.0, 0) @ basis)
        weight = _van_vleck(sphere, lengths[:-1], lengths[1:], x[:steps], 0.0)
        logs.append(float(np.log(weight).sum() - np.log(np.abs(eigenvalues)).sum()) / 2)
    return DustOneLoop(base.time, (logs[2] - logs[0]) / (2 * delta), float(np.exp(logs[1])))


def _recollapse_window(sphere: RegularSphere, start: float, plateau: float) -> tuple[float, float, float, float]:
    """Place the flat part around the two-step saddle, away from both singular limits."""
    peak = float(solve_dust(sphere, start, start, 2, recollapse=True).lengths[1])
    # At middle = 2 - start the mean reaches the turning length and
    # the one-shell stationary height diverges. Exclude that tail.
    left, right = peak - start, 2 - start - peak
    if not (left > 0 and right > 0):
        raise ArithmeticError("no finite isolated two-step recollapse saddle")
    return peak - 0.8 * left, peak - plateau * left, peak + plateau * right, peak + 0.8 * right


def edge_contribution(
    sphere: RegularSphere,
    start: float,
    eps: float,
    *,
    points: int,
    cutoff: float,
    refine: int = 1,
    powers: tuple[float, ...] = (0.0,),
    measure: Measure = "published",
    edge_plateau: float = 0.4,
    saddle_plateau: float = 0.5,
) -> np.ndarray:
    """Two-step amplitudes start -> l -> start through small l and through large l.

    Column 0 integrates a neighbourhood of the zero endpoint. Column 1
    integrates a neighbourhood of the classical recollapse. These windows
    omit the diagonal and do not partition the full amplitude. The plateau
    fractions set where each smooth taper begins, relative to the distance
    to the diagonal or the infinite-height boundary. Row i uses l^powers[i].
    """
    if not (0 < start < 1 and all(isfinite(p) and p > -1 for p in powers)):
        raise ValueError("need 0 < start < 1 and powers > -1")
    if not (0 <= edge_plateau < 0.8 and 0 < saddle_plateau < 0.8):
        raise ValueError("tapers must start inside the integration windows")
    if points < 1:
        raise ValueError("need a positive number of quadrature points")
    lo, left, right, hi = _recollapse_window(sphere, start, saddle_plateau)
    nodes, weights = roots_legendre(points)
    mass, result = dust_mass(sphere), []
    for low, high in ((0.0, 0.8 * start), (lo, hi)):
        middle = low + (high - low) * (nodes + 1) / 2
        z = np.array(
            [_step_weights(sphere, start, float(m), eps, cutoff, refine, measure, 0.0, mass)[0].sum() for m in middle]
        )
        if low == 0:
            window = _taper(middle, edge_plateau * start, high)
        else:
            window = _taper(-middle, -left, -low) * _taper(middle, right, high)
        result.append([((high - low) / 2 * weights * window * middle**p * z * z).sum() for p in powers])
    return np.array(result).T
