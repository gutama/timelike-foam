"""Effective spin foam of a closed universe with a cosmological constant.

Space is a regular triangulated three-sphere (5-, 16- or 600-cell) with one
edge length l. A time step is a layer of equal four-dimensional frusta of
height h between edge lengths l1 and l2. This is the shell model of Dittrich,
Gielen and Schander (arXiv:2109.00875) and Dittrich and Padua-Arguelles
(arXiv:2306.06012), here with any number of steps.

Lengths are in units of Lambda^(-1/2). The only quantum parameter is
eps = l_P^2 Lambda with l_P^2 = 8 pi G hbar, and amplitudes are exp(i S / eps).
See docs/EFFECTIVE_COSMOLOGY.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, acosh, ceil, cosh, isfinite, pi, sqrt
from typing import Any, Literal, NamedTuple

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

__all__ = [
    "CELL_5",
    "CELL_16",
    "CELL_600",
    "Evolution",
    "Measure",
    "RegularSphere",
    "StepSum",
    "VolumeOneLoop",
    "alias_threshold",
    "compose_steps",
    "continuum_volume",
    "expansion_rate_ratio",
    "one_loop_volume",
    "shell",
    "slice_shift_action",
    "solve_evolution",
    "static_length_square",
    "step_sum",
    "uniform_two_step_volume",
]

_TINY = 1e-30
Measure = Literal["published", "height"]


@dataclass(frozen=True)
class RegularSphere:
    """A regular triangulation of S^3 with all edges equal."""

    name: str
    tetrahedra: int
    triangles: int
    edges: int

    @property
    def valence(self) -> int:
        """Tetrahedra around each edge."""
        return 6 * self.tetrahedra // self.edges

    @property
    def rest_deficit(self) -> float:
        """Deficit at an edge worldsheet of a static universe."""
        return 2 * pi - self.valence * acos(1 / 3)

    @property
    def scale_ratio_square(self) -> float:
        """l^2/a^2 when the three-volume equals that of a round sphere of radius a."""
        return (2 * pi**2 * 12 / (self.tetrahedra * sqrt(2))) ** (2 / 3)


CELL_5 = RegularSphere("5-cell", 5, 10, 10)
CELL_16 = RegularSphere("16-cell", 16, 32, 24)
CELL_600 = RegularSphere("600-cell", 600, 1200, 720)


class Shell(NamedTuple):
    action: Any
    d_l1: Any
    d_l2: Any
    d_h: Any
    timelike_area: Any
    volume: Any


def shell(
    sphere: RegularSphere, l1: Any, l2: Any, h: Any, lam: float = 1.0, winding: int = 0, mass: float = 0.0
) -> Shell:
    """Lorentzian Regge action 8 pi G S of one step and its first derivatives.

    Valid while the trapezoids are timelike, (l2 - l1)^2 < 8 h^2, which is where
    the light cones are regular. ``timelike_area`` is the area of one trapezoid.
    ``mass`` is 8 pi G times the mass of dust at rest at the frustum centres, whose
    proper time in the step is h. ``winding`` = k replaces the bulk deficit by deficit - 2 pi k. The derivatives
    use the Schlaefli identity and accept complex arguments.
    """
    d, s = l2 - l1, l1 + l2
    r = np.sqrt(h * h - d * d / 8)
    area = s * r / 2
    deficit = 2 * pi * (1 - winding) - sphere.valence * np.arccos((8 * h * h + d * d) / (24 * h * h - d * d))
    boost = np.arcsinh(d / np.sqrt(24 * h * h - d * d))
    squares = l1 * l1 + l2 * l2
    c = lam * sphere.tetrahedra * sqrt(2) / 48
    ne, nt = sphere.edges, sphere.triangles
    return Shell(
        ne * area * deficit - nt * sqrt(3) / 2 * (l2 * l2 - l1 * l1) * boost - c * s * squares * h - mass * h,
        ne * deficit * (r + s * d / (8 * r)) / 2 + nt * sqrt(3) * l1 * boost - c * h * (squares + 2 * l1 * s),
        ne * deficit * (r - s * d / (8 * r)) / 2 - nt * sqrt(3) * l2 * boost - c * h * (squares + 2 * l2 * s),
        ne * deficit * s * h / (2 * r) - c * s * squares - mass,
        area,
        sphere.tetrahedra * sqrt(2) / 48 * s * squares * h,
    )


def _length_square(sphere: RegularSphere, v: Any, winding: int = 0) -> Any:
    """Lambda l^2 on a classical trajectory moving at v = dl/dtau (continuous time)."""
    deficit = 2 * pi * (1 - winding) - sphere.valence * np.arccos((8 + v * v) / (24 - v * v))
    return 12 * sphere.edges * deficit / (sqrt(2) * sphere.tetrahedra * np.sqrt(1 - v * v / 8))


def static_length_square(sphere: RegularSphere, winding: int = 0) -> float:
    """Lambda l^2 at the turning point; winding 0 is the de Sitter neck."""
    return float(_length_square(sphere, 0.0, winding))


def expansion_rate_ratio(sphere: RegularSphere, size: float) -> float:
    """Expansion rate over the general-relativity rate at l = size * l_neck.

    Measures how well the fixed spatial triangulation follows the continuum in
    the limit of short time steps, with round spheres of equal three-volume.
    """
    square = size**2 * static_length_square(sphere)
    v = float(brentq(lambda u: float(_length_square(sphere, u)) - square, 0.0, sqrt(8) * (1 - 1e-13)))
    return v / sqrt(square / 3 - sphere.scale_ratio_square)


def alias_threshold(sphere: RegularSphere, gap: float = 1.0) -> float:
    """Threshold in Lambda (l1^2 + l2^2)/2 for a finite step with unequal ends.

    This becomes Lambda l^2 in the short-step limit.
    ``gap`` is the step of the total timelike area sum_t a_t in units of l_P^2.
    Summing over the spectrum is the same as integrating with every deficit
    taken modulo 2 pi / gap. The result does not contain l_P.
    """
    if not isfinite(gap) or gap <= 0:
        raise ValueError("the area gap must be finite and positive")
    return static_length_square(sphere) * (1 + 2 * pi / (gap * sphere.rest_deficit))


def continuum_volume(sphere: RegularSphere, l0: float, l1: float, bounce: bool = False) -> float:
    """Lambda^2 times the four-volume of de Sitter space between the matching round slices."""
    root = sqrt(3)
    nu = sqrt(sphere.scale_ratio_square)

    def from_neck(length: float) -> float:
        end = root * acosh(length / nu / root)
        return 2 * pi**2 * float(quad(lambda t: (root * cosh(t / root)) ** 3, 0, end)[0])

    return from_neck(l1) + (from_neck(l0) if bounce else -from_neck(l0))


@dataclass(frozen=True)
class Evolution:
    """A stationary point of the K-step action between fixed edge lengths."""

    heights: np.ndarray
    lengths: np.ndarray
    action: float
    volume: float
    timelike_area: float  # total over all trapezoids and steps
    residual: float
    lam: float = 1.0
    winding: int = 0

    @property
    def steps(self) -> int:
        return len(self.heights)


def _trajectory(
    sphere: RegularSphere, l0: float, l1: float, steps: int, bounce: bool, winding: int, lam: float
) -> np.ndarray:
    """Exact one-step height, or a continuous-time seed for several steps."""

    def speed(square: float) -> float:
        def gap(v: float) -> float:
            return float(_length_square(sphere, v, winding)) - lam * square

        return float(brentq(gap, 0.0, sqrt(8) * (1 - 1e-13)))

    neck = static_length_square(sphere, winding)
    # Rounding a threshold through two square roots can shift it a few ulps.
    margin = 8 * np.spacing(neck)
    if steps == 1:
        # d_h S = 0 uses the mean squared length, even when one endpoint
        # is below the continuous turning point. Equality requires h -> infinity.
        mean_square = (l0**2 + l1**2) / 2
        if lam * mean_square <= neck + margin:
            raise ValueError("no finite one-step saddle at or below the turning point")
        return np.array([(l1 - l0) / speed(mean_square)])

    if lam * min(l0, l1) ** 2 < neck - margin:
        raise ValueError("multi-step initialization requires both endpoints at or above the turning point")
    if lam * max(l0, l1) ** 2 <= neck + margin:
        raise ValueError("the continuous trajectory has zero duration at the turning point")
    v = np.linspace(0.0, speed(max(l0, l1) ** 2), 20001)
    path = np.sqrt(_length_square(sphere, v, winding) / lam)
    clock = np.concatenate([[0.0], np.cumsum(2 * np.diff(path) / (v[1:] + v[:-1]))])
    start = float(np.interp(l0, path, clock))
    times = np.linspace(-start if bounce else start, float(np.interp(l1, path, clock)), steps + 1)
    if times[-1] <= times[0]:
        raise ValueError("the continuous trajectory has zero or negative duration")
    return np.concatenate([np.diff(times), np.interp(np.abs(times[1:-1]), clock, path)])


def _terms(
    sphere: RegularSphere, x: np.ndarray, ends: tuple[float, float], lam: float, winding: int
) -> tuple[Shell, np.ndarray]:
    steps = (len(x) + 1) // 2
    lengths = np.concatenate([[ends[0]], x[steps:], [ends[1]]])
    out = shell(sphere, lengths[:-1], lengths[1:], x[:steps], lam, winding)
    return out, np.concatenate([out.d_h, out.d_l2[:-1] + out.d_l1[1:]])


def _hessian(sphere: RegularSphere, x: np.ndarray, ends: tuple[float, float], lam: float, winding: int) -> np.ndarray:
    n = len(x)
    out = np.empty((n, n))
    for i in range(n):
        y = x.astype(complex)
        y[i] += 1j * _TINY
        out[:, i] = _terms(sphere, y, ends, lam, winding)[1].imag / _TINY
    return (out + out.T) / 2


def _uniform_basis(steps: int) -> np.ndarray:
    """Directions that keep all heights equal: total height, then interior lengths."""
    basis = np.zeros((2 * steps - 1, steps))
    basis[:steps, 0] = 1 / steps
    basis[steps:, 1:] = np.eye(steps - 1)
    return basis


def _check_branch(lengths: np.ndarray, bounce: bool, tol: float) -> None:
    """Reject collapsed slices and converged roots on the wrong branch."""
    if np.min(lengths) <= tol * np.max(lengths):
        raise ArithmeticError("stationary point has a nonpositive or unresolved edge length")
    jumps = np.diff(lengths)
    if bounce:
        turn = int(np.argmin(lengths))
        if lengths[turn] >= min(lengths[0], lengths[-1]) or np.any(jumps[:turn] > 0) or np.any(jumps[turn:] < 0):
            raise ArithmeticError("stationary point is not a single contraction followed by expansion")
    elif np.any(jumps < 0):
        raise ArithmeticError("stationary point is not on the expanding branch")


def _newton(
    sphere: RegularSphere,
    x: np.ndarray,
    ends: tuple[float, float],
    lam: float,
    winding: int,
    basis: np.ndarray,
    *,
    bounce: bool,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float]:
    # Moving a slice in time is almost free when steps are short, so plain Newton
    # steps overshoot along those directions. Damp small Hessian eigenvalues
    # until the step stays in the regular domain and lowers the residual.
    steps = (len(x) + 1) // 2
    jumps = np.diff(np.concatenate([[ends[0]], x[steps:], [ends[1]]]))
    if not (np.all(x > 0) and np.all(jumps**2 < 8 * x[:steps] ** 2)):
        raise ArithmeticError("initial trajectory is outside the regular timelike domain")
    scale = 1 + ends[1] ** 2  # derivatives grow with the size of the universe
    grad = basis.T @ _terms(sphere, x, ends, lam, winding)[1]
    for _ in range(200):
        residual = float(np.abs(grad).max())
        if residual < tol * scale:
            _check_branch(np.concatenate([[ends[0]], x[steps:], [ends[1]]]), bounce, tol)
            return x, residual
        values, vectors = np.linalg.eigh(basis.T @ _hessian(sphere, x, ends, lam, winding) @ basis)
        modes = vectors.T @ grad
        smallest = float(np.abs(values).min())
        damping = 0.0 if smallest else np.finfo(float).eps
        while True:
            y = x - basis @ (vectors @ (modes * values / (values**2 + damping**2)))
            jumps = np.diff(np.concatenate([[ends[0]], y[steps:], [ends[1]]]))
            if np.all(y[steps:] > 0) and np.all(y[:steps] > 0.4 * x[:steps]) and np.all(jumps**2 < 8 * y[:steps] ** 2):
                trial = basis.T @ _terms(sphere, y, ends, lam, winding)[1]
                if np.linalg.norm(trial) < np.linalg.norm(grad):
                    break
            damping = max(3 * damping, 0.1 * smallest)
            if damping > 1e12:
                raise ArithmeticError(f"no descent step (residual {residual:.2e})")
        x, grad = y, trial
    raise ArithmeticError(f"no stationary point found (residual {residual:.2e})")


def solve_evolution(
    sphere: RegularSphere,
    l0: float,
    l1: float,
    steps: int,
    *,
    bounce: bool = False,
    uniform: bool = False,
    winding: int = 0,
    lam: float = 1.0,
) -> Evolution:
    """Classical expanding or bouncing solution for positive Lambda.

    ``bounce`` selects the solution that contracts through the neck first.
    ``uniform`` varies one common height instead of one height per step.
    A finite single step uses its exact height equation. For several steps
    both boundaries must admit a continuous-time seed. A coarse grid may
    fail to resolve the requested branch, in which case raise ArithmeticError.
    """
    if steps < 1 or not all(isfinite(v) and v > 0 for v in (l0, l1, lam)):
        raise ValueError("steps, edge lengths and Lambda must be positive and finite")
    if winding > 0:
        raise ValueError("positive winding has no timelike saddle for positive Lambda")
    if not bounce and l1 <= l0:
        raise ValueError("the final edge length must exceed the initial one unless bounce is set")
    if bounce and steps < 2:
        raise ValueError("a bounce needs at least two steps")
    ends = (l0, l1)
    x = _trajectory(sphere, l0, l1, steps, bounce, winding, lam)
    if uniform:
        x[:steps] = x[:steps].mean()
    basis = _uniform_basis(steps) if uniform else np.eye(2 * steps - 1)
    x, residual = _newton(sphere, x, ends, lam, winding, basis, bounce=bounce)
    out = _terms(sphere, x, ends, lam, winding)[0]
    return Evolution(
        heights=x[:steps],
        lengths=np.concatenate([[l0], x[steps:], [l1]]),
        action=float(out.action.sum()),
        volume=float(out.volume.sum()),
        timelike_area=float(sphere.edges * out.timelike_area.sum()),
        residual=residual,
        lam=lam,
        winding=winding,
    )


def slice_shift_action(sphere: RegularSphere, evolution: Evolution) -> float:
    """Second-order action cost of moving the middle slice one step along the trajectory.

    Zero would be exact time-reparametrisation invariance. Divide by eps for the phase.
    """
    n = evolution.steps
    if n < 2:
        raise ValueError("a single step has no interior slice")
    x = np.concatenate([evolution.heights, evolution.lengths[1:-1]])
    i = n // 2
    shift = np.zeros(len(x))
    h1, h2 = evolution.heights[i - 1], evolution.heights[i]
    step = (h1 + h2) / 2
    shift[i - 1], shift[i] = step, -step
    shift[n + i - 1] = step * (evolution.lengths[i + 1] - evolution.lengths[i - 1]) / (h1 + h2)
    ends = (float(evolution.lengths[0]), float(evolution.lengths[-1]))
    hessian = _hessian(sphere, x, ends, evolution.lam, evolution.winding)
    return float(abs(shift @ hessian @ shift) / 2)


def _van_vleck(sphere: RegularSphere, l1: Any, l2: Any, h: Any, lam: float = 1.0) -> Any:
    """|d^2 S / dl1 dl2| of each step."""
    return np.abs(shell(sphere, l1 + 1j * _TINY, l2 + 0j, h + 0j, lam).d_l2.imag / _TINY)


@dataclass(frozen=True)
class VolumeOneLoop:
    """<V> = classical + 1j * eps * correction + O(eps^2), V in units of Lambda^-2."""

    classical: float
    correction: float


def one_loop_volume(
    sphere: RegularSphere, l0: float, l1: float, steps: int, *, uniform: bool, bounce: bool = False
) -> VolumeOneLoop:
    """Mean four-volume to first order in eps.

    An insertion of V is i eps d/d Lambda acting on exp(i S / eps) alone, so the
    measure is moved with the stationary point but keeps Lambda = 1 itself.
    Each step carries the measure |d^2 S/dl1 dl2|^(1/2), and heights and interior
    lengths are integrated with dh and dl. ``uniform`` integrates one common
    height (a time gauge); otherwise every step has its own height.
    """
    base = solve_evolution(sphere, l0, l1, steps, bounce=bounce, uniform=uniform)
    basis = _uniform_basis(steps) if uniform else np.eye(2 * steps - 1)
    ends, delta, logs = (l0, l1), 1e-4, []
    for lam in (1 - delta, 1 + delta):
        x = np.concatenate([base.heights, base.lengths[1:-1]])
        x, _ = _newton(sphere, x, ends, lam, 0, basis, bounce=bounce, tol=1e-7)
        eigenvalues = np.linalg.eigvalsh(basis.T @ _hessian(sphere, x, ends, lam, 0) @ basis)
        lengths = np.concatenate([[l0], x[steps:], [l1]])
        weight = _van_vleck(sphere, lengths[:-1], lengths[1:], x[:steps])
        logs.append(float(np.log(weight).sum() - np.log(np.abs(eigenvalues)).sum()) / 2)
    return VolumeOneLoop(base.volume, (logs[1] - logs[0]) / (2 * delta))


def _taper(x: np.ndarray, start: float, stop: float) -> np.ndarray:
    """Smooth step from 1 (x <= start) to 0 (x >= stop)."""
    u = np.clip((x - start) / (stop - start), 1e-12, 1 - 1e-12)
    return np.asarray(1 / (1 + np.exp(np.clip(1 / (1 - u) - 1 / u, -700, 700))))


@dataclass(frozen=True)
class StepSum:
    amplitude: complex
    volume: complex


def _step_weights(
    sphere: RegularSphere,
    l1: float,
    l2: float,
    eps: float,
    cutoff: float,
    refine: int,
    measure: Measure,
    lam: float = 1.0,
    mass: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    if refine < 1 or not all(isfinite(v) and v > 0 for v in (l1 + l2, eps, cutoff)) or min(l1, l2) < 0:
        raise ValueError("lengths, eps, cutoff and refinement must be positive and finite")
    n = np.arange(1, ceil(cutoff * refine) + 1) / refine
    s = l1 + l2
    b = n * eps / sphere.edges
    db = eps / (sphere.edges * refine)
    r = 2 * b / s
    h = np.sqrt(r * r + (l2 - l1) ** 2 / 8)
    out = shell(sphere, l1, l2, h, lam, 0, mass)
    if measure == "published":
        # Eq. (10) and the shell substitution following it in arXiv:2306.06012.
        # The boundary variable is a squared area. b is a single trapezoid area.
        mean_area_sq = 3 * (l1**4 + l2**4) / 32
        prefactor = np.exp(-0.25j * pi) * 4 * 2**0.25 / sqrt(eps)
        weight = prefactor * b * db / (mean_area_sq / 3 + 2 * b**2) ** 0.75
    elif measure == "height":
        # Alternative sqrt((l1+l2)/h) dh, with dh/db = 2 r / (s h).
        weight = r / h**1.5 * (2 * db / s) * sqrt(s)
    else:
        raise ValueError(f"unknown shell measure: {measure}")
    return weight * _taper(n, 0.4 * cutoff, cutoff) * np.exp(1j * out.action / eps), out.volume


def step_sum(
    sphere: RegularSphere,
    l1: float,
    l2: float,
    eps: float,
    *,
    cutoff: float,
    refine: int = 1,
    measure: Measure = "published",
    lam: float = 1.0,
    mass: float = 0.0,
) -> StepSum:
    """Sum one step over the discrete timelike area, a = n l_P^2 / (number of trapezoids).

    ``refine`` divides the spacing; large values give the Regge integral. The
    default is the shell area measure in arXiv:2306.06012, Sec. II.7.
    ``height`` instead uses sqrt((l1+l2)/h) dh. Terms are switched off
    smoothly between 0.4 cutoff and cutoff, which gives the limit of the
    oscillating series when the cutoff lies far above every stationary point.
    Trapezoids that are not timelike are left out.
    """
    weights, volume = _step_weights(sphere, l1, l2, eps, cutoff, refine, measure, lam, mass)
    z = weights.sum()
    return StepSum(complex(z), complex((weights * volume).sum() / z))


def compose_steps(
    sphere: RegularSphere,
    l0: float,
    l1: float,
    eps: float,
    max_steps: int,
    *,
    window: tuple[float, float],
    taper: float,
    points: int,
    cutoff: float,
    refine: int = 1,
    measure: Measure = "published",
) -> tuple[tuple[float, float], list[StepSum]]:
    """Chain 1..max_steps independent step sums, integrating every interior slice.

    Interior lengths run over ``window`` with a smooth edge of width ``taper``.
    Each shell uses the specified ``step_sum`` measure.
    The end lengths are moved to the nearest grid points, which are returned.
    """
    grid = np.linspace(*window, points)
    z = np.zeros((points, points), complex)
    y = np.zeros_like(z)
    for i in range(points):
        for j in range(i, points):
            weights, volume = _step_weights(sphere, float(grid[i]), float(grid[j]), eps, cutoff, refine, measure)
            z[i, j] = z[j, i] = weights.sum()
            y[i, j] = y[j, i] = (weights * volume).sum()
    a, b = (int(np.argmin(np.abs(grid - end))) for end in (l0, l1))
    edge = _taper(grid, window[1] - taper, window[1]) * _taper(-grid, -window[0] - taper, -window[0])
    edge = edge * (grid[1] - grid[0])
    amplitude, moment, out = z[a], y[a], []
    for _ in range(max_steps):
        out.append(StepSum(complex(amplitude[b]), complex(moment[b] / amplitude[b])))
        moment = (moment * edge) @ z + (amplitude * edge) @ y
        amplitude = (amplitude * edge) @ z
    return (float(grid[a]), float(grid[b])), out


def uniform_two_step_volume(
    sphere: RegularSphere,
    l0: float,
    l1: float,
    eps: float,
    *,
    bounce: bool = False,
    half_widths: tuple[float, float],
    points: tuple[int, int],
) -> complex:
    """<V> for two steps of equal height by direct integration over height and middle length.

    Checks ``one_loop_volume(..., uniform=True)``. The integrand is switched off
    smoothly at ``half_widths`` (height, length) around the classical solution.
    """
    base = solve_evolution(sphere, l0, l1, 2, bounce=bounce, uniform=True)
    h0, m0 = float(base.heights[0]), float(base.lengths[1])
    h = h0 + np.linspace(-1, 1, points[0]) * half_widths[0]
    total, moment = 0j, 0j
    window_h = _taper(np.abs(h - h0) / half_widths[0], 0.3, 1.0)
    for m in m0 + np.linspace(-1, 1, points[1]) * half_widths[1]:
        first, second = shell(sphere, l0, m, h), shell(sphere, m, l1, h)
        measure = np.sqrt(_van_vleck(sphere, l0, m, h) * _van_vleck(sphere, m, l1, h))
        window = window_h * _taper(np.array(abs(m - m0) / half_widths[1]), 0.3, 1.0)
        weights = measure * window * np.exp(1j * (first.action + second.action - base.action) / eps)
        total += weights.sum()
        moment += (weights * (first.volume + second.volume)).sum()
    return complex(moment / total)
