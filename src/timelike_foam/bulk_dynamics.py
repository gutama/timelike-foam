"""Coupled complex bulk dynamics, lifted-mode analysis, Carroll contraction, and refinement ladder.

Solves the stationary equations of coupled three-geometry Hartle-Sorkin Regge
gravity and gauge-covariant fermion/boson bulk matter across Euclidean
(``kappa > 0``), Lorentzian (``kappa < 0``), and intrinsic clocked Carroll
(``kappa = 0``) regimes on arbitrary valid finite 4D simplicial complexes.

When interior vertices exist (``1-to-5``, ``1-to-9``, ``1-to-13``, ...), a
curvilinear Schur-complement ``(y, z*(y))`` + unsymmetric Broyden solver
eliminates the stiff bulk directions via fast Regge-only subspace Hessians
and solves the lifted vertex-displacement / clock-shift equations without
artificial symmetrization.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import sqrt

import numpy as np

from .bulk_geometry import (
    BulkComplexGeometry,
    CarrollBulkGeometry,
    evaluate_carroll_bulk_regge,
    evaluate_complex_regge,
)
from .bulk_matter import (
    ComplexMatterConfig,
    ComplexMatterEvaluation,
    evaluate_carroll_bulk_matter,
    evaluate_complex_matter,
)
from .bulk_regge import BulkDomainError
from .conventions import EvidenceTier
from .simplicial_complex import (
    SimplicialFourComplex,
    carroll_connected_coordinates,
    euclidean_nested_coordinates,
    pachner_two_to_four_complex,
    refinement_ladder,
)

__all__ = [
    "CarrollBulkContractionPoint",
    "CarrollBulkContractionReport",
    "ComplexBulkSolution",
    "DiscretizationComparisonReport",
    "LiftedModeSpectrum",
    "RefinementLadderReport",
    "RefinementLevelResult",
    "analyze_lifted_modes",
    "compare_matter_discretizations",
    "run_refinement_ladder",
    "scan_carroll_bulk_contraction",
    "solve_complex_bulk",
]


# A damped iteration that cuts its residual by less than 5% for four accepted
# steps in a row has stalled (a runaway direction or the noise floor).
_STALL_STEPS = 4
_STALL_RATIO = 0.95
# The inner bulk solve is stiff and well conditioned: it converges in a few
# Newton steps or not at all, so it is capped well below the outer budget.
_INNER_MAX_ITER = 12
_INNER_HALVINGS = 6
# Levenberg-Marquardt damping of the outer step, relative to the largest Schur
# singular value: start, floor, and factors on acceptance / rejection.
_LM_START = 1e-3
_LM_MIN = 1e-7
_LM_SHRINK = 0.3
_LM_GROW = 10.0
_DEFAULT_MATTER_CONFIG = ComplexMatterConfig()
_DEFAULT_CARROLL_CONFIG = ComplexMatterConfig(scaling_mode="carroll")
_DEFAULT_LADDER_CONFIG = ComplexMatterConfig(matter_weight=0.005)


def _validate_finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real scalar, not bool")
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return scalar


def _validate_positive_scalar(value: float, name: str) -> float:
    scalar = _validate_finite_scalar(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {value!r}")
    return scalar


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer, got {value!r}")
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return ival


def _solve_linear_with_fallback(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    sv = np.linalg.svd(mat, compute_uv=False)
    if sv.size > 0 and float(sv[0]) > 0.0 and float(sv[-1]) > 1e-12 * float(sv[0]):
        try:
            return np.asarray(np.linalg.solve(mat, rhs), dtype=float)
        except np.linalg.LinAlgError:
            pass
    scale = float(sv[0]) if sv.size > 0 else 1.0
    lam = 1e-10 * max(1.0, scale * scale)
    normal_mat = mat.T @ mat + lam * np.eye(mat.shape[1], dtype=float)
    return np.asarray(np.linalg.solve(normal_mat, mat.T @ rhs), dtype=float)


def _cap_step(vec: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > max_norm and norm > 0.0:
        return vec * (max_norm / norm)
    return vec


@dataclass(frozen=True)
class LiftedModeSpectrum:
    """Eigenvalue decomposition of an effective Hessian into displacement and bulk subspaces."""

    full_eigenvalues: np.ndarray
    morse_inertia: tuple[int, int, int]
    displacement_eigenvalues: np.ndarray
    bulk_eigenvalues: np.ndarray
    mixing_norm: float
    displacement_weights: np.ndarray
    displacement_rank: int
    bulk_count: int
    evidence: EvidenceTier = EvidenceTier.EXACT


def analyze_lifted_modes(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    hessian: np.ndarray,
    *,
    kappa: float = 1.0,
    is_carroll: bool = False,
    zero_tol: float | None = None,
) -> LiftedModeSpectrum:
    """Decompose an effective Hessian into flat-displacement and orthogonal bulk subspaces.

    The displacement subspace is the column span of the displacement Jacobian
    at ``reference_coords`` (pass the solution's base coordinates): the
    Carroll ``(delta c_0, delta_1 x_sp)`` Jacobian when ``is_carroll`` is set,
    otherwise ``ds_e / dx_w``. Morse inertia counts eigenvalues with
    ``|lambda| <= zero_tol`` as zero; the default is
    ``1e-9 * max(1, max |lambda|)``.
    """
    k_val = _validate_finite_scalar(kappa, "kappa")
    coords = complex_data.coords_array(reference_coords)
    n_int = len(complex_data.interior_edges)

    hess_arr = np.asarray(hessian, dtype=float)
    if hess_arr.shape != (n_int, n_int) or not np.all(np.isfinite(hess_arr)):
        raise ValueError(
            f"hessian must be finite with shape ({n_int}, {n_int}), got {hess_arr.shape}"
        )
    h_sym = 0.5 * (hess_arr + hess_arr.T)

    if n_int == 0:
        return LiftedModeSpectrum(
            full_eigenvalues=np.empty(0, dtype=float),
            morse_inertia=(0, 0, 0),
            displacement_eigenvalues=np.empty(0, dtype=float),
            bulk_eigenvalues=np.empty(0, dtype=float),
            mixing_norm=0.0,
            displacement_weights=np.empty(0, dtype=float),
            displacement_rank=0,
            bulk_count=0,
        )

    jac = (
        complex_data.carroll_displacement_jacobian(coords)
        if is_carroll
        else complex_data.vertex_displacement_jacobian(coords, k_val)
    )
    full_eigenvalues, evecs = np.linalg.eigh(h_sym)
    thresh = (
        1e-9 * max(1.0, float(np.max(np.abs(full_eigenvalues))))
        if zero_tol is None
        else _validate_positive_scalar(zero_tol, "zero_tol")
    )
    n_neg = int(np.sum(full_eigenvalues < -thresh))
    n_zero = int(np.sum(np.abs(full_eigenvalues) <= thresh))
    n_pos = int(np.sum(full_eigenvalues > thresh))
    morse_inertia = (n_neg, n_zero, n_pos)

    if jac.shape[1] == 0:
        return LiftedModeSpectrum(
            full_eigenvalues=full_eigenvalues,
            morse_inertia=morse_inertia,
            displacement_eigenvalues=np.empty(0, dtype=float),
            bulk_eigenvalues=full_eigenvalues.copy(),
            mixing_norm=0.0,
            displacement_weights=np.zeros(n_int, dtype=float),
            displacement_rank=0,
            bulk_count=n_int,
        )

    u_mat, sv, _ = np.linalg.svd(jac, full_matrices=True)
    rank = 0 if sv.size == 0 or float(sv[0]) == 0.0 else int(np.sum(sv > 1e-10 * float(sv[0])))
    bulk_count = n_int - rank

    if rank == 0:
        return LiftedModeSpectrum(
            full_eigenvalues=full_eigenvalues,
            morse_inertia=morse_inertia,
            displacement_eigenvalues=np.empty(0, dtype=float),
            bulk_eigenvalues=full_eigenvalues.copy(),
            mixing_norm=0.0,
            displacement_weights=np.zeros(n_int, dtype=float),
            displacement_rank=0,
            bulk_count=n_int,
        )

    q_j = u_mat[:, :rank]
    q_perp = u_mat[:, rank:]
    h_j = q_j.T @ h_sym @ q_j
    displacement_eigenvalues = np.linalg.eigvalsh(0.5 * (h_j + h_j.T))

    if rank == n_int:
        bulk_eigenvalues = np.empty(0, dtype=float)
        mixing_norm = 0.0
    else:
        h_p = q_perp.T @ h_sym @ q_perp
        bulk_eigenvalues = np.linalg.eigvalsh(0.5 * (h_p + h_p.T))
        mixing_norm = float(np.linalg.norm(q_j.T @ h_sym @ q_perp, ord="fro"))

    displacement_weights = np.sum((q_j.T @ evecs) ** 2, axis=0)
    return LiftedModeSpectrum(
        full_eigenvalues=full_eigenvalues,
        morse_inertia=morse_inertia,
        displacement_eigenvalues=displacement_eigenvalues,
        bulk_eigenvalues=bulk_eigenvalues,
        mixing_norm=mixing_norm,
        displacement_weights=displacement_weights,
        displacement_rank=rank,
        bulk_count=bulk_count,
    )


class _FlatChart:
    """Curvilinear chart ``x(w) = a + b Delta(y)^T M Delta(y) + L u + Q z`` on interior-edge data.

    ``w = (y, u, z)`` has exactly ``n_int`` components. ``y`` moves interior
    vertices along the flat family (all four coordinates, or only the clock in
    the Carroll gauge slice), ``u`` are the linear Carroll spatial
    ``delta_1 x_sp`` shifts (slice charts only) and ``z`` spans the fixed
    orthogonal complement of the reference displacement Jacobian. The flat
    family is exactly quadratic in ``y``, so its second derivatives are
    constant and analytic.
    """

    def __init__(
        self,
        complex_data: SimplicialFourComplex,
        coords: np.ndarray,
        *,
        mode: str,
        kappa: float,
    ) -> None:
        edges = complex_data.interior_edges
        v_idx = complex_data.vertex_index
        int_idx = {w: i for i, w in enumerate(complex_data.interior_vertices)}
        self.n_int = len(edges)
        self.n_v = len(int_idx)
        if mode == "clock":
            comps = [0]
            self.metric = np.array([1.0])
            self.scale = 1.0
            self.offset = np.zeros(self.n_int, dtype=float)
        elif mode in ("s", "q"):
            comps = [0, 1, 2, 3]
            self.metric = np.array([-kappa, -1.0, -1.0, -1.0])
            if mode == "s":
                self.scale = 1.0
                self.offset = np.zeros(self.n_int, dtype=float)
            else:
                self.scale = -1.0 / kappa
                self.offset = complex_data.flat_interior_edge_squares(coords, 0.0) / kappa
        else:  # pragma: no cover - internal guard
            raise ValueError(f"unknown chart mode {mode!r}")
        self.m = len(comps)
        self.n_y = self.m * self.n_v
        self.delta0 = np.zeros((self.n_int, self.m), dtype=float)
        self.inc = np.zeros((self.n_int, self.n_v), dtype=float)
        for row, (u, v) in enumerate(edges):
            self.delta0[row] = (coords[v_idx[u]] - coords[v_idx[v]])[comps]
            if u in int_idx:
                self.inc[row, int_idx[u]] = 1.0
            if v in int_idx:
                self.inc[row, int_idx[v]] = -1.0
        if mode == "clock" and self.n_v > 0:
            carroll = complex_data.carroll_displacement_jacobian(coords)
            self.lin = carroll[:, [c for c in range(4 * self.n_v) if c % 4 != 0]]
            full_jac = carroll
        else:
            self.lin = np.zeros((self.n_int, 0), dtype=float)
            full_jac = self.jacobian_y(np.zeros(self.n_y, dtype=float))
        self.n_u = int(self.lin.shape[1])
        expected = self.n_y + self.n_u
        u_mat, sv, _ = np.linalg.svd(full_jac, full_matrices=True)
        if expected > 0 and (
            sv.size < expected
            or float(sv[0]) == 0.0
            or float(sv[expected - 1]) <= 1e-12 * float(sv[0])
        ):
            raise BulkDomainError("degenerate displacement Jacobian at reference coordinates")
        self.q_perp = u_mat[:, expected:] if expected > 0 else np.eye(self.n_int, dtype=float)
        self.n_z = int(self.q_perp.shape[1])
        self.n_w = self.n_y + self.n_u + self.n_z
        # Constant second derivatives d^2 x_e / dy dy = 2 b (inc_e inc_e^T) (x) M.
        self.curv_tensor = np.zeros((self.n_int, self.n_y, self.n_y), dtype=float)
        block = 2.0 * self.scale * np.diag(self.metric)
        for row in range(self.n_int):
            self.curv_tensor[row] = np.kron(np.outer(self.inc[row], self.inc[row]), block)

    def delta(self, y: np.ndarray) -> np.ndarray:
        shifts = y.reshape(self.n_v, self.m) if self.n_v > 0 else np.zeros((0, self.m))
        return np.asarray(self.delta0 + self.inc @ shifts, dtype=float)

    def jacobian_y(self, y: np.ndarray) -> np.ndarray:
        d_mat = self.delta(y)
        rows = 2.0 * self.scale * d_mat * self.metric
        jac = np.einsum("rv,ri->rvi", self.inc, rows).reshape(self.n_int, self.n_y)
        return np.asarray(jac, dtype=float)

    def x_of(self, w: np.ndarray) -> np.ndarray:
        y = w[: self.n_y]
        d_mat = self.delta(y)
        flat = self.offset + self.scale * np.einsum("ri,i,ri->r", d_mat, self.metric, d_mat)
        lin = self.lin @ w[self.n_y : self.n_y + self.n_u]
        bulk = self.q_perp @ w[self.n_y + self.n_u :]
        return np.asarray(flat + lin + bulk, dtype=float)

    def tangent(self, w: np.ndarray) -> np.ndarray:
        return np.column_stack([self.jacobian_y(w[: self.n_y]), self.lin, self.q_perp])

    def curvature_term(self, grad_x: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_w, self.n_w), dtype=float)
        if self.n_y > 0:
            out[: self.n_y, : self.n_y] = np.einsum("r,rab->ab", grad_x, self.curv_tensor)
        return out

    def base_coords(self, coords: np.ndarray, w: np.ndarray, int_rows: Sequence[int]) -> np.ndarray:
        """Reference coordinates with interior vertices moved by ``y``."""
        out = coords.copy()
        y = w[: self.n_y].reshape(self.n_v, self.m) if self.n_v > 0 else np.zeros((0, self.m))
        for k_i, row in enumerate(int_rows):
            if self.m == 1:
                out[row, 0] += float(y[k_i, 0])
            else:
                out[row] += y[k_i]
        return out


@dataclass(frozen=True)
class ComplexBulkSolution:
    """Stationary solution, dual-step certification, chart Hessian, and lifted-mode report.

    ``gradient`` and ``certified_gradient`` are the full interior-edge
    gradients at the finite-difference step ``fd_step`` and at ``fd_step / 2``.
    ``slice_gradient_norm`` is the larger of the two projected onto the solved
    coordinates: the clock gauge slice when ``gauge_slice`` is set, only the
    bulk complement when ``pinned_vertices`` is set, otherwise all
    coordinates. ``held_gradient_norm`` is the chart gradient along the
    coordinates that were held fixed (Carroll spatial shifts in the gauge
    slice; all vertex displacements when pinned), in chart units; it is zero
    when nothing is held. ``hessian`` is the interior-edge Hessian obtained from
    the chart Hessian, and ``base_coordinates`` are the reference coordinates
    with the interior vertices moved to the flat base point of the solution.
    ``converged`` certifies the requested solved subspace; ``fully_converged``
    additionally requires both full gradients to pass the same tolerance.
    ``clock_fallback_evaluations`` counts the geometry evaluations during the
    solve (finite-difference stencil points included) in which some simplex
    could not use the cancellation-free clock-sector reconstruction and was
    rebuilt from the formed edge squares; it is always zero for edge-square
    variables and at ``kappa == 0``.
    """

    evaluation: ComplexMatterEvaluation
    variables: np.ndarray
    use_carroll_q: bool
    gauge_slice: bool
    pinned_vertices: bool
    gradient: np.ndarray
    certified_gradient: np.ndarray
    gradient_norm: float
    certified_gradient_norm: float
    slice_gradient_norm: float
    held_gradient_norm: float
    hessian: np.ndarray
    lifted_modes: LiftedModeSpectrum
    iterations: int
    converged: bool
    fully_converged: bool
    base_coordinates: np.ndarray
    fd_step: float
    clock_fallback_evaluations: int = 0
    evidence: EvidenceTier = EvidenceTier.MODEL

    @property
    def stationarity(self) -> str:
        """Certification scope, including the distinction for pinned/sliced solves."""
        if self.fully_converged:
            return "full"
        return "constrained" if self.converged else "not-converged"


def solve_complex_bulk(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    config: ComplexMatterConfig = _DEFAULT_MATTER_CONFIG,
    *,
    kappa: float = 1.0,
    use_carroll_q: bool | None = None,
    gauge_slice: bool | None = None,
    pin_interior_vertices: bool = False,
    initial_vars: Sequence[float] | np.ndarray | None = None,
    tol: float = 1e-9,
    max_iter: int = 40,
    fd_step: float | None = None,
    continuation_steps: int = 1,
) -> ComplexBulkSolution:
    """Solve coupled bulk Regge + matter equations on a valid finite 4D simplicial complex.

    The unknowns are the interior edge squares ``s`` (``kappa != 0``) or the
    clock variables ``q`` with ``s = s_sp - kappa q`` (``use_carroll_q``; always
    at ``kappa == 0``). They are parametrized by the curvilinear chart
    ``x(y, z) = x_flat(y) + Q_perp z``: ``y`` moves the interior vertices along
    the exactly quadratic flat family and ``z`` spans the bulk complement. In
    the gauge slice (default only at ``kappa == 0`` with interior vertices) ``y`` is only the
    clock shift and the linear Carroll spatial shifts are held at zero; at
    ``kappa == 0`` they are exact symmetries. With ``pin_interior_vertices``
    the interior vertices stay at ``reference_coords`` and only the bulk equations
    ``Q_perp^T dS/dx = 0`` are solved; the remaining displacement force is
    reported as ``held_gradient_norm``.

    The solve is a curvilinear Schur complement. An inner damped Newton/Broyden
    solve gives ``z*(y)`` at fixed ``y``. An outer Broyden iteration then
    drives the reduced gradient ``R(y) = J_y^T dS/dx`` at ``(y, z*(y))`` to zero,
    using the full unsymmetric Broyden update and Levenberg-Marquardt damping
    (at a flat point the flat family is lifted only at O(curvature), so the
    reduced Jacobian has near-null directions). The outer iteration starts from
    the Schur complement of a chart Hessian; each trial ``y`` re-solves
    ``z*(y)``, so steps follow the curved valley. Finite-difference steps are
    relative to each ``|s_e|`` for edge-square variables. The chart Hessian has two parts: the
    gravitational part is a centered difference of the exact Schläfli gradient
    pulled back to the chart, and the matter part is a second difference of the
    scalar matter action in chart coordinates. The chart Hessian keeps the soft
    displacement block accurate, whereas an interior-edge Hessian loses it to
    the cancellation against the curvature of the flat family. Matter
    gradients are centered differences: second order in ``s``, sixth order in
    ``q``. The wider clock stencil reduces small-``|kappa|`` reconstruction
    round-off without the truncation error of a wider fourth-order stencil.
    """
    k_val = _validate_finite_scalar(kappa, "kappa")
    coords = complex_data.coords_array(reference_coords)
    tol_val = _validate_positive_scalar(tol, "tol")
    max_iter_val = _validate_positive_int(max_iter, "max_iter")
    cont_steps = _validate_positive_int(continuation_steps, "continuation_steps")

    is_car = k_val == 0.0
    use_q = is_car if use_carroll_q is None else bool(use_carroll_q)
    if is_car and not use_q:
        raise ValueError("kappa == 0.0 requires use_carroll_q=True")

    n_int = len(complex_data.interior_edges)
    n_vint = len(complex_data.interior_vertices)
    slice_mode = (is_car and n_vint > 0) if gauge_slice is None else bool(gauge_slice)
    pinned = bool(pin_interior_vertices) and n_vint > 0
    if slice_mode and not use_q:
        raise ValueError("gauge_slice=True requires use_carroll_q=True")
    if is_car and n_vint > 0 and not slice_mode:
        raise ValueError(
            "kappa == 0.0 requires the gauge slice: Carroll spatial shifts are exact symmetries"
        )

    x_ref = (
        complex_data.flat_clock_squares(coords)
        if use_q
        else complex_data.flat_interior_edge_squares(coords, k_val)
    )
    if initial_vars is not None:
        x_init = np.asarray(initial_vars, dtype=float).copy()
        if x_init.shape != (n_int,) or not np.all(np.isfinite(x_init)):
            raise ValueError(
                f"initial_vars must be finite with shape ({n_int},), got {x_init.shape}"
            )
    else:
        x_init = x_ref.copy()

    nz_ref = np.abs(x_ref[np.abs(x_ref) > 0.0])
    x_scale = float(np.median(nz_ref)) if nz_ref.size > 0 else 1.0
    # Per-edge scales for edge-square variables: finite-difference steps and
    # step caps are relative to each |s_e|, so short edges in nested
    # subdivisions are not over-stepped. Clock variables ``q`` enter only
    # through ``kappa q`` and keep the uniform, round-off-limited step.
    # ``w_scale`` is 1 when every variable has the median scale.
    if use_q:
        w_scale = np.ones(n_int, dtype=float)
    else:
        w_scale = x_scale / np.maximum(np.abs(x_ref), 0.05 * x_scale)
    if fd_step is not None:
        step = _validate_positive_scalar(fd_step, "fd_step")
    else:
        step = (4e-2 if use_q else 1e-5) * x_scale
    hess_step = (1e-2 if use_q else 1e-3) * x_scale

    has_matter = config.matter_weight != 0.0 and (config.include_fermion or config.include_boson)

    fallback_count = [0]

    def _note_clock_fallbacks(geom: BulkComplexGeometry) -> None:
        if geom.clock_fallback_simplices:
            fallback_count[0] += 1

    def _evaluate(x: np.ndarray, cfg: ComplexMatterConfig) -> ComplexMatterEvaluation:
        if is_car:
            return evaluate_carroll_bulk_matter(complex_data, coords, x, cfg)
        ev = evaluate_complex_matter(
            complex_data, coords, x, cfg, kappa=k_val, is_carroll_q=use_q
        )
        assert isinstance(ev.geometry, BulkComplexGeometry)
        _note_clock_fallbacks(ev.geometry)
        return ev

    if n_int == 0:
        ev0 = _evaluate(x_init, config)
        empty_vec = np.empty(0, dtype=float)
        empty_mat = np.zeros((0, 0), dtype=float)
        return ComplexBulkSolution(
            evaluation=ev0,
            variables=x_init.copy(),
            use_carroll_q=use_q,
            gauge_slice=slice_mode,
            pinned_vertices=pinned,
            gradient=empty_vec,
            certified_gradient=empty_vec.copy(),
            gradient_norm=0.0,
            certified_gradient_norm=0.0,
            slice_gradient_norm=0.0,
            held_gradient_norm=0.0,
            hessian=empty_mat,
            lifted_modes=analyze_lifted_modes(
                complex_data, coords, empty_mat, kappa=k_val, is_carroll=is_car
            ),
            iterations=0,
            converged=True,
            fully_converged=True,
            base_coordinates=coords.copy(),
            fd_step=step,
            clock_fallback_evaluations=fallback_count[0],
        )

    chart = _FlatChart(
        complex_data,
        coords,
        mode="clock" if (slice_mode or is_car) else ("q" if use_q else "s"),
        kappa=k_val,
    )
    if chart.n_w != n_int:
        raise BulkDomainError(
            f"chart has {chart.n_w} coordinates for {n_int} interior edges"
        )
    z_idx = (chart.n_y + chart.n_u + np.arange(chart.n_z)).astype(int)
    y_idx = np.arange(0 if pinned else chart.n_y, dtype=int)
    solve_idx = np.concatenate([y_idx, z_idx]).astype(int)
    held_idx = np.setdiff1d(np.arange(chart.n_w), solve_idx).astype(int)
    int_rows = [complex_data.vertex_index[v] for v in complex_data.interior_vertices]

    regge_cache: dict[bytes, np.ndarray] = {}
    matter_cache: dict[bytes, float] = {}

    def _regge_grad(x: np.ndarray) -> np.ndarray:
        key = np.ascontiguousarray(x, dtype=float).tobytes()
        cached = regge_cache.get(key)
        if cached is not None:
            return cached
        if is_car:
            grad = evaluate_carroll_bulk_regge(
                complex_data, coords, x, newton_constant=config.newton_constant
            ).gradient
        else:
            geom_x = evaluate_complex_regge(
                complex_data,
                coords,
                x,
                kappa=k_val,
                newton_constant=config.newton_constant,
                is_carroll_q=use_q,
            )
            _note_clock_fallbacks(geom_x)
            g_s = geom_x.gradient
            if use_q:
                # S_G = raw / (8 pi G kappa sqrt|kappa|): dS/dq = +g_s / sqrt|kappa|;
                # naive / unscaled: dS/dq = -kappa g_s.
                grad = (
                    g_s / sqrt(abs(k_val))
                    if config.scaling_mode == "carroll"
                    else -k_val * g_s
                )
            else:
                grad = (
                    -g_s / (k_val * sqrt(abs(k_val)))
                    if config.scaling_mode == "carroll"
                    else g_s
                )
        if len(regge_cache) >= 4096:
            regge_cache.clear()
        regge_cache[key] = np.asarray(grad, dtype=float)
        return regge_cache[key]

    def _matter(x: np.ndarray, cfg: ComplexMatterConfig) -> float:
        if cfg.matter_weight == 0.0 or not has_matter:
            return 0.0
        key = np.ascontiguousarray(x, dtype=float).tobytes()
        cached = matter_cache.get(key)
        if cached is None:
            ev = _evaluate(x, cfg)
            cached = float(ev.fermion_action + ev.boson_action)
            if len(matter_cache) >= 8192:
                matter_cache.clear()
            matter_cache[key] = cached
        return float(cfg.matter_weight * cached)

    eye_x = np.eye(n_int, dtype=float)

    def _matter_directional(x: np.ndarray, h: float, direction: np.ndarray, cfg: ComplexMatterConfig) -> float:
        diff1 = _matter(x + h * direction, cfg) - _matter(x - h * direction, cfg)
        if not use_q:
            return diff1 / (2.0 * h)
        diff2 = _matter(x + 2.0 * h * direction, cfg) - _matter(x - 2.0 * h * direction, cfg)
        diff3 = _matter(x + 3.0 * h * direction, cfg) - _matter(x - 3.0 * h * direction, cfg)
        return (45.0 * diff1 - 9.0 * diff2 + diff3) / (60.0 * h)

    def _grad_x(x: np.ndarray, h: float, cfg: ComplexMatterConfig) -> np.ndarray:
        grad = _regge_grad(x).copy()
        if cfg.matter_weight == 0.0 or not has_matter:
            return grad
        for idx in range(n_int):
            h_i = h / float(w_scale[idx])
            e_i = eye_x[idx]
            grad[idx] += _matter_directional(x, h_i, e_i, cfg)
        return grad

    eye_w = np.eye(chart.n_w, dtype=float)

    def _chart_hessian(
        w: np.ndarray, idx: np.ndarray, cfg: ComplexMatterConfig
    ) -> np.ndarray:
        """Chart Hessian on coordinates ``idx`` (gravity: pulled-back Schläfli; matter: 2nd diffs)."""
        tan = chart.tangent(w)
        col_norms = np.linalg.norm(w_scale[:, None] * tan[:, idx], axis=0)
        last_exc: Exception | None = None
        for factor in (1.0, 0.5, 0.25, 0.125):
            steps = factor * hess_step / np.maximum(col_norms, 1e-12)
            try:
                cols: list[np.ndarray] = []
                for a, j in enumerate(idx):
                    hh = 1e-2 * float(steps[a])
                    w_p = w + hh * eye_w[j]
                    w_m = w - hh * eye_w[j]
                    g_p = chart.tangent(w_p).T @ _regge_grad(chart.x_of(w_p))
                    g_m = chart.tangent(w_m).T @ _regge_grad(chart.x_of(w_m))
                    cols.append(((g_p - g_m) / (2.0 * hh))[idx])
                h_grav = np.column_stack(cols)
                h_grav = 0.5 * (h_grav + h_grav.T)
                if cfg.matter_weight == 0.0 or not has_matter:
                    return np.asarray(h_grav, dtype=float)
                n_s = len(idx)
                f00 = _matter(chart.x_of(w), cfg)
                f_p = [_matter(chart.x_of(w + steps[a] * eye_w[j]), cfg) for a, j in enumerate(idx)]
                f_m = [_matter(chart.x_of(w - steps[a] * eye_w[j]), cfg) for a, j in enumerate(idx)]
                h_mat = np.zeros((n_s, n_s), dtype=float)
                for a, j in enumerate(idx):
                    h_mat[a, a] = (f_p[a] - 2.0 * f00 + f_m[a]) / steps[a] ** 2
                    for b in range(a + 1, n_s):
                        jb = idx[b]
                        f_pp = _matter(
                            chart.x_of(w + steps[a] * eye_w[j] + steps[b] * eye_w[jb]), cfg
                        )
                        f_mm = _matter(
                            chart.x_of(w - steps[a] * eye_w[j] - steps[b] * eye_w[jb]), cfg
                        )
                        val = (
                            (f_pp - f_p[a] - f_p[b] + f00) + (f_mm - f_m[a] - f_m[b] + f00)
                        ) / (2.0 * steps[a] * steps[b])
                        h_mat[a, b] = val
                        h_mat[b, a] = val
                return np.asarray(h_grav + h_mat, dtype=float)
            except (BulkDomainError, ValueError) as exc:
                last_exc = exc
                continue
        raise BulkDomainError(
            f"chart Hessian left the valid domain at every step size: {last_exc}"
        )

    step_cap = 0.1 * x_scale * sqrt(float(n_int))
    n_y = len(y_idx)
    inner_tol = min(1e-11, 0.01 * tol_val)
    cert_thresh = max(1e-8, 10.0 * tol_val)

    def _chart_grad(
        w: np.ndarray, idx: np.ndarray, h: float, cfg: ComplexMatterConfig
    ) -> np.ndarray:
        """Chart gradient ``(T^T dS/dx)[idx]`` with matter directional differences."""
        x = chart.x_of(w)
        tan = chart.tangent(w)[:, idx]
        out = np.asarray(tan.T @ _regge_grad(x), dtype=float).copy()
        if cfg.matter_weight == 0.0 or not has_matter:
            return out
        for a in range(len(idx)):
            col = tan[:, a]
            nrm = float(np.linalg.norm(w_scale * col))
            if nrm == 0.0:
                continue
            unit = col / nrm
            out[a] += nrm * _matter_directional(x, h, unit, cfg)
        return out

    def _capped(w: np.ndarray, idx: np.ndarray, dw: np.ndarray) -> np.ndarray:
        dx_norm = float(np.linalg.norm(w_scale * (chart.tangent(w)[:, idx] @ dw)))
        if dx_norm > step_cap > 0.0:
            return dw * (step_cap / dx_norm)
        return dw

    def _broyden(mat: np.ndarray, s_vec: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
        # Full unsymmetric Broyden update; do not symmetrize.
        s_sq = float(s_vec @ s_vec)
        if s_sq <= 0.0:
            return mat
        return np.asarray(mat + np.outer(y_vec - mat @ s_vec, s_vec) / s_sq, dtype=float)

    def _solve_z(
        w_start: np.ndarray, cfg: ComplexMatterConfig, hzz: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Inner bulk solve ``Q_perp^T dS/dx = 0`` at fixed ``y`` (damped Newton/Broyden)."""
        w = w_start.copy()
        if chart.n_z == 0:
            return w, np.empty(0, dtype=float), hzz, 0
        g_z = _chart_grad(w, z_idx, step, cfg)
        g_norm = float(np.linalg.norm(g_z))
        if g_norm < inner_tol:
            return w, g_z, hzz, 0
        if hzz is None:
            hzz = _chart_hessian(w, z_idx, cfg)
        refreshed_at: np.ndarray | None = None
        taken = 0
        stalled = 0
        for _ in range(min(max_iter_val, _INNER_MAX_ITER)):
            if g_norm < inner_tol or stalled >= _STALL_STEPS:
                break
            dz = _capped(w, z_idx, _solve_linear_with_fallback(hzz, -g_z))
            accepted = False
            eta = 1.0
            w_try, g_try, g_try_norm = w, g_z, g_norm
            for _ in range(2 if g_norm < cert_thresh else _INNER_HALVINGS):
                w_try = w.copy()
                w_try[z_idx] += eta * dz
                try:
                    g_try = _chart_grad(w_try, z_idx, step, cfg)
                except (BulkDomainError, ValueError):
                    eta *= 0.5
                    continue
                g_try_norm = float(np.linalg.norm(g_try))
                if g_try_norm <= (1.0 - 1e-4 * eta) * g_norm:
                    accepted = True
                    break
                eta *= 0.5
            if not accepted:
                if g_norm < cert_thresh or (
                    refreshed_at is not None and np.array_equal(refreshed_at, w)
                ):
                    break
                hzz = _chart_hessian(w, z_idx, cfg)
                refreshed_at = w.copy()
                continue
            hzz = _broyden(hzz, (w_try - w)[z_idx], g_try - g_z)
            stalled = stalled + 1 if g_try_norm > _STALL_RATIO * g_norm else 0
            w, g_z, g_norm = w_try, g_try, g_try_norm
            taken += 1
        return w, g_z, hzz, taken

    def _solve_stage(
        w_start: np.ndarray, cfg: ComplexMatterConfig
    ) -> tuple[np.ndarray, int]:
        """Curvilinear Schur complement: outer ``y`` Broyden on ``R(y) = J_y^T g`` at ``z*(y)``."""
        w, g_z, hzz, taken = _solve_z(w_start, cfg, None)
        if n_y == 0:
            return w, taken
        r_cur = _chart_grad(w, y_idx, step, cfg)
        h_full = _chart_hessian(w, solve_idx, cfg)
        h_yy = h_full[:n_y, :n_y]
        h_yz = h_full[:n_y, n_y:]
        h_zy = h_full[n_y:, :n_y]
        hzz = h_full[n_y:, n_y:] if chart.n_z > 0 else hzz
        if chart.n_z > 0:
            dz_dy = -_solve_linear_with_fallback(h_full[n_y:, n_y:], h_zy)
            schur = h_yy + h_yz @ dz_dy
        else:
            dz_dy = np.zeros((0, n_y), dtype=float)
            schur = h_yy.copy()
        refreshed_at: np.ndarray | None = w.copy()
        norm_r = float(np.linalg.norm(r_cur))
        norm_z = float(np.linalg.norm(g_z))
        stalled = 0
        mu_rel = _LM_START
        for _ in range(max_iter_val):
            if (norm_r < tol_val and norm_z < tol_val) or stalled >= _STALL_STEPS:
                break
            # Levenberg-Marquardt step on R(y) = 0: directions whose Schur
            # singular value is far below the largest are damped, so the
            # near-null flat directions at a flat point (lifted only at
            # O(curvature)) do not amplify finite-difference noise.
            u_s, sig, vt_s = np.linalg.svd(schur)
            sig_max = float(sig[0]) if sig.size > 0 else 0.0
            r_proj = u_s.T @ r_cur
            accepted = False
            w_try, r_try, gz_try, hzz_try = w, r_cur, g_z, hzz
            norm_r_try = norm_r
            near = norm_r < cert_thresh and norm_z < cert_thresh
            for _ in range(2 if near else 12):
                mu = (mu_rel * sig_max) ** 2
                filt = np.divide(sig, sig * sig + mu, out=np.zeros_like(sig), where=sig > 0.0)
                dy = _capped(w, y_idx, -(vt_s.T @ (filt * r_proj)))
                if np.array_equal(w[y_idx] + dy, w[y_idx]):
                    break
                w_pred = w.copy()
                w_pred[y_idx] += dy
                if chart.n_z > 0:
                    w_pred[z_idx] += dz_dy @ dy
                try:
                    w_try, gz_try, hzz_try, _ = _solve_z(w_pred, cfg, hzz)
                    r_try = _chart_grad(w_try, y_idx, step, cfg)
                except (BulkDomainError, ValueError):
                    mu_rel *= _LM_GROW
                    continue
                norm_r_try = float(np.linalg.norm(r_try))
                if norm_r_try <= (1.0 - 1e-4) * norm_r:
                    accepted = True
                    break
                mu_rel *= _LM_GROW
            if accepted:
                mu_rel = max(_LM_MIN, mu_rel * _LM_SHRINK)
            else:
                mu_rel = _LM_START
                if near or (refreshed_at is not None and np.array_equal(refreshed_at, w)):
                    break
                h_full = _chart_hessian(w, solve_idx, cfg)
                h_zy = h_full[n_y:, :n_y]
                if chart.n_z > 0:
                    hzz = h_full[n_y:, n_y:]
                    dz_dy = -_solve_linear_with_fallback(hzz, h_zy)
                    schur = h_full[:n_y, :n_y] + h_full[:n_y, n_y:] @ dz_dy
                else:
                    schur = h_full[:n_y, :n_y].copy()
                refreshed_at = w.copy()
                continue
            schur = _broyden(schur, (w_try - w)[y_idx], r_try - r_cur)
            stalled = stalled + 1 if norm_r_try > _STALL_RATIO * norm_r else 0
            w, r_cur, g_z, hzz = w_try, r_try, gz_try, hzz_try
            norm_r = norm_r_try
            norm_z = float(np.linalg.norm(g_z))
            taken += 1
        return w, taken

    # Fit the chart coordinates to the initial interior data (Gauss-Newton).
    w_cur = np.zeros(chart.n_w, dtype=float)
    if initial_vars is not None:
        for _ in range(8):
            res = chart.x_of(w_cur) - x_init
            res_norm = float(np.linalg.norm(res))
            if res_norm < 1e-14 * max(1.0, x_scale):
                break
            delta, *_ = np.linalg.lstsq(chart.tangent(w_cur)[:, solve_idx], -res, rcond=None)
            w_cur[solve_idx] += delta

    total_iterations = 0
    effective_stages = cont_steps if has_matter else 1
    for stage in range(1, effective_stages + 1):
        w_stage = config.matter_weight * (float(stage) / float(effective_stages))
        w_cur, taken = _solve_stage(w_cur, replace(config, matter_weight=w_stage))
        total_iterations += taken

    x_star = chart.x_of(w_cur)
    tan_star = chart.tangent(w_cur)
    gradient = _grad_x(x_star, step, config)
    certified_gradient = _grad_x(x_star, 0.5 * step, config)
    gradient_norm = float(np.linalg.norm(gradient))
    certified_gradient_norm = float(np.linalg.norm(certified_gradient))
    q_slice, _ = np.linalg.qr(tan_star[:, solve_idx], mode="reduced")
    slice_gradient_norm = max(
        float(np.linalg.norm(q_slice.T @ gradient)),
        float(np.linalg.norm(q_slice.T @ certified_gradient)),
    )
    held_gradient_norm = (
        float(np.linalg.norm((tan_star.T @ gradient)[held_idx])) if held_idx.size > 0 else 0.0
    )
    fully_converged = bool(
        slice_gradient_norm < cert_thresh
        and gradient_norm < cert_thresh
        and certified_gradient_norm < cert_thresh
    )
    converged = (
        bool(slice_gradient_norm < cert_thresh)
        if (slice_mode and not is_car) or pinned else fully_converged
    )

    h_chart = _chart_hessian(w_cur, np.arange(chart.n_w), config)
    tan_inv = np.linalg.inv(tan_star)
    h_eff = tan_inv.T @ (h_chart - chart.curvature_term(gradient)) @ tan_inv
    h_eff = 0.5 * (h_eff + h_eff.T)
    base = chart.base_coords(coords, w_cur, int_rows)
    lifted = analyze_lifted_modes(
        complex_data,
        base,
        h_eff,
        kappa=k_val,
        is_carroll=slice_mode,
    )
    final_evaluation = _evaluate(x_star, config)
    return ComplexBulkSolution(
        evaluation=final_evaluation,
        variables=x_star.copy(),
        use_carroll_q=use_q,
        gauge_slice=slice_mode,
        pinned_vertices=pinned,
        gradient=gradient,
        certified_gradient=certified_gradient,
        gradient_norm=gradient_norm,
        certified_gradient_norm=certified_gradient_norm,
        slice_gradient_norm=slice_gradient_norm,
        held_gradient_norm=held_gradient_norm,
        hessian=h_eff,
        lifted_modes=lifted,
        iterations=total_iterations,
        converged=converged,
        fully_converged=fully_converged,
        base_coordinates=base,
        fd_step=step,
        clock_fallback_evaluations=fallback_count[0],
    )


@dataclass(frozen=True)
class CarrollBulkContractionPoint:
    """Single ``kappa = sign / c^2`` dynamical solution point compared against intrinsic ``kappa = 0``.

    ``focusing_residual`` compares the gauge-invariant focusing determinant
    ``ln |det F|``. The raw eigenvalues of ``F`` transform by congruence under
    local boosts, so on the Lorentzian side their minimum depends on each
    simplex's reconstruction frame and is not compared.
    """

    sign: int
    speed: float
    kappa: float
    scaling_mode: str
    status: str
    failure_reason: str | None
    var_residual: float
    deficit_residual: float
    action_residual: float
    focusing_residual: float
    gradient_norm: float
    full_gradient_norm: float
    held_gradient_norm: float
    solution: ComplexBulkSolution | None = None


@dataclass(frozen=True)
class CarrollBulkContractionReport:
    """Two-sided contraction comparison in an explicitly chosen variational subspace."""

    carroll_reference: ComplexBulkSolution
    speeds: tuple[float, ...]
    gauge_slice: bool
    max_iter: int
    certification_threshold: float
    euclidean_controlled_points: tuple[CarrollBulkContractionPoint, ...]
    lorentzian_controlled_points: tuple[CarrollBulkContractionPoint, ...]
    euclidean_naive_points: tuple[CarrollBulkContractionPoint, ...]
    lorentzian_naive_points: tuple[CarrollBulkContractionPoint, ...]
    euclidean_var_slope: float
    euclidean_deficit_slope: float
    euclidean_action_slope: float
    euclidean_focusing_slope: float
    lorentzian_var_slope: float
    lorentzian_deficit_slope: float
    lorentzian_action_slope: float
    lorentzian_focusing_slope: float
    evidence: EvidenceTier = EvidenceTier.MODEL


def _focusing_log_abs_det(evaluation: ComplexMatterEvaluation) -> float:
    """Gauge-invariant ``ln |det F|`` of the focusing operator (``det g = 1`` for every gauge element)."""
    eigs = np.asarray(evaluation.focusing_eigenvalues, dtype=float)
    return float(np.sum(np.log(np.abs(eigs))))


def _fit_contraction_slope(
    points: Sequence[CarrollBulkContractionPoint],
    attr: str,
    *,
    allow_constrained: bool = False,
) -> float:
    tail = points[-3:] if len(points) >= 4 else points
    xs: list[float] = []
    ys: list[float] = []
    for pt in tail:
        if pt.status != "converged" and not (
            allow_constrained and pt.status == "constrained-converged"
        ):
            return float("nan")
        val = float(getattr(pt, attr))
        if not np.isfinite(val) or val <= 0.0:
            return float("nan")
        xs.append(float(pt.speed))
        ys.append(val)
    if len(xs) < 2:
        return float("nan")
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def scan_carroll_bulk_contraction(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    config: ComplexMatterConfig = _DEFAULT_CARROLL_CONFIG,
    *,
    speeds: Sequence[float] = (2.0, 4.0, 8.0, 16.0, 32.0),
    tol: float = 2e-9,
    max_iter: int = 12,
    gauge_slice: bool = False,
) -> CarrollBulkContractionReport:
    """Compare controlled ``O(c^-2)`` contraction against naive ``kappa -> 0`` scaling.

    Both scalings start from the same certified intrinsic ``kappa = 0``
    solution at every speed, use the same iteration budget, and solve the full
    equations by default. ``gauge_slice=True`` explicitly requests constrained
    equations at nonzero kappa; their slopes describe only that constrained
    model. Full and constrained certification are distinguished, using
    ``max(1e-8, 10 tol)`` at both finite-difference steps. Uncertified points
    keep a failure status and NaN residuals; numerical nonconvergence does not
    imply physical instability. Fits require every point in the last three
    speeds (or both speeds for a two-point scan) to be certified with strictly
    positive finite residuals; a missing sample never silently shortens a fit.
    The focusing residual compares ``ln |det F|``, which is invariant under
    the local ``Spin(4)`` / ``Spin^+(1,3)`` gauge transformations; the raw
    minimum eigenvalue of ``F`` is frame dependent on the Lorentzian side.
    """
    coords = complex_data.coords_array(reference_coords)
    tol_val = _validate_positive_scalar(tol, "tol")
    speed_vals = tuple(_validate_positive_scalar(c, "speed") for c in speeds)
    iter_budget = _validate_positive_int(max_iter, "max_iter")
    if len(speed_vals) < 2 or any(a >= b for a, b in pairwise(speed_vals)):
        raise ValueError("speeds must contain at least two strictly increasing finite positive values")

    ctrl_cfg = replace(config, scaling_mode="carroll")
    naive_cfg = replace(config, scaling_mode="naive")

    carroll_ref = solve_complex_bulk(
        complex_data,
        coords,
        ctrl_cfg,
        kappa=0.0,
        use_carroll_q=True,
        tol=tol_val,
    )
    if not carroll_ref.fully_converged:
        raise BulkDomainError("intrinsic Carroll reference did not certify full stationarity")
    ref_geom = carroll_ref.evaluation.geometry
    assert isinstance(ref_geom, CarrollBulkGeometry)
    q0 = carroll_ref.variables
    eps0 = ref_geom.hinge_carroll_deficits
    s_tot0 = carroll_ref.evaluation.total_action
    log_det_f0 = _focusing_log_abs_det(carroll_ref.evaluation)

    def _run_point(sign: int, c_val: float, mode: str) -> CarrollBulkContractionPoint:
        k_val = float(sign) / (c_val * c_val)
        cfg_pt = ctrl_cfg if mode == "carroll" else naive_cfg
        try:
            sol = solve_complex_bulk(
                complex_data,
                coords,
                cfg_pt,
                kappa=k_val,
                use_carroll_q=True,
                gauge_slice=gauge_slice,
                initial_vars=q0,
                tol=tol_val,
                max_iter=iter_budget,
            )
        except (BulkDomainError, ValueError, np.linalg.LinAlgError) as exc:
            nan_val = float("nan")
            return CarrollBulkContractionPoint(
                sign=sign,
                speed=c_val,
                kappa=k_val,
                scaling_mode=mode,
                status="domain-failure" if isinstance(exc, BulkDomainError) else "solver-error",
                failure_reason=str(exc),
                var_residual=nan_val,
                deficit_residual=nan_val,
                action_residual=nan_val,
                focusing_residual=nan_val,
                gradient_norm=nan_val,
                full_gradient_norm=nan_val,
                held_gradient_norm=nan_val,
                solution=None,
            )

        geom_k = sol.evaluation.geometry
        assert isinstance(geom_k, BulkComplexGeometry)
        if sol.fully_converged or (gauge_slice and sol.converged):
            status = "converged" if sol.fully_converged else "constrained-converged"
            reason = None
            var_res = float(np.linalg.norm(sol.variables - q0))
            def_res = (
                float(np.max(np.abs(geom_k.hinge_deficits / sqrt(abs(k_val)) - eps0)))
                if len(eps0) > 0
                else 0.0
            )
            act_res = abs(sol.evaluation.total_action - s_tot0)
            foc_res = abs(_focusing_log_abs_det(sol.evaluation) - log_det_f0)
        else:
            # Residuals of an uncertified point are not reported: NaN, never fitted.
            status = "not-converged"
            reason = (
                f"solver did not converge (slice_grad={sol.slice_gradient_norm:.3e}, "
                f"cert_grad={sol.certified_gradient_norm:.3e})"
            )
            var_res = def_res = act_res = foc_res = float("nan")
        return CarrollBulkContractionPoint(
            sign=sign,
            speed=c_val,
            kappa=k_val,
            scaling_mode=mode,
            status=status,
            failure_reason=reason,
            var_residual=var_res,
            deficit_residual=def_res,
            action_residual=act_res,
            focusing_residual=foc_res,
            gradient_norm=sol.slice_gradient_norm,
            full_gradient_norm=max(sol.gradient_norm, sol.certified_gradient_norm),
            held_gradient_norm=sol.held_gradient_norm,
            solution=sol,
        )

    euc_ctrl = tuple(_run_point(1, c_val, "carroll") for c_val in speed_vals)
    lor_ctrl = tuple(_run_point(-1, c_val, "carroll") for c_val in speed_vals)
    euc_naive = tuple(_run_point(1, c_val, "naive") for c_val in speed_vals)
    lor_naive = tuple(_run_point(-1, c_val, "naive") for c_val in speed_vals)

    return CarrollBulkContractionReport(
        carroll_reference=carroll_ref,
        speeds=speed_vals,
        gauge_slice=gauge_slice,
        max_iter=iter_budget,
        certification_threshold=max(1e-8, 10.0 * tol_val),
        euclidean_controlled_points=euc_ctrl,
        lorentzian_controlled_points=lor_ctrl,
        euclidean_naive_points=euc_naive,
        lorentzian_naive_points=lor_naive,
        euclidean_var_slope=_fit_contraction_slope(euc_ctrl, "var_residual", allow_constrained=gauge_slice),
        euclidean_deficit_slope=_fit_contraction_slope(euc_ctrl, "deficit_residual", allow_constrained=gauge_slice),
        euclidean_action_slope=_fit_contraction_slope(euc_ctrl, "action_residual", allow_constrained=gauge_slice),
        euclidean_focusing_slope=_fit_contraction_slope(euc_ctrl, "focusing_residual", allow_constrained=gauge_slice),
        lorentzian_var_slope=_fit_contraction_slope(lor_ctrl, "var_residual", allow_constrained=gauge_slice),
        lorentzian_deficit_slope=_fit_contraction_slope(lor_ctrl, "deficit_residual", allow_constrained=gauge_slice),
        lorentzian_action_slope=_fit_contraction_slope(lor_ctrl, "action_residual", allow_constrained=gauge_slice),
        lorentzian_focusing_slope=_fit_contraction_slope(lor_ctrl, "focusing_residual", allow_constrained=gauge_slice),
    )


@dataclass(frozen=True)
class DiscretizationComparisonReport:
    """Comparison of stationary solutions under ``symmetric_hopping`` vs ``simplicial_dirac``."""

    kappa: float
    symmetric_hopping: ComplexBulkSolution
    simplicial_dirac: ComplexBulkSolution
    variable_difference_norm: float
    max_deficit_difference: float
    action_difference: float
    focusing_margin_difference: float
    fermion_action_difference: float
    lifted_displacement_eigenvalue_difference: float
    evidence: EvidenceTier = EvidenceTier.MODEL


def _geometry_deficits(geom: BulkComplexGeometry | CarrollBulkGeometry) -> np.ndarray:
    if isinstance(geom, CarrollBulkGeometry):
        return geom.hinge_carroll_deficits
    return geom.hinge_deficits


def _geometry_areas(geom: BulkComplexGeometry | CarrollBulkGeometry) -> np.ndarray:
    if isinstance(geom, CarrollBulkGeometry):
        return geom.hinge_spatial_areas
    return geom.hinge_areas


def compare_matter_discretizations(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    base_config: ComplexMatterConfig = _DEFAULT_MATTER_CONFIG,
    *,
    kappa: float = 1.0,
    pin_interior_vertices: bool = False,
    tol: float = 1e-9,
) -> DiscretizationComparisonReport:
    """Solve and compare ``symmetric_hopping`` and ``simplicial_dirac`` matter discretizations.

    ``pin_interior_vertices`` is passed to both solves (needed on the mixed-causal
    Lorentzian ``1-to-5``, whose free-vertex problem has no stationary point).
    """
    k_val = _validate_finite_scalar(kappa, "kappa")
    tol_val = _validate_positive_scalar(tol, "tol")
    coords = complex_data.coords_array(reference_coords)

    cfg_sym = replace(base_config, fermion_discretization="symmetric_hopping")
    cfg_dir = replace(base_config, fermion_discretization="simplicial_dirac")

    sol_sym = solve_complex_bulk(
        complex_data,
        coords,
        cfg_sym,
        kappa=k_val,
        pin_interior_vertices=pin_interior_vertices,
        tol=tol_val,
    )
    sol_dir = solve_complex_bulk(
        complex_data,
        coords,
        cfg_dir,
        kappa=k_val,
        pin_interior_vertices=pin_interior_vertices,
        tol=tol_val,
    )

    def_sym = _geometry_deficits(sol_sym.evaluation.geometry)
    def_dir = _geometry_deficits(sol_dir.evaluation.geometry)
    max_def_diff = float(np.max(np.abs(def_sym - def_dir))) if len(def_sym) > 0 else 0.0

    disp_sym = sol_sym.lifted_modes.displacement_eigenvalues
    disp_dir = sol_dir.lifted_modes.displacement_eigenvalues
    disp_diff = float(np.linalg.norm(disp_sym - disp_dir)) if len(disp_sym) > 0 else 0.0

    return DiscretizationComparisonReport(
        kappa=k_val,
        symmetric_hopping=sol_sym,
        simplicial_dirac=sol_dir,
        variable_difference_norm=float(np.linalg.norm(sol_sym.variables - sol_dir.variables)),
        max_deficit_difference=max_def_diff,
        action_difference=abs(sol_sym.evaluation.total_action - sol_dir.evaluation.total_action),
        focusing_margin_difference=abs(
            sol_sym.evaluation.focusing_min_eigenvalue - sol_dir.evaluation.focusing_min_eigenvalue
        ),
        fermion_action_difference=abs(
            sol_sym.evaluation.fermion_action - sol_dir.evaluation.fermion_action
        ),
        lifted_displacement_eigenvalue_difference=disp_diff,
    )


@dataclass(frozen=True)
class RefinementLevelResult:
    """Solved dynamics and mode-count metrics for one level of the refinement ladder."""

    name: str
    n_simplices: int
    n_interior_vertices: int
    n_interior_edges: int
    n_interior_hinges: int
    displacement_rank: int
    bulk_count: int
    solution: ComplexBulkSolution
    max_abs_deficit: float
    min_focusing_eigenvalue: float
    mean_hinge_area: float


@dataclass(frozen=True)
class RefinementLadderReport:
    """Fixed-boundary ``1-to-5 -> 1-to-9 -> 1-to-13`` refinement ladder and ``2-to-4`` control."""

    kappa: float
    levels: tuple[RefinementLevelResult, ...]
    control_two_to_four: RefinementLevelResult
    evidence: EvidenceTier = EvidenceTier.MODEL


def run_refinement_ladder(
    config: ComplexMatterConfig = _DEFAULT_LADDER_CONFIG,
    *,
    kappa: float = 1.0,
    clock_scale: float = 0.25,
    pin_interior_vertices: bool = True,
    tol: float = 1e-9,
) -> RefinementLadderReport:
    """Solve coupled dynamics along ``1-to-5``, ``1-to-9``, ``1-to-13`` plus a ``2-to-4`` control.

    The ladder is Euclidean (``kappa > 0``): the nested levels use
    ``euclidean_nested_coordinates`` (volume-balanced simplices) and the
    ``2-to-4`` control uses ``carroll_connected_coordinates`` with
    ``clock_scale``. Pinned bulk solves of the Lorentzian ladder on
    Carroll-connected coordinates do not reach the certification threshold, so
    ``kappa <= 0`` is rejected.

    By default the interior vertices are pinned and only the bulk equations are
    solved; the residual displacement force is ``held_gradient_norm``. With
    free vertices the Euclidean ``1-to-9`` reduced action decreases
    monotonically towards a degenerate simplex, so there is no stationary point
    to certify (the free ``1-to-5`` problem does have one).
    """
    k_val = _validate_positive_scalar(kappa, "kappa")
    c_scale = _validate_positive_scalar(clock_scale, "clock_scale")
    tol_val = _validate_positive_scalar(tol, "tol")

    def _solve_level(
        cpx: SimplicialFourComplex, coords: np.ndarray
    ) -> RefinementLevelResult:
        sol = solve_complex_bulk(
            cpx,
            coords,
            config,
            kappa=k_val,
            pin_interior_vertices=pin_interior_vertices,
            tol=tol_val,
        )
        deficits = _geometry_deficits(sol.evaluation.geometry)
        areas = _geometry_areas(sol.evaluation.geometry)
        return RefinementLevelResult(
            name=cpx.name,
            n_simplices=len(cpx.simplices),
            n_interior_vertices=len(cpx.interior_vertices),
            n_interior_edges=len(cpx.interior_edges),
            n_interior_hinges=len(cpx.interior_triangles),
            displacement_rank=sol.lifted_modes.displacement_rank,
            bulk_count=sol.lifted_modes.bulk_count,
            solution=sol,
            max_abs_deficit=float(np.max(np.abs(deficits))) if len(deficits) > 0 else 0.0,
            min_focusing_eigenvalue=float(sol.evaluation.focusing_min_eigenvalue),
            mean_hinge_area=float(np.mean(areas)) if len(areas) > 0 else 0.0,
        )

    levels = tuple(
        _solve_level(cpx, euclidean_nested_coordinates(cpx)) for cpx in refinement_ladder()
    )
    c24 = pachner_two_to_four_complex()
    control = _solve_level(c24, carroll_connected_coordinates(c24, clock_scale=c_scale))
    return RefinementLadderReport(
        kappa=k_val,
        levels=levels,
        control_two_to_four=control,
    )
