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
) -> LiftedModeSpectrum:
    """Decompose an effective Hessian into flat-displacement and orthogonal bulk subspaces."""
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
    thresh = 1e-7 * max(1.0, float(np.max(np.abs(full_eigenvalues))))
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


@dataclass(frozen=True)
class ComplexBulkSolution:
    """Stationary solution, dual-step certification, split Hessian, and lifted-mode report."""

    evaluation: ComplexMatterEvaluation
    variables: np.ndarray
    use_carroll_q: bool
    gauge_slice: bool
    gradient: np.ndarray
    certified_gradient: np.ndarray
    gradient_norm: float
    certified_gradient_norm: float
    slice_gradient_norm: float
    hessian: np.ndarray
    lifted_modes: LiftedModeSpectrum
    iterations: int
    converged: bool
    evidence: EvidenceTier = EvidenceTier.MODEL


def solve_complex_bulk(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    config: ComplexMatterConfig = _DEFAULT_MATTER_CONFIG,
    *,
    kappa: float = 1.0,
    use_carroll_q: bool | None = None,
    gauge_slice: bool | None = None,
    initial_vars: Sequence[float] | np.ndarray | None = None,
    tol: float = 1e-9,
    max_iter: int = 25,
    fd_step: float | None = None,
    continuation_steps: int = 1,
) -> ComplexBulkSolution:
    """Solve coupled bulk Regge + matter equations on an arbitrary valid 4D simplicial complex."""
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
    slice_mode = (use_q and n_vint > 0) if gauge_slice is None else bool(gauge_slice)

    if initial_vars is not None:
        x_init = np.asarray(initial_vars, dtype=float).copy()
        if x_init.shape != (n_int,) or not np.all(np.isfinite(x_init)):
            raise ValueError(
                f"initial_vars must be finite with shape ({n_int},), got {x_init.shape}"
            )
    else:
        x_init = (
            complex_data.flat_clock_squares(coords)
            if use_q
            else complex_data.flat_interior_edge_squares(coords, k_val)
        )

    if fd_step is not None:
        step = _validate_positive_scalar(fd_step, "fd_step")
    elif is_car:
        nz_vals = np.abs(x_init[np.abs(x_init) > 0.0]) if n_int > 0 else np.empty(0)
        q_scale = float(np.median(nz_vals)) if nz_vals.size > 0 else 1.0
        step = min(1e-5, max(1e-6, 1e-4 * q_scale))
    elif use_q:
        nz_vals = np.abs(x_init[np.abs(x_init) > 0.0]) if n_int > 0 else np.empty(0)
        q_scale = float(np.median(nz_vals)) if nz_vals.size > 0 else 1.0
        base_q_step = min(1e-5, max(1e-6, 2e-4 * q_scale))
        step = min(3.5e-5, max(base_q_step, 3.5e-8 / abs(k_val)))
    else:
        step = 1e-6

    s_sp = complex_data.flat_interior_edge_squares(coords, 0.0)
    regge_grad_cache: dict[bytes, np.ndarray] = {}
    matter_sum_cache: dict[bytes, float] = {}

    def _to_s(x: np.ndarray) -> np.ndarray:
        return s_sp - k_val * x if use_q else x

    def _eval_regge_grad(x: np.ndarray) -> np.ndarray:
        key = np.ascontiguousarray(x, dtype=float).tobytes()
        cached = regge_grad_cache.get(key)
        if cached is not None:
            return cached
        if is_car:
            grad = evaluate_carroll_bulk_regge(
                complex_data, coords, x, newton_constant=config.newton_constant
            ).gradient
        elif use_q:
            g_s = evaluate_complex_regge(
                complex_data,
                coords,
                s_sp - k_val * x,
                kappa=k_val,
                newton_constant=config.newton_constant,
            ).gradient
            grad = (
                g_s / sqrt(abs(k_val))
                if config.scaling_mode == "carroll"
                else -k_val * g_s
            )
        else:
            g_s = evaluate_complex_regge(
                complex_data,
                coords,
                x,
                kappa=k_val,
                newton_constant=config.newton_constant,
            ).gradient
            grad = (
                -g_s / (k_val * sqrt(abs(k_val)))
                if config.scaling_mode == "carroll"
                else g_s
            )
        if len(regge_grad_cache) >= 4096:
            regge_grad_cache.clear()
        regge_grad_cache[key] = grad
        return grad

    def _eval_matter_scalar(x: np.ndarray, cfg: ComplexMatterConfig) -> float:
        if cfg.matter_weight == 0.0 or (not cfg.include_fermion and not cfg.include_boson):
            return 0.0
        key = np.ascontiguousarray(x, dtype=float).tobytes()
        cached = matter_sum_cache.get(key)
        if cached is None:
            ev = (
                evaluate_carroll_bulk_matter(complex_data, coords, x, cfg)
                if is_car
                else evaluate_complex_matter(complex_data, coords, _to_s(x), cfg, kappa=k_val)
            )
            cached = float(ev.fermion_action + ev.boson_action)
            if len(matter_sum_cache) >= 4096:
                matter_sum_cache.clear()
            matter_sum_cache[key] = cached
        return float(cfg.matter_weight * cached)

    def _dir_grad(
        x: np.ndarray,
        dirs: np.ndarray,
        h: float,
        cfg: ComplexMatterConfig,
    ) -> np.ndarray:
        if dirs.shape[1] == 0:
            return np.empty(0, dtype=float)
        g_reg = _eval_regge_grad(x)
        out = np.asarray(dirs.T @ g_reg, dtype=float).copy()
        if cfg.matter_weight > 0.0 and (cfg.include_fermion or cfg.include_boson):
            for col_idx in range(dirs.shape[1]):
                d = dirs[:, col_idx]
                dn = float(np.linalg.norm(d))
                if dn == 0.0:
                    continue
                unit_d = d / dn
                f_p = _eval_matter_scalar(x + h * unit_d, cfg)
                f_m = _eval_matter_scalar(x - h * unit_d, cfg)
                out[col_idx] += dn * (f_p - f_m) / (2.0 * h)
        return out

    def _split_hessian(x: np.ndarray, cfg: ComplexMatterConfig) -> np.ndarray:
        if n_int == 0:
            return np.zeros((0, 0), dtype=float)
        eye = np.eye(n_int, dtype=float)
        h_g = step
        grav_cols = [
            (_eval_regge_grad(x + h_g * eye[:, idx]) - _eval_regge_grad(x - h_g * eye[:, idx]))
            / (2.0 * h_g)
            for idx in range(n_int)
        ]
        h_grav = np.column_stack(grav_cols)
        h_grav = 0.5 * (h_grav + h_grav.T)

        if cfg.matter_weight == 0.0 or (not cfg.include_fermion and not cfg.include_boson):
            return h_grav

        h_mat = np.zeros((n_int, n_int), dtype=float)
        if is_car:
            nz_x = np.abs(x[np.abs(x) > 0.0])
            x_scale = float(np.median(nz_x)) if nz_x.size > 0 else 1.0
            base_hm = max(1e-5, min(1e-4, 1e-3 * x_scale), 10.0 * step)
        else:
            base_hm = max(1e-4, 10.0 * step)
        computed = False
        for factor in (1.0, 0.5, 0.25):
            hm = base_hm * factor
            try:
                f00 = _eval_matter_scalar(x, cfg)
                f_plus = [_eval_matter_scalar(x + hm * eye[:, i], cfg) for i in range(n_int)]
                f_minus = [_eval_matter_scalar(x - hm * eye[:, i], cfg) for i in range(n_int)]
                inv_hm2 = 1.0 / (hm * hm)
                for i in range(n_int):
                    h_mat[i, i] = (f_plus[i] - 2.0 * f00 + f_minus[i]) * inv_hm2
                for i in range(n_int):
                    for j in range(i + 1, n_int):
                        f_pp = _eval_matter_scalar(x + hm * eye[:, i] + hm * eye[:, j], cfg)
                        if n_int <= 10:
                            f_mm = _eval_matter_scalar(
                                x - hm * eye[:, i] - hm * eye[:, j], cfg
                            )
                            val = (
                                (f_pp - f_plus[i] - f_plus[j] + f00)
                                + (f_mm - f_minus[i] - f_minus[j] + f00)
                            ) * (0.5 * inv_hm2)
                        else:
                            val = (f_pp - f_plus[i] - f_plus[j] + f00) * inv_hm2
                        h_mat[i, j] = val
                        h_mat[j, i] = val
                computed = True
                break
            except (BulkDomainError, ValueError):
                continue
        if not computed:
            raise BulkDomainError("failed to evaluate split matter Hessian within valid domain")
        h_eff = h_grav + h_mat
        return 0.5 * (h_eff + h_eff.T)

    if n_int == 0:
        ev0 = (
            evaluate_carroll_bulk_matter(complex_data, coords, x_init, config)
            if is_car
            else evaluate_complex_matter(complex_data, coords, _to_s(x_init), config, kappa=k_val)
        )
        empty_vec = np.empty(0, dtype=float)
        empty_mat = np.zeros((0, 0), dtype=float)
        return ComplexBulkSolution(
            evaluation=ev0,
            variables=x_init.copy(),
            use_carroll_q=use_q,
            gauge_slice=slice_mode,
            gradient=empty_vec,
            certified_gradient=empty_vec.copy(),
            gradient_norm=0.0,
            certified_gradient_norm=0.0,
            slice_gradient_norm=0.0,
            hessian=empty_mat,
            lifted_modes=analyze_lifted_modes(
                complex_data, coords, empty_mat, kappa=k_val, is_carroll=is_car
            ),
            iterations=0,
            converged=True,
        )

    cert_thresh = max(1e-8, 10.0 * tol_val)
    total_iterations = 0
    solver_converged = False
    x_star = x_init.copy()
    q_slice_basis: np.ndarray | None = None

    effective_stages = (
        1
        if (config.matter_weight == 0.0 or (not config.include_fermion and not config.include_boson))
        else cont_steps
    )

    if n_vint == 0:
        # Case A: direct damped Newton in x
        eye_int = np.eye(n_int, dtype=float)
        x_cur = x_init.copy()
        for stage in range(1, effective_stages + 1):
            w_stage = config.matter_weight * (float(stage) / float(effective_stages))
            cfg_stage = replace(config, matter_weight=w_stage)
            g_cur = _dir_grad(x_cur, eye_int, step, cfg_stage)
            g_norm = float(np.linalg.norm(g_cur))
            tiny_streak = 0
            for _ in range(max_iter_val):
                if g_norm < tol_val:
                    break
                h_cur = _split_hessian(x_cur, cfg_stage)
                dx = _cap_step(_solve_linear_with_fallback(h_cur, -g_cur), 0.15)
                accepted = False
                eta = 1.0
                max_h_a = 2 if g_norm < cert_thresh else 10
                for _ in range(max_h_a):
                    x_try = x_cur + eta * dx
                    try:
                        g_try = _dir_grad(x_try, eye_int, step, cfg_stage)
                    except (BulkDomainError, ValueError):
                        eta *= 0.5
                        continue
                    g_try_norm = float(np.linalg.norm(g_try))
                    if g_try_norm <= (1.0 - 1e-4 * eta) * g_norm or g_try_norm < tol_val:
                        tiny_step = eta < 0.02 and g_try_norm > 0.99 * g_norm
                        tiny_streak = tiny_streak + 1 if tiny_step else 0
                        x_cur = x_try
                        g_cur = g_try
                        g_norm = g_try_norm
                        accepted = True
                        total_iterations += 1
                        break
                    eta *= 0.5
                if not accepted or tiny_streak >= 2:
                    break
            solver_converged = bool(g_norm < cert_thresh)
        x_star = x_cur
    else:
        # Case B: curvilinear Schur-complement (y, z*(y)) + unsymmetric Broyden solver
        int_verts = complex_data.interior_vertices
        v_idx = complex_data.vertex_index
        use_clock_slice = is_car or (use_q and slice_mode)
        n_y = n_vint if use_clock_slice else 4 * n_vint

        j0 = (
            complex_data.carroll_displacement_jacobian(coords)
            if use_clock_slice
            else complex_data.vertex_displacement_jacobian(coords, k_val)
        )
        u0, sv0, _ = np.linalg.svd(j0, full_matrices=True)
        expected_rank = 4 * n_vint
        if (
            sv0.size < expected_rank
            or float(sv0[0]) == 0.0
            or float(sv0[expected_rank - 1]) <= 1e-12 * float(sv0[0])
        ):
            raise BulkDomainError("degenerate displacement Jacobian at reference coordinates")
        q_perp = u0[:, expected_rank:]
        n_z = int(q_perp.shape[1])

        def _shifted_coords(y: np.ndarray) -> np.ndarray:
            c_sh = coords.copy()
            if use_clock_slice:
                for k_i, v_lbl in enumerate(int_verts):
                    c_sh[v_idx[v_lbl], 0] += float(y[k_i])
            else:
                for k_i, v_lbl in enumerate(int_verts):
                    c_sh[v_idx[v_lbl]] += y[4 * k_i : 4 * k_i + 4]
            return c_sh

        def _x_flat(y: np.ndarray) -> np.ndarray:
            c_sh = _shifted_coords(y)
            if use_clock_slice:
                return complex_data.flat_clock_squares(c_sh)
            if use_q:
                return (s_sp - complex_data.flat_interior_edge_squares(c_sh, k_val)) / k_val
            return complex_data.flat_interior_edge_squares(c_sh, k_val)

        def _jy(y: np.ndarray) -> np.ndarray:
            c_sh = _shifted_coords(y)
            if use_clock_slice:
                return complex_data.carroll_displacement_jacobian(c_sh)[:, 0::4]
            if use_q:
                return -(1.0 / k_val) * complex_data.vertex_displacement_jacobian(c_sh, k_val)
            return complex_data.vertex_displacement_jacobian(c_sh, k_val)

        def _x_of_yz(y: np.ndarray, z: np.ndarray) -> np.ndarray:
            base = _x_flat(y)
            return base + q_perp @ z if n_z > 0 else base

        y_cur = np.zeros(n_y, dtype=float)
        z_cur = np.zeros(n_z, dtype=float)

        if initial_vars is not None:
            for _ in range(5):
                res = _x_of_yz(y_cur, z_cur) - x_init
                res_norm = float(np.linalg.norm(res))
                if res_norm < 1e-13:
                    break
                j_gn = _jy(y_cur) if n_z == 0 else np.column_stack([_jy(y_cur), q_perp])
                delta_yz, *_ = np.linalg.lstsq(j_gn, -res, rcond=None)
                dy_gn = delta_yz[:n_y]
                dz_gn = delta_yz[n_y:]
                alpha = 1.0
                accepted_gn = False
                for _ in range(8):
                    y_try = y_cur + alpha * dy_gn
                    z_try = z_cur + alpha * dz_gn
                    res_try = _x_of_yz(y_try, z_try) - x_init
                    if float(np.linalg.norm(res_try)) < res_norm:
                        y_cur, z_cur = y_try, z_try
                        accepted_gn = True
                        break
                    alpha *= 0.5
                if not accepted_gn:
                    break

        inner_tol = min(1e-11, 0.01 * tol_val)

        def _regge_hz(x_base: np.ndarray) -> np.ndarray:
            cols: list[np.ndarray] = []
            for a in range(n_z):
                qa = q_perp[:, a]
                gp = q_perp.T @ _eval_regge_grad(x_base + step * qa)
                gm = q_perp.T @ _eval_regge_grad(x_base - step * qa)
                cols.append((gp - gm) / (2.0 * step))
            hz_mat = np.column_stack(cols)
            return 0.5 * (hz_mat + hz_mat.T)

        def _full_hz(x_base: np.ndarray, cfg_cur: ComplexMatterConfig) -> np.ndarray:
            cols: list[np.ndarray] = []
            for a in range(n_z):
                qa = q_perp[:, a]
                gp = _dir_grad(x_base + step * qa, q_perp, step, cfg_cur)
                gm = _dir_grad(x_base - step * qa, q_perp, step, cfg_cur)
                cols.append((gp - gm) / (2.0 * step))
            hz_mat = np.column_stack(cols)
            return 0.5 * (hz_mat + hz_mat.T)

        def _solve_z(
            y_val: np.ndarray,
            z_start: np.ndarray,
            cfg_cur: ComplexMatterConfig,
            hz_hint: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            if n_z == 0:
                return np.empty(0, dtype=float), np.empty(0, dtype=float), None
            base_x = _x_flat(y_val)
            z_val = z_start.copy()
            r_z = _dir_grad(base_x + q_perp @ z_val, q_perp, step, cfg_cur)
            r_norm = float(np.linalg.norm(r_z))
            if r_norm < inner_tol:
                return z_val, r_z, hz_hint

            hz_mat = _regge_hz(base_x + q_perp @ z_val) if hz_hint is None else hz_hint
            used_full_hz = False
            for _ in range(25):
                if r_norm < inner_tol:
                    break
                dz = _cap_step(_solve_linear_with_fallback(hz_mat, -r_z), 0.1)
                accepted_z = False
                eta_z = 1.0
                max_hz = 2 if r_norm < cert_thresh else 8
                for _ in range(max_hz):
                    z_try = z_val + eta_z * dz
                    try:
                        r_try = _dir_grad(base_x + q_perp @ z_try, q_perp, step, cfg_cur)
                    except (BulkDomainError, ValueError):
                        eta_z *= 0.5
                        continue
                    r_try_norm = float(np.linalg.norm(r_try))
                    if r_try_norm < r_norm:
                        z_val = z_try
                        if r_try_norm > 0.3 * r_norm and r_try_norm >= tol_val:
                            hz_mat = _regge_hz(base_x + q_perp @ z_val)
                        r_z = r_try
                        r_norm = r_try_norm
                        accepted_z = True
                        break
                    eta_z *= 0.5
                if not accepted_z:
                    if r_norm < cert_thresh:
                        break
                    if not used_full_hz:
                        hz_mat = _full_hz(base_x + q_perp @ z_val, cfg_cur)
                        used_full_hz = True
                    else:
                        break
            return z_val, r_z, hz_mat

        def _initial_b(
            y_val: np.ndarray,
            z_val: np.ndarray,
            cfg_cur: ComplexMatterConfig,
        ) -> np.ndarray:
            z_off = q_perp @ z_val if n_z > 0 else np.zeros(n_int, dtype=float)
            eye_y = np.eye(n_y, dtype=float)
            for hy in (5e-4, 2.5e-4, 1.25e-4):
                try:
                    g0_reg = _jy(y_val).T @ _eval_regge_grad(_x_flat(y_val) + z_off)
                    h_grav_y = np.zeros((n_y, n_y), dtype=float)
                    for a in range(n_y):
                        y_p = y_val + hy * eye_y[:, a]
                        ga_reg = _jy(y_p).T @ _eval_regge_grad(_x_flat(y_p) + z_off)
                        h_grav_y[:, a] = (ga_reg - g0_reg) / hy

                    h_mat_y = np.zeros((n_y, n_y), dtype=float)
                    if cfg_cur.matter_weight > 0.0 and (
                        cfg_cur.include_fermion or cfg_cur.include_boson
                    ):
                        f0 = _eval_matter_scalar(_x_flat(y_val) + z_off, cfg_cur)
                        f_p = [
                            _eval_matter_scalar(_x_flat(y_val + hy * eye_y[:, a]) + z_off, cfg_cur)
                            for a in range(n_y)
                        ]
                        f_m = [
                            _eval_matter_scalar(_x_flat(y_val - hy * eye_y[:, a]) + z_off, cfg_cur)
                            for a in range(n_y)
                        ]
                        inv_hy2 = 1.0 / (hy * hy)
                        for a in range(n_y):
                            h_mat_y[a, a] = (f_p[a] - 2.0 * f0 + f_m[a]) * inv_hy2
                        for a in range(n_y):
                            for b in range(a + 1, n_y):
                                f_ab = _eval_matter_scalar(
                                    _x_flat(y_val + hy * eye_y[:, a] + hy * eye_y[:, b]) + z_off,
                                    cfg_cur,
                                )
                                val = (f_ab - f_p[a] - f_p[b] + f0) * inv_hy2
                                h_mat_y[a, b] = val
                                h_mat_y[b, a] = val

                    b_init = h_mat_y + h_grav_y
                    return 0.5 * (b_init + b_init.T)
                except (BulkDomainError, ValueError):
                    continue
            raise BulkDomainError("failed to initialize outer Schur Jacobian within valid domain")

        def _exact_fd_b(
            y_val: np.ndarray,
            z_val: np.ndarray,
            r_val: np.ndarray,
            cfg_cur: ComplexMatterConfig,
            hz_hint: np.ndarray | None,
        ) -> np.ndarray:
            eye_y = np.eye(n_y, dtype=float)
            for hy in (1e-4, 5e-5, 2.5e-5):
                try:
                    cols: list[np.ndarray] = []
                    for a in range(n_y):
                        y_p = y_val + hy * eye_y[:, a]
                        z_p, _, _ = _solve_z(y_p, z_val, cfg_cur, hz_hint)
                        r_p = _dir_grad(_x_of_yz(y_p, z_p), _jy(y_p), step, cfg_cur)
                        cols.append((r_p - r_val) / hy)
                    return np.column_stack(cols)
                except (BulkDomainError, ValueError):
                    continue
            raise BulkDomainError("failed to recompute exact outer Schur Jacobian within valid domain")

        hz_cached: np.ndarray | None = None
        for stage in range(1, effective_stages + 1):
            w_stage = config.matter_weight * (float(stage) / float(effective_stages))
            cfg_stage = replace(config, matter_weight=w_stage)

            z_cur, r_z, hz_cached = _solve_z(y_cur, z_cur, cfg_stage, hz_cached)
            r_cur = _dir_grad(_x_of_yz(y_cur, z_cur), _jy(y_cur), step, cfg_stage)
            norm_r = float(np.linalg.norm(r_cur))
            norm_rz = float(np.linalg.norm(r_z))

            if norm_r < tol_val and norm_rz < tol_val:
                solver_converged = True
                continue

            b_mat = (
                _exact_fd_b(y_cur, z_cur, r_cur, cfg_stage, hz_cached)
                if use_clock_slice
                else _initial_b(y_cur, z_cur, cfg_stage)
            )
            refreshed_b = use_clock_slice
            tiny_streak_y = 0
            for _ in range(max_iter_val):
                if norm_r < tol_val and norm_rz < tol_val:
                    break
                dy = _cap_step(_solve_linear_with_fallback(b_mat, -r_cur), 0.15)
                accepted_y = False
                eta_y = 1.0
                max_halvings = 2 if (norm_r < cert_thresh and norm_rz < cert_thresh) else 10
                for _ in range(max_halvings):
                    y_try = y_cur + eta_y * dy
                    try:
                        z_try, rz_try, hz_try = _solve_z(y_try, z_cur, cfg_stage, hz_cached)
                        r_try = _dir_grad(_x_of_yz(y_try, z_try), _jy(y_try), step, cfg_stage)
                    except (BulkDomainError, ValueError):
                        eta_y *= 0.5
                        continue
                    norm_r_try = float(np.linalg.norm(r_try))
                    if norm_r_try <= (1.0 - 1e-4 * eta_y) * norm_r or norm_r_try < tol_val:
                        tiny_step = eta_y < 0.02 and norm_r_try > 0.99 * norm_r
                        tiny_streak_y = tiny_streak_y + 1 if tiny_step else 0
                        sv_vec = y_try - y_cur
                        yv_vec = r_try - r_cur
                        sv_sq = float(sv_vec @ sv_vec)
                        if sv_sq > 0.0:
                            b_mat = b_mat + np.outer(yv_vec - b_mat @ sv_vec, sv_vec) / sv_sq
                        y_cur = y_try
                        z_cur = z_try
                        r_z = rz_try
                        hz_cached = hz_try
                        r_cur = r_try
                        norm_r = norm_r_try
                        norm_rz = float(np.linalg.norm(r_z))
                        accepted_y = True
                        refreshed_b = False
                        total_iterations += 1
                        break
                    eta_y *= 0.5

                if not accepted_y:
                    if norm_r < cert_thresh and norm_rz < cert_thresh:
                        break
                    if not refreshed_b:
                        b_mat = _exact_fd_b(y_cur, z_cur, r_cur, cfg_stage, hz_cached)
                        refreshed_b = True
                    else:
                        break
                elif tiny_streak_y >= 2:
                    break

            solver_converged = bool(norm_r < cert_thresh and norm_rz < cert_thresh)

        x_star = _x_of_yz(y_cur, z_cur)
        if slice_mode:
            span_mat = _jy(y_cur) if n_z == 0 else np.column_stack([_jy(y_cur), q_perp])
            q_slice_basis, _ = np.linalg.qr(span_mat, mode="reduced")

    evaluation = (
        evaluate_carroll_bulk_matter(complex_data, coords, x_star, config)
        if is_car
        else evaluate_complex_matter(complex_data, coords, _to_s(x_star), config, kappa=k_val)
    )
    h_eff = _split_hessian(x_star, config)
    eye_full = np.eye(n_int, dtype=float)
    gradient = _dir_grad(x_star, eye_full, step, config)
    certified_gradient = _dir_grad(x_star, eye_full, 2.0 * step, config)
    gradient_norm = float(np.linalg.norm(gradient))
    certified_gradient_norm = float(np.linalg.norm(certified_gradient))

    if slice_mode and q_slice_basis is not None:
        slice_gradient_norm = float(np.linalg.norm(q_slice_basis.T @ certified_gradient))
    else:
        slice_gradient_norm = certified_gradient_norm

    if slice_mode and n_vint > 0 and not is_car:
        converged = bool(solver_converged and slice_gradient_norm < cert_thresh)
    else:
        converged = bool(
            solver_converged
            and slice_gradient_norm < cert_thresh
            and certified_gradient_norm < cert_thresh
        )

    lifted = analyze_lifted_modes(
        complex_data,
        coords,
        h_eff,
        kappa=k_val,
        is_carroll=is_car,
    )
    return ComplexBulkSolution(
        evaluation=evaluation,
        variables=x_star.copy(),
        use_carroll_q=use_q,
        gauge_slice=slice_mode,
        gradient=gradient,
        certified_gradient=certified_gradient,
        gradient_norm=gradient_norm,
        certified_gradient_norm=certified_gradient_norm,
        slice_gradient_norm=slice_gradient_norm,
        hessian=h_eff,
        lifted_modes=lifted,
        iterations=total_iterations,
        converged=converged,
    )


@dataclass(frozen=True)
class CarrollBulkContractionPoint:
    """Single ``kappa = sign / c^2`` dynamical solution point compared against intrinsic ``kappa = 0``."""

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
    solution: ComplexBulkSolution | None = None


@dataclass(frozen=True)
class CarrollBulkContractionReport:
    """Two-sided controlled ``O(c^-2)`` dynamical contraction vs naive scaling breakdown."""

    carroll_reference: ComplexBulkSolution
    speeds: tuple[float, ...]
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


def _fit_contraction_slope(
    points: Sequence[CarrollBulkContractionPoint],
    attr: str,
) -> float:
    tail = points[-3:] if len(points) >= 4 else points
    xs: list[float] = []
    ys: list[float] = []
    for pt in tail:
        if pt.status != "converged":
            continue
        val = float(getattr(pt, attr))
        if np.isfinite(val) and val > 1e-13:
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
    tol: float = 1e-9,
) -> CarrollBulkContractionReport:
    """Compare controlled ``O(c^-2)`` contraction against naive ``kappa -> 0`` scaling."""
    coords = complex_data.coords_array(reference_coords)
    tol_val = _validate_positive_scalar(tol, "tol")
    speed_vals = tuple(_validate_positive_scalar(c, "speed") for c in speeds)
    if len(speed_vals) < 2 or len(set(speed_vals)) < 2:
        raise ValueError("speeds must contain at least two distinct finite positive values")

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
    ref_geom = carroll_ref.evaluation.geometry
    assert isinstance(ref_geom, CarrollBulkGeometry)
    q0 = carroll_ref.variables
    eps0 = ref_geom.hinge_carroll_deficits
    s_tot0 = carroll_ref.evaluation.total_action
    f_min0 = carroll_ref.evaluation.focusing_min_eigenvalue

    def _run_point(sign: int, c_val: float, mode: str) -> CarrollBulkContractionPoint:
        k_val = float(sign) / (c_val * c_val)
        cfg_pt = ctrl_cfg if mode == "carroll" else naive_cfg
        warm = q0 if mode == "carroll" else None
        try:
            sol = solve_complex_bulk(
                complex_data,
                coords,
                cfg_pt,
                kappa=k_val,
                use_carroll_q=True,
                initial_vars=warm,
                tol=tol_val,
            )
        except (BulkDomainError, ValueError) as exc:
            nan_val = float("nan")
            return CarrollBulkContractionPoint(
                sign=sign,
                speed=c_val,
                kappa=k_val,
                scaling_mode=mode,
                status="unstable-naive-limit" if mode == "naive" else "domain-failure",
                failure_reason=str(exc),
                var_residual=nan_val,
                deficit_residual=nan_val,
                action_residual=nan_val,
                focusing_residual=nan_val,
                gradient_norm=nan_val,
                full_gradient_norm=nan_val,
                solution=None,
            )

        geom_k = sol.evaluation.geometry
        assert isinstance(geom_k, BulkComplexGeometry)
        var_res = float(np.linalg.norm(sol.variables - q0))
        def_res = (
            float(np.max(np.abs(geom_k.hinge_deficits / sqrt(abs(k_val)) - eps0)))
            if len(eps0) > 0
            else 0.0
        )
        act_res = abs(sol.evaluation.total_action - s_tot0)
        foc_res = abs(sol.evaluation.focusing_min_eigenvalue - f_min0)
        status = "converged" if sol.converged else "not-converged"
        reason = (
            None
            if sol.converged
            else (
                f"solver did not converge (slice_grad={sol.slice_gradient_norm:.3e}, "
                f"cert_grad={sol.certified_gradient_norm:.3e})"
            )
        )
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
            full_gradient_norm=sol.certified_gradient_norm,
            solution=sol,
        )

    euc_ctrl = tuple(_run_point(1, c_val, "carroll") for c_val in speed_vals)
    lor_ctrl = tuple(_run_point(-1, c_val, "carroll") for c_val in speed_vals)
    euc_naive = tuple(_run_point(1, c_val, "naive") for c_val in speed_vals)
    lor_naive = tuple(_run_point(-1, c_val, "naive") for c_val in speed_vals)

    return CarrollBulkContractionReport(
        carroll_reference=carroll_ref,
        speeds=speed_vals,
        euclidean_controlled_points=euc_ctrl,
        lorentzian_controlled_points=lor_ctrl,
        euclidean_naive_points=euc_naive,
        lorentzian_naive_points=lor_naive,
        euclidean_var_slope=_fit_contraction_slope(euc_ctrl, "var_residual"),
        euclidean_deficit_slope=_fit_contraction_slope(euc_ctrl, "deficit_residual"),
        euclidean_action_slope=_fit_contraction_slope(euc_ctrl, "action_residual"),
        euclidean_focusing_slope=_fit_contraction_slope(euc_ctrl, "focusing_residual"),
        lorentzian_var_slope=_fit_contraction_slope(lor_ctrl, "var_residual"),
        lorentzian_deficit_slope=_fit_contraction_slope(lor_ctrl, "deficit_residual"),
        lorentzian_action_slope=_fit_contraction_slope(lor_ctrl, "action_residual"),
        lorentzian_focusing_slope=_fit_contraction_slope(lor_ctrl, "focusing_residual"),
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
    tol: float = 1e-9,
) -> DiscretizationComparisonReport:
    """Solve and compare ``symmetric_hopping`` and ``simplicial_dirac`` matter discretizations."""
    k_val = _validate_finite_scalar(kappa, "kappa")
    tol_val = _validate_positive_scalar(tol, "tol")
    coords = complex_data.coords_array(reference_coords)

    cfg_sym = replace(base_config, fermion_discretization="symmetric_hopping")
    cfg_dir = replace(base_config, fermion_discretization="simplicial_dirac")

    sol_sym = solve_complex_bulk(complex_data, coords, cfg_sym, kappa=k_val, tol=tol_val)
    sol_dir = solve_complex_bulk(complex_data, coords, cfg_dir, kappa=k_val, tol=tol_val)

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
    tol: float = 1e-9,
) -> RefinementLadderReport:
    """Solve coupled dynamics along ``1-to-5``, ``1-to-9``, ``1-to-13`` plus ``2-to-4`` control."""
    k_val = _validate_finite_scalar(kappa, "kappa")
    c_scale = _validate_positive_scalar(clock_scale, "clock_scale")
    tol_val = _validate_positive_scalar(tol, "tol")

    def _solve_level(cpx: SimplicialFourComplex) -> RefinementLevelResult:
        coords = carroll_connected_coordinates(cpx, clock_scale=c_scale)
        sol = solve_complex_bulk(cpx, coords, config, kappa=k_val, tol=tol_val)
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

    levels = tuple(_solve_level(cpx) for cpx in refinement_ladder())
    control = _solve_level(pachner_two_to_four_complex())
    return RefinementLadderReport(
        kappa=k_val,
        levels=levels,
        control_two_to_four=control,
    )
