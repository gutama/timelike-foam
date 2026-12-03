"""Coherent intertwiners peaked on classical tetrahedral geometry across three causal regimes.

Bridges ``SpacetimeTetrahedron`` (classical intrinsic face fluxes ``F_f`` obeying
``sum_f F_f = 0`` and ``-B_f^2 = Q_kappa(F_f) = F_{f,0}^2 + kappa (F_{f,1}^2 + F_{f,2}^2)``)
to quantum coherent intertwiners across all three causal geometries:

1. **Finite-dimensional Clifford-Weyl harmonic coherent intertwiners (Tier A).**
   For every ``kappa`` and every nonzero face flux ``F_f`` (spacelike, timelike,
   or null), ``face_coherent_state`` builds the exact harmonic polynomial
   ``(m_f . x)^{l_f}`` in ``V_{l_f}(kappa) = ker(kappa d_0^2 + d_1^2 + d_2^2)``
   obeying ``L(F_f) |F_f> = lambda_f l_f |F_f>`` with
   ``L(F) = F_0 L_3 - F_1 L_2 + F_2 L_1``.
   - At ``kappa > 0`` (spacelike), the Fischer metric ``G_{F,kappa}`` is the
     exact positive-definite Gaussian ``L^2`` inner product on ``V_l(kappa)``.
     Projecting onto ``Inv_kappa`` gives the exact Livine-Speziale coherent
     intertwiner (= ``SO(3)`` Haar average), recovering Euclidean dihedral
     cosines at rate ``O(1/l)`` and suppressing broken closure exponentially.
   - At ``kappa < 0`` (timelike), ``G_{F,kappa}`` is an exact ``SO^+(1,2)``-invariant
     Krein metric on ``V_l(kappa)`` whose restriction to the weight-zero subspace
     (and hence all of ``Inv_kappa``) is strictly positive definite. Krein
     projection produces an exact ``SO^+(1,2)``-invariant ray in ``Inv_kappa``.
     Because ``Inv_kappa`` is Wick-isospectral to ``Inv_{|kappa|}``, however,
     the finite-dimensional pairwise dihedral operator ``O_{fg} / (kappa l_f l_g)``
     is bounded in ``[-1 - 1/l, 1 + 1/l]`` and **cannot** reproduce hyperbolic
     dihedral invariants ``|cosh eta_{fg}| > 1`` at large ``l``.
   - At ``kappa = 0`` (null), the ``kappa -> 0+/-`` contraction limit of the CW
     coherent intertwiner converges at ``O(kappa)`` to a canonical ray inside
     ``Inv_0^lim subset Inv_0``, while direct projection onto ``Inv_0`` measures
     the projection weight in ``Inv_0^lim`` versus the null excess.

2. **Unitary group-averaged coherent intertwiners across all three regimes.**
   - **Spacelike (``kappa > 0``, Tier A):** exact ``SU(2)`` Gauss-Legendre group
     averaging over Perelomov/Livine-Speziale spinors for any integer or
     half-integer spins ``j_f >= 1/2``; cross-validates the finite CW Fischer
     projection at integer spins to machine precision.
   - **Timelike (``kappa < 0``, spacelike faces, Tier B):** exact analytic
     ``SU(1,1)`` Perelomov overlaps in the infinite-dimensional unitary discrete
     series ``D_{k_f}^+`` and ``D_{k_f}^-`` integrated over ``SU(1,1)`` with
     explicit rapidity-cutoff tail bound (no Hilbert-space cutoff truncation).
     Recovers all six hyperbolic dihedral invariants ``+/- cosh eta_{fg}``
     (magnitude ``> 1``) at rate ``O(1/k)`` and exponentially suppresses broken
     closure. Timelike faces (``Q_kappa(F_f) < 0``) belong to the distributional
     continuous series ``C_s^epsilon`` and remain outside this discrete-series
     integrator.
   - **Null (``kappa = 0``, Tier B):** unitary ``ISO(2)`` Bargmann induced
     representations ``H_{rho_f} = L^2(S^1)`` with Casimir
     ``L_1^2 + L_2^2 = rho_f^2 = |F_{f,perp}|^2``. Integrating ``R^2``
     analytically imposes exact transverse closure on the 4-bar linkage (or
     rigid triangle when one face has ``rho_f = 0``), and ``SO(2)`` averaging
     evaluates in closed form via modified Bessel functions ``I_{|M|}``.
     Recovers all six ``ISO(2)``-invariant Bargmann dot products
     ``P_{fg} = F_{f,perp} . F_{g,perp}`` and chiral cross products
     ``X_{fg} = F_{f,perp} x F_{g,perp}`` at rate ``O(1/sigma)`` while
     exponentially suppressing broken transverse closure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, factorial, pi, sqrt

import numpy as np
from scipy.special import ive

from .closure_invariants import (
    ClosureInvariantSpace,
    FaceSpinCarrier,
    associated_graded,
    closure_invariant_space,
    face_monomials,
    face_spin_carrier,
    subspace_residual,
    x0_degree_grading,
)
from .conventions import CHSeries, EvidenceTier
from .intertwiners import TimelikeIntertwinerBasis
from .representations import (
    coherent_tail_bound,
    discrete_series_generators,
    perelomov_coherent_state,
)
from .spacetime_tetrahedron import (
    SpacetimeTetrahedron,
    TetrahedronCausalType,
)

Pair = tuple[int, int]
_PAIRS: tuple[Pair, ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


# ---------------------------------------------------------------------------
# Reference tetrahedral geometries and area-matched spin helpers
# ---------------------------------------------------------------------------


def regular_spacelike_tetrahedron(
    kappa: float = 1.0,
    *,
    labels: tuple[int, int, int, int] = (0, 1, 2, 3),
) -> SpacetimeTetrahedron:
    """Equal-area regular spacelike tetrahedron for ``kappa > 0``.

    For every ``kappa > 0``, all six edges have squared length ``-2``, all four
    faces have metric area ``sqrt(3)/2``, and all six pairwise dihedral cosines
    equal ``-1/3``.
    """

    k_val = float(kappa)
    if not np.isfinite(k_val) or k_val <= 0.0:
        raise ValueError("regular_spacelike_tetrahedron requires finite kappa > 0")
    inv_rt = 1.0 / sqrt(k_val)
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [inv_rt, 1.0, 0.0],
            [inv_rt, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    return SpacetimeTetrahedron.from_intrinsic_coordinates(coords, kappa=k_val, labels=labels)


def equal_area_timelike_disphenoid(
    height: float = 0.35,
    *,
    kappa: float = -1.0,
    labels: tuple[int, int, int, int] = (0, 1, 2, 3),
) -> SpacetimeTetrahedron:
    """Equal-area timelike disphenoid with four spacelike faces in ``(D+, D+, D-, D-)`` balance.

    Intrinsic vertices ``(0, +/-1, 0)`` and ``(height, 0, +/-1)`` satisfy
    ``Q_kappa(F_f) = 1 - |kappa| height^2 > 0`` whenever ``0 < |height| < 1/sqrt(|kappa|)``.
    All four faces are congruent spacelike triangles with equal metric area and
    strictly hyperbolic pairwise dihedral cosines ``+/- cosh(eta)`` of magnitude ``> 1``.
    """

    k_val = float(kappa)
    h_val = float(height)
    if not np.isfinite(k_val) or k_val >= 0.0:
        raise ValueError("equal_area_timelike_disphenoid requires finite kappa < 0")
    if not np.isfinite(h_val) or h_val <= 0.0 or abs(k_val) * h_val * h_val >= 1.0:
        raise ValueError("height must satisfy 0 < height < 1 / sqrt(|kappa|) so all faces are spacelike")
    coords = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [h_val, 0.0, 1.0],
            [h_val, 0.0, -1.0],
        ],
        dtype=float,
    )
    return SpacetimeTetrahedron.from_intrinsic_coordinates(coords, kappa=k_val, labels=labels)


def area_matched_spins(
    tetrahedron: SpacetimeTetrahedron,
    scale: float,
    *,
    minimum_spin: int = 1,
) -> tuple[int, int, int, int]:
    """Choose positive integer spins ``l_f ~ scale * A_f`` matching the classical face areas."""

    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be a finite positive scalar")
    if isinstance(minimum_spin, bool) or minimum_spin < 0:
        raise ValueError("minimum_spin must be a nonnegative integer")
    raw = tuple(
        max(minimum_spin, round(scale * (face.metric_area if face.causal_type is not None else face.bargmann_null_area)))
        for face in tetrahedron.faces
    )
    return (raw[0], raw[1], raw[2], raw[3])


def _normalize_four_fluxes(
    tetrahedron_or_fluxes: SpacetimeTetrahedron | Sequence[Sequence[float] | np.ndarray],
    kappa: float | None = None,
) -> tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if isinstance(tetrahedron_or_fluxes, SpacetimeTetrahedron):
        k_val = tetrahedron_or_fluxes.frame.kappa
        if kappa is not None and abs(float(kappa) - k_val) > 1e-12 * max(1.0, abs(k_val)):
            raise ValueError("supplied kappa does not match tetrahedron.frame.kappa")
        fluxes = tuple(face.intrinsic_flux.copy() for face in tetrahedron_or_fluxes.faces)
        return k_val, (fluxes[0], fluxes[1], fluxes[2], fluxes[3])
    if kappa is None:
        raise ValueError("kappa must be provided when passing raw flux vectors")
    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    raw_list = [np.asarray(vec, dtype=float) for vec in tetrahedron_or_fluxes]
    if len(raw_list) != 4:
        raise ValueError("exactly four face flux vectors are required")
    for vec in raw_list:
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise ValueError("each face flux must be a finite length-3 vector")
    return k_val, (raw_list[0], raw_list[1], raw_list[2], raw_list[3])


def _coherent_harmonic_vector(kappa: float, flux: np.ndarray) -> tuple[np.ndarray, complex, str]:
    """Exact harmonic vector ``m in C^3`` obeying ``kappa m_0^2 + m_1^2 + m_2^2 = 0`` and ``L(F)(m.x) = lam (m.x)``."""

    f0, f1, f2 = (float(flux[0]), float(flux[1]), float(flux[2]))
    r_sq = f1 * f1 + f2 * f2
    if f0 == 0.0 and r_sq == 0.0:
        raise ValueError("face flux vector must be nonzero")
    q_val = f0 * f0 + kappa * r_sq
    scale = max(f0 * f0, abs(kappa) * r_sq, 1e-30)
    tol = 1e-12 * scale
    if q_val > tol:
        area = sqrt(q_val)
        if f0 >= 0.0:
            u = (f1 + 1j * f2) / (area + f0)
            m = np.array([-2.0 * u, 1.0 - kappa * u * u, 1j * (1.0 + kappa * u * u)], dtype=complex)
        else:
            v = (f1 - 1j * f2) / (area - f0)
            m = np.array([2.0 * v, 1.0 - kappa * v * v, -1j * (1.0 + kappa * v * v)], dtype=complex)
        return m, complex(area), "spacelike"
    if q_val < -tol:
        area = sqrt(-q_val)
        r = sqrt(r_sq)
        m = np.array([r, (-f0 * f1 - area * f2) / r, (-f0 * f2 + area * f1) / r], dtype=complex)
        return m, 1j * area, "timelike"
    # Null face: Q_kappa(F) == 0
    if abs(kappa) <= 1e-14 or abs(f0) <= 1e-12 * sqrt(max(1e-30, r_sq)):
        return np.array([1.0, 0.0, 0.0], dtype=complex), 0.0j, "null"
    return np.array([f0, kappa * f1, kappa * f2], dtype=complex), 0.0j, "null"


def _power_monomial_vector(m_vec: np.ndarray, spin: int) -> np.ndarray:
    """Normalized Cartesian monomial vector of ``(m_vec . x)^spin``."""

    m0, m1, m2 = m_vec
    fact_l = factorial(spin)
    coeffs = np.array(
        [
            (fact_l // (factorial(a0) * factorial(a1) * factorial(a2))) * (m0**a0) * (m1**a1) * (m2**a2)
            for a0, a1, a2 in face_monomials(spin)
        ],
        dtype=complex,
    )
    norm = float(np.linalg.norm(coeffs))
    if norm == 0.0 or not np.isfinite(norm):
        raise RuntimeError("coherent polynomial vanished or overflowed")
    return coeffs / norm


def classical_dihedral_invariants(
    kappa: float,
    fluxes: Sequence[Sequence[float] | np.ndarray],
) -> dict[Pair, complex]:
    """Classical normalized pairwise flux invariants ``B_kappa(F_f, F_g) / (lambda_f lambda_g)``.

    For spacelike faces (``Q_kappa(F_f) > 0``) this equals the Euclidean dihedral
    cosine (``kappa > 0``) or Lorentzian hyperbolic dihedral invariant
    ``+/- cosh(eta_{fg})`` (``kappa < 0``). Returns ``nan`` for pairs involving a
    null face (``lambda_f == 0``).
    """

    k_val, f_tuple = _normalize_four_fluxes(fluxes, kappa=kappa)
    lams = [_coherent_harmonic_vector(k_val, vec)[1] for vec in f_tuple]
    result: dict[Pair, complex] = {}
    for f_idx, g_idx in _PAIRS:
        ff, fg = f_tuple[f_idx], f_tuple[g_idx]
        b_fg = float(ff[0] * fg[0] + k_val * (ff[1] * fg[1] + ff[2] * fg[2]))
        denom = lams[f_idx] * lams[g_idx]
        result[(f_idx, g_idx)] = complex(b_fg / denom) if abs(denom) > 0.0 else complex(float("nan"))
    return result


# ---------------------------------------------------------------------------
# Layer 1: Finite-dimensional CW harmonic coherent states & intertwiners
# ---------------------------------------------------------------------------


def _fischer_monomial_weights(kappa: float, spin: int) -> np.ndarray:
    """Diagonal of the ``g_kappa``-invariant Fischer/Krein metric ``a_0! a_1! a_2! kappa^{-(a_1+a_2)}``."""

    if not np.isfinite(kappa) or kappa == 0.0:
        raise ValueError("nondegenerate Fischer/Krein metric requires finite nonzero kappa")
    return np.array(
        [
            factorial(a0) * factorial(a1) * factorial(a2) * (kappa ** (-(a1 + a2)))
            for a0, a1, a2 in face_monomials(spin)
        ],
        dtype=float,
    )


def carrier_fischer_metric(kappa: float, carrier: FaceSpinCarrier) -> np.ndarray:
    """Exact ``g_kappa``-invariant Fischer (``kappa > 0``) or Krein (``kappa < 0``) metric on ``V_l(kappa)``.

    For ``kappa > 0`` this is strictly positive definite and equals the exact
    Gaussian ``L^2(R^3, kappa e^{-Q_kappa/2} / (2 pi)^{3/2} d^3x)`` inner product
    on harmonic polynomials. For ``kappa < 0`` it is an indefinite Krein metric
    making ``L_1, L_2, L_3`` Krein-Hermitian, and its tensor product restricts
    to a strictly positive-definite inner product on the weight-zero subspace
    (and hence on all of ``Inv_kappa``).
    """

    k_val = float(kappa)
    if abs(carrier.kappa - k_val) > 1e-12 * max(1.0, abs(k_val)):
        raise ValueError("carrier kappa does not match")
    weights = _fischer_monomial_weights(k_val, carrier.spin)
    metric = carrier.basis.conj().T @ (weights[:, None] * carrier.basis)
    return np.asarray(0.5 * (metric + metric.conj().T), dtype=complex)


def _apply_tensor_metrics(metrics: Sequence[np.ndarray], array: np.ndarray) -> np.ndarray:
    shape = [mat.shape[0] for mat in metrics]
    if array.ndim == 1:
        tensor = array.reshape(shape)
        for axis, mat in enumerate(metrics):
            tensor = np.moveaxis(np.tensordot(mat, tensor, axes=(1, axis)), 0, axis)
        return tensor.reshape(array.shape)
    tensor = array.reshape((*shape, array.shape[1]))
    for axis, mat in enumerate(metrics):
        tensor = np.moveaxis(np.tensordot(mat, tensor, axes=(1, axis)), 0, axis)
    return tensor.reshape(array.shape)


@dataclass(frozen=True)
class FaceCoherentState:
    """Exact harmonic coherent polynomial ``(m_f . x)^l`` in ``V_l(kappa)`` peaked on flux ``F_f``."""

    kappa: float
    spin: int
    flux: np.ndarray
    face_causal_kind: str
    harmonic_vector: np.ndarray
    flux_eigenvalue: complex
    monomial_vector: np.ndarray
    carrier_vector: np.ndarray
    harmonic_residual: float
    eigenvalue_residual: float
    fischer_norm: float | None
    flux_expectation: np.ndarray | None
    flux_dispersion: float | None
    evidence: EvidenceTier = EvidenceTier.EXACT


def face_coherent_state(
    kappa: float,
    flux: Sequence[float] | np.ndarray,
    spin: int,
    *,
    carrier: FaceSpinCarrier | None = None,
) -> FaceCoherentState:
    """Construct the exact harmonic coherent state ``(m . x)^spin in V_spin(kappa)`` for flux ``F``."""

    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    if isinstance(spin, bool) or spin < 0:
        raise ValueError("spin must be a nonnegative integer")
    flux_arr = np.asarray(flux, dtype=float)
    if flux_arr.shape != (3,) or not np.all(np.isfinite(flux_arr)):
        raise ValueError("flux must be a finite length-3 vector")
    active_carrier = face_spin_carrier(k_val, spin) if carrier is None else carrier
    if active_carrier.spin != spin or abs(active_carrier.kappa - k_val) > 1e-12 * max(1.0, abs(k_val)):
        raise ValueError("supplied carrier does not match (kappa, spin)")

    m_vec, lam, kind = _coherent_harmonic_vector(k_val, flux_arr)
    poly = _power_monomial_vector(m_vec, spin)
    coeff = np.linalg.lstsq(active_carrier.basis, poly, rcond=None)[0]
    harm_res = float(np.linalg.norm(active_carrier.basis @ coeff - poly))
    l1, l2, l3 = active_carrier.generators
    l_flux = flux_arr[0] * l3 - flux_arr[1] * l2 + flux_arr[2] * l1
    eig_scale = max(1.0, abs(spin * lam) * float(np.linalg.norm(coeff)), float(np.linalg.norm(l_flux @ coeff)))
    eig_res = float(np.linalg.norm(l_flux @ coeff - spin * lam * coeff)) / eig_scale

    fischer_norm: float | None = None
    flux_exp: np.ndarray | None = None
    flux_disp: float | None = None
    if k_val != 0.0:
        g_c = carrier_fischer_metric(k_val, active_carrier)
        raw_norm = complex(coeff.conj() @ g_c @ coeff).real
        fischer_norm = float(raw_norm)
        # Expectation of (L_3, -L_2, L_1) is well-defined when the Fischer/Krein norm is nonzero.
        norm_scale = float(np.linalg.norm(g_c)) * float(np.vdot(coeff, coeff).real)
        if abs(raw_norm) > 1e-12 * max(1.0, norm_scale):
            e_l3 = complex(coeff.conj() @ g_c @ (l3 @ coeff)) / raw_norm
            e_ml2 = complex(coeff.conj() @ g_c @ (-l2 @ coeff)) / raw_norm
            e_l1 = complex(coeff.conj() @ g_c @ (l1 @ coeff)) / raw_norm
            flux_exp = np.array([e_l3, e_ml2, e_l1], dtype=complex)
            cas_exp = complex(coeff.conj() @ g_c @ (active_carrier.casimir @ coeff)) / raw_norm
            var_val = (cas_exp - (e_l1 * e_l1 + e_ml2 * e_ml2 + k_val * e_l3 * e_l3)).real
            flux_disp = float(sqrt(max(0.0, var_val))) if k_val > 0.0 else float(var_val)

    return FaceCoherentState(
        kappa=k_val,
        spin=int(spin),
        flux=flux_arr.copy(),
        face_causal_kind=kind,
        harmonic_vector=m_vec,
        flux_eigenvalue=lam,
        monomial_vector=poly,
        carrier_vector=coeff,
        harmonic_residual=harm_res,
        eigenvalue_residual=eig_res,
        fischer_norm=fischer_norm,
        flux_expectation=flux_exp,
        flux_dispersion=flux_disp,
    )


@dataclass(frozen=True)
class CWCoherentIntertwiner:
    """Finite-dimensional CW coherent intertwiner projected onto ``Inv_kappa``."""

    kappa: float
    spins: tuple[int, int, int, int]
    fluxes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    face_states: tuple[FaceCoherentState, FaceCoherentState, FaceCoherentState, FaceCoherentState]
    carrier_vector: np.ndarray
    monomial_vector: np.ndarray
    invariant_coordinates: np.ndarray
    constraint_residual: float
    relative_constraint_residual: float
    product_metric_norm: float
    projected_metric_norm: float
    projection_ratio: float
    pairwise_expectations: dict[Pair, complex] | None
    classical_dihedrals: dict[Pair, complex]
    spectral_ceiling_applies: bool
    null_limit_fraction: float | None
    projection_kind: str
    evidence: EvidenceTier = EvidenceTier.EXACT


def _pairwise_cw_expectations(
    carriers: Sequence[FaceSpinCarrier],
    metrics: Sequence[np.ndarray],
    state: np.ndarray,
    kappa: float,
) -> dict[Pair, complex]:
    shape = [c.dimension for c in carriers]
    g_state = _apply_tensor_metrics(metrics, state)
    denom = complex(g_state.conj() @ state)
    results: dict[Pair, complex] = {}
    for f_idx, g_idx in _PAIRS:
        if carriers[f_idx].spin == 0 or carriers[g_idx].spin == 0 or abs(denom) == 0.0:
            results[(f_idx, g_idx)] = complex(float("nan"))
            continue

        def apply_pair(op_f: np.ndarray, op_g: np.ndarray, fi: int = f_idx, gi: int = g_idx) -> np.ndarray:
            t = state.reshape(shape)
            t = np.moveaxis(np.tensordot(op_f, t, axes=(1, fi)), 0, fi)
            t = np.moveaxis(np.tensordot(op_g, t, axes=(1, gi)), 0, gi)
            return t.reshape(-1)

        acted = (
            apply_pair(carriers[f_idx].generators[0], carriers[g_idx].generators[0])
            + apply_pair(carriers[f_idx].generators[1], carriers[g_idx].generators[1])
            + kappa * apply_pair(carriers[f_idx].generators[2], carriers[g_idx].generators[2])
        )
        val = complex(g_state.conj() @ acted) / denom
        results[(f_idx, g_idx)] = val / (kappa * carriers[f_idx].spin * carriers[g_idx].spin)
    return results


def _cw_constraint_residual(carriers: Sequence[FaceSpinCarrier], state: np.ndarray) -> tuple[float, float]:
    dims = [c.dimension for c in carriers]
    tensor = state.reshape(dims)
    state_norm = float(np.linalg.norm(state))
    absolute = 0.0
    relative = 0.0
    for axis in range(3):
        mats = [c.generators[axis] for c in carriers]
        scale = max(1.0, *(float(np.max(np.abs(m))) for m in mats))
        action = np.zeros_like(tensor)
        for face, mat in enumerate(mats):
            action += np.moveaxis(np.tensordot(mat / scale, tensor, axes=(1, face)), 0, face)
        err = float(np.linalg.norm(action))
        absolute = max(absolute, err * scale)
        relative = max(relative, err / (len(carriers) * max(1e-30, state_norm)))
    return absolute, relative


def cw_coherent_intertwiner_from_fluxes(
    kappa: float,
    fluxes: Sequence[Sequence[float] | np.ndarray],
    spins: Sequence[int],
    *,
    invariant_space: ClosureInvariantSpace | None = None,
) -> CWCoherentIntertwiner:
    """Project the four-face harmonic coherent product state onto ``Inv_kappa``.

    Uses the exact ``G_{F,kappa}`` Fischer/Krein projection for ``kappa != 0``
    (positive definite on all of ``Inv_kappa`` for both ``kappa > 0`` and
    ``kappa < 0``) and the Euclidean carrier projection at ``kappa = 0`` (also
    reporting the fraction of norm inside ``Inv_0^lim``).
    """

    k_val, f_tuple = _normalize_four_fluxes(fluxes, kappa=kappa)
    spin_list = [int(s) for s in spins]
    if len(spin_list) != 4 or any(isinstance(s, bool) or s < 0 for s in spins):
        raise ValueError("spins must be four nonnegative integers")
    spin_tuple = (spin_list[0], spin_list[1], spin_list[2], spin_list[3])
    inv = closure_invariant_space(k_val, spin_tuple) if invariant_space is None else invariant_space
    if inv.spins != spin_tuple or abs(inv.kappa - k_val) > 1e-12 * max(1.0, abs(k_val)):
        raise ValueError("supplied invariant_space does not match (kappa, spins)")

    face_states = tuple(
        face_coherent_state(k_val, flux, spin, carrier=carrier)
        for flux, spin, carrier in zip(f_tuple, spin_tuple, inv.carriers, strict=True)
    )
    fs0, fs1, fs2, fs3 = face_states
    prod_carrier = fs0.carrier_vector
    for st in face_states[1:]:
        prod_carrier = np.kron(prod_carrier, st.carrier_vector)

    classical = classical_dihedral_invariants(k_val, f_tuple)
    if k_val != 0.0:
        # Solve in unit curvature sgn(kappa) = +/-1 via the exact monomial rescaling
        # tilde_c_a = |kappa|^{-(a1+a2)/2} c_a so the Fischer/Krein Gram matrix stays
        # O(1)-conditioned for arbitrarily small |kappa| > 0.
        sgn = 1.0 if k_val > 0.0 else -1.0
        rt_k = sqrt(abs(k_val))
        unit_inv = inv if abs(abs(k_val) - 1.0) <= 1e-14 else closure_invariant_space(sgn, spin_tuple)
        unit_metrics = [carrier_fischer_metric(sgn, carrier) for carrier in unit_inv.carriers]

        unit_face_vecs: list[np.ndarray] = []
        t_mats: list[np.ndarray] = []
        face_alphas: list[float] = []
        for fs, c_k, c_u in zip(face_states, inv.carriers, unit_inv.carriers, strict=True):
            deg = np.array([a1 + a2 for _, a1, a2 in face_monomials(c_k.spin)], dtype=float)
            raw_tilde = fs.monomial_vector * (rt_k ** (-deg))
            alpha_f = float(np.linalg.norm(raw_tilde))
            if alpha_f == 0.0 or not np.isfinite(alpha_f):
                raise RuntimeError("rescaled coherent state vanished or overflowed")
            face_alphas.append(alpha_f)
            u_coeff = np.linalg.lstsq(c_u.basis, raw_tilde / alpha_f, rcond=None)[0]
            unit_face_vecs.append(u_coeff)
            if abs(abs(k_val) - 1.0) <= 1e-14:
                t_mats.append(np.eye(c_k.dimension, dtype=complex))
            else:
                scaled_u = (rt_k**deg)[:, None] * c_u.basis
                t_f = np.linalg.lstsq(c_k.basis, scaled_u, rcond=None)[0]
                t_mats.append(t_f)

        unit_prod = unit_face_vecs[0]
        for vec in unit_face_vecs[1:]:
            unit_prod = np.kron(unit_prod, vec)
        g_unit_prod = _apply_tensor_metrics(unit_metrics, unit_prod)
        unit_prod_norm = float(complex(unit_prod.conj() @ g_unit_prod).real)
        alpha_prod = float(np.prod(face_alphas))
        prod_norm = unit_prod_norm * (alpha_prod * alpha_prod)

        if inv.dimension == 0:
            coords = np.zeros(0, dtype=complex)
            coh_carrier = np.zeros_like(prod_carrier)
            coh_mono = np.zeros(inv.monomial_basis.shape[0], dtype=complex)
            proj_norm = 0.0
            unit_proj_norm = 0.0
            pairwise: dict[Pair, complex] | None = None
        else:
            g_unit_basis = _apply_tensor_metrics(unit_metrics, unit_inv.basis)
            g_unit_inv = unit_inv.basis.conj().T @ g_unit_basis
            g_unit_inv = 0.5 * (g_unit_inv + g_unit_inv.conj().T)
            eigs = np.linalg.eigvalsh(g_unit_inv)
            if eigs[0] <= 0.0:
                raise RuntimeError(f"Fischer/Krein metric failed positivity on Inv_kappa (min eig={eigs[0]:.3e})")
            unit_coords = np.linalg.solve(g_unit_inv, unit_inv.basis.conj().T @ g_unit_prod)
            unit_coh_carrier = unit_inv.basis @ unit_coords
            unit_proj_norm = float(complex(unit_coords.conj() @ g_unit_inv @ unit_coords).real)
            proj_norm = unit_proj_norm * (alpha_prod * alpha_prod)
            mapped_carrier = _apply_tensor_metrics(t_mats, unit_coh_carrier)
            coh_carrier = alpha_prod * mapped_carrier if np.isfinite(alpha_prod) else mapped_carrier
            coords = inv.basis.conj().T @ coh_carrier
            coh_carrier = inv.basis @ coords
            coh_mono = inv.monomial_basis @ coords
            pairwise = (
                _pairwise_cw_expectations(unit_inv.carriers, unit_metrics, unit_coh_carrier, sgn)
                if unit_proj_norm > 0.0
                else None
            )
        ratio = (
            unit_proj_norm / unit_prod_norm
            if abs(unit_prod_norm) > 1e-14 * max(1.0, abs(unit_proj_norm))
            else float("nan")
        )
        proj_kind = "fischer-hilbert" if k_val > 0.0 else "krein-continuation"
        null_frac: float | None = None
    else:
        prod_norm = float(np.vdot(prod_carrier, prod_carrier).real)
        if inv.dimension == 0:
            coords = np.zeros(0, dtype=complex)
            coh_carrier = np.zeros_like(prod_carrier)
            coh_mono = np.zeros(inv.monomial_basis.shape[0], dtype=complex)
            proj_norm = 0.0
            null_frac = None
        else:
            coords = inv.basis.conj().T @ prod_carrier
            coh_carrier = inv.basis @ coords
            coh_mono = inv.monomial_basis @ coords
            proj_norm = float(np.vdot(coh_carrier, coh_carrier).real)
            compact_mono = closure_invariant_space(1.0, spin_tuple).monomial_basis
            limit_basis = associated_graded(compact_mono, x0_degree_grading(spin_tuple))
            mono_norm_sq = float(np.vdot(coh_mono, coh_mono).real)
            if mono_norm_sq > 0.0 and limit_basis.shape[1] > 0:
                in_lim = limit_basis @ (limit_basis.conj().T @ coh_mono)
                null_frac = float(np.vdot(in_lim, in_lim).real / mono_norm_sq)
            else:
                null_frac = 0.0
        ratio = proj_norm / prod_norm if prod_norm > 0.0 else float("nan")
        pairwise = None
        proj_kind = "euclidean-null-projection"

    abs_res, rel_res = _cw_constraint_residual(inv.carriers, coh_carrier)
    return CWCoherentIntertwiner(
        kappa=k_val,
        spins=spin_tuple,
        fluxes=f_tuple,
        face_states=(fs0, fs1, fs2, fs3),
        carrier_vector=coh_carrier,
        monomial_vector=coh_mono,
        invariant_coordinates=coords,
        constraint_residual=abs_res,
        relative_constraint_residual=rel_res,
        product_metric_norm=prod_norm,
        projected_metric_norm=proj_norm,
        projection_ratio=ratio,
        pairwise_expectations=pairwise,
        classical_dihedrals=classical,
        spectral_ceiling_applies=k_val < 0.0,
        null_limit_fraction=null_frac,
        projection_kind=proj_kind,
    )


def cw_coherent_intertwiner(
    tetrahedron: SpacetimeTetrahedron,
    spins: Sequence[int],
    *,
    invariant_space: ClosureInvariantSpace | None = None,
) -> CWCoherentIntertwiner:
    """Project the harmonic coherent state peaked on ``tetrahedron``'s four face fluxes onto ``Inv_kappa``."""

    fluxes = tuple(face.intrinsic_flux for face in tetrahedron.faces)
    return cw_coherent_intertwiner_from_fluxes(
        tetrahedron.frame.kappa,
        fluxes,
        spins,
        invariant_space=invariant_space,
    )


@dataclass(frozen=True)
class CoherentContractionReport:
    """``O(c^{-2}) = O(kappa)`` convergence of the CW coherent ray into ``Inv_0^lim subset Inv_0``."""

    sign: int
    spins: tuple[int, int, int, int]
    points: tuple[tuple[float, float, float], ...]
    """``(kappa, distance_to_Inv0_limit, distance_to_Inv0)`` per speed."""
    fitted_slope: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def scan_coherent_contraction(
    intrinsic_coordinates: Sequence[Sequence[float]] | np.ndarray,
    spins: Sequence[int],
    *,
    speeds: Sequence[float] = (4.0, 8.0, 16.0, 32.0),
    sign: int = -1,
) -> CoherentContractionReport:
    """Measure the ``O(c^{-2})`` contraction of ``cw_coherent_intertwiner`` into ``Inv_0^lim``."""

    if sign not in (-1, 1):
        raise ValueError("sign must be -1 (timelike -> null) or +1 (spacelike -> null)")
    speed_vals = [float(c) for c in speeds]
    if any(not np.isfinite(c) or c <= 0.0 for c in speed_vals) or len(set(speed_vals)) < 2:
        raise ValueError("speeds must contain at least two distinct finite positive values")
    spin_list = [int(s) for s in spins]
    if len(spin_list) != 4 or any(isinstance(s, bool) or s < 0 for s in spins):
        raise ValueError("spins must be four nonnegative integers")
    spin_tuple = (spin_list[0], spin_list[1], spin_list[2], spin_list[3])
    coords = np.asarray(intrinsic_coordinates, dtype=float)
    inv0 = closure_invariant_space(0.0, spin_tuple).monomial_basis
    compact = closure_invariant_space(1.0, spin_tuple).monomial_basis
    limit_basis = associated_graded(compact, x0_degree_grading(spin_tuple))

    pts: list[tuple[float, float, float]] = []
    for c_val in speed_vals:
        k_val = float(sign) / (c_val * c_val)
        tet = SpacetimeTetrahedron.from_intrinsic_coordinates(coords, kappa=k_val)
        coh = cw_coherent_intertwiner(tet, spin_tuple)
        ray = coh.monomial_vector[:, None]
        d_lim = subspace_residual(ray, limit_basis)
        d_null = subspace_residual(ray, inv0)
        pts.append((k_val, d_lim, d_null))

    log_c = np.log(speed_vals)
    d_vals = [p[1] for p in pts]
    slope = float(np.polyfit(log_c, np.log(d_vals), 1)[0]) if all(d > 1e-14 for d in d_vals) else float("nan")
    return CoherentContractionReport(sign=sign, spins=spin_tuple, points=tuple(pts), fitted_slope=slope)


# ---------------------------------------------------------------------------
# Layer 2: Unitary group-averaged coherent intertwiners across all 3 regimes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnitaryCoherentIntertwinerReport:
    """Unitary group-averaged coherent intertwiner observables and peaking diagnostics."""

    regime: str
    kappa: float
    labels: tuple[float, float, float, float]
    sharpness: float | None
    norm_squared: float
    closure_identity_residual: float
    pairwise_expectations: dict[Pair, float]
    classical_invariants: dict[Pair, float]
    max_invariant_error: float
    chiral_expectations: dict[Pair, float] | None
    classical_chiral: dict[Pair, float] | None
    quadrature_metadata: dict[str, float]
    evidence: EvidenceTier


def _validate_half_integer_spins(spins: Sequence[float]) -> tuple[float, float, float, float]:
    if len(spins) != 4 or any(isinstance(s, bool) for s in spins):
        raise ValueError("exactly four numeric spins are required")
    vals = [float(s) for s in spins]
    for s in vals:
        if not np.isfinite(s) or s < 0.5 or abs(2.0 * s - round(2.0 * s)) > 1e-12:
            raise ValueError("SU(2) coherent spins must be positive half-integers >= 1/2")
    if round(sum(2.0 * s for s in vals)) % 2 != 0:
        raise ValueError("sum of spins must be an integer for an SU(2) invariant to exist")
    return (vals[0], vals[1], vals[2], vals[3])


def unitary_spacelike_coherent_intertwiner(
    tetrahedron_or_fluxes: SpacetimeTetrahedron | Sequence[Sequence[float] | np.ndarray],
    spins: Sequence[float],
    *,
    kappa: float | None = None,
    n_phi: int | None = None,
    n_theta: int | None = None,
) -> UnitaryCoherentIntertwinerReport:
    """Exact unitary ``SU(2)`` Livine-Speziale coherent intertwiner via exact Gauss-Legendre integration.

    Accepts any positive integer or half-integer spins ``j_f >= 1/2`` with
    integer total spin. For integer spins, ``norm_squared`` and
    ``pairwise_expectations`` match ``cw_coherent_intertwiner`` in the Gaussian
    ``L^2`` Fischer inner product to machine precision.
    """

    k_val, fluxes = _normalize_four_fluxes(tetrahedron_or_fluxes, kappa=kappa)
    if k_val <= 0.0:
        raise ValueError("unitary_spacelike_coherent_intertwiner requires kappa > 0")
    j_vals = _validate_half_integer_spins(spins)
    rt_k = sqrt(k_val)

    # Unit vectors n_f = (F_0, sqrt(kappa) F_1, sqrt(kappa) F_2) / A_f and SU(2) spinors |n_f>
    unit_vecs: list[np.ndarray] = []
    spinors: list[np.ndarray] = []
    for flux in fluxes:
        vec = np.array([flux[0], rt_k * flux[1], rt_k * flux[2]], dtype=float)
        area = float(np.linalg.norm(vec))
        if area == 0.0:
            raise ValueError("face flux vector must be nonzero")
        n_hat = vec / area
        unit_vecs.append(n_hat)
        theta_n = float(np.arccos(np.clip(n_hat[0], -1.0, 1.0)))
        phi_n = float(np.arctan2(n_hat[2], n_hat[1]))
        spinors.append(np.array([np.cos(0.5 * theta_n), np.sin(0.5 * theta_n) * np.exp(1j * phi_n)], dtype=complex))

    classical = {
        (f_idx, g_idx): float(np.dot(unit_vecs[f_idx], unit_vecs[g_idx])) for f_idx, g_idx in _PAIRS
    }

    total_2j = round(sum(2.0 * j for j in j_vals))
    grid_phi = max(16, total_2j + 6) if n_phi is None else int(n_phi)
    grid_theta = max(16, ceil(0.5 * total_2j) + 6) if n_theta is None else int(n_theta)
    if grid_phi < 4 or grid_theta < 4:
        raise ValueError("quadrature grid sizes must be at least 4")

    phi1 = np.linspace(0.0, 2.0 * pi, grid_phi, endpoint=False)
    phi2 = np.linspace(0.0, 2.0 * pi, grid_phi, endpoint=False)
    cos_t, w_t = np.polynomial.legendre.leggauss(grid_theta)
    theta = np.arccos(cos_t)
    p1, th, p2 = np.meshgrid(phi1, theta, phi2, indexing="ij")
    weights = (1.0 / (grid_phi * grid_phi)) * np.broadcast_to((0.5 * w_t)[None, :, None], p1.shape)

    ct = np.cos(0.5 * th)
    st = np.sin(0.5 * th)
    g00 = ct * np.exp(-0.5j * (p1 + p2))
    g01 = -st * np.exp(-0.5j * (p1 - p2))
    g10 = st * np.exp(0.5j * (p1 - p2))
    g11 = ct * np.exp(0.5j * (p1 + p2))

    # Build overlaps (v^dag g v)^{2j} and operator ratios j (v^dag sigma_a g v) / (v^dag g v)
    # Note: numerator (v^dag g v)^{2j - 1} * (v^dag sigma_a g v) avoids 0/0 at nodal points!
    pow_ov: list[np.ndarray] = []
    pow_ov_m1: list[np.ndarray] = []
    j_num: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for sp, j_val in zip(spinors, j_vals, strict=True):
        s0, s1 = sp[0], sp[1]
        c0, c1 = np.conj(s0), np.conj(s1)
        gv0 = g00 * s0 + g01 * s1
        gv1 = g10 * s0 + g11 * s1
        ov1 = c0 * gv0 + c1 * gv1
        two_j = round(2.0 * j_val)
        pow_ov.append(ov1**two_j)
        pow_ov_m1.append(ov1 ** (two_j - 1))
        # sigma_3 -> n0, sigma_1 -> n1, sigma_2 -> n2
        n0 = j_val * (c0 * gv0 - c1 * gv1)
        n1 = j_val * (c0 * gv1 + c1 * gv0)
        n2 = j_val * (-1j * c0 * gv1 + 1j * c1 * gv0)
        j_num.append((n0, n1, n2))

    integrand = pow_ov[0] * pow_ov[1] * pow_ov[2] * pow_ov[3]
    raw_norm_sq = float(complex(np.sum(weights * integrand)).real)
    norm_sq = 0.0 if abs(raw_norm_sq) <= 1e-14 else raw_norm_sq
    pairs: dict[Pair, float] = {}
    closure_err = 0.0
    if norm_sq > 1e-14:
        raw_pairs: dict[Pair, float] = {}
        for f_idx, g_idx in _PAIRS:
            others = [idx for idx in range(4) if idx not in (f_idx, g_idx)]
            factor = pow_ov[others[0]] * pow_ov[others[1]] * pow_ov_m1[f_idx] * pow_ov_m1[g_idx]
            dot_op = (
                j_num[f_idx][0] * j_num[g_idx][0]
                + j_num[f_idx][1] * j_num[g_idx][1]
                + j_num[f_idx][2] * j_num[g_idx][2]
            )
            val = float(complex(np.sum(weights * factor * dot_op)).real) / norm_sq
            raw_pairs[(f_idx, g_idx)] = val
            pairs[(f_idx, g_idx)] = val / (j_vals[f_idx] * j_vals[g_idx])
        for f_idx in range(4):
            row_sum = sum(
                raw_pairs[(min(f_idx, g_idx), max(f_idx, g_idx))] for g_idx in range(4) if g_idx != f_idx
            )
            closure_err = max(closure_err, abs(row_sum + j_vals[f_idx] * (j_vals[f_idx] + 1.0)))
        max_err = max(abs(pairs[p] - classical[p]) for p in _PAIRS)
    else:
        max_err = float("nan")

    return UnitaryCoherentIntertwinerReport(
        regime="spacelike-su2",
        kappa=k_val,
        labels=j_vals,
        sharpness=None,
        norm_squared=norm_sq,
        closure_identity_residual=closure_err,
        pairwise_expectations=pairs,
        classical_invariants=classical,
        max_invariant_error=max_err,
        chiral_expectations=None,
        classical_chiral=None,
        quadrature_metadata={"n_phi": float(grid_phi), "n_theta": float(grid_theta)},
        evidence=EvidenceTier.EXACT,
    )


def unitary_timelike_coherent_intertwiner(
    tetrahedron_or_fluxes: SpacetimeTetrahedron | Sequence[Sequence[float] | np.ndarray],
    k_labels: Sequence[float],
    *,
    kappa: float | None = None,
    eta_max: float | None = None,
    n_phi: int | None = None,
    n_eta: int = 48,
) -> UnitaryCoherentIntertwinerReport:
    """Unitary infinite-dimensional ``SU(1,1)`` Conrady-Hnybida coherent intertwiner (Tier B).

    Uses exact analytic Perelomov overlaps in ``D_{k_f}^+`` (``F_{f,0} > 0``)
    and ``D_{k_f}^-`` (``F_{f,0} < 0``) integrated over ``SU(1,1)`` without any
    Hilbert-space cutoff truncation. Absolutely convergent whenever
    ``sum_f k_f > 1``; reports an analytic upper bound for the omitted rapidity
    tail ``eta > eta_max``.

    Requires all four faces to be spacelike (``Q_kappa(F_f) > 0``). Timelike
    faces belong to the distributional continuous series ``C_s^epsilon`` and
    raise ``NotImplementedError``.
    """

    k_val, fluxes = _normalize_four_fluxes(tetrahedron_or_fluxes, kappa=kappa)
    if k_val >= 0.0:
        raise ValueError("unitary_timelike_coherent_intertwiner requires kappa < 0")
    if len(k_labels) != 4 or any(isinstance(k, bool) for k in k_labels):
        raise ValueError("k_labels must be four finite discrete-series labels >= 1/2")
    k_list = [float(k) for k in k_labels]
    if any(not np.isfinite(k) or k < 0.5 for k in k_list):
        raise ValueError("k_labels must be four finite discrete-series labels >= 1/2")
    k_tuple = (k_list[0], k_list[1], k_list[2], k_list[3])
    sum_k = sum(k_tuple)
    if sum_k <= 1.0:
        raise ValueError("SU(1,1) coherent intertwiner integral requires sum(k_labels) > 1 for convergence")

    abs_k = abs(k_val)
    rt_k = sqrt(abs_k)
    zetas: list[complex] = []
    sheet_signs: list[int] = []
    face_rapidities: list[float] = []
    areas: list[float] = []
    for flux in fluxes:
        f0, f1, f2 = (float(flux[0]), float(flux[1]), float(flux[2]))
        q_val = f0 * f0 - abs_k * (f1 * f1 + f2 * f2)
        if q_val <= 1e-12 * max(1.0, f0 * f0 + abs_k * (f1 * f1 + f2 * f2)):
            raise NotImplementedError(
                "unitary_timelike_coherent_intertwiner supports spacelike faces (D_k^+/- discrete series); "
                "timelike/null faces require distributional continuous-series coherent packets"
            )
        area = sqrt(q_val)
        areas.append(area)
        if f0 > 0.0:
            zeta = rt_k * (f1 - 1j * f2) / (f0 + area)
            sheet_signs.append(1)
        else:
            zeta = rt_k * (-f1 + 1j * f2) / (-f0 + area)
            sheet_signs.append(-1)
        zetas.append(complex(zeta))
        face_rapidities.append(float(2.0 * np.arctanh(abs(zeta))))

    classical = {
        (f_idx, g_idx): float(
            (fluxes[f_idx][0] * fluxes[g_idx][0] + k_val * (fluxes[f_idx][1] * fluxes[g_idx][1] + fluxes[f_idx][2] * fluxes[g_idx][2]))
            / (areas[f_idx] * areas[g_idx])
        )
        for f_idx, g_idx in _PAIRS
    }

    # Exact zero when all four faces share the same D+ or D- sheet (K_0^tot > 0 or < 0 strictly).
    if abs(sum(sheet_signs)) == 4:
        return UnitaryCoherentIntertwinerReport(
            regime="timelike-su11",
            kappa=k_val,
            labels=k_tuple,
            sharpness=None,
            norm_squared=0.0,
            closure_identity_residual=0.0,
            pairwise_expectations={},
            classical_invariants=classical,
            max_invariant_error=float("nan"),
            chiral_expectations=None,
            classical_chiral=None,
            quadrature_metadata={
                "eta_max": 0.0,
                "n_phi": 0.0,
                "n_eta": 0.0,
                "rapidity_tail_bound": 0.0,
            },
            evidence=EvidenceTier.EXACT,
        )

    # Choose rapidity cutoff eta_max so the analytic tail bound is tiny
    min_eta = 2.0 * max(face_rapidities) + 18.0 / (sum_k - 1.0)
    cut_eta = max(6.0, min_eta) if eta_max is None else float(eta_max)
    if not np.isfinite(cut_eta) or cut_eta <= 0.0:
        raise ValueError("eta_max must be finite and positive")
    grid_phi = max(32, 2 * ceil(sum_k) + 12) if n_phi is None else int(n_phi)
    if grid_phi < 8 or n_eta < 8:
        raise ValueError("quadrature grid sizes must be at least 8")

    # Analytic upper bound for omitted tail eta > cut_eta when cut_eta > 2 max(eta_f)
    if cut_eta > 2.0 * max(face_rapidities):
        log_tail = (
            (2.0 * sum_k - 2.0) * np.log(2.0)
            - np.log(sum_k - 1.0)
            + sum(2.0 * k_f * eta_f for k_f, eta_f in zip(k_tuple, face_rapidities, strict=True))
            - (sum_k - 1.0) * cut_eta
        )
        tail_bound = float(np.exp(min(log_tail, 700.0)))
    else:
        tail_bound = float("inf")

    phi1 = np.linspace(0.0, 2.0 * pi, grid_phi, endpoint=False)
    phi2 = np.linspace(0.0, 2.0 * pi, grid_phi, endpoint=False)
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_eta)
    eta_g = 0.5 * cut_eta * (gl_x + 1.0)
    w_eta = 0.5 * cut_eta * gl_w * 0.5 * np.sinh(eta_g)
    p1, e_grid, p2 = np.meshgrid(phi1, eta_g, phi2, indexing="ij")
    weights = (1.0 / (grid_phi * grid_phi)) * np.broadcast_to(w_eta[None, :, None], p1.shape)

    c_half = np.cosh(0.5 * e_grid)
    s_half = np.sinh(0.5 * e_grid)
    a_mat = c_half * np.exp(0.5j * (p1 + p2))
    b_mat = 1j * s_half * np.exp(-0.5j * (p1 - p2))
    m00, m01, m10, m11 = a_mat, -np.conj(b_mat), -b_mat, np.conj(a_mat)

    log_ov = np.zeros_like(p1, dtype=complex)
    k_vecs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for zeta, sgn, kf in zip(zetas, sheet_signs, k_tuple, strict=True):
        jmv0 = m00 + m01 * zeta
        jmv1 = -(m10 + m11 * zeta)
        den = jmv0 + np.conj(zeta) * jmv1
        ov_p = (1.0 - abs(zeta) ** 2) / den
        k0_p = kf * (jmv0 - np.conj(zeta) * jmv1) / den
        k1_p = kf * (-jmv1 + np.conj(zeta) * jmv0) / den
        k2_p = -1j * kf * (jmv1 + np.conj(zeta) * jmv0) / den
        if sgn > 0:
            log_ov += 2.0 * kf * np.log(ov_p)
            k_vecs.append((k0_p, k1_p, k2_p))
        else:
            log_ov += 2.0 * kf * np.log(np.conj(ov_p))
            k_vecs.append((-np.conj(k0_p), -np.conj(k1_p), -np.conj(k2_p)))

    integrand = np.exp(log_ov)
    raw_norm_sq = float(complex(np.sum(weights * integrand)).real)
    norm_sq = 0.0 if abs(raw_norm_sq) <= 1e-14 else raw_norm_sq
    pairs: dict[Pair, float] = {}
    closure_err = 0.0
    if norm_sq > 1e-14:
        raw_pairs: dict[Pair, float] = {}
        for f_idx, g_idx in _PAIRS:
            op = (
                k_vecs[f_idx][0] * k_vecs[g_idx][0]
                - k_vecs[f_idx][1] * k_vecs[g_idx][1]
                - k_vecs[f_idx][2] * k_vecs[g_idx][2]
            )
            val = float(complex(np.sum(weights * integrand * op)).real) / norm_sq
            raw_pairs[(f_idx, g_idx)] = val
            pairs[(f_idx, g_idx)] = val / (k_tuple[f_idx] * k_tuple[g_idx])
        for f_idx in range(4):
            row_sum = sum(
                raw_pairs[(min(f_idx, g_idx), max(f_idx, g_idx))] for g_idx in range(4) if g_idx != f_idx
            )
            # Exact SU(1,1) identity: sum_{g != f} <K_f . K_g> = -<K_f . K_f> = -k_f (k_f - 1)
            closure_err = max(closure_err, abs(row_sum + k_tuple[f_idx] * (k_tuple[f_idx] - 1.0)))
        max_err = max(abs(pairs[p] - classical[p]) for p in _PAIRS)
    else:
        max_err = float("nan")

    return UnitaryCoherentIntertwinerReport(
        regime="timelike-su11",
        kappa=k_val,
        labels=k_tuple,
        sharpness=None,
        norm_squared=norm_sq,
        closure_identity_residual=closure_err,
        pairwise_expectations=pairs,
        classical_invariants=classical,
        max_invariant_error=max_err,
        chiral_expectations=None,
        classical_chiral=None,
        quadrature_metadata={
            "eta_max": cut_eta,
            "n_phi": float(grid_phi),
            "n_eta": float(n_eta),
            "rapidity_tail_bound": tail_bound,
        },
        evidence=EvidenceTier.TRUNCATED,
    )


def unitary_null_coherent_intertwiner(
    tetrahedron_or_fluxes: SpacetimeTetrahedron | Sequence[Sequence[float] | np.ndarray],
    *,
    sharpness: float = 10.0,
    longitudinal_weights: Sequence[int] = (0, 0, 0, 0),
    n_grid: int = 512,
    gauge_fix_null_boost: bool = False,
) -> UnitaryCoherentIntertwinerReport:
    """Unitary ``ISO(2)`` Bargmann coherent intertwiner for a null tetrahedron.

    Uses the unitary induced representations ``H_{rho_f} = L^2(S^1)`` with
    Bargmann null Casimir ``L_1^2 + L_2^2 = rho_f^2 = |F_{f,perp}|^2`` (and
    the trivial-translation 1D rep when ``rho_f == 0``). Integrates ``R^2``
    analytically onto the exact closed transverse polygon (4-bar linkage when
    all four ``rho_f > 0`` [Tier B quadrature], or rigid two-orientation
    triangle when one face has ``rho_f = 0`` [Tier A closed form]), and
    evaluates ``SO(2)`` averaging in closed form via scaled modified Bessel
    functions ``I_{|M|}``.

    Because the Killing form degenerates at ``kappa = 0``, raw face fluxes
    ``F_f = (F_{f,0}, F_{f,1}, F_{f,2})`` transform in the adjoint rep of
    ``ISO(2)`` (shifting ``F_{f,perp} -> F_{f,perp} - F_{f,0} t`` under null
    boosts that change the Bargmann partner ``n_-``).
    - With ``gauge_fix_null_boost=False`` (default), the packet peaks on the
      explicit Bargmann-frame transverse fluxes ``F_{f,perp}`` (matching
      ``face.bargmann_null_area``) and is strictly invariant under the Bargmann
      frame stabilizer ``SO(2)`` (``axis="12"``).
    - With ``gauge_fix_null_boost=True``, ``F_{f,perp}`` is shifted to the
      canonical center-of-flux Bargmann frame ``sum_f F_{f,0} F_{f,perp} = 0``
      (preserving closure ``sum_f F_{f,perp} = 0``), making the coherent
      intertwiner strictly invariant under the full 3-parameter ``ISO(2)`` null
      stabilizer (``"01"``, ``"02"``, and ``"12"``).

    Recovers all six ``SO(2)``-invariant Bargmann dot products
    ``P_{fg} = F_{f,perp} . F_{g,perp}`` and chiral cross products
    ``X_{fg} = F_{f,perp} x F_{g,perp}`` at rate ``O(1/sharpness)`` while
    exponentially suppressing broken transverse closure.
    """

    k_val, raw_fluxes = _normalize_four_fluxes(tetrahedron_or_fluxes, kappa=0.0)
    if abs(k_val) > 1e-12:
        raise ValueError("unitary_null_coherent_intertwiner requires kappa = 0")
    sigma = float(sharpness)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sharpness must be finite and positive")
    m_list = [int(m) for m in longitudinal_weights]
    if len(m_list) != 4 or any(isinstance(m, bool) for m in longitudinal_weights):
        raise ValueError("longitudinal_weights must be four integers")
    if n_grid < 16:
        raise ValueError("n_grid must be at least 16")

    flux_arr = np.array(raw_fluxes, dtype=float)
    if gauge_fix_null_boost:
        f0_col = flux_arr[:, 0]
        denom_f0 = float(np.dot(f0_col, f0_col))
        if denom_f0 > 1e-24:
            t_star = (f0_col[:, None] * flux_arr[:, 1:]).sum(axis=0) / denom_f0
            flux_arr[:, 1:] -= f0_col[:, None] * t_star[None, :]
    fluxes = tuple(flux_arr[idx] for idx in range(4))

    rhos = [float(np.hypot(f[1], f[2])) for f in fluxes]
    alphas_star = [float(np.arctan2(-f[1], f[2])) if rho > 0.0 else 0.0 for f, rho in zip(fluxes, rhos, strict=True)]
    rho_scale = max(rhos)
    if rho_scale == 0.0:
        raise ValueError("at least three faces must have nonzero transverse Bargmann flux")
    active = [idx for idx, rho in enumerate(rhos) if rho > 1e-13 * rho_scale]
    if len(active) < 3:
        raise ValueError("unitary_null_coherent_intertwiner requires 3 or 4 faces with nonzero transverse flux")

    classical_p = {
        (f_idx, g_idx): float(fluxes[f_idx][1] * fluxes[g_idx][1] + fluxes[f_idx][2] * fluxes[g_idx][2])
        for f_idx, g_idx in _PAIRS
    }
    classical_x = {
        (f_idx, g_idx): float(fluxes[f_idx][1] * fluxes[g_idx][2] - fluxes[f_idx][2] * fluxes[g_idx][1])
        for f_idx, g_idx in _PAIRS
    }
    total_m = abs(sum(m_list))

    total_norm = 0.0
    p_acc = {pair: 0.0 for pair in _PAIRS}
    x_acc = {pair: 0.0 for pair in _PAIRS}

    if len(active) == 3:
        # One face has rho == 0 (trivial-translation 1D rep); the 3 active faces form a rigid triangle!
        i0, i1, i2 = active
        r0, r1, r2 = rhos[i0], rhos[i1], rhos[i2]
        if r0 + r1 > r2 and r0 + r2 > r1 and r1 + r2 > r0:
            cos_1 = float(np.clip((r2 * r2 - r0 * r0 - r1 * r1) / (2.0 * r0 * r1), -1.0, 1.0))
            cos_2 = float(np.clip((r1 * r1 - r0 * r0 - r2 * r2) / (2.0 * r0 * r2), -1.0, 1.0))
            d1 = float(np.arccos(cos_1))
            d2 = float(np.arccos(cos_2))
            norm_den = float(ive(0, 2.0 * sigma)) ** 3
            for branch in (1.0, -1.0):
                ang = [0.0, 0.0, 0.0, 0.0]
                ang[i0] = 0.0
                ang[i1] = branch * d1
                ang[i2] = -branch * d2
                sin_12 = abs(float(np.sin(ang[i1] - ang[i2])))
                if sin_12 <= 1e-13:
                    continue
                jac = 1.0 / (r1 * r2 * sin_12)
                z_val = sum(np.exp(1j * (ang[idx] - alphas_star[idx])) for idx in active)
                abs_z = float(abs(z_val))
                prob = float(np.exp(2.0 * sigma * (abs_z - 3.0))) * (float(ive(total_m, sigma * abs_z)) ** 2) / norm_den
                wt = jac * prob
                total_norm += wt
                for f_idx, g_idx in _PAIRS:
                    p_acc[(f_idx, g_idx)] += wt * rhos[f_idx] * rhos[g_idx] * float(np.cos(ang[f_idx] - ang[g_idx]))
                    x_acc[(f_idx, g_idx)] += wt * rhos[f_idx] * rhos[g_idx] * float(np.sin(ang[g_idx] - ang[f_idx]))
    else:
        # All 4 faces have rho > 0: 1D closed 4-bar linkage parameterized by alpha_1 (with alpha_0 = 0 mod SO(2)).
        r0, r1, r2, r3 = rhos
        d_min = abs(r2 - r3)
        d_max = r2 + r3
        c_lo = max(-1.0, (d_min * d_min - r0 * r0 - r1 * r1) / (2.0 * r0 * r1))
        c_hi = min(1.0, (d_max * d_max - r0 * r0 - r1 * r1) / (2.0 * r0 * r1))
        if c_lo < c_hi:
            a_lo = float(np.arccos(c_hi))
            a_hi = float(np.arccos(c_lo))
            gl_t, gl_w = np.polynomial.legendre.leggauss(n_grid)
            # Sin-substitution softens integrable 1/sqrt(x) endpoint singularities at linkage turning points.
            u = 0.5 * (a_lo + a_hi) + 0.5 * (a_hi - a_lo) * np.sin(0.5 * pi * gl_t)
            du = 0.5 * (a_hi - a_lo) * (0.5 * pi) * np.cos(0.5 * pi * gl_t) * gl_w
            a1_all = np.concatenate([u, -u])
            w1_all = np.concatenate([du, du]) / (2.0 * pi)

            d_vec = -(r0 + r1 * np.exp(1j * a1_all))
            d_mag = np.abs(d_vec)
            beta = np.angle(d_vec)
            cos_d2 = np.clip((r2 * r2 + d_mag * d_mag - r3 * r3) / (2.0 * r2 * d_mag), -1.0, 1.0)
            cos_d3 = np.clip((r3 * r3 + d_mag * d_mag - r2 * r2) / (2.0 * r3 * d_mag), -1.0, 1.0)
            d2_arr = np.arccos(cos_d2)
            d3_arr = np.arccos(cos_d3)
            norm_den = float(ive(0, 2.0 * sigma)) ** 4

            for branch in (1.0, -1.0):
                a0 = np.zeros_like(a1_all)
                a1 = a1_all
                a2 = beta + branch * d2_arr
                a3 = beta - branch * d3_arr
                alphas = (a0, a1, a2, a3)
                sin_23 = np.abs(np.sin(a2 - a3))
                mask = sin_23 > 1e-13
                jac_arr = np.zeros_like(sin_23)
                jac_arr[mask] = 1.0 / (r2 * r3 * sin_23[mask])

                z_arr = np.zeros_like(a1_all, dtype=complex)
                for a_f, a_s in zip(alphas, alphas_star, strict=True):
                    z_arr += np.exp(1j * (a_f - a_s))
                abs_z_arr = np.abs(z_arr)
                ive_vals = np.asarray(ive(total_m, sigma * abs_z_arr), dtype=float)
                prob_arr = np.exp(2.0 * sigma * (abs_z_arr - 4.0)) * (ive_vals * ive_vals) / norm_den
                wt_arr = w1_all * jac_arr * prob_arr
                total_norm += float(np.sum(wt_arr))
                for f_idx, g_idx in _PAIRS:
                    p_fg = rhos[f_idx] * rhos[g_idx] * np.cos(alphas[f_idx] - alphas[g_idx])
                    x_fg = rhos[f_idx] * rhos[g_idx] * np.sin(alphas[g_idx] - alphas[f_idx])
                    p_acc[(f_idx, g_idx)] += float(np.sum(wt_arr * p_fg))
                    x_acc[(f_idx, g_idx)] += float(np.sum(wt_arr * x_fg))

    p_exp: dict[Pair, float] = {}
    x_exp: dict[Pair, float] = {}
    closure_err = 0.0
    if total_norm > 1e-300:
        for pair in _PAIRS:
            p_exp[pair] = p_acc[pair] / total_norm
            x_exp[pair] = x_acc[pair] / total_norm
        for f_idx in range(4):
            row_p = sum(p_exp[(min(f_idx, g_idx), max(f_idx, g_idx))] for g_idx in range(4) if g_idx != f_idx)
            row_x = sum(
                x_exp[(f_idx, g_idx)] if f_idx < g_idx else -x_exp[(g_idx, f_idx)]
                for g_idx in range(4)
                if g_idx != f_idx
            )
            closure_err = max(closure_err, abs(row_p + rhos[f_idx] ** 2), abs(row_x))
        max_err = max(
            max(abs(p_exp[p] - classical_p[p]) for p in _PAIRS),
            max(abs(x_exp[p] - classical_x[p]) for p in _PAIRS),
        )
    else:
        max_err = float("nan")

    return UnitaryCoherentIntertwinerReport(
        regime="null-iso2",
        kappa=0.0,
        labels=(rhos[0], rhos[1], rhos[2], rhos[3]),
        sharpness=sigma,
        norm_squared=total_norm,
        closure_identity_residual=closure_err,
        pairwise_expectations=p_exp,
        classical_invariants=classical_p,
        max_invariant_error=max_err,
        chiral_expectations=x_exp,
        classical_chiral=classical_x,
        quadrature_metadata={
            "n_grid": float(n_grid),
            "active_transverse_faces": float(len(active)),
            "gauge_fix_null_boost": 1.0 if gauge_fix_null_boost else 0.0,
        },
        evidence=EvidenceTier.EXACT if len(active) == 3 else EvidenceTier.TRUNCATED,
    )


@dataclass(frozen=True)
class TetrahedronCoherentReport:
    """Unified coherent intertwiner bundle (CW harmonic + unitary regime) for a ``SpacetimeTetrahedron``."""

    causal_type: TetrahedronCausalType
    kappa: float
    cw_intertwiner: CWCoherentIntertwiner
    unitary_intertwiner: UnitaryCoherentIntertwinerReport | None
    unitary_limitation: str | None


def coherent_intertwiner_for_tetrahedron(
    tetrahedron: SpacetimeTetrahedron,
    *,
    spins: Sequence[int] = (2, 2, 2, 2),
    k_labels: Sequence[float] | None = None,
    null_sharpness: float = 10.0,
    null_gauge_fix: bool = False,
) -> TetrahedronCoherentReport:
    """Build both the CW harmonic intertwiner and the regime-matched unitary coherent intertwiner."""

    cw_rep = cw_coherent_intertwiner(tetrahedron, spins)
    causal = tetrahedron.causal_type
    unitary: UnitaryCoherentIntertwinerReport | None = None
    note: str | None = None
    if causal is TetrahedronCausalType.SPACELIKE:
        unitary = unitary_spacelike_coherent_intertwiner(tetrahedron, [float(s) for s in spins])
    elif causal is TetrahedronCausalType.TIMELIKE:
        k_use = [max(1.5, float(s)) for s in spins] if k_labels is None else [float(k) for k in k_labels]
        try:
            unitary = unitary_timelike_coherent_intertwiner(tetrahedron, k_use)
        except NotImplementedError as exc:
            note = str(exc)
    else:
        unitary = unitary_null_coherent_intertwiner(
            tetrahedron,
            sharpness=null_sharpness,
            gauge_fix_null_boost=null_gauge_fix,
        )
    return TetrahedronCoherentReport(
        causal_type=causal,
        kappa=tetrahedron.frame.kappa,
        cw_intertwiner=cw_rep,
        unitary_intertwiner=unitary,
        unitary_limitation=note,
    )


# ---------------------------------------------------------------------------
# Bridge to TimelikeIntertwinerBasis.paired_discrete_series
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedCHComparisonReport:
    """Comparison between the 2D paired-discrete CH projection and the full ``SU(1,1)`` coherent intertwiner."""

    k: float
    cutoff: int
    face_zetas: tuple[complex, complex, complex, complex]
    max_coherent_tail_bound: float
    paired_projection_norm_squared: float
    paired_pairwise_expectations: dict[Pair, float]
    full_su11_report: UnitaryCoherentIntertwinerReport
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def compare_paired_ch_coherent_projection(
    tetrahedron: SpacetimeTetrahedron,
    *,
    k: float = 2.0,
    gamma: float = 1.0,
    cutoff: int = 8,
) -> PairedCHComparisonReport:
    """Compare the finite-cutoff 2D paired CH projection against the full ``SU(1,1)`` coherent intertwiner.

    Constructs the Perelomov product state from ``tetrahedron``'s spacelike face
    fluxes (globally orientation-aligned with the ``D+`` / ``D-`` outward normal
    sheet hints so ``sum_f <K_f> / k = 0``), projects it onto
    ``TimelikeIntertwinerBasis.paired_discrete_series``, and contrasts its
    finite-cutoff pairwise expectations with the exact infinite-dimensional
    ``SU(1,1)`` group-averaged coherent intertwiner.
    """

    shared = tetrahedron.to_shared_timelike_tetrahedron(gamma=gamma, k_override=k)
    basis = TimelikeIntertwinerBasis.paired_discrete_series(shared, cutoff=cutoff)
    abs_k = abs(tetrahedron.frame.kappa)
    rt_k = sqrt(abs_k)

    # Align the single global orientation sign of intrinsic fluxes with outward-normal D+/D- hints.
    first_f0 = float(tetrahedron.faces[0].intrinsic_flux[0])
    orient = 1.0 if (first_f0 > 0.0) == (shared.faces[0].series is CHSeries.DISCRETE_PLUS) else -1.0

    packets: list[np.ndarray] = []
    zetas: list[complex] = []
    tails: list[float] = []
    for face, label in zip(tetrahedron.faces, shared.faces, strict=True):
        aligned = orient * face.intrinsic_flux
        f0, f1, f2 = (float(aligned[0]), float(aligned[1]), float(aligned[2]))
        area = face.metric_area
        if label.series is CHSeries.DISCRETE_PLUS:
            zeta = rt_k * (f1 - 1j * f2) / (f0 + area)
        else:
            zeta = rt_k * (-f1 + 1j * f2) / (-f0 + area)
        zetas.append(complex(zeta))
        packets.append(perelomov_coherent_state(k, zeta, cutoff=cutoff, series=label.series))
        tails.append(coherent_tail_bound(k, zeta, cutoff=cutoff))

    product_state = packets[0]
    for packet in packets[1:]:
        product_state = np.kron(product_state, packet)
    projected = basis.project(product_state)
    proj_norm_sq = float(np.vdot(projected, projected).real)

    reps = [discrete_series_generators(k, cutoff, label.series) for label in shared.faces]
    paired_pairs: dict[Pair, float] = {}
    if proj_norm_sq > 1e-30:
        tensor = projected.reshape((cutoff,) * 4)
        for f_idx, g_idx in _PAIRS:

            def apply_two(op_f: np.ndarray, op_g: np.ndarray, fi: int = f_idx, gi: int = g_idx) -> np.ndarray:
                tmp = np.moveaxis(np.tensordot(op_f, tensor, axes=(1, fi)), 0, fi)
                tmp = np.moveaxis(np.tensordot(op_g, tmp, axes=(1, gi)), 0, gi)
                return tmp.reshape(-1)

            acted = (
                apply_two(reps[f_idx].k0, reps[g_idx].k0)
                - apply_two(reps[f_idx].k1, reps[g_idx].k1)
                - apply_two(reps[f_idx].k2, reps[g_idx].k2)
            )
            paired_pairs[(f_idx, g_idx)] = float(complex(np.vdot(projected, acted)).real / (proj_norm_sq * k * k))

    full_report = unitary_timelike_coherent_intertwiner(tetrahedron, (k, k, k, k))
    return PairedCHComparisonReport(
        k=float(k),
        cutoff=int(cutoff),
        face_zetas=(zetas[0], zetas[1], zetas[2], zetas[3]),
        max_coherent_tail_bound=max(tails),
        paired_projection_norm_squared=proj_norm_sq,
        paired_pairwise_expectations=paired_pairs,
        full_su11_report=full_report,
    )
