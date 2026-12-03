"""Coherent intertwiners peaked on classical tetrahedral geometry across three causal regimes.

Bridges ``SpacetimeTetrahedron`` in ambient ``Cl(1,3)`` (signature ``+---``,
intrinsic hyperplanes ``Cl(0,3)`` for ``kappa > 0``, ``Cl(1,2)`` for
``kappa < 0``, and degenerate ``Cl(0,2,1)`` for ``kappa = 0``) to quantum
coherent intertwiners across all three causal geometries.

Each face carries a simple 2-vector ``B_f in Lambda^2 R^{1,3}``
(``B_f ^ B_f = 0``) obeying the Khosravi-Taylor reversion pairing
``<B_f ~B_g>_0 = -<B_f B_g>_0 = B_kappa(F_f, F_g) = F_{f,0} F_{g,0} + kappa (F_{f,1} F_{g,1} + F_{f,2} F_{g,2})``
and the flat-face Fundamental Theorem of Geometric Calculus (FTGC) identities
``sum_f B_f = 0`` (``f = 1``) and ``sum_f x_f ^ B_f = 3 V_trivector``
(``f = x``). For ``kappa != 0`` the tangent pseudoscalar ``w`` is invertible
(``w^2 != 0``), so FTGC divides by ``w`` (``d->w = n w``) and the Hodge star
identifies 2-blades with normal 1-vectors; at ``kappa = 0``, ``w^2 = 0`` so
the Hodge star is non-invertible and transverse fluxes require contracting
with a Bargmann Witt partner ``n_-``.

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
     Pairwise moments are divided by ``l_f l_g``; closure fixes
     ``sum_{g != f} <J_f . J_g> = -l_f (l_f + 1)``, so part of the ``O(1/l)``
     offset is this Casimir shift (exactly ``-(1 + 1/l)/3`` on the regular
     tetrahedron, where dividing by ``l (l + 1)`` gives ``-1/3`` at every ``l``).
   - At ``kappa < 0`` (timelike), ``G_{F,kappa}`` is an exact ``SO^+(1,2)``-invariant
     Krein metric on ``V_l(kappa)`` whose restriction to the weight-zero subspace
     (and hence all of ``Inv_kappa``) is strictly positive definite. Krein
     projection produces an exact ``SO^+(1,2)``-invariant ray in ``Inv_kappa``.
     Because ``Inv_kappa`` is Wick-isospectral to ``Inv_{|kappa|}``, however,
     the finite-dimensional pairwise dihedral operator ``O_{fg} / (kappa l_f l_g)``
     keeps the compact spectrum, contained in ``[-1 - 1/max(l_f, l_g), 1]``
     (for equal spins exactly ``{(J(J+1) - 2l(l+1)) / (2 l^2) : J = 0..2l}``).
     Positive hyperbolic invariants ``+cosh eta_{fg} > 1`` are unreachable at
     every ``l``; negative ones ``-cosh eta_{fg} < -1`` are reachable only
     through the ``O(1/l)`` Casimir overshoot, which closes as ``l -> infinity``.
     The finite continuation therefore cannot converge to hyperbolic dihedrals.
   - At ``kappa = 0`` (null), the ``kappa -> 0+/-`` contraction limit of the CW
     coherent intertwiner has measured ``O(|kappa|)`` distance to
     ``Inv_0^lim subset Inv_0``, while direct projection onto ``Inv_0`` measures
     the projection weight in ``Inv_0^lim`` versus the null excess.

2. **Unitary group-averaged coherent intertwiners across all three regimes.**
   - **Spacelike (``kappa > 0``, Tier A):** exact ``SU(2)`` recoupling projection
     over Perelomov/Livine-Speziale spinors for integer or
     half-integer spins ``j_f >= 1/2``; cross-validates the finite CW Fischer
     projection at integer spins to machine precision.
   - **Timelike (``kappa < 0``, spacelike faces, Tier B):** exact analytic
     ``SU(1,1)`` Perelomov overlaps in the infinite-dimensional unitary discrete
     series ``D_{k_f}^+`` and ``D_{k_f}^-`` integrated over ``SU(1,1)`` with
     explicit rapidity-cutoff tail bounds and grid refinement. There is no
     Hilbert-space cutoff: the ``TRUNCATED`` tier refers to the rapidity
     cutoff ``eta_max`` and the Cartan quadrature grid. Unresolved quadrature
     is Tier Open. Converges to all six hyperbolic dihedral invariants
     ``+/- cosh eta_{fg}`` at rate ``O(1/k)`` and exponentially suppresses
     broken closure; same-sheet moments exceed ``+1`` already at ``k = 2``,
     while opposite-sheet moments pass ``-1`` only at larger ``k`` (about
     ``k = 8`` on ``equal_area_timelike_disphenoid(0.35)``). Timelike faces
     (``Q_kappa(F_f) < 0``) belong to the distributional
     continuous series ``C_s^epsilon`` and remain outside this discrete-series
     integrator.
   - **Null (``kappa = 0``, Tier A / Tier B):** unitary ``ISO(2)`` Bargmann
     induced representations ``H_{rho_f} = L^2(S^1)`` with Casimir
     ``L_1^2 + L_2^2 = rho_f^2 = |F_{f,perp}|^2``. Integrating ``R^2``
     analytically imposes exact transverse closure on the 4-bar linkage (or
     rigid triangle when one face has ``rho_f = 0``) on regular closure levels;
     singular linkages require a regulator. The ``SO(2)`` averaging
     evaluates in closed form via modified Bessel functions ``I_{|M|}``.
     Recovers all six ``SO(2)``-invariant Bargmann dot products
     ``P_{fg} = F_{f,perp} . F_{g,perp}`` and chiral cross products
     ``X_{fg} = F_{f,perp} x F_{g,perp}`` at rate ``O(1/sigma)`` while
     exponentially suppressing broken transverse closure. Because the ``R^2``
     delta function is solved exactly, transverse closure holds at every
     quadrature node; its residual checks the linkage parametrization, not
     the averaging.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from math import ceil, floor, lgamma, pi, prod, sqrt
from numbers import Real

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
from .recoupling import admissible_intertwiners, clebsch_gordan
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
_FLOAT_LOG_MAX = float(np.log(np.finfo(float).max))
_FLOAT_LOG_MIN = float(np.log(np.nextafter(0.0, 1.0)))
_EPS = float(np.finfo(float).eps)


def _integer(value: int, name: str, *, minimum: int | None = None) -> int:
    try:
        parsed = operator.index(value) if not isinstance(value, (bool, np.bool_)) else None
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed is None or (minimum is not None and parsed < minimum):
        raise ValueError(f"invalid integer {name}")
    return parsed


def _four_spins(spins: Sequence[int]) -> tuple[int, int, int, int]:
    if len(spins) != 4:
        raise ValueError("spins must be four nonnegative integers")
    parsed = [_integer(s, "spin", minimum=0) for s in spins]
    return parsed[0], parsed[1], parsed[2], parsed[3]


def _real_from_log(log_abs: float, sign: float = 1.0) -> float:
    """Materialize a scalar only where representable; log metadata is authoritative."""
    if sign == 0.0 or log_abs == -float("inf"):
        return 0.0
    if log_abs > _FLOAT_LOG_MAX:
        return sign * float("inf")
    if log_abs < _FLOAT_LOG_MIN:
        return sign * 0.0
    return sign * float(np.exp(log_abs))


def _scaled_vector(vector: np.ndarray, log_factors: np.ndarray | float) -> tuple[np.ndarray, float]:
    """Return the normalized diagonal-scaled vector and log of its norm."""
    values = np.asarray(vector, dtype=complex)
    magnitudes = np.abs(values)
    nonzero = magnitudes > 0.0
    if not np.any(nonzero):
        return np.zeros_like(values), -float("inf")
    scales = np.broadcast_to(np.asarray(log_factors, dtype=float), values.shape)
    log_abs = np.log(magnitudes[nonzero]) + scales[nonzero]
    peak = float(np.max(log_abs))
    out = np.zeros_like(values)
    active = values[nonzero]
    # Complex division by subnormal real numbers can overflow internally.
    phase = active.real / magnitudes[nonzero] + 1j * (active.imag / magnitudes[nonzero])
    out[nonzero] = phase * np.exp(log_abs - peak)
    norm = float(np.linalg.norm(out))
    if not np.isfinite(norm) or norm == 0.0:
        raise RuntimeError("scaled vector cannot be represented")
    return out / norm, peak + float(np.log(norm))


def _materialize_scaled(vector: np.ndarray, log_scale: float) -> np.ndarray:
    """Scale componentwise without an overflowing intermediate scalar."""
    magnitude = np.abs(vector)
    result = np.zeros_like(vector, dtype=complex)
    mask = magnitude > 0.0
    if np.any(mask):
        exponents = np.log(magnitude[mask]) + log_scale
        if np.any(exponents > _FLOAT_LOG_MAX):
            raise ValueError("scaled coefficient exceeds floating-point range")
        active = vector[mask]
        phase = active.real / magnitude[mask] + 1j * (active.imag / magnitude[mask])
        result[mask] = phase * np.exp(exponents)
    return result


def _scaled_flux(kappa: float, flux: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit-curvature coordinates with a separate positive flux scale."""
    nonzero = np.abs(flux) > 0.0
    if not np.any(nonzero):
        raise ValueError("face flux vector must be nonzero")
    logs = np.full(3, -np.inf)
    logs[nonzero] = np.log(np.abs(flux[nonzero]))
    if kappa != 0.0:
        logs[1:] += 0.5 * float(np.log(abs(kappa)))
    peak = float(np.max(logs))
    return np.sign(flux) * np.exp(logs - peak), peak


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
    """Right-handed equal-area timelike disphenoid with four spacelike faces in ``(D+, D+, D-, D-)`` balance.

    Intrinsic vertices ``(0, +/-1, 0)`` and ``(height, 0, -/+1)`` are ordered
    with positive coordinate three-volume (``coordinate_volume > 0``) so the
    FTGC-induced face fluxes ``F_f`` directly align with the outward-normal
    ``D+`` / ``D-`` sheet hints (``F_{f,0} > 0`` iff ``D+``). All four faces
    satisfy ``Q_kappa(F_f) = 1 - |kappa| height^2 > 0`` whenever
    ``0 < height < 1 / sqrt(|kappa|)``, with equal metric area and strictly
    hyperbolic pairwise dihedral cosines ``+/- cosh(eta)`` of magnitude ``> 1``.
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
            [h_val, 0.0, -1.0],
            [h_val, 0.0, 1.0],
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
    """Choose positive integer spins ``l_f ~ scale * A_f`` matching the classical face areas.

    ``scale * A_f`` is rounded half up (``2.5 -> 3``), not with Python's
    round-half-to-even. For spacelike and timelike faces (``face.causal_type is not None``) this
    uses ``face.metric_area = sqrt(|<B_f ~B_f>_0|)``. For a null face
    (``face.causal_type is None``, where ``<B_f ~B_f>_0 == 0``), it falls back
    to the Bargmann transverse area ``face.bargmann_null_area = |n_- |_ B_f|``
    (which is ``ISO(2)``-invariant on null faces ``F_0 = 0``, though it carries
    a different boost weight under ``n_+/-`` rescalings than ``|F_0|``).
    """

    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be a finite positive scalar")
    minimum_spin = _integer(minimum_spin, "minimum_spin", minimum=0)
    raw = tuple(
        max(minimum_spin, floor(scale * (face.metric_area if face.causal_type is not None else face.bargmann_null_area) + 0.5))
        for face in tetrahedron.faces
    )
    return (raw[0], raw[1], raw[2], raw[3])


def _normalize_four_fluxes(
    tetrahedron_or_fluxes: SpacetimeTetrahedron | Sequence[Sequence[float] | np.ndarray],
    kappa: float | None = None,
) -> tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if isinstance(tetrahedron_or_fluxes, SpacetimeTetrahedron):
        k_val = tetrahedron_or_fluxes.frame.kappa
        if kappa is not None and float(kappa) != k_val:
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


def _unit_harmonic_vector(kappa: float, flux: np.ndarray) -> tuple[np.ndarray, complex, str]:
    """Harmonic vector in sign(kappa) coordinates for a scaled face flux."""

    f0, f1, f2 = (float(flux[0]), float(flux[1]), float(flux[2]))
    r = float(np.hypot(f1, f2))
    if kappa == 0.0:
        if f0 == 0.0:
            return np.array([1.0, 0.0, 0.0], dtype=complex), 0.0j, "null"
        # Homogeneous charts avoid dividing by a nearly vanishing null height.
        if f0 > 0.0:
            m = np.array([-f1 - 1j * f2, f0, 1j * f0], dtype=complex)
        else:
            m = np.array([f1 - 1j * f2, -f0, 1j * f0], dtype=complex)
        return m, complex(abs(f0)), "spacelike"
    q_val = f0 * f0 + r * r if kappa > 0.0 else (abs(f0) - r) * (abs(f0) + r)
    # Only indefinite face norms can suffer a cancellation at the light cone.
    tol = 0.0 if kappa > 0.0 else 8.0 * _EPS * max(f0 * f0, r * r)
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
        m = np.array([r, (-f0 * f1 - area * f2) / r, (-f0 * f2 + area * f1) / r], dtype=complex)
        return m, 1j * area, "timelike"
    # Indefinite null face (within the precision of the input geometry).
    return np.array([f0, kappa * f1, kappa * f2], dtype=complex), 0.0j, "null"


def _physical_eigenvalue(value: complex, log_flux_scale: float) -> complex:
    if value == 0.0j:
        return 0.0j
    magnitude = _real_from_log(float(np.log(abs(value))) + log_flux_scale)
    if not np.isfinite(magnitude):
        raise ValueError("physical flux eigenvalue exceeds floating-point range")
    return complex(value / abs(value) * magnitude)


def _power_monomial_vector(m_vec: np.ndarray, spin: int) -> np.ndarray:
    """Normalized Cartesian monomial vector of ``(m_vec . x)^spin``."""

    monomials = face_monomials(spin)
    magnitude = np.abs(m_vec)
    phase = np.ones(3, dtype=complex)
    nonzero = magnitude > 0.0
    phase[nonzero] = m_vec[nonzero].real / magnitude[nonzero] + 1j * (m_vec[nonzero].imag / magnitude[nonzero])
    logs = np.full(len(monomials), -np.inf)
    phases = np.ones(len(monomials), dtype=complex)
    for i, monomial in enumerate(monomials):
        if any(a and not nonzero[j] for j, a in enumerate(monomial)):
            continue
        logs[i] = lgamma(spin + 1) - sum(lgamma(a + 1) for a in monomial) + sum(
            a * float(np.log(magnitude[j])) for j, a in enumerate(monomial) if a
        )
        phases[i] = prod(phase[j]**a for j, a in enumerate(monomial))
    peak = float(np.max(logs))
    if not np.isfinite(peak):
        raise RuntimeError("coherent polynomial vanished")
    coeffs = phases * np.exp(logs - peak)
    return coeffs / np.linalg.norm(coeffs)


def _chiral_face_coefficients(
    carrier: FaceSpinCarrier, flux: np.ndarray, lam: complex, kind: str, m_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Log magnitudes/phases of harmonic weight coefficients, no ill-conditioned solve.

    The leading term of H_m is w^(l-|m|) z^|m| (or zbar). A coherent
    power's leading chiral coefficient follows directly from its binomial
    expansion. In the pole charts the suppressed chiral factor is -k*u^2
    or -k*v^2; forming it as (m1 +/- i*m2)/2 loses it to cancellation.
    """
    kappa, spin = carrier.kappa, carrier.spin
    f0, f1, f2 = (float(x) for x in flux)
    factors = np.array([m_vec[0], 0.5*(m_vec[1]-1j*m_vec[2]), 0.5*(m_vec[1]+1j*m_vec[2])])
    if kind == "spacelike" and kappa != 0.0:
        chart = (f1+1j*f2)/(lam.real+f0) if f0 >= 0.0 else (f1-1j*f2)/(lam.real-f0)
        factors[1:] = (1.0, 0.0) if f0 >= 0.0 else (0.0, 1.0)
        suppressed = 2 if f0 >= 0.0 else 1
    else:
        chart = 0.0j
        suppressed = -1
    factor_logs = np.full(3, -np.inf)
    factor_phase = np.ones(3, dtype=complex)
    for i, value in enumerate(factors):
        if value != 0.0:
            magnitude = abs(value)
            factor_logs[i] = np.log(magnitude)
            factor_phase[i] = complex(value.real/magnitude, value.imag/magnitude)
    if suppressed >= 0 and chart != 0.0:
        magnitude = abs(chart)
        factor_logs[suppressed] = 2.0*np.log(magnitude)
        factor_phase[suppressed] = -kappa * complex(chart.real/magnitude, chart.imag/magnitude)**2
    logs = np.full(carrier.dimension, -np.inf)
    phases = np.ones(carrier.dimension, dtype=complex)
    for col, m in enumerate(carrier.weights):
        r = abs(m)
        exponents = (spin-r, r if m >= 0 else 0, r if m < 0 else 0)
        if any(a and not np.isfinite(factor_logs[i]) for i, a in enumerate(exponents)):
            continue
        logs[col] = (lgamma(spin+1)-lgamma(r+1)-lgamma(spin-r+1)+np.log(carrier.chiral_norms[col])
                     + sum(a*factor_logs[i] for i, a in enumerate(exponents) if a))
        phases[col] = prod(factor_phase[i]**a for i, a in enumerate(exponents))
    return logs, phases


def _chiral_normalized_polynomial(
    carrier: FaceSpinCarrier, logs: np.ndarray, phases: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    peak = float(np.max(logs))
    if not np.isfinite(peak):
        raise RuntimeError("chiral coherent packet vanished")
    coeff = phases * np.exp(logs-peak)
    poly = carrier.basis @ coeff
    norm = float(np.linalg.norm(poly))
    if norm == 0.0 or not np.isfinite(norm):
        raise RuntimeError("chiral coherent polynomial lost numerical rank")
    return poly/norm, coeff/norm, peak+float(np.log(norm))


def classical_dihedral_invariants(
    kappa: float,
    fluxes: Sequence[Sequence[float] | np.ndarray],
) -> dict[Pair, complex]:
    """Classical normalized simple-2-vector pairings ``<B_f ~B_g>_0 / (lambda_f lambda_g)``.

    In ambient ``Cl(1,3)`` (``+---``), the Khosravi-Taylor reversion pairing of
    two simple face 2-vectors is ``<B_f ~B_g>_0 = -<B_f B_g>_0 = B_kappa(F_f, F_g)``
    (reversion sign ``(-1)^{k(k-1)/2} = -1`` for ``k = 2``), and
    ``lambda_f = sqrt(Q_kappa(F_f))`` uses the principal square root:
    - Spacelike-spacelike (``Q > 0``): Euclidean dihedral cosine (``kappa > 0``)
      or Lorentzian hyperbolic invariant ``+/- cosh(eta_{fg})`` (``kappa < 0``).
    - Timelike-timelike (``Q < 0``, ``lambda_f = +i A_f``): real ratio
      ``-<B_f ~B_g>_0 / (A_f A_g)`` (negated by ``(+i)(+i) = -1``).
    - Spacelike-timelike: purely imaginary ``<B_f ~B_g>_0 / (i A_f A_g)``.
    - Null tetrahedron (``kappa = 0``): degenerates to ``sgn(F_{f,0}) sgn(F_{g,0}) = +/-1``
      on faces with ``F_0 != 0`` (transverse geometry lives in the Bargmann
      contractions ``P_{fg}, X_{fg}``), and returns ``nan`` whenever ``lambda_f == 0``.
    """

    k_val, f_tuple = _normalize_four_fluxes(fluxes, kappa=kappa)
    unit = 0.0 if k_val == 0.0 else (1.0 if k_val > 0.0 else -1.0)
    scaled = [_scaled_flux(k_val, vec)[0] for vec in f_tuple]
    lams = [_unit_harmonic_vector(unit, vec)[1] for vec in scaled]
    result: dict[Pair, complex] = {}
    for f_idx, g_idx in _PAIRS:
        ff, fg = scaled[f_idx], scaled[g_idx]
        if unit == 0.0:
            result[(f_idx, g_idx)] = complex(np.sign(ff[0]) * np.sign(fg[0])) if ff[0] != 0.0 and fg[0] != 0.0 else complex(float("nan"))
            continue
        b_fg = float(ff[0] * fg[0] + unit * (ff[1] * fg[1] + ff[2] * fg[2]))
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
    logs = np.array([
        lgamma(a0 + 1) + lgamma(a1 + 1) + lgamma(a2 + 1) - (a1 + a2) * np.log(abs(kappa))
        for a0, a1, a2 in face_monomials(spin)
    ])
    if np.any(logs > _FLOAT_LOG_MAX) or np.any(logs < _FLOAT_LOG_MIN):
        raise ValueError("raw Fischer metric exceeds floating-point range; use unit-curvature coordinates")
    signs = np.array([(-1.0)**(a1 + a2) if kappa < 0.0 else 1.0 for _, a1, a2 in face_monomials(spin)])
    return signs * np.exp(logs)


def _chiral_transport_logs(unit: FaceSpinCarrier, target: FaceSpinCarrier) -> np.ndarray:
    """D(rt): x_perp -> rt*x_perp in normalized chiral weight coordinates."""
    if unit.spin != target.spin or unit.kappa != (1.0 if target.kappa > 0.0 else -1.0):
        raise ValueError("unit and target carriers are incompatible")
    if not unit.chiral_norms or not target.chiral_norms:
        raise ValueError("analytic chiral carrier normalization is required")
    power = np.array([abs(m) + 2 * n for m, n in zip(target.weights, target.chiral_scale_powers, strict=True)], dtype=float)
    return 0.5 * np.log(abs(target.kappa)) * power + np.log(target.chiral_norms) - np.log(unit.chiral_norms)


def _unit_metric(carrier: FaceSpinCarrier) -> np.ndarray:
    # L3 already has distinct exact weights, so its invariant metric is
    # diagonal. Avoid creating meaningless small off-diagonal entries that
    # would be amplified by the similarity at extreme kappa.
    weights = _fischer_monomial_weights(carrier.kappa, carrier.spin)
    diagonal = np.sum(weights[:, None] * np.abs(carrier.basis)**2, axis=0)
    if np.any(diagonal == 0.0) or not np.all(np.isfinite(diagonal)):
        raise RuntimeError("unit-curvature Fischer metric is degenerate")
    return np.diag(diagonal).astype(complex)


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
    if carrier.kappa != k_val or not np.isfinite(k_val) or k_val == 0.0:
        raise ValueError("carrier kappa does not match")
    if abs(k_val) == 1.0:
        return _unit_metric(carrier)
    ref = face_spin_carrier(1.0 if k_val > 0.0 else -1.0, carrier.spin)
    diagonal = np.diag(_unit_metric(ref)).real
    logs = np.log(np.abs(diagonal)) - 2.0 * _chiral_transport_logs(ref, carrier)
    if np.any(logs > _FLOAT_LOG_MAX) or np.any(logs < _FLOAT_LOG_MIN):
        raise ValueError("raw Fischer metric exceeds floating-point range; use unit-curvature coordinates")
    return np.diag(np.sign(diagonal) * np.exp(logs)).astype(complex)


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
    unit_kappa: float | None = None
    unit_monomial_vector: np.ndarray | None = None
    unit_carrier_vector: np.ndarray | None = None
    unit_to_cartesian_log_norm: float | None = None
    fischer_norm_logabs: float | None = None
    fischer_norm_sign: float | None = None
    unit_carrier_logabs: np.ndarray | None = None
    unit_carrier_phase: np.ndarray | None = None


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
    spin = _integer(spin, "spin", minimum=0)
    flux_arr = np.asarray(flux, dtype=float)
    if flux_arr.shape != (3,) or not np.all(np.isfinite(flux_arr)):
        raise ValueError("flux must be a finite length-3 vector")
    active_carrier = face_spin_carrier(k_val, spin) if carrier is None else carrier
    if active_carrier.spin != spin or active_carrier.kappa != k_val:
        raise ValueError("supplied carrier does not match (kappa, spin)")

    unit_k = 0.0 if k_val == 0.0 else (1.0 if k_val > 0.0 else -1.0)
    scaled_flux, log_flux_scale = _scaled_flux(k_val, flux_arr)
    m_unit, scaled_lam, kind = _unit_harmonic_vector(unit_k, scaled_flux)
    lam = _physical_eigenvalue(scaled_lam, log_flux_scale)
    unit_carrier = active_carrier if k_val == unit_k else face_spin_carrier(unit_k, spin)
    raw_logs, phases = _chiral_face_coefficients(unit_carrier, scaled_flux, scaled_lam, kind, m_unit)
    unit_poly, unit_coeff, unit_log_norm = _chiral_normalized_polynomial(unit_carrier, raw_logs, phases)
    unit_logs = raw_logs-unit_log_norm
    # Compare the chiral construction with the independent Cartesian
    # multinomial formula (not a least-squares fit).
    direct_poly = _power_monomial_vector(m_unit, spin)
    harm_res = subspace_residual(unit_poly[:, None], direct_poly[:, None])
    l1, l2, l3 = unit_carrier.generators
    l_flux = scaled_flux[0] * l3 - scaled_flux[1] * l2 + scaled_flux[2] * l1
    eig_scale = max(float(np.linalg.norm(l_flux)) * float(np.linalg.norm(unit_coeff)), abs(spin * scaled_lam) * float(np.linalg.norm(unit_coeff)))
    eig_res = float(np.linalg.norm(l_flux @ unit_coeff - spin * scaled_lam * unit_coeff)) / eig_scale if eig_scale else 0.0

    log_poly_norm = 0.0
    if k_val != 0.0:
        log_rt = 0.5 * float(np.log(abs(k_val)))
        poly, coeff, log_poly_norm = _chiral_normalized_polynomial(
            active_carrier, unit_logs + _chiral_transport_logs(unit_carrier, active_carrier), phases
        )
        m_vec, _ = _scaled_vector(m_unit, np.array([0.0, log_rt, log_rt]))
    else:
        poly, coeff, m_vec = unit_poly, unit_coeff, m_unit
    harm_res = max(harm_res, float(np.linalg.norm(active_carrier.basis @ coeff - poly)))
    if harm_res > 1e-10 or eig_res > 1e-10 or not np.isfinite(harm_res + eig_res):
        raise RuntimeError(f"coherent face failed harmonic/eigenvalue validation ({harm_res:.3g}, {eig_res:.3g})")

    fischer_norm: float | None = None
    flux_exp: np.ndarray | None = None
    flux_disp: float | None = None
    norm_log: float | None = None
    norm_sign: float | None = None
    if k_val != 0.0:
        g_c = _unit_metric(unit_carrier)
        raw_norm = float(complex(unit_coeff.conj() @ g_c @ unit_coeff).real)
        # Non-real boost eigenvalues (and nonconstant null highest weight
        # polynomials) have analytically zero Krein norm, not rounding noise.
        if k_val < 0.0 and spin > 0 and kind != "spacelike":
            raw_norm = 0.0
        norm_sign = float(np.sign(raw_norm))
        norm_log = float(np.log(abs(raw_norm))) - 2.0 * log_poly_norm if raw_norm != 0.0 else -float("inf")
        fischer_norm = _real_from_log(norm_log, norm_sign)
        norm_scale = float(np.sum(np.abs(np.diag(g_c)) * np.abs(unit_coeff)**2))
        if abs(raw_norm) > 32.0 * _EPS * norm_scale:
            e_l3 = complex(unit_coeff.conj() @ g_c @ (l3 @ unit_coeff)) / raw_norm
            e_ml2 = complex(unit_coeff.conj() @ g_c @ (-l2 @ unit_coeff)) / raw_norm
            e_l1 = complex(unit_coeff.conj() @ g_c @ (l1 @ unit_coeff)) / raw_norm
            rt = sqrt(abs(k_val))
            flux_exp = np.array([e_l3, rt * e_ml2, rt * e_l1], dtype=complex)
            cas_exp = complex(unit_coeff.conj() @ g_c @ (unit_carrier.casimir @ unit_coeff)) / raw_norm
            var_val = abs(k_val) * (cas_exp - (e_l1 * e_l1 + e_ml2 * e_ml2 + unit_k * e_l3 * e_l3)).real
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
        unit_kappa=unit_k,
        unit_monomial_vector=unit_poly,
        unit_carrier_vector=unit_coeff,
        unit_to_cartesian_log_norm=log_poly_norm,
        fischer_norm_logabs=norm_log,
        fischer_norm_sign=norm_sign,
        unit_carrier_logabs=unit_logs,
        unit_carrier_phase=phases,
    )


@dataclass(frozen=True)
class CWCoherentIntertwiner:
    """Finite-dimensional CW coherent intertwiner projected onto ``Inv_kappa``.

    ``pairwise_expectations`` are divided by ``kappa l_f l_g``, not by the
    Casimir ``l (l + 1)``, so they carry an ``O(1/l)`` Casimir offset from the
    classical normalized pairings. At ``kappa < 0`` they stay inside the
    compact spectrum ``[-1 - 1/max(l_f, l_g), 1]`` (``spectral_ceiling_applies``).
    """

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
    # Primary nondegenerate representation: a unit-curvature ray with unit
    # Cartesian Euclidean norm. Physical coordinates are
    # exp(unit_log_amplitude) * D(sqrt(|kappa|)) * unit_monomial_vector.
    unit_kappa: float | None = None
    unit_monomial_vector: np.ndarray | None = None
    unit_carrier_vector: np.ndarray | None = None
    unit_invariant_coordinates: np.ndarray | None = None
    unit_log_amplitude: float | None = None
    product_metric_norm_logabs: float | None = None
    projected_metric_norm_logabs: float | None = None
    product_metric_norm_sign: float | None = None
    cartesian_log_scale: float = 0.0
    transport_roundtrip_residual: float | None = None
    cartesian_resolved: bool = True
    projection_status: str = "computed"


def _tensor_log_sum(factors: Sequence[np.ndarray]) -> np.ndarray:
    result = factors[0]
    for factor in factors[1:]:
        result = np.add.outer(result, factor).reshape(-1)
    return result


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
    peak = float(np.max(np.abs(state)))
    if peak == 0.0:
        return 0.0, 0.0
    tensor = (state / peak).reshape(dims)
    state_norm = float(np.linalg.norm(tensor))
    absolute = 0.0
    relative = 0.0
    for axis in range(3):
        mats = [c.generators[axis] for c in carriers]
        scale = max(float(np.max(np.abs(m))) for m in mats)
        if scale == 0.0:
            continue
        action = np.zeros_like(tensor)
        for face, mat in enumerate(mats):
            action += np.moveaxis(np.tensordot(mat / scale, tensor, axes=(1, face)), 0, face)
        err = float(np.linalg.norm(action))
        if err:
            absolute = max(absolute, _real_from_log(float(np.log(err) + np.log(scale) + np.log(peak))))
        relative = max(relative, err / (len(carriers) * state_norm))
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
    spin_tuple = _four_spins(spins)
    inv = closure_invariant_space(k_val, spin_tuple) if invariant_space is None else invariant_space
    if inv.spins != spin_tuple or inv.kappa != k_val:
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
    primary_k: float | None = None
    primary_mono: np.ndarray | None = None
    primary_carrier: np.ndarray | None = None
    primary_coords: np.ndarray | None = None
    primary_log_amp: float | None = None
    prod_log: float | None = None
    proj_log: float | None = None
    prod_sign: float | None = None
    cart_scale = 0.0
    roundtrip: float | None = None
    cart_resolved = True
    projection_status = "computed"
    if k_val != 0.0:
        # Solve in unit curvature and transport componentwise, never by an
        # ill-conditioned Cartesian least-squares map or Euclidean reprojection.
        sgn = 1.0 if k_val > 0.0 else -1.0
        primary_k = sgn
        log_rt = 0.5 * float(np.log(abs(k_val)))
        unit_inv = inv if k_val == sgn else closure_invariant_space(sgn, spin_tuple)
        unit_metrics = [_unit_metric(carrier) for carrier in unit_inv.carriers]
        unit_face_logs: list[np.ndarray] = []
        unit_face_phases: list[np.ndarray] = []
        input_log_scale = 0.0
        prod_sign = 1.0
        prod_log = 0.0
        for fs in face_states:
            assert fs.unit_carrier_logabs is not None and fs.unit_carrier_phase is not None
            assert fs.unit_to_cartesian_log_norm is not None
            assert fs.fischer_norm_logabs is not None and fs.fischer_norm_sign is not None
            unit_face_logs.append(fs.unit_carrier_logabs)
            unit_face_phases.append(fs.unit_carrier_phase)
            input_log_scale += fs.unit_to_cartesian_log_norm
            prod_sign *= fs.fischer_norm_sign
            prod_log += fs.fischer_norm_logabs

        log_product = _tensor_log_sum(unit_face_logs)
        total_weight = _tensor_log_sum([np.asarray(c.weights, dtype=float) for c in unit_inv.carriers])
        # Only total L3 weight zero can contribute to an invariant. Scale
        # that sector directly; its probability may be far below float range.
        supported = (total_weight == 0.0) & np.isfinite(log_product)
        product_peak = float(np.max(log_product[supported])) if np.any(supported) else -float("inf")
        phase_product = unit_face_phases[0]
        for vec in unit_face_phases[1:]:
            phase_product = np.kron(phase_product, vec)
        unit_prod = np.zeros_like(phase_product)
        unit_prod[supported] = phase_product[supported] * np.exp(log_product[supported] - product_peak)
        g_unit_prod = _apply_tensor_metrics(unit_metrics, unit_prod)
        prod_norm = _real_from_log(prod_log, prod_sign)

        if inv.dimension == 0 or not np.any(supported):
            coords = np.zeros(inv.dimension, dtype=complex)
            coh_carrier = np.zeros_like(prod_carrier)
            coh_mono = np.zeros(inv.monomial_basis.shape[0], dtype=complex)
            proj_norm = 0.0
            proj_log = -float("inf")
            pairwise: dict[Pair, complex] | None = None
            primary_coords = np.zeros(unit_inv.dimension, dtype=complex)
            primary_carrier = np.zeros_like(unit_prod)
            primary_mono = np.zeros(unit_inv.monomial_basis.shape[0], dtype=complex)
            primary_log_amp = -float("inf")
            projection_status = "exact-zero"
        else:
            g_unit_basis = _apply_tensor_metrics(unit_metrics, unit_inv.basis)
            g_unit_inv = unit_inv.basis.conj().T @ g_unit_basis
            g_unit_inv = 0.5 * (g_unit_inv + g_unit_inv.conj().T)
            eigs = np.linalg.eigvalsh(g_unit_inv)
            if eigs[0] <= 0.0:
                raise RuntimeError(f"Fischer/Krein metric failed positivity on Inv_kappa (min eig={eigs[0]:.3e})")
            rhs = unit_inv.basis.conj().T @ g_unit_prod
            cancellation_scale = float(np.linalg.norm(np.abs(unit_inv.basis).T @ np.abs(g_unit_prod)))
            if float(np.linalg.norm(rhs)) <= 32.0 * _EPS * max(1, int(np.count_nonzero(supported))) * cancellation_scale:
                unit_coords = np.zeros(unit_inv.dimension, dtype=complex)
            else:
                unit_coords = np.linalg.solve(g_unit_inv, rhs)
            unit_coh_carrier = unit_inv.basis @ unit_coords
            unit_proj_norm = float(complex(unit_coords.conj() @ g_unit_inv @ unit_coords).real)
            if unit_proj_norm < 0.0 or not np.isfinite(unit_proj_norm):
                raise RuntimeError("unit-curvature projection has invalid Gram norm")
            unit_mono = unit_inv.monomial_basis @ unit_coords
            primary_mono, unit_log = _scaled_vector(unit_mono, 0.0)
            if unit_log == -float("inf"):
                primary_carrier = np.zeros_like(unit_coh_carrier)
                primary_coords = np.zeros_like(unit_coords)
                primary_log_amp = proj_log = -float("inf")
                coh_carrier = np.zeros_like(prod_carrier)
                coh_mono = np.zeros(inv.monomial_basis.shape[0], dtype=complex)
                coords = np.zeros(inv.dimension, dtype=complex)
                proj_norm = float("nan")
                pairwise = None
                projection_status = "unresolved"
                cart_resolved = False
            else:
                primary_carrier = _materialize_scaled(unit_coh_carrier, -unit_log)
                primary_coords = _materialize_scaled(unit_coords, -unit_log)
                primary_log_amp = unit_log + product_peak - input_log_scale
                _, primary_residual = _cw_constraint_residual(unit_inv.carriers, primary_carrier)
                if primary_residual > 1e-10 or not np.isfinite(primary_residual):
                    raise RuntimeError("unit-curvature coherent ray failed closure validation")
                monomial_degrees = _tensor_log_sum([
                    np.asarray([a1 + a2 for _, a1, a2 in face_monomials(l)], dtype=float) for l in spin_tuple
                ])
                carrier_logs = _tensor_log_sum([
                    _chiral_transport_logs(c_u, c_k) for c_u, c_k in zip(unit_inv.carriers, inv.carriers, strict=True)
                ])
                mono_ray, mono_log = _scaled_vector(primary_mono, log_rt * monomial_degrees)
                carrier_ray, carrier_log = _scaled_vector(primary_carrier, carrier_logs)
                mono_log += primary_log_amp
                carrier_log += primary_log_amp
                peak_log = max(mono_log, carrier_log)
                if peak_log > _FLOAT_LOG_MAX - 4.0 or peak_log < -700.0:
                    cart_scale = peak_log
                coh_mono = _materialize_scaled(mono_ray, mono_log - cart_scale)
                coh_carrier = _materialize_scaled(carrier_ray, carrier_log - cart_scale)
                # This is diagnostic only: substituting an ill-conditioned
                # Euclidean coordinate reconstruction here would corrupt the ray.
                coords = inv.basis.conj().T @ coh_carrier
                back, _ = _scaled_vector(coh_mono, -log_rt * monomial_degrees)
                back_carrier, _ = _scaled_vector(coh_carrier, -carrier_logs)
                roundtrip = max(subspace_residual(back[:, None], primary_mono[:, None]),
                                subspace_residual(back_carrier[:, None], primary_carrier[:, None]))
                cart_resolved = roundtrip <= 1e-10 and bool(np.any(coh_mono)) and bool(np.any(coh_carrier))
                # The authoritative Gram norm and observables are calculated
                # on the normalized primary ray, not via extreme Fischer weights.
                metric_ray = _apply_tensor_metrics(unit_metrics, primary_carrier)
                ray_norm = float(complex(np.vdot(primary_carrier, metric_ray)).real)
                if ray_norm <= 0.0:
                    raise RuntimeError("invariant ray failed positive Fischer/Krein norm validation")
                proj_log = float(np.log(ray_norm)) + 2.0 * primary_log_amp
                proj_norm = _real_from_log(proj_log)
                pairwise = _pairwise_cw_expectations(unit_inv.carriers, unit_metrics, primary_carrier, sgn)
        assert proj_log is not None
        ratio = _real_from_log(proj_log - prod_log, prod_sign) if prod_sign != 0.0 and projection_status != "unresolved" else float("nan")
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
    if rel_res > 1e-10 or not np.isfinite(rel_res):
        if k_val == 0.0:
            raise RuntimeError("null coherent projection failed closure validation")
        cart_resolved = False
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
        evidence=EvidenceTier.OPEN if projection_status == "unresolved" else EvidenceTier.EXACT,
        unit_kappa=primary_k,
        unit_monomial_vector=primary_mono,
        unit_carrier_vector=primary_carrier,
        unit_invariant_coordinates=primary_coords,
        unit_log_amplitude=primary_log_amp,
        product_metric_norm_logabs=prod_log,
        projected_metric_norm_logabs=proj_log,
        product_metric_norm_sign=prod_sign,
        cartesian_log_scale=cart_scale,
        transport_roundtrip_residual=roundtrip,
        cartesian_resolved=cart_resolved,
        projection_status=projection_status,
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

    if isinstance(sign, (bool, np.bool_)) or sign not in (-1, 1):
        raise ValueError("sign must be -1 (timelike -> null) or +1 (spacelike -> null)")
    speed_vals = [float(c) for c in speeds]
    if any(not np.isfinite(c) or c <= 0.0 for c in speed_vals) or len(set(speed_vals)) < 2:
        raise ValueError("speeds must contain at least two distinct finite positive values")
    spin_tuple = _four_spins(spins)
    coords = np.asarray(intrinsic_coordinates, dtype=float)
    inv0 = closure_invariant_space(0.0, spin_tuple).monomial_basis
    compact = closure_invariant_space(1.0, spin_tuple).monomial_basis
    limit_basis = associated_graded(compact, x0_degree_grading(spin_tuple))

    pts: list[tuple[float, float, float]] = []
    for c_val in speed_vals:
        k_val = (float(sign) / c_val) / c_val
        if k_val == 0.0 or not np.isfinite(k_val):
            raise ValueError("speed produces an unrepresentable nonzero kappa")
        tet = SpacetimeTetrahedron.from_intrinsic_coordinates(coords, kappa=k_val)
        coh = cw_coherent_intertwiner(tet, spin_tuple)
        if not coh.cartesian_resolved or not np.any(coh.monomial_vector):
            raise ValueError("contraction scan requires a nonzero, resolved Cartesian ray")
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
    """Unitary group-averaged coherent intertwiner observables and peaking diagnostics.

    ``SU(2)`` and ``SU(1,1)`` pairwise moments are divided by the labels
    ``j_f j_g`` (``k_f k_g``), not by the Casimirs ``j (j + 1)`` (``k (k - 1)``);
    the closure identities fix their face sums at ``-(1 + 1/j)`` (``-(1 - 1/k)``)
    for equal labels, so ``max_invariant_error`` includes this ``O(1/label)``
    Casimir offset as well as the geometric spread of the packet.
    """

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
    norm_status: str = "computed"
    log_norm_squared: float | None = None
    quadrature_converged: bool | None = None


def _half_integer_labels(spins: Sequence[float], name: str) -> tuple[float, float, float, float]:
    if len(spins) != 4 or any(isinstance(s, (bool, np.bool_)) or not isinstance(s, Real) for s in spins):
        raise ValueError(f"exactly four numeric {name} labels are required")
    vals = [float(s) for s in spins]
    for s in vals:
        if not np.isfinite(s) or s < 0.5 or not np.isfinite(2.0 * s) or 2.0 * s != round(2.0 * s):
            raise ValueError(f"{name} labels must be positive half-integers >= 1/2")
    return vals[0], vals[1], vals[2], vals[3]


def _validate_half_integer_spins(spins: Sequence[float]) -> tuple[float, float, float, float]:
    vals = _half_integer_labels(spins, "SU(2)")
    if round(sum(2.0 * s for s in vals)) % 2 != 0:
        raise ValueError("sum of spins must be an integer for an SU(2) invariant to exist")
    return vals


def _spinor_for_direction(direction: np.ndarray) -> np.ndarray:
    n0, n1, n2 = (float(x) for x in direction)
    if n0 >= 0.0:
        u = sqrt(0.5 * (1.0 + n0))
        return np.array([u, (n1 + 1j * n2) / (2.0 * u)], dtype=complex)
    v = sqrt(0.5 * (1.0 - n0))
    return np.array([(n1 - 1j * n2) / (2.0 * v), v], dtype=complex)


def _spinor_packet_logs(spinor: np.ndarray, doubled: int) -> tuple[np.ndarray, np.ndarray]:
    """Magnetic amplitudes in ascending m, as logarithmic magnitudes and phases."""
    mag = np.abs(spinor)
    phases = np.ones(2, dtype=complex)
    active = mag > 0.0
    phases[active] = spinor[active].real / mag[active] + 1j * (spinor[active].imag / mag[active])
    logs = np.full(doubled + 1, -np.inf)
    phase = np.ones(doubled + 1, dtype=complex)
    for up in range(doubled + 1):
        down = doubled - up
        if (up and not active[0]) or (down and not active[1]):
            continue
        logs[up] = 0.5 * (lgamma(doubled + 1) - lgamma(up + 1) - lgamma(down + 1))
        if up:
            logs[up] += up * float(np.log(mag[0]))
        if down:
            logs[up] += down * float(np.log(mag[1]))
        phase[up] = phases[0]**up * phases[1]**down
    return logs, phase


def _su2_recoupled_projection(
    spinors: Sequence[np.ndarray], spins: tuple[float, float, float, float]
) -> tuple[float | None, str, dict[Pair, float], float]:
    """Positive norm via orthonormal recoupling, not a cancelling Haar integral."""
    channels = admissible_intertwiners(spins)
    if not channels:
        return -float("inf"), "exact-zero", {}, float("nan")
    doubled = tuple(round(2.0 * spin) for spin in spins)
    # Rotate the first spinor exactly to the north pole. Small coherent
    # overlaps near a parallel configuration then remain small * amplitudes,
    # rather than a small difference of O(1) oscillatory integrals.
    a, b = spinors[0]
    rotated = [np.array([1.0, 0.0], dtype=complex)]
    for u, v in spinors[1:]:
        rotated.append(np.array([np.conj(a) * u + np.conj(b) * v, -b * u + a * v], dtype=complex))
    packets = [_spinor_packet_logs(sp, j) for sp, j in zip(rotated, doubled, strict=True)]
    weights = [(*prefix, -sum(prefix)) for prefix in product(*(range(-n, n + 1, 2) for n in doubled[:-1]))
               if abs(sum(prefix)) <= doubled[-1] and (doubled[-1] - sum(prefix)) % 2 == 0]
    if not weights:
        return -float("inf"), "exact-zero", {}, float("nan")
    log_product = np.zeros(len(weights))
    phase = np.ones(len(weights), dtype=complex)
    for i, weight in enumerate(weights):
        for face, doubled_m in enumerate(weight):
            idx = (doubled_m + doubled[face]) // 2
            log_product[i] += packets[face][0][idx]
            phase[i] *= packets[face][1][idx]
    peak = float(np.max(log_product))
    if peak == -float("inf"):
        return -float("inf"), "exact-zero", {}, float("nan")
    product_state = phase * np.exp(log_product - peak)

    basis = np.zeros((len(weights), len(channels)), dtype=float)
    j1, j2, j3, j4 = spins
    for i, weight in enumerate(weights):
        m1, m2, m3, m4 = (m / 2.0 for m in weight)
        mm = m1 + m2
        for col, channel in enumerate(channels):
            if abs(mm) <= channel:
                basis[i, col] = (
                    (-1.0)**round(channel - mm) / sqrt(2.0 * channel + 1.0)
                    * clebsch_gordan(j1, m1, j2, m2, channel, mm)
                    * clebsch_gordan(j3, m3, j4, m4, channel, -mm)
                )
    gram_error = float(np.linalg.norm(basis.T @ basis - np.eye(len(channels))))
    if not np.isfinite(gram_error) or gram_error > 1e-10:
        raise RuntimeError("compact recoupling basis failed orthonormality validation")
    coordinates = basis.T @ product_state
    amplitude = float(np.linalg.norm(coordinates))
    cancellation_scale = float(np.linalg.norm(np.abs(basis).T @ np.abs(product_state)))
    if cancellation_scale == 0.0 and amplitude == 0.0:
        return -float("inf"), "exact-zero", {}, float("nan")
    if amplitude <= 32.0 * _EPS * max(1, len(weights)) * cancellation_scale:
        # Not a proof of a zero vector: cancellation has reached numerical
        # resolution. Do not erase it with an absolute probability threshold.
        return None, "unresolved", {}, float("nan")
    log_norm = 2.0 * (peak + float(np.log(amplitude)))
    state = basis @ (coordinates / amplitude)
    lookup = {w: i for i, w in enumerate(weights)}
    raw_pairs: dict[Pair, float] = {}
    for f, g in _PAIRS:
        action = np.zeros_like(state)
        for i, weight in enumerate(weights):
            mf, mg = weight[f] / 2.0, weight[g] / 2.0
            action[i] += mf * mg * state[i]
            for direction in (-1, 1):
                target = list(weight)
                target[f] += 2 * direction
                target[g] -= 2 * direction
                row = lookup.get(tuple(target))
                if row is not None:
                    coefficient = sqrt((spins[f] - direction * mf) * (spins[f] + direction * mf + 1.0)
                                       * (spins[g] + direction * mg) * (spins[g] - direction * mg + 1.0))
                    action[row] += 0.5 * coefficient * state[i]
        raw_pairs[(f, g)] = float(complex(np.vdot(state, action)).real)
    closure_err = max(abs(sum(raw_pairs[(min(f, g), max(f, g))] for g in range(4) if g != f)
                          + spins[f] * (spins[f] + 1.0)) for f in range(4))
    if closure_err > 1e-10 * max(1.0, max(spins)**2):
        raise RuntimeError("compact coherent projection failed closure validation")
    return log_norm, "underflow" if log_norm < _FLOAT_LOG_MIN else "computed", {
        pair: val / (spins[pair[0]] * spins[pair[1]]) for pair, val in raw_pairs.items()
    }, closure_err


def _su2_quadrature_norm(spinors: Sequence[np.ndarray], spins: Sequence[float], n_phi: int, n_theta: int) -> complex:
    """Independent angular Haar check (only used when explicitly requested)."""
    phi = np.linspace(0.0, 2.0 * pi, n_phi, endpoint=False)
    p1, p2 = np.meshgrid(phi, phi, indexing="ij")
    cos_t, weights = np.polynomial.legendre.leggauss(n_theta)
    total = 0.0j
    for c_t, weight in zip(cos_t, weights, strict=True):
        ct = sqrt(0.5 * (1.0 + float(c_t)))
        st = sqrt(0.5 * (1.0 - float(c_t)))
        g00 = ct * np.exp(-0.5j * (p1 + p2))
        g01 = -st * np.exp(-0.5j * (p1 - p2))
        g10 = -g01.conj()
        g11 = g00.conj()
        integrand = np.ones_like(g00)
        for sp, spin in zip(spinors, spins, strict=True):
            s0, s1 = sp
            ov = s0.conjugate() * (g00 * s0 + g01 * s1) + s1.conjugate() * (g10 * s0 + g11 * s1)
            integrand *= ov**round(2.0 * spin)
        total += complex(np.mean(integrand)) * 0.5 * float(weight)
    return total


def unitary_spacelike_coherent_intertwiner(
    tetrahedron_or_fluxes: SpacetimeTetrahedron | Sequence[Sequence[float] | np.ndarray],
    spins: Sequence[float],
    *,
    kappa: float | None = None,
    n_phi: int | None = None,
    n_theta: int | None = None,
) -> UnitaryCoherentIntertwinerReport:
    """Unitary SU(2) coherent intertwiner via positive recoupling projection.

    Accepts any positive integer or half-integer spins ``j_f >= 1/2`` with
    integer total spin. For integer spins, ``norm_squared`` and
    ``pairwise_expectations`` match ``cw_coherent_intertwiner`` in the Gaussian
    ``L^2`` Fischer inner product to machine precision. Optional angular
    grids independently check the norm, and must satisfy the Haar exactness
    degree bound. Tiny nonzero norms are retained in logarithmic form.
    """

    k_val, fluxes = _normalize_four_fluxes(tetrahedron_or_fluxes, kappa=kappa)
    if k_val <= 0.0:
        raise ValueError("unitary_spacelike_coherent_intertwiner requires kappa > 0")
    j_vals = _validate_half_integer_spins(spins)
    # Unit vectors n_f = (F_0, sqrt(kappa) F_1, sqrt(kappa) F_2) / A_f and SU(2) spinors |n_f>
    unit_vecs: list[np.ndarray] = []
    spinors: list[np.ndarray] = []
    for flux in fluxes:
        vec = _scaled_flux(k_val, flux)[0]
        area = float(np.linalg.norm(vec))
        if area == 0.0:
            raise ValueError("face flux vector must be nonzero")
        n_hat = vec / area
        unit_vecs.append(n_hat)
        spinors.append(_spinor_for_direction(n_hat))

    classical = {
        (f_idx, g_idx): float(np.dot(unit_vecs[f_idx], unit_vecs[g_idx])) for f_idx, g_idx in _PAIRS
    }

    total_j = round(sum(j_vals))
    min_phi = max(4, total_j + 1)
    min_theta = max(4, ceil((total_j + 1) / 2))
    requested = n_phi is not None or n_theta is not None
    grid_phi = min_phi if n_phi is None else _integer(n_phi, "n_phi", minimum=min_phi)
    grid_theta = min_theta if n_theta is None else _integer(n_theta, "n_theta", minimum=min_theta)
    log_norm, status, pairs, closure_err = _su2_recoupled_projection(spinors, j_vals)
    norm_sq = _real_from_log(log_norm) if log_norm is not None else float("nan")
    max_err = max((abs(pairs[p] - classical[p]) for p in pairs), default=float("nan"))
    metadata = {"n_phi": float(grid_phi if requested else 0), "n_theta": float(grid_theta if requested else 0),
                "min_n_phi": float(min_phi), "min_n_theta": float(min_theta), "recoupling_projection": 1.0}
    quadrature_ok: bool | None = None
    if requested:
        check = _su2_quadrature_norm(spinors, j_vals, grid_phi, grid_theta)
        error = abs(check - norm_sq)
        metadata["quadrature_absolute_error"] = float(error)
        # Relative resolution is impossible for tiny norms after subtractive
        # angular cancellation; the independent positive projection remains valid.
        quadrature_ok = bool(error <= 1e-10 * norm_sq) if norm_sq > 0.0 else None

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
        quadrature_metadata=metadata,
        evidence=EvidenceTier.OPEN if status == "unresolved" else EvidenceTier.EXACT,
        norm_status=status,
        log_norm_squared=log_norm,
        quadrature_converged=quadrature_ok,
    )


@dataclass(frozen=True)
class _SU11Estimate:
    log_norm: float | None
    pairs: dict[Pair, float]
    imaginary_relative_residual: float


def _su11_integral(
    zetas: Sequence[complex], sheets: Sequence[int], labels: Sequence[float],
    eta_max: float, n_phi: int, n_eta: int,
) -> _SU11Estimate:
    """Cartan quadrature with per-slice log scaling and analytic weak insertions."""
    phi = np.linspace(0.0, 2.0 * pi, n_phi, endpoint=False)
    p1, p2 = np.meshgrid(phi, phi, indexing="ij")
    a_phase = np.exp(0.5j * (p1 + p2))
    b_phase = 1j * np.exp(-0.5j * (p1 - p2))
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_eta)
    eta_g = 0.5 * eta_max * (gl_x + 1.0)
    peaks: list[float] = []
    partials: list[np.ndarray] = []
    masses: list[float] = []
    for eta, quadrature_weight in zip(eta_g, gl_w, strict=True):
        # Strip the common exp(eta/2) before forming matrix entries.
        decay = float(np.exp(-eta))
        a_mat = 0.5 * (1.0 + decay) * a_phase
        b_mat = -0.5 * float(np.expm1(-eta)) * b_phase
        m00, m01, m10, m11 = a_mat, -b_mat.conj(), -b_mat, a_mat.conj()
        log_overlap = np.zeros_like(a_mat)
        weak_vectors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for zeta, sheet, label in zip(zetas, sheets, labels, strict=True):
            jmv0 = m00 + m01 * zeta
            jmv1 = -(m10 + m11 * zeta)
            den = jmv0 + zeta.conjugate() * jmv1
            ov = np.log1p(-abs(zeta)**2) - np.log(den) - 0.5 * eta
            # Weak insertions normalized by their own representation label.
            k0 = (jmv0 - zeta.conjugate() * jmv1) / den
            k1 = (-jmv1 + zeta.conjugate() * jmv0) / den
            k2 = -1j * (jmv1 + zeta.conjugate() * jmv0) / den
            if sheet > 0:
                log_overlap += round(2.0 * label) * ov
                weak_vectors.append((k0, k1, k2))
            else:
                log_overlap += round(2.0 * label) * ov.conj()
                weak_vectors.append((-k0.conj(), -k1.conj(), -k2.conj()))
        # 1/2 sinh(eta) d eta = GL_weight * eta_max/4 * sinh(eta).
        log_sinh = float(eta + np.log(-np.expm1(-2.0 * eta)) - np.log(2.0))
        log_weight = float(np.log(eta_max) + np.log(quadrature_weight) - np.log(4.0) + log_sinh)
        peak = float(np.max(log_overlap.real)) + log_weight
        integrand = np.exp(log_overlap.real + log_weight - peak + 1j * log_overlap.imag)
        values = [complex(np.mean(integrand))]
        for f, g in _PAIRS:
            u, v = weak_vectors[f], weak_vectors[g]
            values.append(complex(np.mean(integrand * (u[0] * v[0] - u[1] * v[1] - u[2] * v[2]))))
        peaks.append(peak)
        partials.append(np.asarray(values, dtype=complex))
        masses.append(float(np.mean(np.abs(integrand))))
    common_peak = max(peaks)
    factors = np.exp(np.asarray(peaks) - common_peak)
    sums = factors @ np.asarray(partials)
    mass = float(factors @ np.asarray(masses))
    denominator = float(sums[0].real)
    imaginary = float(abs(sums[0].imag) / max(abs(denominator), np.finfo(float).tiny))
    # A norm below the cancellation floor is not an exact selection zero.
    if denominator <= 64.0 * _EPS * mass or not np.all(np.isfinite(sums)):
        return _SU11Estimate(None, {}, imaginary)
    return _SU11Estimate(common_peak + float(np.log(denominator)), {
        pair: float(sums[i + 1].real / denominator) for i, pair in enumerate(_PAIRS)
    }, imaginary)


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
    Hilbert-space cutoff. Absolutely convergent whenever ``sum_f k_f > 1``;
    reports an analytic upper bound for the omitted rapidity tail
    ``eta > eta_max``. A converged result is Tier ``TRUNCATED`` because of
    that rapidity cutoff and the Cartan quadrature grid, not because of a
    truncated representation.

    Requires all four faces to be spacelike (``Q_kappa(F_f) > 0``). Timelike
    faces belong to the distributional continuous series ``C_s^epsilon`` and
    raise ``NotImplementedError``.
    """

    k_val, fluxes = _normalize_four_fluxes(tetrahedron_or_fluxes, kappa=kappa)
    if k_val >= 0.0:
        raise ValueError("unitary_timelike_coherent_intertwiner requires kappa < 0")
    k_tuple = _half_integer_labels(k_labels, "SU(1,1) discrete-series")
    sum_k = sum(k_tuple)
    if sum_k <= 1.0:
        raise ValueError("SU(1,1) coherent intertwiner integral requires sum(k_labels) > 1 for convergence")

    zetas: list[complex] = []
    sheet_signs: list[int] = []
    face_rapidities: list[float] = []
    areas: list[float] = []
    scaled_fluxes: list[np.ndarray] = []
    for flux in fluxes:
        scaled = _scaled_flux(k_val, flux)[0]
        scaled_fluxes.append(scaled)
        f0, f1, f2 = (float(scaled[0]), float(scaled[1]), float(scaled[2]))
        r = float(np.hypot(f1, f2))
        q_val = (abs(f0) - r) * (abs(f0) + r)
        if q_val <= 8.0 * _EPS * max(f0*f0, r*r):
            raise NotImplementedError(
                "unitary_timelike_coherent_intertwiner supports spacelike faces (D_k^+/- discrete series); "
                "timelike/null faces require distributional continuous-series coherent packets"
            )
        area = sqrt(q_val)
        areas.append(area)
        if f0 > 0.0:
            zeta = (f1 - 1j * f2) / (f0 + area)
            sheet_signs.append(1)
        else:
            zeta = (-f1 + 1j * f2) / (-f0 + area)
            sheet_signs.append(-1)
        if abs(zeta) >= 1.0:
            raise ValueError("Perelomov disk coordinate is numerically unresolved at the light cone")
        zetas.append(complex(zeta))
        face_rapidities.append(float(2.0 * np.arctanh(abs(zeta))))

    classical = {
        (f_idx, g_idx): float(
            (scaled_fluxes[f_idx][0] * scaled_fluxes[g_idx][0] - (scaled_fluxes[f_idx][1] * scaled_fluxes[g_idx][1] + scaled_fluxes[f_idx][2] * scaled_fluxes[g_idx][2]))
            / (areas[f_idx] * areas[g_idx])
        )
        for f_idx, g_idx in _PAIRS
    }

    # Tensor products of same-sheet discrete series have labels sum(k)+N,
    # N>=0. Opposite sheets can pair only at a common label. Central parity
    # must agree, and an isolated face must be at least the multi-face minimum.
    plus = [round(2.0 * k) for k, s in zip(k_tuple, sheet_signs, strict=True) if s > 0]
    minus = [round(2.0 * k) for k, s in zip(k_tuple, sheet_signs, strict=True) if s < 0]
    forbidden = (not plus or not minus or (sum(plus) - sum(minus)) % 2 != 0
                 or (len(plus) == 1 and plus[0] < sum(minus))
                 or (len(minus) == 1 and minus[0] < sum(plus)))
    if forbidden:
        return UnitaryCoherentIntertwinerReport(
            regime="timelike-su11",
            kappa=k_val,
            labels=k_tuple,
            sharpness=None,
            norm_squared=0.0,
            closure_identity_residual=float("nan"),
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
                "selection_rule_zero": 1.0,
            },
            evidence=EvidenceTier.EXACT,
            norm_status="exact-zero",
            log_norm_squared=-float("inf"),
        )

    # Choose rapidity cutoff eta_max so the analytic tail bound is tiny
    log_prefactor = ((2.0 * sum_k - 2.0) * np.log(2.0) - np.log(sum_k - 1.0)
                     + sum(2.0 * k_f * eta_f for k_f, eta_f in zip(k_tuple, face_rapidities, strict=True)))
    min_eta = max(2.0 * max(face_rapidities) + 1.0, float((log_prefactor + 40.0) / (sum_k - 1.0)))
    cut_eta = max(6.0, min_eta) if eta_max is None else float(eta_max)
    if not np.isfinite(cut_eta) or cut_eta <= 0.0:
        raise ValueError("eta_max must be finite and positive")
    grid_phi = max(32, 2 * ceil(sum_k) + 12) if n_phi is None else _integer(n_phi, "n_phi", minimum=8)
    n_eta = _integer(n_eta, "n_eta", minimum=8)

    # Analytic upper bound for omitted tail eta > cut_eta when cut_eta > 2 max(eta_f)
    if cut_eta > 2.0 * max(face_rapidities):
        log_tail = float(log_prefactor - (sum_k - 1.0) * cut_eta)
        tail_bound = _real_from_log(log_tail)
    else:
        log_tail = float("inf")
        tail_bound = float("inf")
    # |weak K_a/k| <= (1+|zeta|)/(1-|zeta|) = exp(eta_f).
    log_insert_bound = float(np.log(3.0) + max(face_rapidities[f] + face_rapidities[g] for f, g in _PAIRS))
    numerator_tail = _real_from_log(log_tail + log_insert_bound)
    coarse = _su11_integral(zetas, sheet_signs, k_tuple, cut_eta, grid_phi, n_eta)
    fine = _su11_integral(zetas, sheet_signs, k_tuple, cut_eta, 2 * grid_phi, 2 * n_eta)
    log_norm = fine.log_norm
    pairs = fine.pairs
    closure_err = max((abs(sum(pairs[(min(f, g), max(f, g))] * k_tuple[f] * k_tuple[g]
                               for g in range(4) if g != f) + k_tuple[f] * (k_tuple[f] - 1.0))
                       for f in range(4)), default=float("nan")) if pairs else float("nan")
    if log_norm is not None and coarse.log_norm is not None:
        norm_delta = abs(_real_from_log(coarse.log_norm - log_norm) - 1.0)
        pair_delta = max(abs(pairs[p] - coarse.pairs[p]) for p in _PAIRS)
        tail_relative = _real_from_log(log_tail - log_norm)
        numerator_relative = _real_from_log(log_tail + log_insert_bound - log_norm)
        # Denominator and numerator tail propagation for normalized observables.
        observable_tail = ((numerator_relative + max(abs(v) for v in pairs.values()) * tail_relative)
                           / (1.0 - tail_relative)) if tail_relative < 1.0 else float("inf")
        converged = bool(max(norm_delta, pair_delta, tail_relative, observable_tail, fine.imaginary_relative_residual,
                             closure_err / max(1.0, max(k_tuple)**2)) <= 1e-7)
    else:
        norm_delta = pair_delta = tail_relative = observable_tail = float("inf")
        converged = False
    if log_norm is None:
        norm_sq = float("nan")
        status = "unresolved"
    else:
        norm_sq = _real_from_log(log_norm)
        status = ("underflow" if log_norm < _FLOAT_LOG_MIN else "computed") if converged else "unconverged"
    if not converged:
        # The estimate remains visible, but cannot be promoted to a validated
        # norm/moment result or used as a physical probability.
        max_err = float("nan")
    else:
        max_err = max(abs(pairs[p] - classical[p]) for p in _PAIRS)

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
            "rapidity_observable_numerator_tail_bound": numerator_tail,
            "relative_norm_grid_error": norm_delta,
            "max_observable_grid_error": pair_delta,
            "relative_norm_tail_bound": tail_relative,
            "observable_tail_error_bound": observable_tail,
            "imaginary_relative_residual": fine.imaginary_relative_residual,
            "refined_n_phi": float(2 * grid_phi),
            "refined_n_eta": float(2 * n_eta),
        },
        evidence=EvidenceTier.TRUNCATED if converged else EvidenceTier.OPEN,
        norm_status=status,
        log_norm_squared=log_norm,
        quadrature_converged=converged,
    )


@dataclass(frozen=True)
class _NullEstimate:
    log_norm: float | None
    p: dict[Pair, float]
    x: dict[Pair, float]


def _null_linkage_integral(
    rhos: Sequence[float], alphas_star: Sequence[float], active: Sequence[int],
    total_m: int, sigma: float, n_grid: int,
) -> _NullEstimate:
    """Regular-level-set coarea quadrature; radii are normalized to O(1)."""
    angles: list[np.ndarray] = []
    log_jacobians: list[np.ndarray] = []
    if len(active) == 3:
        i0, i1, i2 = active
        r0, r1, r2 = rhos[i0], rhos[i1], rhos[i2]
        d1 = float(np.arccos(np.clip((r2*r2-r0*r0-r1*r1)/(2*r0*r1), -1.0, 1.0)))
        d2_angle = float(np.arccos(np.clip((r1*r1-r0*r0-r2*r2)/(2*r0*r2), -1.0, 1.0)))
        sin_12 = abs(float(np.sin(d1 + d2_angle)))
        if sin_12 == 0.0:
            raise NotImplementedError("singular null triangle requires regulated group averaging")
        for branch in (1.0, -1.0):
            a = np.zeros((1, 4), dtype=float)
            a[0, i1], a[0, i2] = branch * d1, -branch * d2_angle
            angles.append(a)
            log_jacobians.append(np.array([-np.log(r1) - np.log(r2) - np.log(sin_12)]))
    else:
        r0, r1, r2, r3 = rhos
        d_min, d_max = abs(r2-r3), r2+r3
        raw_c_lo = (d_min*d_min-r0*r0-r1*r1)/(2*r0*r1)
        raw_c_hi = (d_max*d_max-r0*r0-r1*r1)/(2*r0*r1)
        c_lo, c_hi = max(-1.0, raw_c_lo), min(1.0, raw_c_hi)
        if c_lo >= c_hi:
            raise RuntimeError("regular null linkage interval is numerically unresolved")
        a_lo, a_hi = float(np.arccos(c_hi)), float(np.arccos(c_lo))
        gl_t, gl_w = np.polynomial.legendre.leggauss(n_grid)
        width = a_hi - a_lo
        u = 0.5 * (a_lo + a_hi) + 0.5 * width * np.sin(0.5 * pi * gl_t)
        du = 0.25 * width * pi * np.cos(0.5 * pi * gl_t) * gl_w
        # 1/(r2 r3 |sin(a2-a3)|) = 2/sqrt((dmax^2-d^2)(d^2-dmin^2)).
        # Compute vanishing endpoint differences with half-angle identities,
        # rather than dropping near-zero Jacobians with an absolute cutoff.
        upper = (4.0*r0*r1*np.sin(0.5*(u+a_lo))*np.sin(0.5*(u-a_lo))
                 if raw_c_hi <= 1.0 else 2.0*r0*r1*(raw_c_hi-np.cos(u)))
        lower = (4.0*r0*r1*np.sin(0.5*(a_hi+u))*np.sin(0.5*(a_hi-u))
                 if raw_c_lo >= -1.0 else 2.0*r0*r1*(np.cos(u)-raw_c_lo))
        if np.any(upper <= 0.0) or np.any(lower <= 0.0):
            raise RuntimeError("null linkage Jacobian reached numerical resolution")
        log_jac = np.log(2.0) - 0.5*(np.log(upper)+np.log(lower)) + np.log(du/(2.0*pi))
        a1 = np.concatenate([u, -u])
        d_vec = -(r0 + r1*np.exp(1j*a1))
        d_mag = np.abs(d_vec)
        if np.any(d_mag == 0.0):
            raise NotImplementedError("singular null linkage requires regulated group averaging")
        beta = np.angle(d_vec)
        d2 = np.arccos(np.clip((r2*r2+d_mag*d_mag-r3*r3)/(2*r2*d_mag), -1.0, 1.0))
        d3 = np.arccos(np.clip((r3*r3+d_mag*d_mag-r2*r2)/(2*r3*d_mag), -1.0, 1.0))
        for branch in (1.0, -1.0):
            angles.append(np.column_stack([np.zeros_like(a1), a1, beta+branch*d2, beta-branch*d3]))
            log_jacobians.append(np.concatenate([log_jac, log_jac]))
    angle_grid = np.concatenate(angles, axis=0)
    jac_logs = np.concatenate(log_jacobians)
    z = np.sum(np.exp(1j*(angle_grid[:, active]-np.asarray(alphas_star)[list(active)])), axis=1)
    abs_z = np.minimum(np.abs(z), float(len(active)))
    if sigma > np.finfo(float).max / 8.0:
        return _NullEstimate(None, {}, {})
    bessel0 = float(ive(0, 2.0*sigma))
    bessel = np.asarray(ive(total_m, sigma*abs_z), dtype=float)
    if bessel0 <= 0.0 or not np.isfinite(bessel0):
        return _NullEstimate(None, {}, {})
    valid = (bessel > 0.0) & np.isfinite(bessel)
    logs = np.full(len(abs_z), -np.inf)
    logs[valid] = (jac_logs[valid] + 2.0*sigma*(abs_z[valid]-len(active))
                   + 2.0*np.log(bessel[valid])-len(active)*np.log(bessel0))
    peak = float(np.max(logs))
    if not np.isfinite(peak):
        # Bessel underflow is unresolved, not a representation-theoretic zero.
        return _NullEstimate(None, {}, {})
    weights = np.exp(logs-peak)
    weight_sum = float(np.sum(weights))
    weights /= weight_sum
    p = {pair: float(np.sum(weights * rhos[pair[0]] * rhos[pair[1]]
                            * np.cos(angle_grid[:, pair[0]]-angle_grid[:, pair[1]]))) for pair in _PAIRS}
    x = {pair: float(np.sum(weights * rhos[pair[0]] * rhos[pair[1]]
                            * np.sin(angle_grid[:, pair[1]]-angle_grid[:, pair[0]]))) for pair in _PAIRS}
    return _NullEstimate(peak+float(np.log(weight_sum)), p, x)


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
      (preserving transverse closure if ``sum_f F_{f,0} = 0``), making the coherent
      intertwiner strictly invariant under the full 3-parameter ``ISO(2)`` null
      stabilizer (``"01"``, ``"02"``, and ``"12"``).

    Recovers all six ``SO(2)``-invariant Bargmann dot products
    ``P_{fg} = F_{f,perp} . F_{g,perp}`` and chiral cross products
    ``X_{fg} = F_{f,perp} x F_{g,perp}`` at rate ``O(1/sharpness)`` while
    exponentially suppressing broken transverse closure.
    """

    k_val, raw_fluxes = _normalize_four_fluxes(tetrahedron_or_fluxes, kappa=0.0)
    if k_val != 0.0:
        raise ValueError("unitary_null_coherent_intertwiner requires kappa = 0")
    sigma = float(sharpness)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sharpness must be finite and positive")
    if len(longitudinal_weights) != 4:
        raise ValueError("longitudinal_weights must be four integers")
    m_list = [_integer(m, "longitudinal_weight") for m in longitudinal_weights]
    n_grid = _integer(n_grid, "n_grid", minimum=16)

    # Scale geometry first; the coarea measure is homogeneous of degree -2.
    raw = np.asarray(raw_fluxes, dtype=float)
    flux_scale = float(np.max(np.abs(raw)))
    if flux_scale == 0.0:
        raise ValueError("at least three faces must have nonzero transverse Bargmann flux")
    flux_arr = raw / flux_scale
    longitudinal_closure = abs(float(np.sum(flux_arr[:, 0])))
    if gauge_fix_null_boost:
        f0_col = flux_arr[:, 0]
        peak_f0 = float(np.max(np.abs(f0_col)))
        if peak_f0 != 0.0:
            scaled_f0 = f0_col / peak_f0
            t_star = (scaled_f0[:, None] * flux_arr[:, 1:]).sum(axis=0) / float(np.dot(scaled_f0, scaled_f0))
            flux_arr[:, 1:] -= scaled_f0[:, None] * t_star[None, :]
    fluxes = tuple(flux_arr[idx] for idx in range(4))

    scaled_rhos = [float(np.hypot(f[1], f[2])) for f in fluxes]
    alphas_star = [float(np.arctan2(-f[1], f[2])) if rho > 0.0 else 0.0 for f, rho in zip(fluxes, scaled_rhos, strict=True)]
    rho_scale = max(scaled_rhos)
    if rho_scale == 0.0:
        raise ValueError("at least three faces must have nonzero transverse Bargmann flux")
    rhos = [rho / rho_scale for rho in scaled_rhos]
    active = [idx for idx, rho in enumerate(rhos) if rho > 0.0]
    if len(active) < 3:
        raise ValueError("unitary_null_coherent_intertwiner requires 3 or 4 faces with nonzero transverse flux")
    log_radius_scale = float(np.log(flux_scale) + np.log(rho_scale))
    physical_rhos = [_real_from_log(float(np.log(rho)) + log_radius_scale) if rho > 0.0 else 0.0 for rho in rhos]
    if any(not np.isfinite(r) or (r == 0.0 and rho > 0.0) for r, rho in zip(physical_rhos, rhos, strict=True)):
        raise ValueError("transverse representation labels exceed floating-point range")
    perps = flux_arr[:, 1:] / rho_scale
    p_scaled = {(f, g): float(np.dot(perps[f], perps[g])) for f, g in _PAIRS}
    x_scaled = {(f, g): float(perps[f, 0]*perps[g, 1]-perps[f, 1]*perps[g, 0]) for f, g in _PAIRS}

    def physical_moment(value: float) -> float:
        return _real_from_log(float(np.log(abs(value))) + 2.0*log_radius_scale, float(np.sign(value))) if value else 0.0

    classical_p = {pair: physical_moment(value) for pair, value in p_scaled.items()}
    classical_x = {pair: physical_moment(value) for pair, value in x_scaled.items()}
    total_m = abs(sum(m_list))
    active_radii = [rhos[i] for i in active]
    perimeter = sum(active_radii)
    # Collinear configurations occur precisely when a signed radius sum is
    # zero. The translation moment map is then not a submersion: the coarea
    # measure is singular (log divergent for equal-radius quadrilaterals).
    # Do not silently introduce an undocumented endpoint cutoff.
    critical_tolerance = 64.0 * _EPS * perimeter
    critical_gap = min(abs(sum(s*r for s, r in zip(signs, active_radii, strict=True)))
                       for signs in product((-1.0, 1.0), repeat=len(active_radii)))
    if critical_gap <= critical_tolerance:
        raise NotImplementedError("singular/near-critical ISO(2) closure linkage: regulated group averaging is required")
    no_polygon = 2.0 * max(active_radii) > perimeter
    if no_polygon:
        estimate = _NullEstimate(-float("inf"), {}, {})
        norm_grid_error = moment_grid_error = 0.0
        converged = True
        status = "exact-zero"
    else:
        coarse = _null_linkage_integral(rhos, alphas_star, active, total_m, sigma, n_grid)
        estimate = coarse if len(active) == 3 else _null_linkage_integral(rhos, alphas_star, active, total_m, sigma, 2*n_grid)
        if estimate.log_norm is not None and coarse.log_norm is not None:
            norm_grid_error = abs(_real_from_log(coarse.log_norm-estimate.log_norm)-1.0)
            moment_grid_error = max(max(abs(estimate.p[p]-coarse.p[p]), abs(estimate.x[p]-coarse.x[p])) for p in _PAIRS)
            converged = max(norm_grid_error, moment_grid_error) <= 1e-7
            status = "computed" if converged else "unconverged"
        else:
            norm_grid_error = moment_grid_error = float("inf")
            converged = False
            status = "unresolved"
    log_norm = estimate.log_norm - 2.0*log_radius_scale if estimate.log_norm is not None else None
    total_norm = _real_from_log(log_norm) if log_norm is not None else float("nan")
    if status == "computed" and log_norm is not None and log_norm < _FLOAT_LOG_MIN:
        status = "underflow"
    p_exp = {pair: physical_moment(value) for pair, value in estimate.p.items()}
    x_exp = {pair: physical_moment(value) for pair, value in estimate.x.items()}
    # Every quadrature node is a closed transverse polygon, so this residual
    # validates the linkage parametrization; it is not evidence of peaking.
    closure_err = max((max(abs(sum(estimate.p[(min(f,g), max(f,g))] for g in range(4) if g != f)+rhos[f]**2),
                           abs(sum(estimate.x[(f,g)] if f < g else -estimate.x[(g,f)] for g in range(4) if g != f)))
                       for f in range(4)), default=float("nan")) if estimate.p else float("nan")
    if estimate.p and (not np.isfinite(closure_err) or closure_err > 1e-10):
        converged = False
        status = "unconverged"
    max_err = physical_moment(max(max(abs(estimate.p[p]-p_scaled[p]), abs(estimate.x[p]-x_scaled[p])) for p in _PAIRS)) if estimate.p and converged else float("nan")

    return UnitaryCoherentIntertwinerReport(
        regime="null-iso2",
        kappa=0.0,
        labels=(physical_rhos[0], physical_rhos[1], physical_rhos[2], physical_rhos[3]),
        sharpness=sigma,
        norm_squared=total_norm,
        closure_identity_residual=physical_moment(closure_err) if np.isfinite(closure_err) else float("nan"),
        pairwise_expectations=p_exp,
        classical_invariants=classical_p,
        max_invariant_error=max_err,
        chiral_expectations=x_exp,
        classical_chiral=classical_x,
        quadrature_metadata={
            "n_grid": float(n_grid),
            "active_transverse_faces": float(len(active)),
            "gauge_fix_null_boost": 1.0 if gauge_fix_null_boost else 0.0,
            "normalized_longitudinal_closure_residual": longitudinal_closure,
            "critical_signed_radius_gap": critical_gap,
            "relative_norm_grid_error": norm_grid_error,
            "normalized_moment_grid_error": moment_grid_error,
            "normalized_closure_identity_residual": closure_err,
            "refined_n_grid": float(2*n_grid if len(active) == 4 and not no_polygon else 0),
        },
        evidence=(EvidenceTier.EXACT if len(active) == 3 or no_polygon else EvidenceTier.TRUNCATED) if converged else EvidenceTier.OPEN,
        norm_status=status,
        log_norm_squared=log_norm,
        quadrature_converged=converged,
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

    spin_tuple = _four_spins(spins)
    cw_rep = cw_coherent_intertwiner(tetrahedron, spin_tuple)
    causal = tetrahedron.causal_type
    unitary: UnitaryCoherentIntertwinerReport | None = None
    note: str | None = None
    if causal is TetrahedronCausalType.SPACELIKE:
        if any(s == 0 for s in spin_tuple):
            note = "unitary compact coherent packets currently require positive spin labels"
        else:
            unitary = unitary_spacelike_coherent_intertwiner(tetrahedron, [float(s) for s in spin_tuple])
    elif causal is TetrahedronCausalType.TIMELIKE:
        k_use = [max(1.5, float(s)) for s in spin_tuple] if k_labels is None else k_labels
        try:
            unitary = unitary_timelike_coherent_intertwiner(tetrahedron, k_use)
        except NotImplementedError as exc:
            note = str(exc)
    else:
        try:
            unitary = unitary_null_coherent_intertwiner(
                tetrahedron,
                sharpness=null_sharpness,
                gauge_fix_null_boost=null_gauge_fix,
            )
        except NotImplementedError as exc:
            note = str(exc)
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
    """Cutoff scan of the 2D paired-discrete CH projection next to the full ``SU(1,1)`` coherent intertwiner.

    The paired moments are reported at ``cutoff`` and ``refined_cutoff``. They
    are an approximation of nothing unless ``paired_cutoff_stable`` holds;
    otherwise ``evidence`` is ``OPEN``. ``max_coherent_tail_bound`` controls
    only the omitted mass of the Perelomov product state, not the projection.
    """

    k: float
    cutoff: int
    face_zetas: tuple[complex, complex, complex, complex]
    max_coherent_tail_bound: float
    paired_projection_norm_squared: float
    paired_pairwise_expectations: dict[Pair, float]
    refined_cutoff: int
    refined_paired_projection_norm_squared: float
    refined_paired_pairwise_expectations: dict[Pair, float]
    paired_cutoff_drift: float
    paired_cutoff_stable: bool
    full_su11_report: UnitaryCoherentIntertwinerReport
    evidence: EvidenceTier = EvidenceTier.OPEN


def _paired_ch_projection(
    tetrahedron: SpacetimeTetrahedron,
    k: float,
    gamma: float,
    cutoff: int,
) -> tuple[list[complex], list[float], float, dict[Pair, float]]:
    shared = tetrahedron.to_shared_timelike_tetrahedron(gamma=gamma, k_override=k)
    basis = TimelikeIntertwinerBasis.paired_discrete_series(shared, cutoff=cutoff)
    rt_k = sqrt(abs(tetrahedron.frame.kappa))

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
    return zetas, tails, proj_norm_sq, paired_pairs


def compare_paired_ch_coherent_projection(
    tetrahedron: SpacetimeTetrahedron,
    *,
    k: float = 2.0,
    gamma: float = 1.0,
    cutoff: int = 8,
    refined_cutoff: int | None = None,
) -> PairedCHComparisonReport:
    """Scan the finite-cutoff 2D paired CH projection in the cutoff, next to the full ``SU(1,1)`` intertwiner.

    Constructs the Perelomov product state from ``tetrahedron``'s spacelike face
    fluxes (globally orientation-aligned with the ``D+`` / ``D-`` outward normal
    sheet hints so ``sum_f <K_f> / k = 0``), projects it onto
    ``TimelikeIntertwinerBasis.paired_discrete_series`` at ``cutoff`` and at
    ``refined_cutoff`` (default ``2 * cutoff``), and reports the pairwise
    moments at both, beside the infinite-dimensional ``SU(1,1)``
    group-averaged coherent intertwiner.

    The paired vectors are flat finite sections of the formal pair invariants
    of ``D_k^+ (x) D_k^-``, which are not normalizable. Two faces on the same
    sheet then couple to ``D_K^+`` with ``K`` up to ``2k + 2(cutoff - 1)``, so
    the paired moments grow with the cutoff instead of converging (on
    ``equal_area_timelike_disphenoid(0.35)`` at ``k = 2``, ``(0, 1)`` is about
    ``+2.8, +7.1, +21.6`` at cutoffs ``4, 8, 16`` while the group average gives
    about ``+1.05``). The report is therefore Tier ``OPEN`` unless the two
    cutoffs agree, and the paired moments must not be read as a finite-cutoff
    approximation of the group average. Memory grows as ``refined_cutoff**4``.
    """

    cutoff = _integer(cutoff, "cutoff", minimum=2)
    refined = 2 * cutoff if refined_cutoff is None else _integer(refined_cutoff, "refined_cutoff", minimum=2)
    if refined <= cutoff:
        raise ValueError("refined_cutoff must exceed cutoff")
    zetas, tails, proj_norm_sq, paired_pairs = _paired_ch_projection(tetrahedron, k, gamma, cutoff)
    _, _, refined_norm_sq, refined_pairs = _paired_ch_projection(tetrahedron, k, gamma, refined)
    if paired_pairs and refined_pairs:
        drift = max(abs(refined_pairs[p] - paired_pairs[p]) for p in _PAIRS)
        scale = max(1.0, max(abs(v) for v in refined_pairs.values()))
        norm_drift = abs(refined_norm_sq - proj_norm_sq) / max(abs(refined_norm_sq), np.finfo(float).tiny)
        stable = bool(drift <= 1e-6 * scale and norm_drift <= 1e-6)
    else:
        drift = float("nan")
        stable = False

    full_report = unitary_timelike_coherent_intertwiner(tetrahedron, (k, k, k, k))
    return PairedCHComparisonReport(
        k=float(k),
        cutoff=int(cutoff),
        face_zetas=(zetas[0], zetas[1], zetas[2], zetas[3]),
        max_coherent_tail_bound=max(tails),
        paired_projection_norm_squared=proj_norm_sq,
        paired_pairwise_expectations=paired_pairs,
        refined_cutoff=int(refined),
        refined_paired_projection_norm_squared=refined_norm_sq,
        refined_paired_pairwise_expectations=refined_pairs,
        paired_cutoff_drift=drift,
        paired_cutoff_stable=stable,
        full_su11_report=full_report,
        evidence=EvidenceTier.TRUNCATED if stable else EvidenceTier.OPEN,
    )
