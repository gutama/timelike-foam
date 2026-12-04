"""Coupled gravitational-matter backreaction and Carroll contraction on a closed hinge star.

Assembles ``n >= 3`` four-simplices ``sigma_i = (0, 1, 2, a_i, a_{i+1})`` around
an internal triangle hinge ``h = (0, 1, 2)`` across all three 4D geometries
parameterized by ``kappa in R`` with metric ``g_kappa = diag(-kappa, -1, -1, -1)``:

* ``kappa > 0`` (**Euclidean**, ``Cl(0,4)``, inertia ``(0,4,0)``, symmetry ``SO(4)``);
* ``kappa = 0`` (**Carroll-type degenerate null**, ``Cl(0,3,1)`` with 5D ``Cl(1,4)``
  Bargmann lift, inertia ``(0,3,1)``, volume-preserving connected symmetry ``ISO(3)``);
* ``kappa < 0`` (**Lorentzian**, ``Cl(1,3)``, inertia ``(1,3,0)``, symmetry ``SO^+(1,3)``).

From the signed squared edge lengths alone (plus the metric-kernel radical clock
``c_0`` per vertex at ``kappa = 0``), this module derives:

1. Each four-simplex via ``SpacetimeFourSimplex.from_edge_squares``, shared
   tetrahedral shape matching, interior hinge dihedral angles ``theta_i``,
   the deficit angle ``epsilon = 2 pi - sum_i theta_i``, the developed-cycle
   ``g_kappa``-isometry Poincare holonomy ``(Lambda, b)``, and the continuous
   Dirac spin lift ``U_spin(epsilon)`` together with an invariant observer
   ``N`` and positive fiber metric ``H(N)`` (Tier A, ``EvidenceTier.EXACT``).
2. The intrinsic ``kappa = 0`` **Carroll dihedrals** ``Theta_t^{Car}``, the
   exact analytic **4D Carroll Schlafli identity**
   ``sum_{t in 10} A_t^{Car} d(Theta_t^{Car}) = 0``, ``ISO(3)`` Carroll-shear
   invariance of the bare Carroll Regge sum, and the controlled **Carroll
   Regge-Hartle-Sorkin limit**

       I_Car^{HS} = lim_{kappa -> 0^+/-} I_grav^{HS}(kappa) / sqrt(|kappa|)
                  = A_h^{Barg} epsilon_h + sum_{b in partial Delta_2} A_b^{sp} (Psi_b^{Car} - Psi_bar_b^{Car})

   (Tier A, ``EvidenceTier.EXACT``).
3. The coupled gravitational-matter effective action over all ``n`` independent
   rim edge squares ``s_{a_i a_{i+1}}`` (boundary edges of the star: each lies
   only in boundary triangles, so this is a mixed boundary-value problem with
   the hinge and shared-tetrahedron edges held fixed) combining the Hartle-Sorkin
   gravitational action (rescaled by ``G_C = G / sqrt(|kappa|) = c G`` in the
   controlled Carroll limit) with dual-ring Dirac fermions (``-ln|det D|``) and
   ``H(N)``-metric focusing bosons (``+ln det F`` with site source
   ``k_site = lambda_C A_h^{rescaled} epsilon / n``), stationary solutions with
   and without matter, matter-induced shifts in curvature, geometry, and
   focusing (including ``CW(E, B)`` Gaussian positivity), and controlled
   ``O(c^-2)`` vs naive unrescaled ``O(c^-1)`` Carroll contractions from both
   Lorentzian (``kappa = -1/c^2``) and Euclidean (``kappa = +1/c^2``) sides
   (Tier C, ``EvidenceTier.MODEL``).

Causal curvature ``kappa`` is kept strictly separate from any quantization or
hypercomplex scalar in the Clifford-Weyl manuscripts.
"""

from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import acos, asin, asinh, atan2, cos, pi, sin, sqrt

import numpy as np
from scipy.linalg import expm

from .clifford_weyl import GaussianPositivityReport
from .conventions import EvidenceTier, SpacetimeSignature
from .curvature import (
    dirac_fiber_metric,
    euclidean_gamma_matrices,
    spin_holonomy_obstruction,
    spin_plane_generator,
)
from .focusing import (
    FocusingResult,
    GradedWeight,
    covariant_laplacian,
    focusing_analysis,
    graded_weight,
    vertex_potential,
)
from .hinge_star import (
    HingeStarComplex,
    critical_hinge_deficit,
    hinge_focusing_margin,
    spinor_vector_action,
)
from .matter_graph import covariant_loop_dirac
from .reconstruction import Edge, _canonical_edge, _edge_gram, _normalized_edge_data
from .spacetime_four_simplex import (
    FourSimplexCausalType,
    SpacetimeFourSimplex,
    _metric_4d,
    four_simplex_causal_type_from_kappa,
)
from .spacetime_tetrahedron import TetrahedronCausalType, tetrahedron_gaussian_state

CARROLL_HINGE_POINTS: Mapping[int, tuple[float, float, float, float]] = {
    0: (0.0, 0.0, 0.0, 0.0),
    1: (0.20, 1.0, 0.0, 0.0),
    2: (-0.15, 2.0, 0.0, 0.0),
}
"""Vertical hinge triangle in ``(c_0, c_1)`` with all three edges spacelike across ``kappa in [-1, +1]``.

Its Bargmann null area is ``A_h^{Barg} = 0.275`` and its metric area is
``sqrt(|kappa|) * 0.275``. Because every hinge edge is strictly spacelike, all
three boundary facets of each star simplex stay spacelike on ``kappa in [-1, +1]``
with zero light-cone crossings during contraction from ``kappa = +/-1`` to ``0``.
"""

_SCALING_MODES = ("carroll", "naive")


class HingeDomainError(ValueError):
    """A rim-edge configuration left the admissible domain of the hinge-star reconstruction.

    Raised when the edge-Gram inertia leaves the signature fixed by ``kappa``, a
    facet changes causal type (a boundary facet stops being spacelike, a shared
    facet stops being timelike, or a facet normal becomes null), a boundary
    facet's time orientation flips relative to the reference boundary, or an
    interior hinge angle collapses towards ``0`` or ``pi``. It subclasses
    ``ValueError``, so existing ``except ValueError`` handlers still catch it.
    """


def _euclidean_space_space_psi(na: np.ndarray, nb: np.ndarray, sk: float, branch: int) -> float:
    """Rescaled ``kappa > 0`` dihedral of two boundary facets on a fixed offset branch.

    For unit normals, ``2 atan2(|na - nb|, |na + nb|) = arccos(na . nb)`` and
    ``-2 atan2(|na + nb|, |na - nb|) = arccos(na . nb) - pi`` for every value of
    ``na . nb``. ``branch = +1`` removes no offset and ``branch = -1`` removes
    ``pi``, so each branch is smooth in the normals; only switching branch jumps.
    """

    if branch > 0:
        return float(2.0 * atan2(float(np.linalg.norm(na - nb)), float(np.linalg.norm(na + nb))) / sk)
    return float(-2.0 * atan2(float(np.linalg.norm(na + nb)), float(np.linalg.norm(na - nb))) / sk)


def _check_branch(branch: int | None) -> None:
    if branch is not None and branch not in (1, -1):
        raise ValueError("branch must be +1, -1 or None")


def _smooth_apex(index: int) -> tuple[float, float, float]:
    """Generic asymmetric ``(c_0, c_1, r)`` coordinates for apex ``a_index``."""

    return (
        0.04 * sin(2.1 * index + 0.3),
        1.0 + 0.12 * cos(1.3 * index + 0.5),
        1.1 + 0.10 * sin(0.9 * index + 1.1),
    )


def _euclidean_spinor_vector_action(spinor: np.ndarray) -> np.ndarray:
    """Vector matrix ``Lambda in SO(4)`` with ``S v-slash_E S^{-1} = (Lambda v)-slash_E``."""

    gamma = euclidean_gamma_matrices()
    inverse = np.linalg.inv(spinor)
    action = np.zeros((4, 4), dtype=float)
    for col in range(4):
        moved = spinor @ gamma[col] @ inverse
        for row in range(4):
            action[row, col] = float(np.trace(gamma[row] @ moved).real / 4.0)
    return action


def _adaptive_reconstruction_tolerance(kappa: float, tolerance: float | None) -> float:
    if tolerance is not None:
        tol = float(tolerance)
        if not np.isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        return tol
    k_val = float(kappa)
    if k_val == 0.0:
        return 1e-10
    return min(1e-10, 1e-5 * abs(k_val))


# ---------------------------------------------------------------------------
# Intrinsic kappa = 0 Carroll dihedrals and exact 4D Carroll Schlafli identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CarrollDihedral:
    """Intrinsic ``kappa = 0`` Carroll area and dihedral angle on a hinge of a 4-simplex.

    From the ``GL(4)``-covariant outward affine conormal ``alpha_a = (alpha_{a,0}, alpha_{a,sp})``:

    * Spacelike facet ``beta`` (``alpha_{beta,0} != 0``): radical sign
      ``sigma_beta = sgn(alpha_{beta,0})`` and Carroll slope
      ``w_beta = alpha_{beta,sp} / alpha_{beta,0} in R^3``.
    * Vertical null facet ``tau`` (``alpha_{tau,0} = 0``): spatial outward unit
      normal ``u_tau = -alpha_{tau,sp} / ||alpha_{tau,sp}|| in S^2``.

    The three hinge types are:

    * ``"null-null"``: ``A = A^{Barg}``, ``Theta = arccos(u_a . u_b)`` (exterior spatial angle);
    * ``"space-space"``: ``A = A^{spatial}``, ``Theta = sigma_a sigma_b ||w_a - w_b||``;
    * ``"space-null"``: ``A = A^{spatial}``, ``Theta = sigma_beta (w_beta . u_tau)``.
    """

    hinge: tuple[int, int, int]
    left_facet_index: int
    right_facet_index: int
    kind: str
    area: float
    value: float
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class CarrollSchlafliReport:
    """Exact 4D Carroll Schlafli identity ``sum_{t in 10} A_t^{Car} d(Theta_t^{Car}) = 0`` at ``kappa = 0``."""

    analytic_residual: float
    relative_analytic_residual: float
    finite_difference_residual: float | None
    relative_finite_difference_residual: float | None
    residual_scale: float
    hinge_contributions: dict[tuple[int, int, int], float]
    bare_carroll_sum: float
    shear_invariance_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def _carroll_facet_descriptors(
    simplex: SpacetimeFourSimplex,
) -> tuple[dict[int, np.ndarray], dict[int, float], dict[int, np.ndarray]]:
    if simplex.kappa != 0.0:
        raise ValueError("intrinsic Carroll facet descriptors require kappa == 0")
    slopes: dict[int, np.ndarray] = {}
    signs: dict[int, float] = {}
    null_normals: dict[int, np.ndarray] = {}
    for facet in simplex.facets:
        alpha = facet.outward_conormal
        if facet.causal_type is TetrahedronCausalType.SPACELIKE:
            if abs(float(alpha[0])) <= 1e-14:
                raise ValueError(f"spacelike facet {facet.index} has vanishing radical conormal")
            signs[facet.index] = 1.0 if float(alpha[0]) >= 0.0 else -1.0
            slopes[facet.index] = np.asarray(alpha[1:] / float(alpha[0]), dtype=float)
        elif facet.causal_type is TetrahedronCausalType.NULL:
            assert facet.outward_normal is not None
            null_normals[facet.index] = np.asarray(facet.outward_normal[1:], dtype=float)
        else:
            raise ValueError(f"unexpected facet causal type {facet.causal_type} at kappa = 0")
    return slopes, signs, null_normals


def carroll_simplex_dihedrals(simplex: SpacetimeFourSimplex) -> tuple[CarrollDihedral, ...]:
    """Compute all ten intrinsic ``kappa = 0`` Carroll areas and dihedral angles (Tier A)."""

    slopes, signs, null_normals = _carroll_facet_descriptors(simplex)
    tri_map = {tri.vertices: tri for tri in simplex.triangles}
    results: list[CarrollDihedral] = []
    for d_rec in simplex.dihedrals:
        a, b = d_rec.left_facet_index, d_rec.right_facet_index
        tri = tri_map[d_rec.hinge]
        if a in null_normals and b in null_normals:
            dot_ab = float(np.dot(null_normals[a], null_normals[b]))
            results.append(
                CarrollDihedral(
                    hinge=d_rec.hinge,
                    left_facet_index=a,
                    right_facet_index=b,
                    kind="null-null",
                    area=tri.bargmann_null_area,
                    value=float(acos(max(-1.0, min(1.0, dot_ab)))),
                )
            )
        elif a in slopes and b in slopes:
            results.append(
                CarrollDihedral(
                    hinge=d_rec.hinge,
                    left_facet_index=a,
                    right_facet_index=b,
                    kind="space-space",
                    area=tri.metric_area,
                    value=float(signs[a] * signs[b] * np.linalg.norm(slopes[a] - slopes[b])),
                )
            )
        else:
            sp_idx, nu_idx = (a, b) if a in slopes else (b, a)
            results.append(
                CarrollDihedral(
                    hinge=d_rec.hinge,
                    left_facet_index=a,
                    right_facet_index=b,
                    kind="space-null",
                    area=tri.metric_area,
                    value=float(signs[sp_idx] * np.dot(slopes[sp_idx], null_normals[nu_idx])),
                )
            )
    return tuple(results)


def _bare_carroll_regge_sum(simplex: SpacetimeFourSimplex) -> float:
    return float(sum(d.area * d.value for d in carroll_simplex_dihedrals(simplex)))


def carroll_schlafli_variation(
    simplex: SpacetimeFourSimplex,
    perturbation: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    fd_step: float = 1e-6,
) -> CarrollSchlafliReport:
    """Verify the exact analytic 4D Carroll Schlafli identity at ``kappa = 0`` (Tier A).

    Solves ``E_{beta,sp} dw_beta = -d(Delta c_{0,beta}) - (dE_{beta,sp}) w_beta``
    on every spacelike facet and the vertical-preserving linear system
    ``E_{tau,sp} du_tau = -(dE_{tau,sp}) u_tau``, ``u_tau . du_tau = 0`` on
    every vertical null facet. Raises ``ValueError`` if ``perturbation`` breaks
    the verticality of an existing null facet.
    """

    if simplex.kappa != 0.0:
        raise ValueError("carroll_schlafli_variation requires a kappa == 0 Carroll four-simplex")
    if not np.isfinite(fd_step) or fd_step < 0.0:
        raise ValueError("fd_step must be finite and nonnegative")

    slopes, signs, null_normals = _carroll_facet_descriptors(simplex)
    diheds = carroll_simplex_dihedrals(simplex)

    if perturbation is None:
        raw = np.array(
            [
                [0.05, -0.03, 0.07, -0.02],
                [-0.04, 0.06, -0.01, 0.08],
                [0.03, 0.02, -0.05, 0.04],
                [-0.02, -0.07, 0.04, -0.03],
                [0.06, 0.01, -0.02, 0.05],
            ],
            dtype=float,
        )
        # Project out any spatial component along vertical null facets so default
        # perturbations preserve every vertical null facet present in the simplex.
        if null_normals:
            # Find vertices belonging to the intersection of all null facets (if any)
            # and keep spatial perturbations inside the vertical plane(s).
            d_pts = raw.copy()
            d_pts[:, 1:] = 0.0  # pure Carroll clock variation always preserves every vertical null facet!
            # Also allow transverse spatial displacement of vertices outside all null facets.
            null_vertex_sets = [set(simplex.facets[idx].vertices) for idx in null_normals]
            for v_idx, lbl in enumerate(simplex.labels):
                if not any(lbl in vset for vset in null_vertex_sets):
                    d_pts[v_idx, 1:] = raw[v_idx, 1:]
                elif sum(lbl in vset for vset in null_vertex_sets) == 1:
                    # Vertex lies on exactly one null facet: project spatial variation tangent to that facet
                    n_idx = next(idx for idx in null_normals if lbl in set(simplex.facets[idx].vertices))
                    u_n = null_normals[n_idx]
                    d_pts[v_idx, 1:] = raw[v_idx, 1:] - float(np.dot(raw[v_idx, 1:], u_n)) * u_n
        else:
            d_pts = raw
    else:
        d_pts = np.asarray(perturbation, dtype=float)
        if d_pts.shape != (5, 4) or not np.all(np.isfinite(d_pts)):
            raise ValueError("perturbation must be a finite (5, 4) array")

    dw: dict[int, np.ndarray] = {}
    du: dict[int, np.ndarray] = {}
    for facet in simplex.facets:
        idxs = [simplex.labels.index(lbl) for lbl in facet.vertices]
        pts = simplex.coordinates[idxs]
        delta_pts = d_pts[idxs]
        de0 = delta_pts[1:, 0] - delta_pts[0, 0]
        esp = pts[1:, 1:] - pts[0, 1:]
        desp = delta_pts[1:, 1:] - delta_pts[0, 1:]
        if facet.index in slopes:
            dw[facet.index] = np.linalg.solve(esp, -de0 - desp @ slopes[facet.index])
        else:
            u_vec = null_normals[facet.index]
            sys_mat = np.vstack([esp, u_vec[None, :]])
            rhs = np.concatenate([-(desp @ u_vec), [0.0]])
            sol, _, _, _ = np.linalg.lstsq(sys_mat, rhs, rcond=None)
            scale_rhs = max(1.0, float(np.linalg.norm(rhs)))
            if float(np.linalg.norm(sys_mat @ sol - rhs)) > 1e-10 * scale_rhs:
                raise ValueError(
                    f"perturbation breaks verticality of null facet {facet.index} "
                    f"(vertices {facet.vertices}); use a vertical-preserving perturbation"
                )
            du[facet.index] = sol

    contribs: dict[tuple[int, int, int], float] = {}
    analytic_sum = 0.0
    for d_rec in diheds:
        a, b = d_rec.left_facet_index, d_rec.right_facet_index
        if d_rec.kind == "space-space":
            diff = slopes[a] - slopes[b]
            diff_norm = float(np.linalg.norm(diff))
            if diff_norm <= 1e-14:
                raise ValueError(f"degenerate parallel Carroll slopes on hinge {d_rec.hinge}")
            dtheta = signs[a] * signs[b] * float(np.dot(diff, dw[a] - dw[b]) / diff_norm)
        elif d_rec.kind == "space-null":
            sp_idx, nu_idx = (a, b) if a in slopes else (b, a)
            dtheta = signs[sp_idx] * float(
                np.dot(dw[sp_idx], null_normals[nu_idx]) + np.dot(slopes[sp_idx], du[nu_idx])
            )
        else:
            dot_ab = float(np.dot(null_normals[a], null_normals[b]))
            ddot = float(np.dot(du[a], null_normals[b]) + np.dot(null_normals[a], du[b]))
            dtheta = -ddot / sqrt(max(1e-30, 1.0 - dot_ab * dot_ab))
        term = d_rec.area * dtheta
        contribs[d_rec.hinge] = float(term)
        analytic_sum += term

    residual_scale = float(sum(abs(val) for val in contribs.values()))

    def _rel(val: float) -> float:
        if residual_scale > 0.0:
            return val / residual_scale
        return 0.0 if val == 0.0 else float("inf")

    fd_res: float | None = None
    if fd_step > 0.0:
        sp = SpacetimeFourSimplex.from_coordinates(
            simplex.coordinates + fd_step * d_pts, kappa=0.0, labels=simplex.labels
        )
        sm = SpacetimeFourSimplex.from_coordinates(
            simplex.coordinates - fd_step * d_pts, kappa=0.0, labels=simplex.labels
        )
        dp_map = {d.hinge: d for d in carroll_simplex_dihedrals(sp)}
        dm_map = {d.hinge: d for d in carroll_simplex_dihedrals(sm)}
        if all(dp_map[d.hinge].kind == d.kind == dm_map[d.hinge].kind for d in diheds):
            fd_sum = sum(
                d.area * (dp_map[d.hinge].value - dm_map[d.hinge].value) / (2.0 * fd_step)
                for d in diheds
            )
            fd_res = float(abs(fd_sum))

    bare_sum = _bare_carroll_regge_sum(simplex)
    shear_err = 0.0
    for plane, vel in (("01", 0.7), ("02", -1.1), ("03", 1.5)):
        sheared = simplex.apply_rotor(plane, vel)
        shear_err = max(shear_err, abs(_bare_carroll_regge_sum(sheared) - bare_sum))

    analytic_res = float(abs(analytic_sum))
    return CarrollSchlafliReport(
        analytic_residual=analytic_res,
        relative_analytic_residual=_rel(analytic_res),
        finite_difference_residual=fd_res,
        relative_finite_difference_residual=None if fd_res is None else _rel(fd_res),
        residual_scale=residual_scale,
        hinge_contributions=contribs,
        bare_carroll_sum=bare_sum,
        shear_invariance_residual=float(shear_err),
    )


def rescaled_boundary_dihedral(
    simplex: SpacetimeFourSimplex,
    left_facet_index: int,
    right_facet_index: int,
    *,
    hinge: tuple[int, int, int] | None = None,
    branch: int | None = None,
) -> float:
    """Cancellation-free rescaled boundary dihedral ``Psi_{ab}(kappa)`` smooth across ``kappa = 0``.

    For ``kappa != 0``, returns the boundary dihedral divided by
    ``sqrt(|kappa|)`` with a constant ``pi`` or ``pi/2`` offset removed (the
    offset cancels in the Hartle-Sorkin difference ``Psi_b - Psi_bar_b`` as long
    as both sides remove the same one), via half-angle ``atan2``/``asin``/``asinh``
    formulas that avoid catastrophic cancellation down to ``|kappa| -> 0``. At
    ``kappa = 0``, returns the exact intrinsic Carroll dihedral ``Theta_{ab}^{Car}``.

    ``hinge`` names the internal hinge triangle by its labels. It is required at
    ``kappa > 0``: every facet is Euclidean there, and only containment of
    ``hinge`` tells the shared facets (vertical null in the limit
    ``kappa -> 0+``) from the boundary facets, ``SO(4)``-invariantly.

    ``branch`` (``+1`` or ``-1``) applies to a pair of boundary facets and is the
    sign ``sigma_a sigma_b`` of the removed offset. At ``kappa <= 0`` the facets'
    time orientations fix it, and a ``branch`` that disagrees raises
    ``HingeDomainError``. At ``kappa > 0`` Euclidean normals carry no time
    orientation: by default the branch is ``sign(n_a . n_b)``, which jumps by
    ``pi / sqrt(kappa)`` where ``n_a . n_b`` crosses ``0``. Pass the branch of the
    reference configuration that defines ``Psi_bar`` so that ``Psi - Psi_bar``
    stays continuous.
    """

    if left_facet_index == right_facet_index:
        raise ValueError("facet indices must be distinct")
    _check_branch(branch)
    k_val = simplex.kappa
    fa = simplex.facets[left_facet_index]
    fb = simplex.facets[right_facet_index]
    if k_val == 0.0:
        slopes, signs, null_normals = _carroll_facet_descriptors(simplex)
        if left_facet_index in slopes and right_facet_index in slopes:
            natural = signs[left_facet_index] * signs[right_facet_index]
            if branch is not None and branch != natural:
                raise HingeDomainError("branch disagrees with the boundary facets' radical signs at kappa == 0")
            return float(natural * np.linalg.norm(slopes[left_facet_index] - slopes[right_facet_index]))
        if branch is not None:
            raise ValueError("branch applies only to a pair of boundary (spacelike) facets")
        if left_facet_index in slopes and right_facet_index in null_normals:
            return float(signs[left_facet_index] * np.dot(slopes[left_facet_index], null_normals[right_facet_index]))
        if right_facet_index in slopes and left_facet_index in null_normals:
            return float(signs[right_facet_index] * np.dot(slopes[right_facet_index], null_normals[left_facet_index]))
        raise ValueError("rescaled_boundary_dihedral does not apply to two vertical null facets")

    assert fa.outward_normal is not None and fb.outward_normal is not None
    sk = sqrt(abs(k_val))
    s_diag = np.array([sk, 1.0, 1.0, 1.0], dtype=float)
    na = fa.outward_normal * s_diag
    nb = fb.outward_normal * s_diag
    if k_val > 0.0:
        if hinge is None:
            raise ValueError(
                "rescaled_boundary_dihedral needs hinge= at kappa > 0 to tell shared facets from boundary facets"
            )
        hinge_set = set(hinge)
        if len(hinge_set) != 3 or not hinge_set <= set(simplex.labels):
            raise ValueError("hinge must name three distinct vertex labels of the simplex")
        a_shared = hinge_set <= set(fa.vertices)
        b_shared = hinge_set <= set(fb.vertices)
        if a_shared and b_shared:
            raise ValueError("rescaled_boundary_dihedral does not apply to two hinge-containing facets")
        dot_ab = float(np.dot(na, nb))
        if a_shared != b_shared:
            if branch is not None:
                raise ValueError("branch applies only to a pair of boundary facets")
            # (boundary, shared): arccos(dot_ab) - pi/2 == -arcsin(dot_ab), smooth across dot_ab = 0
            return float(-asin(max(-1.0, min(1.0, dot_ab))) / sk)
        chosen = branch if branch is not None else (1 if dot_ab >= 0.0 else -1)
        return _euclidean_space_space_psi(na, nb, sk, chosen)

    # Lorentzian (kappa < 0)
    if fa.causal_type is TetrahedronCausalType.SPACELIKE and fb.causal_type is TetrahedronCausalType.SPACELIKE:
        sgn = 1.0 if float(na[0] * nb[0]) >= 0.0 else -1.0
        if branch is not None and branch != sgn:
            raise HingeDomainError("branch disagrees with the boundary facets' time orientations")
        na_sp, nb_sp = na[1:], nb[1:]
        d0 = (float(np.dot(na_sp, na_sp)) - float(np.dot(nb_sp, nb_sp))) / (abs(float(na[0])) + abs(float(nb[0])))
        diff_sp = na_sp - sgn * nb_sp
        q_val = max(0.0, float(np.dot(diff_sp, diff_sp)) - d0 * d0)
        return float(sgn * 2.0 * asinh(0.5 * sqrt(q_val)) / sk)
    if (
        fa.causal_type is TetrahedronCausalType.SPACELIKE and fb.causal_type is TetrahedronCausalType.TIMELIKE
    ) or (
        fa.causal_type is TetrahedronCausalType.TIMELIKE and fb.causal_type is TetrahedronCausalType.SPACELIKE
    ):
        if branch is not None:
            raise ValueError("branch applies only to a pair of boundary (spacelike) facets")
        g_ab = float(na[0] * nb[0] - np.dot(na[1:], nb[1:]))
        return float(asinh(g_ab) / sk)
    raise ValueError(
        f"rescaled_boundary_dihedral expects spacelike/spacelike or spacelike/timelike facets, "
        f"got ({fa.causal_type.value}, {fb.causal_type.value})"
    )


# ---------------------------------------------------------------------------
# Three-geometry hinge star reconstruction, derived deficit, holonomy & spin lift
# ---------------------------------------------------------------------------


def carroll_connected_hinge_star_edges(
    complex_data: HingeStarComplex,
    *,
    kappa: float = -1.0,
    deficit: float = 0.0,
) -> tuple[tuple[dict[Edge, float], ...], tuple[tuple[float, ...], ...]]:
    """Signed squared edge lengths and vertex ``c_0`` clocks for a Carroll-connected hinge star.

    Uses ``CARROLL_HINGE_POINTS`` so all boundary facets remain strictly
    spacelike across the entire interval ``kappa in [-1, +1]`` (zero light-cone
    crossings). Each simplex is embedded independently with apex azimuth
    ``i (2 pi - deficit) / n`` so all shared tetrahedra match identically while
    the cycle closes with the target deficit. ``reconstruct_three_geometry_hinge_star``
    sees only the returned edge squares (and radical clocks when ``kappa = 0``).
    """

    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    d_val = float(deficit)
    if not np.isfinite(d_val):
        raise ValueError("deficit must be finite")
    count = complex_data.apex_count
    span = 2.0 * pi - d_val
    if not 0.0 < span / count < pi:
        raise ValueError("each interior dihedral angle must lie strictly between 0 and pi")

    g_mat = _metric_4d(k_val)
    hinge_pts = {lbl: np.asarray(pt, dtype=float) for lbl, pt in CARROLL_HINGE_POINTS.items()}

    def _apex_point(position: int) -> np.ndarray:
        c0, c1, rad = _smooth_apex(position % count)
        az = position * span / count
        return np.array([c0, c1, rad * cos(az), rad * sin(az)], dtype=float)

    edge_maps: list[dict[Edge, float]] = []
    time_tuples: list[tuple[float, ...]] = []
    for index, labels in enumerate(complex_data.simplices):
        pts = np.vstack([hinge_pts[0], hinge_pts[1], hinge_pts[2], _apex_point(index), _apex_point(index + 1)])
        ed: dict[Edge, float] = {}
        for i in range(5):
            for j in range(i + 1, 5):
                diff = pts[j] - pts[i]
                ed[_canonical_edge(labels[i], labels[j])] = float(diff @ g_mat @ diff)
        edge_maps.append(ed)
        time_tuples.append(tuple(float(v) for v in pts[:, 0]))
    return tuple(edge_maps), tuple(time_tuples)


@dataclass(frozen=True)
class ThreeGeometryAlignment:
    """Metric-preserving affine gluing ``x -> M x + b`` across a shared tetrahedron."""

    linear_matrix: np.ndarray
    translation: np.ndarray
    normal_sign: int
    determinant: float
    metric_residual: float
    shared_vertex_residual: float
    radical_preservation_residual: float
    opposite_sides: bool
    evidence: EvidenceTier = EvidenceTier.EXACT


@dataclass(frozen=True)
class ThreeGeometryHingeStar:
    """``n >= 3`` reconstructed four-simplices assembled around one internal hinge across ``kappa in R``."""

    complex: HingeStarComplex
    kappa: float
    causal_type: FourSimplexCausalType
    simplices: tuple[SpacetimeFourSimplex, ...]
    developed: tuple[SpacetimeFourSimplex, ...]
    alignments: tuple[ThreeGeometryAlignment, ...]
    interior_angles: tuple[float, ...]
    deficit: float
    hinge_metric_area: float
    hinge_bargmann_area: float
    hinge_rescaled_area: float
    rim_edge_squares: tuple[float, ...]
    boundary_triangle_areas: dict[tuple[int, int, int], float]
    holonomy: np.ndarray
    unit_signature_holonomy: np.ndarray
    holonomy_translation: np.ndarray
    holonomy_angle: float
    normal_frame: tuple[np.ndarray, np.ndarray]
    observer: np.ndarray
    fiber_metric: np.ndarray
    spin_holonomy: np.ndarray
    spin_obstruction: builtins.complex
    shape_matching_residual: float
    hinge_fixed_residual: float
    holonomy_metric_residual: float
    radical_preservation_residual: float
    spin_lift_residual: float
    fiber_isometry_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT


def _align_four_simplex(
    left: SpacetimeFourSimplex,
    right: SpacetimeFourSimplex,
    shared: tuple[int, int, int, int],
    *,
    opposite_sides: bool = True,
) -> tuple[SpacetimeFourSimplex, ThreeGeometryAlignment]:
    k_val = left.kappa
    anchor = shared[0]
    p_l = {lbl: left.coordinates[i] for i, lbl in enumerate(left.labels)}
    p_r = {lbl: right.coordinates[i] for i, lbl in enumerate(right.labels)}
    l_tang = [p_l[v] - p_l[anchor] for v in shared[1:]]
    r_tang = [p_r[v] - p_r[anchor] for v in shared[1:]]
    l_facet = next(f for f in left.facets if set(f.vertices) == set(shared))
    r_facet = next(f for f in right.facets if set(f.vertices) == set(shared))
    if l_facet.outward_normal is None or r_facet.outward_normal is None:
        raise ValueError("shared tetrahedron lacks an outward normal for frame alignment")
    n_l = l_facet.outward_normal
    n_r = r_facet.outward_normal
    alpha_l = l_facet.outward_conormal
    l_apex = next(v for v in left.labels if v not in shared)
    r_apex = next(v for v in right.labels if v not in shared)
    l_side = float(alpha_l @ (p_l[l_apex] - p_l[anchor]))
    src = np.column_stack([*r_tang, n_r])
    src_inv = np.linalg.inv(src)
    g_mat = _metric_4d(k_val)
    e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    for nsgn in (1, -1):
        tgt = np.column_stack([*l_tang, float(nsgn) * n_l])
        mat = tgt @ src_inv
        trans = p_l[anchor] - mat @ p_r[anchor]
        coords = (mat @ right.coordinates.T).T + trans
        r_idx = right.labels.index(r_apex)
        r_side = float(alpha_l @ (coords[r_idx] - p_l[anchor]))
        is_opp = bool(l_side * r_side < 0.0)
        if is_opp == opposite_sides:
            aligned = SpacetimeFourSimplex.from_coordinates(coords, kappa=k_val, labels=right.labels)
            shared_res = max(
                float(np.linalg.norm(p_l[v] - aligned.coordinates[aligned.labels.index(v)])) for v in shared
            )
            metric_res = float(np.linalg.norm(mat.T @ g_mat @ mat - g_mat))
            rad_res = float(np.linalg.norm(mat @ e0 - e0)) if k_val == 0.0 else 0.0
            return aligned, ThreeGeometryAlignment(
                linear_matrix=mat,
                translation=trans,
                normal_sign=nsgn,
                determinant=float(np.linalg.det(mat)),
                metric_residual=metric_res,
                shared_vertex_residual=shared_res,
                radical_preservation_residual=rad_res,
                opposite_sides=is_opp,
            )
    raise ValueError("failed to align right simplex on the requested side of the shared tetrahedron")


def _check_shared_tetrahedron_match(
    left: SpacetimeFourSimplex,
    right: SpacetimeFourSimplex,
    shared: tuple[int, int, int, int],
    *,
    tolerance: float,
) -> float:
    l_edges = left.edge_squares
    r_edges = right.edge_squares
    keys = [_canonical_edge(shared[i], shared[j]) for i in range(4) for j in range(i + 1, 4)]
    # The edge-square units are arbitrary. An absolute floor of 1 allowed a
    # percent-scale mismatch of a small simplex to pass the gluing check.
    edge_scale = max(max(abs(l_edges[key]), abs(r_edges[key])) for key in keys)
    max_res = 0.0
    for key in keys:
        diff = abs(l_edges[key] - r_edges[key])
        if diff > tolerance * edge_scale:
            raise ValueError(
                f"shared tetrahedron {shared} edge {key} mismatch: {l_edges[key]} vs {r_edges[key]}"
            )
        max_res = max(max_res, diff)

    clock_scale = 0.0
    if left.kappa == 0.0:
        anchor = shared[0]
        l_anchor = float(left.coordinates[left.labels.index(anchor), 0])
        r_anchor = float(right.coordinates[right.labels.index(anchor), 0])
        clocks = [
            (float(left.coordinates[left.labels.index(v), 0]) - l_anchor,
             float(right.coordinates[right.labels.index(v), 0]) - r_anchor)
            for v in shared[1:]
        ]
        clock_scale = max(max(abs(dt_l), abs(dt_r)) for dt_l, dt_r in clocks)
        for v, (dt_l, dt_r) in zip(shared[1:], clocks, strict=True):
            diff_t = abs(dt_l - dt_r)
            if diff_t > tolerance * clock_scale:
                raise ValueError(f"shared tetrahedron {shared} Carroll clock mismatch on vertex {v}: {dt_l} vs {dt_r}")
            max_res = max(max_res, diff_t)

    l_tris = {tuple(sorted(t.vertices)): t for t in left.triangles}
    r_tris = {tuple(sorted(t.vertices)): t for t in right.triangles}
    for skip in range(4):
        t_key = tuple(sorted(shared[idx] for idx in range(4) if idx != skip))
        tl, tr = l_tris[t_key], r_tris[t_key]
        diff_a = abs(tl.metric_area - tr.metric_area)
        diff_b = abs(tl.bargmann_null_area - tr.bargmann_null_area)
        if diff_a > tolerance * max(edge_scale, tl.metric_area, tr.metric_area):
            raise ValueError(f"shared triangle {t_key} metric area mismatch: {tl.metric_area} vs {tr.metric_area}")
        if left.kappa == 0.0 and diff_b > tolerance * max(
            sqrt(edge_scale) * clock_scale, tl.bargmann_null_area, tr.bargmann_null_area
        ):
            raise ValueError(
                f"shared triangle {t_key} Bargmann null area mismatch: "
                f"{tl.bargmann_null_area} vs {tr.bargmann_null_area}"
            )
        max_res = max(max_res, diff_a, diff_b if left.kappa == 0.0 else 0.0)

    return float(max_res)


def reconstruct_three_geometry_hinge_star(
    complex_data: HingeStarComplex,
    simplex_edge_squares: Sequence[Mapping[Edge, float]],
    *,
    kappa: float = -1.0,
    null_time_coordinates: Sequence[Sequence[float]] | None = None,
    orientation: int = 1,
    tolerance: float | None = None,
) -> ThreeGeometryHingeStar:
    """Reconstruct ``n`` simplices around the internal hinge and derive deficit, holonomy, and spin lift (Tier A)."""

    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    simplices_labels = complex_data.simplices
    count = complex_data.apex_count
    if len(simplex_edge_squares) != count:
        raise ValueError("one edge-square mapping is required per simplex")
    if k_val == 0.0 and (null_time_coordinates is None or len(null_time_coordinates) != count):
        raise ValueError("kappa == 0 reconstruction requires one length-5 radical clock tuple per simplex")
    rec_tol = _adaptive_reconstruction_tolerance(k_val, tolerance)
    match_tol = max(1e-8, 1e2 * rec_tol) if k_val != 0.0 else 1e-8

    reconstructed = tuple(
        SpacetimeFourSimplex.from_edge_squares(
            labels,
            data,
            kappa=k_val,
            orientation=orientation,
            null_time_coordinates=null_time_coordinates[idx] if (k_val == 0.0 and null_time_coordinates is not None) else None,
            tolerance=rec_tol,
        )
        for idx, (labels, data) in enumerate(zip(simplices_labels, simplex_edge_squares, strict=True))
    )

    hinge = complex_data.hinge
    shared = complex_data.shared_tetrahedra
    shape_res = 0.0
    for idx in range(count):
        shape_res = max(
            shape_res,
            _check_shared_tetrahedron_match(
                reconstructed[idx],
                reconstructed[(idx + 1) % count],
                shared[idx],
                tolerance=match_tol,
            ),
        )

    interior_angles: list[float] = []
    rim_squares: list[float] = []
    boundary_areas: dict[tuple[int, int, int], float] = {}
    for idx, (simplex, labels) in enumerate(zip(reconstructed, simplices_labels, strict=True)):
        d_hinge = next(d for d in simplex.dihedrals if d.hinge == hinge)
        if d_hinge.interior_angle is None:
            raise ValueError(f"simplex {idx} does not have an elliptic/spatial-elliptic interior angle at hinge {hinge}")
        interior_angles.append(d_hinge.interior_angle)
        rim_key = _canonical_edge(labels[3], labels[4])
        rim_squares.append(simplex.edge_squares[rim_key])
        for tri in simplex.triangles:
            key = tuple(sorted(tri.vertices))
            if key != hinge:
                boundary_areas[(key[0], key[1], key[2])] = tri.metric_area

    deficit = float(2.0 * pi - sum(interior_angles))
    first = reconstructed[0]
    hinge_tri = next(t for t in first.triangles if t.vertices == hinge)
    hinge_metric_area = hinge_tri.metric_area
    hinge_bargmann_area = hinge_tri.bargmann_null_area
    hinge_rescaled_area = hinge_bargmann_area if k_val == 0.0 else float(hinge_metric_area / sqrt(abs(k_val)))

    developed: list[SpacetimeFourSimplex] = [first]
    alignments: list[ThreeGeometryAlignment] = []
    for idx in range(1, count):
        aligned, align_rec = _align_four_simplex(developed[-1], reconstructed[idx], shared[idx - 1], opposite_sides=True)
        developed.append(aligned)
        alignments.append(align_rec)
    _, closing = _align_four_simplex(developed[-1], first, shared[-1], opposite_sides=True)
    alignments.append(closing)

    holonomy = closing.linear_matrix
    translation = closing.translation
    hinge_fixed_res = max(
        float(np.linalg.norm(holonomy @ first.coordinates[v] + translation - first.coordinates[v])) for v in range(3)
    )
    g_mat = _metric_4d(k_val)
    hol_metric_res = float(np.linalg.norm(holonomy.T @ g_mat @ holonomy - g_mat))
    rad_res = max(a.radical_preservation_residual for a in alignments)

    # Derive unit-signature holonomy, oriented spatial normal frame, observer, fiber metric, and spin lift.
    if k_val != 0.0:
        s_diag = np.array([sqrt(abs(k_val)), 1.0, 1.0, 1.0], dtype=float)
        hat_hol = (s_diag[:, None] * holonomy) / s_diag[None, :]
        hat_pts = first.coordinates * s_diag[None, :]
        eta = np.diag([-1.0, -1.0, -1.0, -1.0] if k_val > 0.0 else [1.0, -1.0, -1.0, -1.0])
        span_h = np.vstack([hat_pts[1] - hat_pts[0], hat_pts[2] - hat_pts[0]])
        gh = span_h @ eta @ span_h.T
        gh_inv = np.linalg.inv(gh)

        def _proj_perp(vec: np.ndarray) -> np.ndarray:
            return vec - (gh_inv @ (span_h @ eta @ vec)) @ span_h

        n1_raw = _proj_perp(hat_pts[3] - hat_pts[0])
        n1 = n1_raw / sqrt(max(1e-30, float(-(n1_raw @ eta @ n1_raw))))
        n2_raw = _proj_perp(hat_pts[4] - hat_pts[0])
        n2_raw = n2_raw + float(n2_raw @ eta @ n1) * n1
        n2 = n2_raw / sqrt(max(1e-30, float(-(n2_raw @ eta @ n2_raw))))
        image = hat_hol @ n1
        hol_angle = float(atan2(float(-(n2 @ eta @ image)), float(-(n1 @ eta @ image))))
        if k_val < 0.0:
            sig = SpacetimeSignature.LORENTZIAN_PLUS_MINUS
            vec_action = spinor_vector_action
            vals, vecs = np.linalg.eigh(gh)
            obs = vecs[:, int(np.argmax(vals))] @ span_h
            obs = obs / sqrt(max(1e-30, float(obs @ eta @ obs)))
            if float(obs[0]) < 0.0:
                obs = -obs
            fiber_metric = dirac_fiber_metric(obs.tolist())
        else:
            sig = SpacetimeSignature.EUCLIDEAN
            vec_action = _euclidean_spinor_vector_action
            vals_e, vecs_e = np.linalg.eigh(-gh)
            obs = vecs_e[:, int(np.argmax(vals_e))] @ span_h
            obs = obs / float(np.linalg.norm(obs))
            fiber_metric = np.eye(4, dtype=complex)
    else:
        hat_hol = holonomy.copy()
        pts = first.coordinates
        e_h = pts[1, 1:] - pts[0, 1:]
        u_h = e_h / float(np.linalg.norm(e_h))
        v1 = pts[3, 1:] - pts[0, 1:]
        v1 = v1 - float(np.dot(v1, u_h)) * u_h
        v1 = v1 / float(np.linalg.norm(v1))
        v2 = pts[4, 1:] - pts[0, 1:]
        v2 = v2 - float(np.dot(v2, u_h)) * u_h
        v2 = v2 - float(np.dot(v2, v1)) * v1
        v2 = v2 / float(np.linalg.norm(v2))
        n1 = np.array([0.0, v1[0], v1[1], v1[2]], dtype=float)
        n2 = np.array([0.0, v2[0], v2[1], v2[2]], dtype=float)
        image = hat_hol @ n1
        hol_angle = float(atan2(float(np.dot(n2[1:], image[1:])), float(np.dot(n1[1:], image[1:]))))
        sig = SpacetimeSignature.LORENTZIAN_PLUS_MINUS
        vec_action = spinor_vector_action
        obs = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        fiber_metric = dirac_fiber_metric(obs.tolist())

    gen = spin_plane_generator(n1.tolist(), n2.tolist(), sig)
    # The ordered first/second apexes define the oriented normal plane, and
    # development rotates it by -deficit. Euclidean gamma matrices square
    # to +1, Lorentzian spatial ones to -1. Fix the corresponding sign for
    # the continuous lift from the flat star, rather than choosing by vector
    # residual: at odd pi both candidates have the same vector action but
    # opposite spin signs.
    spin_sign = 1.0 if k_val > 0.0 else -1.0
    spin_holonomy = np.asarray(expm(spin_sign * deficit * gen), dtype=complex)
    spin_lift_res = float(np.linalg.norm(vec_action(spin_holonomy) - hat_hol))
    if spin_lift_res > max(1e-7, 10.0 * match_tol) * max(1.0, float(np.linalg.norm(hat_hol))):
        raise HingeDomainError("closing holonomy does not match the oriented spin lift")
    fiber_iso_res = float(np.linalg.norm(spin_holonomy.conj().T @ fiber_metric @ spin_holonomy - fiber_metric))

    return ThreeGeometryHingeStar(
        complex=complex_data,
        kappa=k_val,
        causal_type=four_simplex_causal_type_from_kappa(k_val),
        simplices=reconstructed,
        developed=tuple(developed),
        alignments=tuple(alignments),
        interior_angles=tuple(interior_angles),
        deficit=deficit,
        hinge_metric_area=hinge_metric_area,
        hinge_bargmann_area=hinge_bargmann_area,
        hinge_rescaled_area=hinge_rescaled_area,
        rim_edge_squares=tuple(rim_squares),
        boundary_triangle_areas=boundary_areas,
        holonomy=holonomy,
        unit_signature_holonomy=hat_hol,
        holonomy_translation=translation,
        holonomy_angle=hol_angle,
        normal_frame=(n1, n2),
        observer=obs,
        fiber_metric=fiber_metric,
        spin_holonomy=spin_holonomy,
        spin_obstruction=spin_holonomy_obstruction(spin_holonomy),
        shape_matching_residual=float(shape_res),
        hinge_fixed_residual=float(hinge_fixed_res),
        holonomy_metric_residual=float(hol_metric_res),
        radical_preservation_residual=float(rad_res),
        spin_lift_residual=float(spin_lift_res),
        fiber_isometry_residual=float(fiber_iso_res),
    )


# ---------------------------------------------------------------------------
# Fast vectorized Gram evaluator for optimization (exact match to full builder)
# ---------------------------------------------------------------------------


def _fast_simplex_geometry(
    labels: tuple[int, int, int, int, int],
    edge_squares: Mapping[Edge, float],
    kappa: float,
    null_times: tuple[float, ...],
    rec_tol: float,
    branches: Mapping[tuple[int, int, int], int] | None = None,
) -> tuple[float, float, float, float, list[tuple[tuple[int, int, int], float, float, int]]]:
    """Gram-reconstruct one star simplex and return ``(A_h_rescaled, theta_i, r0, r1, boundary_data)``.

    Each ``boundary_data`` entry is ``(triangle_labels, area, Psi, branch)``, with
    ``branch = +1/-1`` the removed-offset sign of a pair of boundary facets and
    ``0`` for a (boundary, shared) pair. ``branches`` (from the reference
    configuration) fixes the ``kappa > 0`` boundary-pair branch so ``Psi - Psi_bar``
    is continuous; at ``kappa <= 0`` a time-orientation flip relative to it
    raises ``HingeDomainError``.
    """

    normalized = _normalized_edge_data(labels, edge_squares)
    gram = _edge_gram(labels, normalized)
    eigvals, eigvecs = np.linalg.eigh(gram)
    scale = float(np.max(np.abs(eigvals))) or 1.0
    thr = rec_tol * scale

    if kappa > 0.0:
        if int(np.count_nonzero(eigvals < -thr)) != 4:
            raise HingeDomainError("edge Gram inertia is not Euclidean (0, 4, 0)")
        scales = np.array(
            [sqrt(abs(float(eigvals[0])) / kappa), *(sqrt(abs(float(eigvals[j]))) for j in range(1, 4))],
            dtype=float,
        )
        edge_mat = eigvecs @ np.diag(scales)
    elif kappa < 0.0:
        pos = np.flatnonzero(eigvals > thr)
        neg = np.flatnonzero(eigvals < -thr)
        if len(pos) != 1 or len(neg) != 3:
            raise HingeDomainError("edge Gram inertia is not Lorentzian (1, 3, 0)")
        order = [int(pos[0]), int(neg[0]), int(neg[1]), int(neg[2])]
        scales = np.array(
            [sqrt(abs(float(eigvals[order[0]])) / abs(kappa)), *(sqrt(abs(float(eigvals[j]))) for j in order[1:])],
            dtype=float,
        )
        edge_mat = eigvecs[:, order] @ np.diag(scales)
    else:
        z_idx = int(np.argmin(np.abs(eigvals)))
        neg_idxs = [i for i in range(4) if i != z_idx]
        if abs(float(eigvals[z_idx])) > thr or any(float(eigvals[i]) >= -thr for i in neg_idxs):
            raise HingeDomainError("edge Gram inertia is not Carroll (0, 3, 1)")
        spatial = eigvecs[:, neg_idxs] @ np.diag([sqrt(abs(float(eigvals[i]))) for i in neg_idxs])
        t_arr = np.asarray(null_times, dtype=float)
        edge_mat = np.column_stack([t_arr[1:] - t_arr[0], spatial])

    if float(np.linalg.det(edge_mat)) < 0.0:
        edge_mat[:, -1] *= -1.0
    coords = np.vstack([np.zeros(4, dtype=float), edge_mat])

    if kappa == 0.0:
        coords[:, 0] += float(null_times[0])
        slopes: dict[int, np.ndarray] = {}
        signs: dict[int, float] = {}
        u_vecs: dict[int, np.ndarray] = {}
        for opp in range(5):
            f_idxs = [j for j in range(5) if j != opp]
            fe = coords[f_idxs[1:]] - coords[f_idxs[0]]
            _, _, vh = np.linalg.svd(fe)
            alpha = vh[-1]
            if float(alpha @ (coords[opp] - coords[f_idxs[0]])) > 0.0:
                alpha = -alpha
            if opp in (0, 1, 2):
                if abs(float(alpha[0])) <= 1e-13:
                    raise HingeDomainError("boundary facet became vertical null at kappa == 0")
                signs[opp] = 1.0 if float(alpha[0]) >= 0.0 else -1.0
                slopes[opp] = alpha[1:] / float(alpha[0])
            else:
                u_vecs[opp] = -alpha[1:] / float(np.linalg.norm(alpha[1:]))
        theta = float(pi - acos(max(-1.0, min(1.0, float(np.dot(u_vecs[3], u_vecs[4]))))))
        eh = coords[1, 1:] - coords[0, 1:]
        uh = eh / float(np.linalg.norm(eh))
        v3 = coords[3, 1:] - coords[0, 1:]
        v4 = coords[4, 1:] - coords[0, 1:]
        r0 = float(np.linalg.norm(v3 - float(np.dot(v3, uh)) * uh))
        r1 = float(np.linalg.norm(v4 - float(np.dot(v4, uh)) * uh))
        d1 = coords[1] - coords[0]
        d2 = coords[2] - coords[0]
        a_h = 0.5 * float(np.linalg.norm(d1[0] * d2[1:] - d2[0] * d1[1:]))
        b_data: list[tuple[tuple[int, int, int], float, float, int]] = []
        for a in range(5):
            for b in range(a + 1, 5):
                if (a, b) == (3, 4):
                    continue
                h_idxs = [j for j in range(5) if j not in (a, b)]
                h_lbls = (labels[h_idxs[0]], labels[h_idxs[1]], labels[h_idxs[2]])
                e1 = coords[h_idxs[1], 1:] - coords[h_idxs[0], 1:]
                e2 = coords[h_idxs[2], 1:] - coords[h_idxs[0], 1:]
                a_b = 0.5 * float(np.linalg.norm(np.cross(e1, e2)))
                branch = 0
                if a in slopes and b in slopes:
                    branch = int(signs[a] * signs[b])
                    if branches is not None and branches[h_lbls] != branch:
                        raise HingeDomainError("boundary facet radical sign flipped relative to the reference")
                    psi = float(branch * np.linalg.norm(slopes[a] - slopes[b]))
                elif a in slopes:
                    psi = float(signs[a] * np.dot(slopes[a], u_vecs[b]))
                else:
                    psi = float(signs[b] * np.dot(slopes[b], u_vecs[a]))
                b_data.append((h_lbls, a_b, psi, branch))
        return a_h, theta, r0, r1, b_data

    sk = sqrt(abs(kappa))
    s_diag = np.array([sk, 1.0, 1.0, 1.0], dtype=float)
    eta = np.diag([-1.0, -1.0, -1.0, -1.0] if kappa > 0.0 else [1.0, -1.0, -1.0, -1.0])
    hat = coords * s_diag[None, :]
    normals: list[np.ndarray] = []
    for opp in range(5):
        f_idxs = [j for j in range(5) if j != opp]
        hfe = hat[f_idxs[1:]] - hat[f_idxs[0]]
        _, _, vh = np.linalg.svd(hfe @ eta if kappa < 0.0 else hfe)
        hn = vh[-1]
        n_sq = float(hn @ eta @ hn)
        if abs(n_sq) <= 1e-13:
            raise HingeDomainError("facet crossed light cone during reconstruction")
        if kappa < 0.0:
            if opp in (0, 1, 2) and n_sq <= 0.0:
                raise HingeDomainError("boundary facet is not spacelike")
            if opp in (3, 4) and n_sq >= 0.0:
                raise HingeDomainError("shared facet is not timelike")
        hn = hn / sqrt(abs(n_sq))
        if float(hn @ eta @ (hat[opp] - hat[f_idxs[0]])) > 0.0:
            hn = -hn
        normals.append(hn)

    theta = float(pi - acos(max(-1.0, min(1.0, -float(normals[3] @ eta @ normals[4])))))
    span_h = np.vstack([hat[1] - hat[0], hat[2] - hat[0]])
    gh = span_h @ eta @ span_h.T
    gh_inv = np.linalg.inv(gh)

    def _radius(v_idx: int) -> float:
        vec = hat[v_idx] - hat[0]
        perp = vec - (gh_inv @ (span_h @ eta @ vec)) @ span_h
        return sqrt(max(0.0, float(-(perp @ eta @ perp))))

    r0, r1 = _radius(3), _radius(4)
    a_h = 0.5 * sqrt(abs(float(np.linalg.det(gh)))) / sk
    b_data = []
    for a in range(5):
        for b in range(a + 1, 5):
            if (a, b) == (3, 4):
                continue
            h_idxs = [j for j in range(5) if j not in (a, b)]
            h_lbls = (labels[h_idxs[0]], labels[h_idxs[1]], labels[h_idxs[2]])
            u1 = hat[h_idxs[1]] - hat[h_idxs[0]]
            u2 = hat[h_idxs[2]] - hat[h_idxs[0]]
            g11 = float(u1 @ eta @ u1)
            g12 = float(u1 @ eta @ u2)
            g22 = float(u2 @ eta @ u2)
            a_b = 0.5 * sqrt(abs(g11 * g22 - g12 * g12))
            na, nb = normals[a], normals[b]
            branch = 0
            if kappa > 0.0:
                dot_ab = float(np.dot(na, nb))
                if a in (0, 1, 2) and b in (0, 1, 2):
                    if branches is not None:
                        branch = branches[h_lbls]
                    else:
                        branch = 1 if dot_ab >= 0.0 else -1
                    psi = _euclidean_space_space_psi(na, nb, sk, branch)
                else:
                    psi = float(-asin(max(-1.0, min(1.0, dot_ab))) / sk)
            elif a in (0, 1, 2) and b in (0, 1, 2):
                sgn = 1.0 if float(na[0] * nb[0]) >= 0.0 else -1.0
                branch = int(sgn)
                if branches is not None and branches[h_lbls] != branch:
                    raise HingeDomainError("boundary facet time orientation flipped relative to the reference")
                na_sp, nb_sp = na[1:], nb[1:]
                d0 = (float(np.dot(na_sp, na_sp)) - float(np.dot(nb_sp, nb_sp))) / (
                    abs(float(na[0])) + abs(float(nb[0]))
                )
                diff_sp = na_sp - sgn * nb_sp
                q_val = max(0.0, float(np.dot(diff_sp, diff_sp)) - d0 * d0)
                psi = float(sgn * 2.0 * asinh(0.5 * sqrt(q_val)) / sk)
            else:
                psi = float(asinh(float(na[0] * nb[0] - np.dot(na[1:], nb[1:]))) / sk)
            b_data.append((h_lbls, a_b, psi, branch))
    return a_h, theta, r0, r1, b_data


# ---------------------------------------------------------------------------
# Coupled gravitational-matter effective action (Tier C)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HingeBackreactionConfig:
    """Model parameters for the coupled gravitational-matter hinge-star effective action (Tier C)."""

    newton_constant_carroll: float = 0.005
    matter_coupling: float = 0.5
    mass: float = 1.2
    focusing_coupling_carroll: float = 0.5
    include_fermion: bool = True
    include_boson: bool = True
    boundary_reference_deficit: float = 0.0
    scaling_mode: str = "carroll"
    thermal_scale: float = 0.5

    def __post_init__(self) -> None:
        if not np.isfinite(self.newton_constant_carroll) or self.newton_constant_carroll <= 0.0:
            raise ValueError("newton_constant_carroll must be finite and positive")
        if not np.isfinite(self.matter_coupling) or self.matter_coupling < 0.0:
            raise ValueError("matter_coupling must be finite and nonnegative")
        if not np.isfinite(self.mass) or self.mass <= 0.0:
            raise ValueError("mass must be finite and positive")
        if not np.isfinite(self.focusing_coupling_carroll) or self.focusing_coupling_carroll < 0.0:
            raise ValueError("focusing_coupling_carroll must be finite and nonnegative")
        if not np.isfinite(self.boundary_reference_deficit):
            raise ValueError("boundary_reference_deficit must be finite")
        if self.scaling_mode not in _SCALING_MODES:
            raise ValueError(f"scaling_mode must be one of {_SCALING_MODES}")
        if not np.isfinite(self.thermal_scale) or self.thermal_scale <= 0.0:
            raise ValueError("thermal_scale must be finite and positive")

    def gravitational_scale(self, kappa: float) -> float:
        """Prefactor multiplying ``I_HS / sqrt(|kappa|)``: ``1`` in Carroll mode, ``sqrt(|kappa|)`` in naive mode."""

        return sqrt(abs(float(kappa))) if self.scaling_mode == "naive" else 1.0

    def effective_focusing_coupling(self, kappa: float) -> float:
        """Effective focusing coupling multiplying ``A_h^{rescaled} epsilon / n``."""

        return (
            self.focusing_coupling_carroll * sqrt(abs(float(kappa)))
            if self.scaling_mode == "naive"
            else self.focusing_coupling_carroll
        )


@dataclass(frozen=True)
class HingeActionEvaluation:
    """Full coupled gravitational-matter action, analytic gradient, and focusing diagnostics (Tier C)."""

    star: ThreeGeometryHingeStar
    config: HingeBackreactionConfig
    hartle_sorkin_bulk: float
    hartle_sorkin_boundary: float
    hartle_sorkin_rescaled: float
    gravitational_action: float
    fermion_action: float
    boson_action: float
    matter_action: float
    total_action: float
    gradient: np.ndarray
    gradient_norm: float
    fermion_determinant: complex
    focusing: FocusingResult
    graded_weight: GradedWeight | None
    focusing_lowest_eigenvalue: float
    focusing_margin: float
    critical_deficit: float
    gaussian_state: GaussianPositivityReport | None
    evidence: EvidenceTier = EvidenceTier.MODEL


def _matter_ring_terms(
    deficit: float,
    *,
    sites: int,
    mass: float,
    area_rescaled: float,
    lambda_eff: float,
    include_fermion: bool,
    include_boson: bool,
) -> tuple[float, float, float, float]:
    """Return the actions and first derivatives from the exact twisted-ring spectra.

    For a spatial Dirac spin rotation, the two spin phases are +/-eps/2,
    each twice. Relabeling one set of Fourier modes gives paired Dirac
    eigenvalues i(m +/- sin(theta_j)), each of multiplicity two. Checking
    those factors prevents a numerically tiny zero mode from being treated
    as a regular logarithm or inverted during the Newton solve.
    """

    modes = np.arange(sites, dtype=float)
    angles = (2.0 * pi * modes + 0.5 * deficit) / sites
    s_ferm = 0.0
    ds_ferm = 0.0
    if include_fermion:
        sn = np.sin(angles)
        plus, minus = mass + sn, mass - sn
        if min(float(np.min(np.abs(plus))), float(np.min(np.abs(minus)))) <= 1e-12 * max(1.0, mass):
            raise ValueError("fermionic ring determinant is singular or numerically unresolved")
        s_ferm = float(-2.0 * np.sum(np.log(np.abs(plus)) + np.log(np.abs(minus))))
        ds_ferm = float((2.0 / sites) * np.sum(sn * np.cos(angles) / (plus * minus)))

    s_bos = 0.0
    ds_bos = 0.0
    if include_boson:
        k_site = lambda_eff * area_rescaled * deficit / sites
        eigs_delta = mass**2 + 4.0 * np.sin(angles / 2.0) ** 2
        eigs_f = eigs_delta - k_site
        # Use the same positivity threshold on the normalized operator as
        # focusing_analysis in the full matrix evaluator.
        if np.any(eigs_f <= 1e-10 * eigs_delta):
            raise ValueError("bosonic focusing operator is not admissible (nonpositive or unresolved mode)")
        s_bos = float(4.0 * np.sum(np.log(eigs_f)))
        ds_bos = float(4.0 * np.sum(((1.0 / sites) * np.sin(angles) - lambda_eff * area_rescaled / sites) / eigs_f))

    return s_ferm, ds_ferm, s_bos, ds_bos


def _build_reference_boundary(
    complex_data: HingeStarComplex,
    kappa: float,
    ref_deficit: float,
) -> tuple[
    tuple[dict[Edge, float], ...],
    tuple[tuple[float, ...], ...],
    dict[tuple[int, tuple[int, int, int]], float],
    tuple[dict[tuple[int, int, int], int], ...],
    np.ndarray,
]:
    """Reference boundary data: edges, clocks, ``Psi_bar``, offset branches, and rim squares.

    The branches are read off the reference configuration and reused for every
    later configuration, so ``Psi_b`` and ``Psi_bar_b`` always remove the same
    constant offset.
    """

    ref_edges, ref_times = carroll_connected_hinge_star_edges(complex_data, kappa=kappa, deficit=ref_deficit)
    rec_tol = _adaptive_reconstruction_tolerance(kappa, None)
    ref_psi: dict[tuple[int, tuple[int, int, int]], float] = {}
    ref_branches: list[dict[tuple[int, int, int], int]] = []
    for idx, labels in enumerate(complex_data.simplices):
        _, _, _, _, b_data = _fast_simplex_geometry(labels, ref_edges[idx], kappa, ref_times[idx], rec_tol)
        branch_map: dict[tuple[int, int, int], int] = {}
        for h_lbls, _, psi, branch in b_data:
            ref_psi[(idx, h_lbls)] = psi
            branch_map[h_lbls] = branch
        ref_branches.append(branch_map)
    ref_rim = np.array(
        [ed[_canonical_edge(lbls[3], lbls[4])] for lbls, ed in zip(complex_data.simplices, ref_edges, strict=True)],
        dtype=float,
    )
    return ref_edges, ref_times, ref_psi, tuple(ref_branches), ref_rim


def evaluate_hinge_backreaction_action(
    complex_data: HingeStarComplex,
    rim_edge_squares: Sequence[float] | np.ndarray,
    *,
    kappa: float = -1.0,
    config: HingeBackreactionConfig | None = None,
) -> HingeActionEvaluation:
    """Reconstruct the hinge star from ``rim_edge_squares`` and evaluate the full coupled action (Tier C)."""

    cfg = HingeBackreactionConfig() if config is None else config
    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    rim_arr = np.asarray(rim_edge_squares, dtype=float)
    sites = complex_data.apex_count
    if rim_arr.shape != (sites,) or not np.all(np.isfinite(rim_arr)):
        raise ValueError(f"rim_edge_squares must be a finite length-{sites} sequence")

    ref_edges, ref_times, ref_psi, ref_branches, _ = _build_reference_boundary(
        complex_data, k_val, cfg.boundary_reference_deficit
    )
    simplex_edges = []
    for idx, labels in enumerate(complex_data.simplices):
        ed = dict(ref_edges[idx])
        ed[_canonical_edge(labels[3], labels[4])] = float(rim_arr[idx])
        simplex_edges.append(ed)

    star = reconstruct_three_geometry_hinge_star(
        complex_data,
        simplex_edges,
        kappa=k_val,
        null_time_coordinates=ref_times if k_val == 0.0 else None,
    )

    # Exact Hartle-Sorkin rescaled action and Schlafli gradient from reconstructed simplices
    hinge = complex_data.hinge
    a_h = star.hinge_rescaled_area
    boundary_sum = 0.0
    dgrav_ds = np.zeros(sites, dtype=float)
    deps_ds = np.zeros(sites, dtype=float)

    for idx, (simplex, labels) in enumerate(zip(star.simplices, complex_data.simplices, strict=True)):
        tri_map = {tri.vertices: tri for tri in simplex.triangles}
        rim_key = _canonical_edge(labels[3], labels[4])
        eds = simplex.edge_squares
        # Normal radii r0, r1 for exact d(eps)/d(s_rim_i) = +1 / (2 r0 r1 sin(theta_i))
        pts = simplex.coordinates
        if k_val == 0.0:
            e_h = pts[1, 1:] - pts[0, 1:]
            u_h = e_h / float(np.linalg.norm(e_h))
            v3 = pts[3, 1:] - pts[0, 1:]
            v4 = pts[4, 1:] - pts[0, 1:]
            r0 = float(np.linalg.norm(v3 - float(np.dot(v3, u_h)) * u_h))
            r1 = float(np.linalg.norm(v4 - float(np.dot(v4, u_h)) * u_h))
        else:
            s_diag = np.array([sqrt(abs(k_val)), 1.0, 1.0, 1.0], dtype=float)
            eta = np.diag([-1.0, -1.0, -1.0, -1.0] if k_val > 0.0 else [1.0, -1.0, -1.0, -1.0])
            hat = pts * s_diag[None, :]
            span_h = np.vstack([hat[1] - hat[0], hat[2] - hat[0]])
            gh_inv = np.linalg.inv(span_h @ eta @ span_h.T)

            v3_h = hat[3] - hat[0]
            p3 = v3_h - (gh_inv @ (span_h @ eta @ v3_h)) @ span_h
            v4_h = hat[4] - hat[0]
            p4 = v4_h - (gh_inv @ (span_h @ eta @ v4_h)) @ span_h
            r0 = sqrt(max(0.0, float(-(p3 @ eta @ p3))))
            r1 = sqrt(max(0.0, float(-(p4 @ eta @ p4))))
        deps_ds[idx] = 1.0 / (2.0 * r0 * r1 * sin(star.interior_angles[idx]))

        for d_rec in simplex.dihedrals:
            if d_rec.hinge == hinge:
                continue
            a_b = tri_map[d_rec.hinge].metric_area
            ref_branch = ref_branches[idx][d_rec.hinge]
            psi = rescaled_boundary_dihedral(
                simplex,
                d_rec.left_facet_index,
                d_rec.right_facet_index,
                hinge=hinge,
                branch=ref_branch if ref_branch != 0 else None,
            )
            psi_bar = ref_psi[(idx, d_rec.hinge)]
            boundary_sum += a_b * (psi - psi_bar)
            if rim_key[0] in d_rec.hinge and rim_key[1] in d_rec.hinge:
                v_other = next(v for v in d_rec.hinge if v not in rim_key)
                s1 = eds[_canonical_edge(v_other, rim_key[0])]
                s2 = eds[_canonical_edge(v_other, rim_key[1])]
                s3 = eds[rim_key]
                dgrav_ds[idx] += (psi - psi_bar) * (s1 + s2 - s3) / (16.0 * a_b)

    bulk_term = a_h * star.deficit
    hs_rescaled = bulk_term + boundary_sum
    grav_scale = cfg.gravitational_scale(k_val)
    grav_denom = 8.0 * pi * cfg.newton_constant_carroll
    s_grav = -grav_scale * hs_rescaled / grav_denom
    ds_grav_ds = -grav_scale * dgrav_ds / grav_denom

    # Dual-ring Dirac fermions and H(N)-metric focusing bosons from derived spin holonomy
    links = [np.eye(4, dtype=complex) for _ in range(sites)]
    links[-1] = star.spin_holonomy
    dirac_mat = covariant_loop_dirac(links, cfg.mass)
    fermion_det = complex(np.linalg.det(dirac_mat))

    vertices = tuple(range(sites))
    edges_ring = tuple((j, (j + 1) % sites) for j in vertices)
    metrics = [star.fiber_metric] * sites
    laplacian = covariant_laplacian(vertices, edges_ring, links, cfg.mass, fiber_metrics=metrics)
    lam_eff = cfg.effective_focusing_coupling(k_val)
    site_curvature = lam_eff * a_h * star.deficit / sites
    potential = vertex_potential(metrics, [site_curvature] * sites)
    foc = focusing_analysis(laplacian, potential)
    # The normalized determinant ratio is undefined when F has a zero mode.
    # Keep the spectral diagnostics even when matter is inactive.
    weight = graded_weight(dirac_mat, foc) if foc.nullity == 0 else None

    # Lowest eigenvalue of H^{-1/2} F H^{-1/2} and analytic margin
    h_eigs, h_vecs = np.linalg.eigh(star.fiber_metric)
    h_inv_sqrt = h_vecs @ np.diag(1.0 / np.sqrt(h_eigs)) @ h_vecs.conj().T
    block_inv_sqrt = np.kron(np.eye(sites, dtype=complex), h_inv_sqrt)
    f_orth = block_inv_sqrt @ foc.focusing_operator @ block_inv_sqrt
    f_orth = 0.5 * (f_orth + f_orth.conj().T)
    lowest_eig = float(np.linalg.eigvalsh(f_orth)[0])
    margin = float(
        hinge_focusing_margin(
            star.deficit, sites=sites, mass=cfg.mass, coupling=lam_eff, area=a_h
        )
    )
    crit_def = (
        critical_hinge_deficit(sites=sites, mass=cfg.mass, coupling=lam_eff, area=a_h)
        if lam_eff > 0.0
        else float("inf")
    )

    gauss_report: GaussianPositivityReport | None = None
    if foc.admissible:
        gauss_report = tetrahedron_gaussian_state(foc.focusing_operator, thermal_scale=cfg.thermal_scale)

    active_fermion = cfg.matter_coupling > 0.0 and cfg.include_fermion
    active_boson = cfg.matter_coupling > 0.0 and cfg.include_boson
    s_ferm = ds_ferm = 0.0
    if active_fermion:
        _, ds_ferm, _, _ = _matter_ring_terms(
            star.deficit,
            sites=sites,
            mass=cfg.mass,
            area_rescaled=a_h,
            lambda_eff=lam_eff,
            include_fermion=True,
            include_boson=False,
        )
        sign_d, log_d = np.linalg.slogdet(dirac_mat)
        if sign_d == 0.0 or not np.isfinite(log_d):
            raise ValueError("fermionic ring determinant is singular or numerically unresolved")
        s_ferm = -float(log_d)

    if active_boson:
        if foc.admissible:
            _, log_f = np.linalg.slogdet(foc.focusing_operator)
            s_bos = float(log_f)
            _, _, _, ds_bos = _matter_ring_terms(
                star.deficit,
                sites=sites,
                mass=cfg.mass,
                area_rescaled=a_h,
                lambda_eff=lam_eff,
                include_fermion=False,
                include_boson=True,
            )
            matter_act = cfg.matter_coupling * (s_ferm + s_bos)
            total_act = s_grav + matter_act
            grad = ds_grav_ds + cfg.matter_coupling * (ds_ferm + ds_bos) * deps_ds
            grad_norm = float(np.linalg.norm(grad))
        else:
            s_bos = float("nan")
            matter_act = float("nan")
            total_act = float("nan")
            grad = np.full(sites, float("nan"), dtype=float)
            grad_norm = float("nan")
    else:
        s_bos = 0.0
        matter_act = cfg.matter_coupling * s_ferm
        total_act = s_grav + matter_act
        grad = ds_grav_ds + cfg.matter_coupling * ds_ferm * deps_ds
        grad_norm = float(np.linalg.norm(grad))

    return HingeActionEvaluation(
        star=star,
        config=cfg,
        hartle_sorkin_bulk=float(bulk_term),
        hartle_sorkin_boundary=float(boundary_sum),
        hartle_sorkin_rescaled=float(hs_rescaled),
        gravitational_action=float(s_grav),
        fermion_action=float(s_ferm),
        boson_action=float(s_bos),
        matter_action=float(matter_act),
        total_action=float(total_act),
        gradient=grad,
        gradient_norm=grad_norm,
        fermion_determinant=fermion_det,
        focusing=foc,
        graded_weight=weight,
        focusing_lowest_eigenvalue=lowest_eig,
        focusing_margin=margin,
        critical_deficit=float(crit_def),
        gaussian_state=gauss_report,
    )


# ---------------------------------------------------------------------------
# Stationary solver and matter-induced shift analysis (Tier C)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StationaryHingeSolution:
    """Converged stationary configuration over all ``n`` independent rim edge squares (Tier C)."""

    evaluation: HingeActionEvaluation
    hessian: np.ndarray
    hessian_eigenvalues: np.ndarray
    rim_edge_shifts: tuple[float, ...]
    iterations: int
    converged: bool
    evidence: EvidenceTier = EvidenceTier.MODEL


@dataclass(frozen=True)
class MatterBackreactionComparison:
    """Comparison of vacuum, pure-fermion, and full coupled stationary hinge-star solutions (Tier C)."""

    kappa: float
    vacuum: StationaryHingeSolution
    pure_fermion: StationaryHingeSolution
    coupled: StationaryHingeSolution
    deficit_shift_fermion: float
    deficit_shift_coupled: float
    rim_edge_shift_norm_coupled: float
    max_interior_angle_shift_coupled: float
    max_boundary_area_shift_coupled: float
    spin_obstruction_shift_coupled: float
    focusing_margin_shift_coupled: float
    focusing_lowest_eigenvalue_shift_coupled: float
    morse_index_vacuum: int
    morse_index_coupled: int
    evidence: EvidenceTier = EvidenceTier.MODEL


def solve_stationary_hinge_star(
    complex_data: HingeStarComplex,
    *,
    kappa: float = -1.0,
    config: HingeBackreactionConfig | None = None,
    initial_rim_squares: Sequence[float] | np.ndarray | None = None,
    gradient_tolerance: float = 1e-11,
    max_iterations: int = 40,
) -> StationaryHingeSolution:
    """Find a stationary rim-edge configuration via damped Newton with exact analytic gradients (Tier C).

    Exploits the exact block structure of the coupled Hessian (diagonal
    gravitational + ``d^2 theta_i / ds_i^2`` plus rank-1 matter curvature
    ``S_M''(eps) (deps/ds)(deps/ds)^T``) for fast convergence, then reconstructs
    and certifies the converged solution through ``evaluate_hinge_backreaction_action``.
    """

    cfg = HingeBackreactionConfig() if config is None else config
    k_val = float(kappa)
    if not np.isfinite(k_val):
        raise ValueError("kappa must be finite")
    if k_val == 0.0 and cfg.scaling_mode == "naive":
        raise ValueError(
            "the naive unrescaled Regge action vanishes identically at kappa == 0 and has no "
            "nondegenerate stationary point; use scaling_mode='carroll' for the intrinsic Carroll limit"
        )
    if not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0.0:
        raise ValueError("gradient_tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    ref_edges, ref_times, ref_psi, ref_branches, ref_rim = _build_reference_boundary(
        complex_data, k_val, cfg.boundary_reference_deficit
    )
    sites = complex_data.apex_count
    if initial_rim_squares is None:
        x = ref_rim.copy()
    else:
        x = np.asarray(initial_rim_squares, dtype=float).copy()
        if x.shape != (sites,) or not np.all(np.isfinite(x)):
            raise ValueError(f"initial_rim_squares must be a finite length-{sites} sequence")

    rec_tol = _adaptive_reconstruction_tolerance(k_val, None)
    grav_scale = cfg.gravitational_scale(k_val)
    grav_denom = 8.0 * pi * cfg.newton_constant_carroll
    lam_eff = cfg.effective_focusing_coupling(k_val)

    def _eval_fast(rim_sq: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        thetas = np.empty(sites, dtype=float)
        deps_ds = np.empty(sites, dtype=float)
        dgrav_ds = np.zeros(sites, dtype=float)
        grav_sum = 0.0
        a_h = 0.0
        for idx, labels in enumerate(complex_data.simplices):
            ed = dict(ref_edges[idx])
            rim_key = _canonical_edge(labels[3], labels[4])
            ed[rim_key] = float(rim_sq[idx])
            a_h, theta_i, r0, r1, b_data = _fast_simplex_geometry(
                labels, ed, k_val, ref_times[idx], rec_tol, branches=ref_branches[idx]
            )
            if not (1e-4 < theta_i < pi - 1e-4):
                raise HingeDomainError("interior hinge angle approached degeneracy")
            thetas[idx] = theta_i
            deps_ds[idx] = 1.0 / (2.0 * r0 * r1 * sin(theta_i))
            for h_lbls, a_b, psi, _ in b_data:
                psi_bar = ref_psi[(idx, h_lbls)]
                grav_sum += a_b * (psi - psi_bar)
                if rim_key[0] in h_lbls and rim_key[1] in h_lbls:
                    v_other = next(v for v in h_lbls if v not in rim_key)
                    s1 = ed[_canonical_edge(v_other, rim_key[0])]
                    s2 = ed[_canonical_edge(v_other, rim_key[1])]
                    s3 = ed[rim_key]
                    dgrav_ds[idx] += (psi - psi_bar) * (s1 + s2 - s3) / (16.0 * a_b)

        deficit = float(2.0 * pi - float(np.sum(thetas)))
        s_grav = -grav_scale * (a_h * deficit + grav_sum) / grav_denom
        ds_grav_ds = -grav_scale * dgrav_ds / grav_denom
        if cfg.matter_coupling == 0.0 or (not cfg.include_fermion and not cfg.include_boson):
            return s_grav, ds_grav_ds, ds_grav_ds, deps_ds, deficit, 0.0, a_h

        s_f, ds_f, s_b, ds_b = _matter_ring_terms(
            deficit,
            sites=sites,
            mass=cfg.mass,
            area_rescaled=a_h,
            lambda_eff=lam_eff,
            include_fermion=cfg.include_fermion,
            include_boson=cfg.include_boson,
        )
        ds_m_deps = cfg.matter_coupling * (ds_f + ds_b)
        total = s_grav + cfg.matter_coupling * (s_f + s_b)
        grad = ds_grav_ds + ds_m_deps * deps_ds
        return total, grad, ds_grav_ds, deps_ds, deficit, ds_m_deps, a_h

    def _fast_hessian(rim_sq: np.ndarray, deficit: float, deps_ds: np.ndarray, ds_m_deps: float, a_h: float) -> np.ndarray:
        h_step = 1e-5
        ones = np.full(sites, h_step, dtype=float)
        _, _, dg_p, dep_p, _, _, _ = _eval_fast(rim_sq + ones)
        _, _, dg_m, dep_m, _, _, _ = _eval_fast(rim_sq - ones)
        h_grav_diag = (dg_p - dg_m) / (2.0 * h_step)
        d2eps_diag = (dep_p - dep_m) / (2.0 * h_step)
        hess = np.diag(h_grav_diag + ds_m_deps * d2eps_diag)
        if cfg.matter_coupling > 0.0 and (cfg.include_fermion or cfg.include_boson):
            eps_step = 1e-5
            _, dsf_p, _, dsb_p = _matter_ring_terms(
                deficit + eps_step,
                sites=sites,
                mass=cfg.mass,
                area_rescaled=a_h,
                lambda_eff=lam_eff,
                include_fermion=cfg.include_fermion,
                include_boson=cfg.include_boson,
            )
            _, dsf_m, _, dsb_m = _matter_ring_terms(
                deficit - eps_step,
                sites=sites,
                mass=cfg.mass,
                area_rescaled=a_h,
                lambda_eff=lam_eff,
                include_fermion=cfg.include_fermion,
                include_boson=cfg.include_boson,
            )
            d2s_m_deps2 = cfg.matter_coupling * ((dsf_p + dsb_p) - (dsf_m + dsb_m)) / (2.0 * eps_step)
            hess = hess + d2s_m_deps2 * np.outer(deps_ds, deps_ds)
        return 0.5 * (hess + hess.T)

    val, grad, _, deps_ds, deficit, ds_m_deps, a_h = _eval_fast(x)
    iters = 0
    for iteration in range(1, max_iterations + 1):
        gnorm = float(np.linalg.norm(grad))
        if gnorm <= gradient_tolerance:
            break
        iters = iteration
        hess = _fast_hessian(x, deficit, deps_ds, ds_m_deps, a_h)
        eigs, vecs = np.linalg.eigh(hess)
        if float(eigs[0]) <= 1e-8:
            step = -vecs @ ((vecs.T @ grad) / np.maximum(eigs, 1e-4))
        else:
            step = -np.linalg.solve(hess, grad)
        step_norm = float(np.linalg.norm(step))
        if step_norm > 0.25:
            step = step * (0.25 / step_norm)
        alpha = 1.0
        accepted = False
        for _ in range(25):
            try:
                v_new, g_new, _, dep_new, eps_new, dsm_new, ah_new = _eval_fast(x + alpha * step)
            except ValueError:
                alpha *= 0.5
                continue
            if v_new <= val + 1e-4 * alpha * float(np.dot(grad, step)) or float(np.linalg.norm(g_new)) < 0.5 * gnorm:
                x = x + alpha * step
                val, grad, deps_ds, deficit, ds_m_deps, a_h = v_new, g_new, dep_new, eps_new, dsm_new, ah_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    final_hess = _fast_hessian(x, deficit, deps_ds, ds_m_deps, a_h)
    final_eigs = np.linalg.eigvalsh(final_hess)
    evaluation = evaluate_hinge_backreaction_action(complex_data, x, kappa=k_val, config=cfg)
    converged = bool(np.isfinite(evaluation.gradient_norm) and evaluation.gradient_norm <= gradient_tolerance)
    shifts = tuple(float(a - b) for a, b in zip(x, ref_rim, strict=True))
    return StationaryHingeSolution(
        evaluation=evaluation,
        hessian=final_hess,
        hessian_eigenvalues=final_eigs,
        rim_edge_shifts=shifts,
        iterations=iters,
        converged=converged,
    )


def compare_vacuum_and_matter_hinge_star(
    complex_data: HingeStarComplex,
    *,
    kappa: float = -1.0,
    config: HingeBackreactionConfig | None = None,
) -> MatterBackreactionComparison:
    """Solve and compare vacuum, pure-fermion, and full coupled stationary hinge stars (Tier C)."""

    cfg = HingeBackreactionConfig() if config is None else config
    vac_cfg = replace(cfg, matter_coupling=0.0)
    ferm_cfg = replace(cfg, include_fermion=True, include_boson=False)
    coupled_cfg = replace(cfg, include_fermion=True, include_boson=True)

    vac = solve_stationary_hinge_star(complex_data, kappa=kappa, config=vac_cfg)
    ferm = solve_stationary_hinge_star(complex_data, kappa=kappa, config=ferm_cfg)
    coupled = solve_stationary_hinge_star(complex_data, kappa=kappa, config=coupled_cfg)

    vac_star = vac.evaluation.star
    cpl_star = coupled.evaluation.star
    rim_diff = np.asarray(cpl_star.rim_edge_squares) - np.asarray(vac_star.rim_edge_squares)
    max_ang_shift = max(
        abs(a - b) for a, b in zip(cpl_star.interior_angles, vac_star.interior_angles, strict=True)
    )
    max_area_shift = max(
        abs(cpl_star.boundary_triangle_areas[k] - vac_star.boundary_triangle_areas[k])
        for k in vac_star.boundary_triangle_areas
    )
    obstruction_shift = abs(cpl_star.spin_obstruction) - abs(vac_star.spin_obstruction)

    return MatterBackreactionComparison(
        kappa=float(kappa),
        vacuum=vac,
        pure_fermion=ferm,
        coupled=coupled,
        deficit_shift_fermion=float(ferm.evaluation.star.deficit - vac_star.deficit),
        deficit_shift_coupled=float(cpl_star.deficit - vac_star.deficit),
        rim_edge_shift_norm_coupled=float(np.linalg.norm(rim_diff)),
        max_interior_angle_shift_coupled=float(max_ang_shift),
        max_boundary_area_shift_coupled=float(max_area_shift),
        spin_obstruction_shift_coupled=float(obstruction_shift),
        focusing_margin_shift_coupled=float(coupled.evaluation.focusing_margin - vac.evaluation.focusing_margin),
        focusing_lowest_eigenvalue_shift_coupled=float(
            coupled.evaluation.focusing_lowest_eigenvalue - vac.evaluation.focusing_lowest_eigenvalue
        ),
        morse_index_vacuum=vac.evaluation.focusing.morse_index,
        morse_index_coupled=coupled.evaluation.focusing.morse_index,
    )


# ---------------------------------------------------------------------------
# Controlled vs naive Carroll contraction study (Tier C / A limit)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CarrollContractionPoint:
    """Single ``kappa = sign / c^2`` point in the backreaction Carroll contraction scan.

    ``status`` is ``"converged"`` or ``"not-converged"`` for a solve that
    returned; ``"unstable-naive-limit"`` when the naive Newton iteration left the
    admissible causal domain (``HingeDomainError``); and ``"solver-error"`` for
    any other ``ValueError``. Failed points carry ``NaN`` fields and keep the
    exception message in ``failure_reason``.
    """

    speed: float
    kappa: float
    deficit: float
    deficit_residual: float
    rim_edge_residual: float
    action_value: float
    action_residual: float
    focusing_margin: float
    focusing_margin_residual: float
    min_hessian_eigenvalue: float
    gradient_norm: float
    admissible: bool
    converged: bool = True
    status: str = "converged"
    failure_reason: str | None = None


@dataclass(frozen=True)
class CarrollContractionStudy:
    """Controlled ``O(c^-2)`` vs naive unrescaled Carroll contraction of stationary solutions (Tier C).

    In the controlled limit (``G_C = G / sqrt(|kappa|)``,
    ``lambda_C = lambda_foc * sqrt(|kappa|)`` fixed), stationary deficit, rim
    edge squares, total action, and focusing margin converge at ``O(c^-2)`` from
    both ``kappa = -1/c^2`` and ``kappa = +1/c^2`` to the exact intrinsic
    ``kappa = 0`` Carroll stationary solution. In the naive unrescaled limit
    (fixed ``G, lambda_foc``), gravitational stiffness vanishes as ``O(1/c)``.
    On ``n = 3, 5`` the backreaction collapses to zero at ``O(1/c)``. On
    ``n = 4`` the naive solve leaves the controlled branch already at ``c = 2``
    (it settles on a different stationary point with a much larger deficit) and
    from ``c = 8`` Newton drives a boundary facet out of the spacelike domain.
    ``naive_failed_count`` counts naive points whose solve raised, whatever
    their ``status``.
    """

    sign: int
    apex_count: int
    config: HingeBackreactionConfig
    carroll_limit: StationaryHingeSolution
    carroll_schlafli_residual: float
    controlled_points: tuple[CarrollContractionPoint, ...]
    fitted_deficit_slope: float
    fitted_rim_slope: float
    fitted_action_slope: float
    fitted_focusing_margin_slope: float
    naive_points: tuple[CarrollContractionPoint, ...]
    fitted_naive_deficit_slope: float
    fitted_naive_hessian_slope: float
    naive_failed_count: int
    evidence: EvidenceTier = EvidenceTier.MODEL


def scan_carroll_backreaction_contraction(
    complex_data: HingeStarComplex | None = None,
    *,
    speeds: Sequence[float] = (2.0, 4.0, 8.0, 16.0, 32.0),
    sign: int = -1,
    config: HingeBackreactionConfig | None = None,
) -> CarrollContractionStudy:
    """Measure controlled ``O(c^-2)`` convergence to the intrinsic ``kappa = 0`` Carroll solution.

    Compares the controlled rescaled limit (``G_C = G / sqrt(|kappa|)`` and
    ``lambda_C = lambda_foc * sqrt(|kappa|)`` fixed) against the naive unrescaled
    limit (fixed ``G, lambda_foc``) across ``kappa = sign / c^2``.
    """

    if sign not in (-1, 1):
        raise ValueError("sign must be -1 (Lorentzian -> Carroll) or +1 (Euclidean -> Carroll)")
    speed_vals = [float(c) for c in speeds]
    if any(not np.isfinite(c) or c <= 0.0 for c in speed_vals) or len(set(speed_vals)) < 2:
        raise ValueError("speeds must contain at least two distinct finite positive values")
    carrier = HingeStarComplex(apex_count=3) if complex_data is None else complex_data
    cfg = HingeBackreactionConfig() if config is None else replace(config, scaling_mode="carroll")
    naive_cfg = replace(cfg, scaling_mode="naive")

    limit_sol = solve_stationary_hinge_star(carrier, kappa=0.0, config=cfg)
    sch_rep = carroll_schlafli_variation(limit_sol.evaluation.star.simplices[0], fd_step=0.0)

    eps0 = limit_sol.evaluation.star.deficit
    rim0 = np.asarray(limit_sol.evaluation.star.rim_edge_squares, dtype=float)
    s0 = limit_sol.evaluation.total_action
    m0 = limit_sol.evaluation.focusing_margin

    ctrl_pts: list[CarrollContractionPoint] = []
    naive_pts: list[CarrollContractionPoint] = []
    naive_failed = 0
    for c_val in speed_vals:
        k_val = float(sign) / (c_val * c_val)
        sol = solve_stationary_hinge_star(carrier, kappa=k_val, config=cfg)
        ev = sol.evaluation
        ctrl_pts.append(
            CarrollContractionPoint(
                speed=c_val,
                kappa=k_val,
                deficit=ev.star.deficit,
                deficit_residual=float(abs(ev.star.deficit - eps0)),
                rim_edge_residual=float(np.linalg.norm(np.asarray(ev.star.rim_edge_squares) - rim0)),
                action_value=ev.total_action,
                action_residual=float(abs(ev.total_action - s0)),
                focusing_margin=ev.focusing_margin,
                focusing_margin_residual=float(abs(ev.focusing_margin - m0)),
                min_hessian_eigenvalue=float(sol.hessian_eigenvalues[0]),
                gradient_norm=ev.gradient_norm,
                admissible=ev.focusing.admissible,
                converged=sol.converged,
                status="converged" if sol.converged else "not-converged",
            )
        )

        try:
            nsol = solve_stationary_hinge_star(carrier, kappa=k_val, config=naive_cfg)
        except ValueError as exc:
            naive_failed += 1
            naive_pts.append(
                CarrollContractionPoint(
                    speed=c_val,
                    kappa=k_val,
                    deficit=float("nan"),
                    deficit_residual=float("nan"),
                    rim_edge_residual=float("nan"),
                    action_value=float("nan"),
                    action_residual=float("nan"),
                    focusing_margin=float("nan"),
                    focusing_margin_residual=float("nan"),
                    min_hessian_eigenvalue=float("nan"),
                    gradient_norm=float("nan"),
                    admissible=False,
                    converged=False,
                    status="unstable-naive-limit" if isinstance(exc, HingeDomainError) else "solver-error",
                    failure_reason=str(exc),
                )
            )
        else:
            nev = nsol.evaluation
            naive_pts.append(
                CarrollContractionPoint(
                    speed=c_val,
                    kappa=k_val,
                    deficit=nev.star.deficit,
                    deficit_residual=float(abs(nev.star.deficit - eps0)),
                    rim_edge_residual=float(np.linalg.norm(np.asarray(nev.star.rim_edge_squares) - rim0)),
                    action_value=nev.total_action,
                    action_residual=float(abs(nev.total_action - s0)),
                    focusing_margin=nev.focusing_margin,
                    focusing_margin_residual=float(abs(nev.focusing_margin - m0)),
                    min_hessian_eigenvalue=float(nsol.hessian_eigenvalues[0]),
                    gradient_norm=nev.gradient_norm,
                    admissible=nev.focusing.admissible,
                    converged=nsol.converged,
                    status="converged" if nsol.converged else "not-converged",
                )
            )

    log_c = np.log(speed_vals)

    def _fit(xs: np.ndarray, vals: list[float]) -> float:
        if len(vals) < 2 or any(not np.isfinite(v) or v <= 1e-14 for v in vals):
            return float("nan")
        return float(np.polyfit(xs, np.log(vals), 1)[0])

    # Use tail speeds (c >= 4 when available) for asymptotic naive O(1/c) slope when all naive points converge
    active_boson = cfg.matter_coupling > 0.0 and cfg.include_boson
    def _usable(p: CarrollContractionPoint) -> bool:
        return p.converged and (p.admissible or not active_boson)

    controlled_valid = limit_sol.converged and (limit_sol.evaluation.focusing.admissible or not active_boson) and all(
        _usable(p) for p in ctrl_pts
    )
    naive_valid = all(_usable(p) for p in naive_pts)
    conv_naive = [p for p in naive_pts if _usable(p)]
    tail_naive = [p for p in conv_naive if p.speed >= 4.0] if len([p for p in conv_naive if p.speed >= 4.0]) >= 2 else conv_naive
    naive_def_slope = (
        _fit(np.log([p.speed for p in tail_naive]), [abs(p.deficit) for p in tail_naive])
        if naive_valid and cfg.boundary_reference_deficit == 0.0 and len(tail_naive) >= 2
        else float("nan")
    )
    naive_hess_slope = (
        _fit(np.log([p.speed for p in tail_naive]), [p.min_hessian_eigenvalue for p in tail_naive])
        if naive_valid and len(tail_naive) >= 2
        else float("nan")
    )

    return CarrollContractionStudy(
        sign=sign,
        apex_count=carrier.apex_count,
        config=cfg,
        carroll_limit=limit_sol,
        carroll_schlafli_residual=sch_rep.relative_analytic_residual,
        controlled_points=tuple(ctrl_pts),
        fitted_deficit_slope=_fit(log_c, [p.deficit_residual for p in ctrl_pts]) if controlled_valid else float("nan"),
        fitted_rim_slope=_fit(log_c, [p.rim_edge_residual for p in ctrl_pts]) if controlled_valid else float("nan"),
        fitted_action_slope=_fit(log_c, [p.action_residual for p in ctrl_pts]) if controlled_valid else float("nan"),
        fitted_focusing_margin_slope=_fit(log_c, [p.focusing_margin_residual for p in ctrl_pts]) if controlled_valid else float("nan"),
        naive_points=tuple(naive_pts),
        fitted_naive_deficit_slope=naive_def_slope,
        fitted_naive_hessian_slope=naive_hess_slope,
        naive_failed_count=naive_failed,
    )
