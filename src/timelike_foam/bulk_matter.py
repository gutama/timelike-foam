"""Gauge-covariant bulk matter operators and effective actions across three geometries.

Provides fermion (``"symmetric_hopping"`` and ``"simplicial_dirac"``) and
``H(N)``-metric focusing boson operators on arbitrary valid finite 4D simplicial
complexes across Euclidean (``kappa > 0``), Lorentzian (``kappa < 0``), and
intrinsic clocked Carroll (``kappa = 0``) geometries.

Both fermion discretizations transform by block similarity ``D' = G D G^{-1}``
and the boson focusing operator ``F = Delta - K`` transforms by congruence
``F' = G^{-dagger} F G^{-1}`` under local ``Spin(4)`` and ``Spin^+(1,3)`` gauge
transformations (boosts included). Since ``det(g_i) = 1`` for every element of
``Spin(4)`` and ``Spin^+(1,3)``, both ``fermion_action = -ln |det D|`` and
``boson_action = +ln det F`` are strictly gauge invariant, as is the whitened
spectrum ``eigvalsh(L^{-1} F L^{-dagger})`` of ``Delta = L L^dagger``.

Note on boundary subtraction:
    ``evaluate_complex_matter`` uses the flat-subtracted Hartle-Sorkin action
    ``BulkComplexGeometry.action``, whereas ``bulk_regge.evaluate_bulk_matter``
    uses ``unsubtracted_action``. Because the outer boundary flat reference term
    depends only on fixed boundary edge lengths, differences in ``total_action``
    between configurations and the interior effective gradient match
    ``bulk_regge`` identically at ``kappa = +1`` on ``1-to-5``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import pi, sqrt
from typing import Literal

import numpy as np

from .bulk_connection import ComplexSpinConnection, build_complex_spin_connection
from .bulk_geometry import (
    BulkComplexGeometry,
    CarrollBulkGeometry,
    evaluate_carroll_bulk_regge,
    evaluate_complex_regge,
)
from .bulk_regge import BulkDomainError
from .conventions import EvidenceTier, SpacetimeSignature
from .curvature import clifford_slash
from .focusing import covariant_laplacian, focusing_analysis, vertex_potential
from .simplicial_complex import SimplicialFourComplex
from .spacetime_four_simplex import SpacetimeFourSimplex

__all__ = [
    "BulkDomainError",
    "ComplexMatterConfig",
    "ComplexMatterEvaluation",
    "build_complex_matter_operators",
    "carroll_effective_gradient",
    "complex_effective_gradient",
    "evaluate_carroll_bulk_matter",
    "evaluate_complex_matter",
]


def _validate_finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real scalar, not bool")
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return scalar


@dataclass(frozen=True)
class ComplexMatterConfig:
    """Configuration for bulk gauge-covariant fermion and focusing-boson matter."""

    newton_constant: float = 0.005
    matter_weight: float = 0.01
    mass: float = 3.0
    hopping: float = 0.25
    focusing_coupling: float = 0.5
    fermion_discretization: Literal["symmetric_hopping", "simplicial_dirac"] = "symmetric_hopping"
    scaling_mode: Literal["unscaled", "carroll", "naive"] = "unscaled"
    include_fermion: bool = True
    include_boson: bool = True

    def __post_init__(self) -> None:
        g_val = _validate_finite_scalar(self.newton_constant, "newton_constant")
        w_matter = _validate_finite_scalar(self.matter_weight, "matter_weight")
        m_val = _validate_finite_scalar(self.mass, "mass")
        hop_val = _validate_finite_scalar(self.hopping, "hopping")
        lam_val = _validate_finite_scalar(self.focusing_coupling, "focusing_coupling")

        if g_val <= 0.0:
            raise ValueError("newton_constant must be strictly positive")
        if w_matter < 0.0 or hop_val < 0.0 or lam_val < 0.0:
            raise ValueError("matter_weight, hopping, and focusing_coupling must be nonnegative")
        if m_val <= 0.0:
            raise ValueError("mass must be strictly positive")
        if self.fermion_discretization not in ("symmetric_hopping", "simplicial_dirac"):
            raise ValueError(
                "fermion_discretization must be 'symmetric_hopping' or 'simplicial_dirac'"
            )
        if self.scaling_mode not in ("unscaled", "carroll", "naive"):
            raise ValueError("scaling_mode must be 'unscaled', 'carroll', or 'naive'")
        if (
            self.fermion_discretization == "symmetric_hopping"
            and w_matter > 0.0
            and self.include_fermion
            and m_val <= 4.0 * hop_val
        ):
            raise ValueError(
                "require mass > 4.0 * hopping for symmetric_hopping fermion discretization"
            )


@dataclass(frozen=True)
class ComplexMatterEvaluation:
    """Evaluated geometry, spin connection, matter operators, and effective action."""

    geometry: BulkComplexGeometry | CarrollBulkGeometry
    connection: ComplexSpinConnection
    dirac_matrix: np.ndarray
    focusing_matrix: np.ndarray
    fermion_action: float
    boson_action: float
    focusing_eigenvalues: np.ndarray
    normalized_focusing_eigenvalues: np.ndarray
    focusing_min_eigenvalue: float
    normalized_min_eigenvalue: float
    gravitational_action: float
    total_action: float
    evidence: EvidenceTier = EvidenceTier.MODEL


def _validate_links(
    complex_data: SimplicialFourComplex,
    links: Mapping[tuple[int, int], np.ndarray],
) -> dict[tuple[int, int], np.ndarray]:
    eye4 = np.eye(4, dtype=complex)
    validated: dict[tuple[int, int], np.ndarray] = {}
    for i, j in complex_data.dual_edges:
        if (i, j) not in links or (j, i) not in links:
            raise BulkDomainError(f"missing spin link for dual edge ({i}, {j})")
        u_ij = np.asarray(links[(i, j)], dtype=complex)
        u_ji = np.asarray(links[(j, i)], dtype=complex)
        if u_ij.shape != (4, 4) or u_ji.shape != (4, 4):
            raise BulkDomainError(f"spin links for ({i}, {j}) must have shape (4, 4)")
        if not np.all(np.isfinite(u_ij)) or not np.all(np.isfinite(u_ji)):
            raise BulkDomainError(f"spin links for ({i}, {j}) contain non-finite entries")
        scale = max(1.0, float(np.linalg.norm(u_ij)) * float(np.linalg.norm(u_ji)))
        tol = 1e-8 * scale
        if (
            float(np.linalg.norm(u_ij @ u_ji - eye4)) > tol
            or float(np.linalg.norm(u_ji @ u_ij - eye4)) > tol
        ):
            raise BulkDomainError(
                f"spin link pair ({i}, {j}) / ({j}, {i}) violates U_ji == inv(U_ij)"
            )
        validated[(i, j)] = u_ij
        validated[(j, i)] = u_ji
    return validated


def _validate_fiber_metrics(
    n_simplices: int,
    fiber_metrics: Sequence[np.ndarray],
) -> list[np.ndarray]:
    if len(fiber_metrics) != n_simplices:
        raise ValueError(
            f"expected {n_simplices} fiber metrics, got {len(fiber_metrics)}"
        )
    validated: list[np.ndarray] = []
    for idx, raw_metric in enumerate(fiber_metrics):
        metric = np.asarray(raw_metric, dtype=complex)
        if metric.shape != (4, 4) or not np.all(np.isfinite(metric)):
            raise BulkDomainError(f"fiber metric {idx} must be finite with shape (4, 4)")
        norm = max(1.0, float(np.linalg.norm(metric)))
        if float(np.linalg.norm(metric - metric.conj().T)) > 1e-10 * norm:
            raise BulkDomainError(f"fiber metric {idx} is not Hermitian")
        if float(np.linalg.eigvalsh(0.5 * (metric + metric.conj().T))[0]) <= 0.0:
            raise BulkDomainError(f"fiber metric {idx} is not positive definite")
        validated.append(0.5 * (metric + metric.conj().T))
    return validated


def _build_matter_components(
    complex_data: SimplicialFourComplex,
    simplices: Sequence[SpacetimeFourSimplex],
    links: Mapping[tuple[int, int], np.ndarray],
    fiber_metrics: Sequence[np.ndarray],
    shared_facet_normals: Mapping[tuple[int, int], np.ndarray],
    hinge_areas: Sequence[float] | np.ndarray,
    hinge_deficits: Sequence[float] | np.ndarray,
    *,
    kappa: float,
    config: ComplexMatterConfig,
    charge_divisor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k_val = _validate_finite_scalar(kappa, "kappa")
    divisor = _validate_finite_scalar(charge_divisor, "charge_divisor")
    if divisor <= 0.0:
        raise ValueError("charge_divisor must be strictly positive")

    n_simplices = len(complex_data.simplices)
    if len(simplices) != n_simplices:
        raise ValueError(f"expected {n_simplices} simplices, got {len(simplices)}")

    areas = np.asarray(hinge_areas, dtype=float)
    deficits = np.asarray(hinge_deficits, dtype=float)
    n_hinges = len(complex_data.interior_triangles)
    if areas.shape != (n_hinges,) or not np.all(np.isfinite(areas)):
        raise ValueError(f"hinge_areas must be finite with shape ({n_hinges},)")
    if deficits.shape != (n_hinges,) or not np.all(np.isfinite(deficits)):
        raise ValueError(f"hinge_deficits must be finite with shape ({n_hinges},)")

    validated_links = _validate_links(complex_data, links)
    validated_metrics = _validate_fiber_metrics(n_simplices, fiber_metrics)

    dim = 4 * n_simplices
    dirac: np.ndarray
    if config.fermion_discretization == "symmetric_hopping":
        adjacency = np.zeros((dim, dim), dtype=complex)
        for i, j in complex_data.dual_edges:
            adjacency[4 * i : 4 * i + 4, 4 * j : 4 * j + 4] = validated_links[(i, j)]
            adjacency[4 * j : 4 * j + 4, 4 * i : 4 * i + 4] = validated_links[(j, i)]
        dirac = 1j * (config.mass * np.eye(dim, dtype=complex) + config.hopping * adjacency)
    else:
        sig = (
            SpacetimeSignature.LORENTZIAN_PLUS_MINUS
            if k_val < 0.0
            else SpacetimeSignature.EUCLIDEAN
        )
        dirac = np.eye(dim, dtype=complex) * float(config.mass)
        for i, j in complex_data.dual_edges:
            if (i, j) not in shared_facet_normals or (j, i) not in shared_facet_normals:
                raise BulkDomainError(
                    f"missing shared facet normals for dual edge ({i}, {j})"
                )
            n_ij = np.asarray(shared_facet_normals[(i, j)], dtype=float)
            n_ji = np.asarray(shared_facet_normals[(j, i)], dtype=float)
            if (
                n_ij.shape != (4,)
                or n_ji.shape != (4,)
                or not np.all(np.isfinite(n_ij))
                or not np.all(np.isfinite(n_ji))
            ):
                raise BulkDomainError(
                    f"shared facet normals for ({i}, {j}) must be finite length-4 vectors"
                )
            s_ij = clifford_slash([float(x) for x in n_ij], sig)
            s_ji = clifford_slash([float(x) for x in n_ji], sig)
            dirac[4 * i : 4 * i + 4, 4 * j : 4 * j + 4] = config.hopping * (
                s_ij @ validated_links[(i, j)]
            )
            dirac[4 * j : 4 * j + 4, 4 * i : 4 * i + 4] = config.hopping * (
                s_ji @ validated_links[(j, i)]
            )

    vertices = tuple(range(n_simplices))
    edge_links = [validated_links[edge] for edge in complex_data.dual_edges]
    laplacian = covariant_laplacian(
        vertices,
        complex_data.dual_edges,
        edge_links,
        config.mass,
        fiber_metrics=validated_metrics,
        convention="symmetric",
    )

    raw_charges = np.zeros(n_simplices, dtype=float)
    for h, area, eps in zip(
        complex_data.interior_triangles, areas, deficits, strict=True
    ):
        incident = complex_data.hinge_to_simplices[h]
        share = float(area * eps) / float(len(incident))
        for s_idx in incident:
            raw_charges[s_idx] += share

    vertex_curvatures = [
        config.focusing_coupling * float(c) / divisor for c in raw_charges
    ]
    potential = vertex_potential(validated_metrics, vertex_curvatures)
    potential = 0.5 * (potential + potential.conj().T)
    focusing = laplacian - potential
    focusing = 0.5 * (focusing + focusing.conj().T)
    return dirac, laplacian, potential, focusing


def build_complex_matter_operators(
    complex_data: SimplicialFourComplex,
    simplices: Sequence[SpacetimeFourSimplex],
    links: Mapping[tuple[int, int], np.ndarray],
    fiber_metrics: Sequence[np.ndarray],
    shared_facet_normals: Mapping[tuple[int, int], np.ndarray],
    hinge_areas: Sequence[float] | np.ndarray,
    hinge_deficits: Sequence[float] | np.ndarray,
    *,
    kappa: float,
    config: ComplexMatterConfig,
    charge_divisor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build gauge-covariant Dirac ``D`` and ``H(N)``-metric focusing operator ``F``."""
    dirac, _, _, focusing = _build_matter_components(
        complex_data,
        simplices,
        links,
        fiber_metrics,
        shared_facet_normals,
        hinge_areas,
        hinge_deficits,
        kappa=kappa,
        config=config,
        charge_divisor=charge_divisor,
    )
    return dirac, focusing


def _finalize_matter_evaluation(
    geometry: BulkComplexGeometry | CarrollBulkGeometry,
    connection: ComplexSpinConnection,
    dirac: np.ndarray,
    laplacian: np.ndarray,
    potential: np.ndarray,
    focusing: np.ndarray,
    gravitational_action: float,
    config: ComplexMatterConfig,
) -> ComplexMatterEvaluation:
    focusing_eigs = np.linalg.eigvalsh(focusing)
    norm_eigs = focusing_analysis(laplacian, potential).eigenvalues
    f_min = float(focusing_eigs[0])
    n_min = float(norm_eigs[0])

    # Keep operator/spectrum diagnostics for vacuum evaluations, but do not
    # require a log determinant of an inactive sector (0 * log(0) is undefined).
    active_boson = config.matter_weight > 0.0 and config.include_boson
    active_fermion = config.matter_weight > 0.0 and config.include_fermion
    if active_boson and f_min <= 1e-10 * float(focusing_eigs[-1]):
        raise BulkDomainError("focusing matrix is not positive definite")

    if active_fermion:
        sv = np.linalg.svd(dirac, compute_uv=False)
        if float(sv[0]) == 0.0 or float(sv[-1]) <= 1e-10 * float(sv[0]):
            raise BulkDomainError("Dirac operator is singular or unresolved")
        fermion_action = -float(np.linalg.slogdet(dirac)[1])
    else:
        fermion_action = 0.0

    boson_action = (
        float(np.sum(np.log(focusing_eigs))) if active_boson else 0.0
    )
    total_action = float(
        gravitational_action + config.matter_weight * (fermion_action + boson_action)
    )
    return ComplexMatterEvaluation(
        geometry=geometry,
        connection=connection,
        dirac_matrix=dirac,
        focusing_matrix=focusing,
        fermion_action=fermion_action,
        boson_action=boson_action,
        focusing_eigenvalues=focusing_eigs,
        normalized_focusing_eigenvalues=norm_eigs,
        focusing_min_eigenvalue=f_min,
        normalized_min_eigenvalue=n_min,
        gravitational_action=float(gravitational_action),
        total_action=total_action,
    )


def evaluate_complex_matter(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    interior_edge_squares: Sequence[float] | np.ndarray | None = None,
    config: ComplexMatterConfig = ComplexMatterConfig(),
    *,
    kappa: float = 1.0,
    is_carroll_q: bool = False,
) -> ComplexMatterEvaluation:
    """Evaluate geometry, spin connection, and matter effective action for ``kappa != 0``."""
    k_val = _validate_finite_scalar(kappa, "kappa")
    if k_val == 0.0:
        raise ValueError(
            "evaluate_complex_matter requires nonzero kappa (use evaluate_carroll_bulk_matter for kappa == 0)"
        )

    geometry = evaluate_complex_regge(
        complex_data,
        reference_coords,
        interior_edge_squares,
        kappa=k_val,
        newton_constant=config.newton_constant,
        is_carroll_q=is_carroll_q,
    )
    connection = build_complex_spin_connection(geometry)

    if config.scaling_mode == "carroll":
        sk = sqrt(abs(k_val))
        grav_action = float(
            geometry.raw_hs_action
            / (8.0 * pi * config.newton_constant * k_val * sk)
        )
        charge_divisor = sk
    else:
        grav_action = float(geometry.action)
        charge_divisor = 1.0

    dirac, laplacian, potential, focusing = _build_matter_components(
        complex_data,
        geometry.simplices,
        connection.links,
        connection.fiber_metrics,
        connection.shared_facet_normals,
        geometry.hinge_areas,
        geometry.hinge_deficits,
        kappa=k_val,
        config=config,
        charge_divisor=charge_divisor,
    )
    return _finalize_matter_evaluation(
        geometry,
        connection,
        dirac,
        laplacian,
        potential,
        focusing,
        grav_action,
        config,
    )


def evaluate_carroll_bulk_matter(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    interior_q: Sequence[float] | np.ndarray | None = None,
    config: ComplexMatterConfig = ComplexMatterConfig(scaling_mode="carroll"),
) -> ComplexMatterEvaluation:
    """Evaluate intrinsic ``kappa = 0`` clocked Carroll bulk geometry and matter action."""
    geometry = evaluate_carroll_bulk_regge(
        complex_data,
        reference_coords,
        interior_q,
        newton_constant=config.newton_constant,
    )
    connection = build_complex_spin_connection(geometry)
    dirac, laplacian, potential, focusing = _build_matter_components(
        complex_data,
        geometry.simplices,
        connection.links,
        connection.fiber_metrics,
        connection.shared_facet_normals,
        geometry.hinge_spatial_areas,
        geometry.hinge_carroll_deficits,
        kappa=0.0,
        config=config,
        charge_divisor=1.0,
    )
    return _finalize_matter_evaluation(
        geometry,
        connection,
        dirac,
        laplacian,
        potential,
        focusing,
        float(geometry.action),
        config,
    )


def complex_effective_gradient(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    interior_edge_squares: Sequence[float] | np.ndarray | None = None,
    config: ComplexMatterConfig = ComplexMatterConfig(),
    *,
    kappa: float = 1.0,
    step: float = 1e-6,
    is_carroll_q: bool = False,
) -> np.ndarray:
    """Exact Schlafli gravitational gradient plus centered matter-action differences.

    With ``is_carroll_q=True`` the variables are the interior clock squares
    ``q`` (``s = s_spatial - kappa q``), every evaluation uses the
    cancellation-free clock-sector reconstruction, ``step`` is a step in ``q``,
    and the result is ``dS/dq = -kappa dS/ds``. Prefer it at small ``|kappa|``:
    differencing formed edge squares there differences the ``O(c^2)``
    round-off of the ``s_spatial - kappa q`` sum.
    """
    k_val = _validate_finite_scalar(kappa, "kappa")
    if k_val == 0.0:
        raise ValueError(
            "complex_effective_gradient requires nonzero kappa (use carroll_effective_gradient for kappa == 0)"
        )
    fd_step = _validate_finite_scalar(step, "step")
    if fd_step <= 0.0:
        raise ValueError("step must be finite and positive")

    coords = complex_data.coords_array(reference_coords)
    n_int = len(complex_data.interior_edges)
    name = "interior clock squares q" if is_carroll_q else "interior_edge_squares"
    if interior_edge_squares is None:
        x_arr = (
            complex_data.flat_clock_squares(coords)
            if is_carroll_q
            else complex_data.flat_interior_edge_squares(coords, k_val)
        )
    else:
        x_arr = np.asarray(interior_edge_squares, dtype=float).copy()
        if x_arr.shape != (n_int,) or not np.all(np.isfinite(x_arr)):
            raise ValueError(f"{name} must be a finite length-{n_int} array")

    base_geom = evaluate_complex_regge(
        complex_data,
        coords,
        x_arr,
        kappa=k_val,
        newton_constant=config.newton_constant,
        is_carroll_q=is_carroll_q,
    )
    if config.scaling_mode == "carroll":
        grad = -base_geom.gradient / (k_val * sqrt(abs(k_val)))
    else:
        grad = base_geom.gradient.copy()
    if is_carroll_q:
        grad = -k_val * grad

    if config.matter_weight == 0.0 or (
        not config.include_fermion and not config.include_boson
    ):
        return grad

    for idx, unit_vec in enumerate(np.eye(n_int, dtype=float)):
        plus = evaluate_complex_matter(
            complex_data,
            coords,
            x_arr + fd_step * unit_vec,
            config,
            kappa=k_val,
            is_carroll_q=is_carroll_q,
        )
        minus = evaluate_complex_matter(
            complex_data,
            coords,
            x_arr - fd_step * unit_vec,
            config,
            kappa=k_val,
            is_carroll_q=is_carroll_q,
        )
        grad[idx] += (
            config.matter_weight
            * (
                (plus.fermion_action - minus.fermion_action)
                + (plus.boson_action - minus.boson_action)
            )
            / (2.0 * fd_step)
        )
    return grad


def carroll_effective_gradient(
    complex_data: SimplicialFourComplex,
    reference_coords: Sequence[Sequence[float]] | np.ndarray,
    interior_q: Sequence[float] | np.ndarray | None = None,
    config: ComplexMatterConfig = ComplexMatterConfig(scaling_mode="carroll"),
    *,
    step: float = 1e-5,
) -> np.ndarray:
    """Exact Carroll Regge gradient plus centered matter-action differences w.r.t. ``q``."""
    fd_step = _validate_finite_scalar(step, "step")
    if fd_step <= 0.0:
        raise ValueError("step must be finite and positive")

    coords = complex_data.coords_array(reference_coords)
    n_int = len(complex_data.interior_edges)
    if interior_q is None:
        q_arr = complex_data.flat_clock_squares(coords)
    else:
        q_arr = np.asarray(interior_q, dtype=float).copy()
        if q_arr.shape != (n_int,) or not np.all(np.isfinite(q_arr)):
            raise ValueError(f"interior_q must be a finite length-{n_int} array")

    base_geom = evaluate_carroll_bulk_regge(
        complex_data,
        coords,
        q_arr,
        newton_constant=config.newton_constant,
    )
    grad = base_geom.gradient.copy()

    if config.matter_weight == 0.0 or (
        not config.include_fermion and not config.include_boson
    ):
        return grad

    for idx, unit_vec in enumerate(np.eye(n_int, dtype=float)):
        plus = evaluate_carroll_bulk_matter(
            complex_data, coords, q_arr + fd_step * unit_vec, config
        )
        minus = evaluate_carroll_bulk_matter(
            complex_data, coords, q_arr - fd_step * unit_vec, config
        )
        grad[idx] += (
            config.matter_weight
            * (
                (plus.fermion_action - minus.fermion_action)
                + (plus.boson_action - minus.boson_action)
            )
            / (2.0 * fd_step)
        )
    return grad
