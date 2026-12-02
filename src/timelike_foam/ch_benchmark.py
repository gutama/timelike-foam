"""Independent full-coefficient benchmarks for mixed-causal CH vertices.

This module evaluates the gauge-fixed coherent Conrady--Hnybida four-simplex
integral directly.  It is deliberately independent of the K5 node-tensor
contraction in :mod:`timelike_foam.ch`: four regulated ``SL(2,C)`` variables
and all ten ``CP1`` face spinors are integrated here.  Independently scrambled
nested QMC is compared with a pseudorandom-group/product-``CP1`` path.  A direct
44-dimensional importance-Sobol estimator is also exposed as a variance stress
test, but is not used to overstate the precision of the primary comparison.

The reference family is a nondegenerate Lorentzian four-simplex with one
timelike and four spacelike boundary tetrahedra and ten spacelike triangles.
Its area ratios are exactly ``1:2:3``, so all face labels are valid integer
spins while geometric closure is retained.  It contains six achronal and four
heterochronal interfaces.  Parachronal (timelike-triangle) coefficients require
distributional continuous-series states and are not silently folded into this
benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from importlib import resources
from itertools import combinations, permutations
from math import log2
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .conventions import EvidenceTier, FaceCausalType
from .lorentz import PAULI
from .reconstruction import MINKOWSKI_METRIC, LorentzianSimplex
from .recoupling import K5_EDGES, K5_NODE_EDGES, K5_NODES

CH_CRITICAL_REFERENCE_REPOSITORY = (
    "https://github.com/dqu2017/Real-and-Complex-Critical-Points"
)
CH_CRITICAL_REFERENCE_COMMIT = "23c164390abface10394cca5a8eb9b6f3a1f3056"
CH_COHERENT_FORMULA_REFERENCE = "https://arxiv.org/abs/2106.15635v4"
CH_FINITE_VERTEX_REFERENCE = "https://arxiv.org/abs/2110.01091"
CH_REFERENCE_ARCHIVE_SHA256 = (
    "87c2bb6f824fa132e73b12ee7f6f759c0187a3d7e16e2fc178184e38169b38c1"
)

_SIGMA3 = np.diag([1.0, -1.0]).astype(complex)
_IDENTITY2 = np.eye(2, dtype=complex)
_KAK_COORDINATES = 6


class CHTetrahedronType(str, Enum):
    SPACELIKE = "spacelike"
    TIMELIKE = "timelike"


class CHInterfaceType(str, Enum):
    ACHRONAL = "achronal"
    HETEROCHRONAL = "heterochronal"
    ORTHOCHRONAL = "orthochronal"
    PARACHRONAL = "parachronal"


def _is_half_integer(value: float, tolerance: float = 1e-12) -> bool:
    return value >= 0.0 and abs(2.0 * value - round(2.0 * value)) <= tolerance


@dataclass(frozen=True)
class CHCoherentEndpoint:
    node: int
    tetrahedron_type: CHTetrahedronType
    spin: float
    spinor: np.ndarray
    sheet: int | None = None

    def __post_init__(self) -> None:
        if self.node not in K5_NODES:
            raise ValueError("a CH endpoint node must belong to K5")
        if not _is_half_integer(self.spin) or self.spin <= 0.0:
            raise ValueError("CH coherent spins must be positive half-integers")
        spinor = np.array(self.spinor, dtype=complex, copy=True)
        if spinor.shape != (2,):
            raise ValueError("a CH boundary spinor must have shape (2,)")
        if self.tetrahedron_type is CHTetrahedronType.SPACELIKE:
            if self.sheet is not None:
                raise ValueError("an SU(2) endpoint does not carry an SU(1,1) sheet")
            norm = float(np.vdot(spinor, spinor).real)
            if abs(norm - 1.0) > 1e-10:
                raise ValueError("an SU(2) boundary spinor must have unit norm")
        else:
            if self.sheet not in (-1, 1):
                raise ValueError("an SU(1,1) discrete endpoint needs sheet +/-1")
            norm = float(np.vdot(spinor, _SIGMA3 @ spinor).real)
            if abs(norm - self.sheet) > 1e-10:
                raise ValueError("an SU(1,1) spinor must be normalized to its sheet")
            if self.spin <= 0.5:
                raise ValueError("the normalized discrete coherent state needs k>1/2")
        spinor.setflags(write=False)
        object.__setattr__(self, "spinor", spinor)


@dataclass(frozen=True)
class CHCoherentFace:
    edge: tuple[int, int]
    causal_type: FaceCausalType
    left: CHCoherentEndpoint
    right: CHCoherentEndpoint

    def __post_init__(self) -> None:
        if self.edge not in K5_EDGES:
            raise ValueError("a CH coherent face must be a canonical K5 edge")
        if (self.left.node, self.right.node) != self.edge:
            raise ValueError("face endpoints must follow the canonical edge order")
        if abs(self.left.spin - self.right.spin) > 1e-12:
            raise ValueError("the two endpoint labels of a face must agree")
        if self.causal_type is FaceCausalType.TIMELIKE:
            if (
                self.left.tetrahedron_type is CHTetrahedronType.SPACELIKE
                or self.right.tetrahedron_type is CHTetrahedronType.SPACELIKE
            ):
                raise ValueError("a timelike face requires two timelike tetrahedra")
            raise NotImplementedError(
                "parachronal faces require continuous-series endpoint states"
            )

    @property
    def interface_type(self) -> CHInterfaceType:
        left = self.left.tetrahedron_type
        right = self.right.tetrahedron_type
        if self.causal_type is FaceCausalType.TIMELIKE:
            return CHInterfaceType.PARACHRONAL
        if left is CHTetrahedronType.SPACELIKE and right is CHTetrahedronType.SPACELIKE:
            return CHInterfaceType.ACHRONAL
        if left is CHTetrahedronType.TIMELIKE and right is CHTetrahedronType.TIMELIKE:
            return CHInterfaceType.ORTHOCHRONAL
        return CHInterfaceType.HETEROCHRONAL


@dataclass(frozen=True)
class CHMixedCausalBoundary:
    gamma: float
    node_types: tuple[
        CHTetrahedronType,
        CHTetrahedronType,
        CHTetrahedronType,
        CHTetrahedronType,
        CHTetrahedronType,
    ]
    faces: tuple[
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
        CHCoherentFace,
    ]
    channel: int
    geometry_coordinates: tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]
    area_unit: float
    four_volume: float
    name: str = "geometric-one-timelike-four-spacelike-four-simplex"
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def __post_init__(self) -> None:
        if self.gamma <= 0.0:
            raise ValueError("the benchmark uses gamma>0")
        if len(self.node_types) != len(K5_NODES):
            raise ValueError("a CH four-simplex boundary needs five node types")
        if tuple(face.edge for face in self.faces) != K5_EDGES:
            raise ValueError("CH coherent faces must follow canonical K5 edge order")
        if set(self.node_types) != {
            CHTetrahedronType.SPACELIKE,
            CHTetrahedronType.TIMELIKE,
        }:
            raise ValueError("a mixed-causal boundary needs both tetrahedron types")
        if self.area_unit <= 0.0 or self.four_volume <= 0.0:
            raise ValueError("geometric scale and four-volume must be positive")
        coordinates = np.asarray(self.geometry_coordinates, dtype=float)
        if coordinates.shape != (5, 4):
            raise ValueError("reference geometry must contain five Minkowski points")
        simplex = LorentzianSimplex(K5_NODES, coordinates)
        if not np.isclose(
            simplex.four_volume, self.four_volume, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("stored four-volume disagrees with the embedded simplex")
        for node, tetrahedron_type in enumerate(self.node_types):
            facet = tuple(label for label in K5_NODES if label != node)
            causal_character = simplex.facet_causal_character(facet)
            if causal_character != tetrahedron_type.value:
                raise ValueError("node causal type disagrees with the embedded facet")
        for face in self.faces:
            if face.left.tetrahedron_type is not self.node_types[face.left.node]:
                raise ValueError("left endpoint causal type disagrees with its node")
            if face.right.tetrahedron_type is not self.node_types[face.right.node]:
                raise ValueError("right endpoint causal type disagrees with its node")
            triangle = tuple(label for label in K5_NODES if label not in face.edge)
            geometry = simplex.triangle(triangle)
            if geometry.causal_type is not face.causal_type:
                raise ValueError("face causal type disagrees with its triangle")
            if not np.isclose(
                geometry.area / self.area_unit,
                face.left.spin,
                rtol=1e-10,
                atol=1e-10,
            ):
                raise ValueError("face spin disagrees with the geometric area scale")

    @property
    def interface_counts(self) -> dict[CHInterfaceType, int]:
        return {
            interface: sum(face.interface_type is interface for face in self.faces)
            for interface in CHInterfaceType
        }

    @property
    def spins(self) -> dict[tuple[int, int], float]:
        return {face.edge: face.left.spin for face in self.faces}

    @property
    def simplex(self) -> LorentzianSimplex:
        return LorentzianSimplex(K5_NODES, np.asarray(self.geometry_coordinates))


@dataclass(frozen=True)
class CHIntegrationRegulator:
    rapidity_cutoff: float = 1.0
    pole_epsilon: float = 1e-12
    gauge_fixed_node: int = 0
    haar_convention: str = "normalized-SU2x(SU2/U1)-KAK:sinh(r)^2-dr"
    cp1_convention: str = "normalized-Fubini-Study"

    def __post_init__(self) -> None:
        if self.rapidity_cutoff <= 0.0:
            raise ValueError("rapidity cutoff must be positive")
        if self.pole_epsilon <= 0.0:
            raise ValueError("pole regulator must be positive")
        if self.gauge_fixed_node not in K5_NODES:
            raise ValueError("the gauge-fixed node must belong to K5")

    @property
    def radial_volume(self) -> float:
        cutoff = self.rapidity_cutoff
        return float((np.sinh(2.0 * cutoff) - 2.0 * cutoff) / 4.0)


@dataclass(frozen=True)
class CHComplexEstimate:
    value: complex
    standard_error: float
    statistical_error: float
    quadrature_error: float
    replica_values: tuple[complex, ...]
    samples_per_replica: int
    cp1_points: int
    method: str
    seed: int
    nonzero_fraction: float
    integrand_evaluations: int
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


@dataclass(frozen=True)
class CHCoefficientBenchmarkReport:
    boundary_name: str
    channel: int
    regulator: CHIntegrationRegulator
    qmc: CHComplexEstimate
    product: CHComplexEstimate
    absolute_difference: float
    relative_difference: float
    combined_standard_error: float
    z_score: float
    consistent: bool
    interface_counts: dict[CHInterfaceType, int]
    max_closure_residual: float
    area_quantization_residual: float
    formula_reference: str = CH_COHERENT_FORMULA_REFERENCE
    external_action_repository: str = CH_CRITICAL_REFERENCE_REPOSITORY
    external_action_commit: str = CH_CRITICAL_REFERENCE_COMMIT
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


@dataclass(frozen=True)
class CHCoefficientVectorBenchmark:
    channels: tuple[int, ...]
    reports: tuple[CHCoefficientBenchmarkReport, ...]
    qmc_coefficients: np.ndarray
    product_coefficients: np.ndarray
    max_z_score: float
    relative_shape_error: float
    all_consistent: bool
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def __post_init__(self) -> None:
        if len(self.channels) != len(self.reports):
            raise ValueError("one CH benchmark report is required per channel")
        qmc_coefficients = np.array(self.qmc_coefficients, dtype=complex, copy=True)
        product_coefficients = np.array(
            self.product_coefficients, dtype=complex, copy=True
        )
        expected = (len(self.channels),)
        if qmc_coefficients.shape != expected or product_coefficients.shape != expected:
            raise ValueError("CH coefficient vectors must match the channel count")
        qmc_coefficients.setflags(write=False)
        product_coefficients.setflags(write=False)
        object.__setattr__(self, "qmc_coefficients", qmc_coefficients)
        object.__setattr__(self, "product_coefficients", product_coefficients)


@dataclass(frozen=True)
class CHRegulatorScanPoint:
    rapidity_cutoff: float
    pole_epsilon: float
    estimate: CHComplexEstimate


@dataclass(frozen=True)
class CHRegulatorScan:
    channel: int
    gauge_fixed_node: int
    points: tuple[CHRegulatorScanPoint, ...]
    successive_differences: tuple[float, ...]
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def _su2_spinor_from_unit_vector(vector: Sequence[float]) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    vector = vector / np.linalg.norm(vector)
    theta = float(np.arccos(np.clip(vector[2], -1.0, 1.0)))
    phi = float(np.arctan2(vector[1], vector[0]))
    return np.array(
        [np.cos(theta / 2.0), np.exp(1j * phi) * np.sin(theta / 2.0)],
        dtype=complex,
    )


def _su11_spinor(sheet: int, rapidity: float, azimuth: float) -> np.ndarray:
    cosine = np.cosh(rapidity / 2.0)
    sine = np.sinh(rapidity / 2.0)
    if sheet == 1:
        return np.array([cosine, np.exp(1j * azimuth) * sine], dtype=complex)
    return np.array([np.exp(-1j * azimuth) * sine, cosine], dtype=complex)


def _local_facet_geometry(
    simplex: LorentzianSimplex,
    node: int,
) -> tuple[dict[int, np.ndarray], np.ndarray, CHTetrahedronType]:
    """Put one tetrahedral facet in an orthonormal intrinsic frame."""

    facet = tuple(label for label in K5_NODES if label != node)
    points = np.vstack([simplex.point(label) for label in facet])
    edge_matrix = (points[1:] - points[0]).T
    induced = edge_matrix.T @ MINKOWSKI_METRIC @ edge_matrix
    eigenvalues = np.linalg.eigvalsh(induced)
    if np.all(eigenvalues < -1e-11):
        # The CH SU(2) flux convention uses a positive Euclidean metric.
        coordinates = np.linalg.cholesky(-induced).T
        metric = np.eye(3)
        tetrahedron_type = CHTetrahedronType.SPACELIKE
    else:
        values, vectors = np.linalg.eigh(induced)
        positive = np.flatnonzero(values > 1e-11)
        negative = np.flatnonzero(values < -1e-11)
        if len(positive) != 1 or len(negative) != 2:
            raise ValueError("the reference facet must be non-null Lorentzian")
        order = np.concatenate((positive, negative))
        values = values[order]
        vectors = vectors[:, order]
        coordinates = np.diag(np.sqrt(np.abs(values))) @ vectors.T
        metric = np.diag([1.0, -1.0, -1.0])
        # Fix the otherwise arbitrary sign of intrinsic time against global t.
        global_time_axis = edge_matrix @ np.linalg.solve(
            coordinates, np.array([1.0, 0.0, 0.0])
        )
        if global_time_axis[0] < 0.0:
            coordinates[0] *= -1.0
        tetrahedron_type = CHTetrahedronType.TIMELIKE

    local = {facet[0]: np.zeros(3)}
    local.update(
        {label: coordinates[:, index] for index, label in enumerate(facet[1:])}
    )
    return local, metric, tetrahedron_type


def _facet_outward_normals(
    simplex: LorentzianSimplex,
    node: int,
) -> tuple[dict[int, np.ndarray], CHTetrahedronType]:
    local, metric, tetrahedron_type = _local_facet_geometry(simplex, node)
    normals: dict[int, np.ndarray] = {}
    for neighbour in K5_NODES:
        if neighbour == node:
            continue
        triangle = tuple(
            label for label in K5_NODES if label not in (node, neighbour)
        )
        points = np.vstack([local[label] for label in triangle])
        covector = np.cross(points[1] - points[0], points[2] - points[0])
        normal = np.linalg.solve(metric, covector)
        square = float(normal @ metric @ normal)
        if square <= 1e-12:
            raise ValueError("the reference triangle must be spacelike and non-null")
        normal /= np.sqrt(square)
        inward = local[neighbour] - np.mean(points, axis=0)
        if normal @ metric @ inward > 0.0:
            normal = -normal
        normals[neighbour] = normal
    return normals, tetrahedron_type


def _reference_coordinates_for_channel(channel: int) -> np.ndarray:
    sheet_channels = tuple(combinations(range(4), 2))
    if channel < 0 or channel >= len(sheet_channels):
        raise ValueError("the reference boundary has channels 0,...,5")

    # These values give a non-null Lorentzian simplex whose triangle-area
    # ratios are exactly 1:2:3.  The apex is label 0; its opposite facet is
    # timelike.  Permuting base vertices realizes all six two-future-sheet
    # assignments without changing the unlabeled geometry.
    a = 1.0 / np.sqrt(5.0)
    base = np.array(
        [
            (a, 1.0, 1.0, 0.0),
            (a, -1.0, -1.0, 0.0),
            (-a, 1.0, -1.0, 0.0),
            (-a, -1.0, 1.0, 0.0),
        ]
    )
    apex = np.array((0.0, 0.0, 0.0, np.sqrt(11.0)))
    target = sheet_channels[channel]
    for permutation in permutations(range(4)):
        coordinates = np.vstack((apex, base[list(permutation)]))
        simplex = LorentzianSimplex(K5_NODES, coordinates)
        normals, tetrahedron_type = _facet_outward_normals(simplex, 0)
        if tetrahedron_type is not CHTetrahedronType.TIMELIKE:
            continue
        future = tuple(
            index
            for index, neighbour in enumerate(K5_NODES[1:])
            if normals[neighbour][0] > 0.0
        )
        if future == target:
            return coordinates
    raise RuntimeError("failed to realize the requested geometric sheet channel")


def mixed_causal_reference_simplex(channel: int = 0) -> LorentzianSimplex:
    """Return the geometric Lorentzian four-simplex used by the benchmark."""

    return LorentzianSimplex(K5_NODES, _reference_coordinates_for_channel(channel))


def _su11_spinor_from_unit_timelike(vector: np.ndarray) -> tuple[np.ndarray, int]:
    vector = np.asarray(vector, dtype=float)
    square = float(vector @ np.diag([1.0, -1.0, -1.0]) @ vector)
    if abs(square - 1.0) > 1e-10 or abs(vector[0]) < 1.0 - 1e-10:
        raise ValueError("an SU(1,1) normal must be unit timelike")
    sheet = 1 if vector[0] > 0.0 else -1
    future = sheet * vector
    rapidity = float(np.arccosh(max(1.0, future[0])))
    azimuth = float(np.arctan2(future[2], future[1]))
    return _su11_spinor(sheet, rapidity, azimuth), sheet


def mixed_causal_reference_boundary(
    channel: int = 0,
    *,
    gamma: float = 1.2,
    base_spin: float = 1.0,
) -> CHMixedCausalBoundary:
    """Geometric K5 data with one timelike tetrahedron.

    The six channels relabel one Lorentzian simplex to realize every choice of
    two future sheets at node 0.  Areas are scaled so that the ten labels are
    ``base_spin * {1,2,3}``; the default is therefore an exactly quantized
    integer-spin boundary.  Intrinsic face normals, not hand-picked coherent
    vectors, determine every endpoint spinor.
    """

    if not _is_half_integer(base_spin) or base_spin <= 0.5:
        raise ValueError("base_spin must be a half-integer greater than 1/2")
    simplex = mixed_causal_reference_simplex(channel)
    base_triangle = simplex.triangle((2, 3, 4))
    area_unit = base_triangle.area / base_spin
    node_types_list: list[CHTetrahedronType] = []
    endpoint_data: dict[
        tuple[int, tuple[int, int]], tuple[np.ndarray, int | None]
    ] = {}
    for node in K5_NODES:
        normals, tetrahedron_type = _facet_outward_normals(simplex, node)
        node_types_list.append(tetrahedron_type)
        for edge in K5_NODE_EDGES[node]:
            neighbour = edge[1] if edge[0] == node else edge[0]
            if tetrahedron_type is CHTetrahedronType.SPACELIKE:
                endpoint_data[(node, edge)] = (
                    _su2_spinor_from_unit_vector(normals[neighbour]),
                    None,
                )
            else:
                endpoint_data[(node, edge)] = _su11_spinor_from_unit_timelike(
                    normals[neighbour]
                )
    node_types = tuple(node_types_list)

    faces = []
    for edge in K5_EDGES:
        left_node, right_node = edge
        triangle = tuple(label for label in K5_NODES if label not in edge)
        raw_spin = simplex.triangle(triangle).area / area_unit
        spin = round(2.0 * raw_spin) / 2.0
        if abs(spin - raw_spin) > 1e-10:
            raise RuntimeError("reference geometric area is not half-integer quantized")
        left_spinor, left_sheet = endpoint_data[(left_node, edge)]
        right_spinor, right_sheet = endpoint_data[(right_node, edge)]
        faces.append(
            CHCoherentFace(
                edge=edge,
                causal_type=FaceCausalType.SPACELIKE,
                left=CHCoherentEndpoint(
                    node=left_node,
                    tetrahedron_type=node_types[left_node],
                    spin=spin,
                    spinor=left_spinor,
                    sheet=left_sheet,
                ),
                right=CHCoherentEndpoint(
                    node=right_node,
                    tetrahedron_type=node_types[right_node],
                    spin=spin,
                    spinor=right_spinor,
                    sheet=right_sheet,
                ),
            )
        )
    return CHMixedCausalBoundary(
        gamma=gamma,
        node_types=node_types,  # type: ignore[arg-type]
        faces=tuple(faces),  # type: ignore[arg-type]
        channel=channel,
        geometry_coordinates=tuple(
            tuple(float(value) for value in row) for row in simplex.coordinates
        ),  # type: ignore[arg-type]
        area_unit=area_unit,
        four_volume=simplex.four_volume,
    )


def su2_closure_residual(boundary: CHMixedCausalBoundary, node: int) -> float:
    if boundary.node_types[node] is not CHTetrahedronType.SPACELIKE:
        raise ValueError("SU(2) closure requires a spacelike tetrahedron")
    normals = []
    for face in boundary.faces:
        endpoint = (
            face.left
            if face.left.node == node
            else face.right
            if face.right.node == node
            else None
        )
        if endpoint is not None:
            normals.append(
                endpoint.spin
                * np.array(
                    [
                        np.vdot(endpoint.spinor, sigma @ endpoint.spinor).real
                        for sigma in PAULI
                    ]
                )
            )
    return float(np.linalg.norm(np.sum(normals, axis=0)))


def su11_closure_residual(boundary: CHMixedCausalBoundary, node: int) -> float:
    if boundary.node_types[node] is not CHTetrahedronType.TIMELIKE:
        raise ValueError("SU(1,1) closure requires a timelike tetrahedron")
    normals = []
    for face in boundary.faces:
        endpoint = (
            face.left
            if face.left.node == node
            else face.right
            if face.right.node == node
            else None
        )
        if endpoint is None:
            continue
        first, second = endpoint.spinor
        sheet = float(endpoint.sheet)
        normals.append(
            endpoint.spin
            * sheet
            * np.array(
                [
                    abs(first) ** 2 + abs(second) ** 2,
                    2.0 * (np.conjugate(first) * second).real,
                    2.0 * (np.conjugate(first) * second).imag,
                ]
            )
        )
    return float(np.linalg.norm(np.sum(normals, axis=0)))


def max_closure_residual(boundary: CHMixedCausalBoundary) -> float:
    residuals = []
    for node, tetrahedron_type in enumerate(boundary.node_types):
        if tetrahedron_type is CHTetrahedronType.SPACELIKE:
            residuals.append(su2_closure_residual(boundary, node))
        else:
            residuals.append(su11_closure_residual(boundary, node))
    return max(residuals)


def area_quantization_residual(boundary: CHMixedCausalBoundary) -> float:
    simplex = boundary.simplex
    residuals = []
    for face in boundary.faces:
        triangle = tuple(label for label in K5_NODES if label not in face.edge)
        geometric_spin = simplex.triangle(triangle).area / boundary.area_unit
        residuals.append(abs(geometric_spin - face.left.spin))
    return max(residuals)


def boundary_invariant_residuals(
    boundary: CHMixedCausalBoundary,
) -> dict[str, float]:
    """Exact geometric and subgroup checks for benchmark boundary data."""

    spinor_normalization = 0.0
    subgroup_metric = 0.0
    subgroup_determinant = 0.0
    seen: set[tuple[int, tuple[int, int]]] = set()
    for face in boundary.faces:
        for endpoint in (face.left, face.right):
            key = (endpoint.node, face.edge)
            if key in seen:
                continue
            seen.add(key)
            matrix = _endpoint_subgroup_matrix(endpoint)
            subgroup_determinant = max(
                subgroup_determinant, abs(np.linalg.det(matrix) - 1.0)
            )
            if endpoint.tetrahedron_type is CHTetrahedronType.SPACELIKE:
                norm = np.vdot(endpoint.spinor, endpoint.spinor).real
                residual = matrix.conj().T @ matrix - _IDENTITY2
            else:
                norm = np.vdot(endpoint.spinor, _SIGMA3 @ endpoint.spinor).real
                residual = matrix.conj().T @ _SIGMA3 @ matrix - _SIGMA3
            spinor_normalization = max(
                spinor_normalization, abs(float(norm) - (endpoint.sheet or 1))
            )
            subgroup_metric = max(subgroup_metric, float(np.linalg.norm(residual)))

    simplex = boundary.simplex
    facet_pattern = tuple(
        simplex.facet_causal_character(
            tuple(label for label in K5_NODES if label != node)
        )
        for node in K5_NODES
    )
    triangle_types = {
        simplex.triangle(
            tuple(label for label in K5_NODES if label not in edge)
        ).causal_type
        for edge in K5_EDGES
    }
    return {
        "max_closure": max_closure_residual(boundary),
        "area_quantization": area_quantization_residual(boundary),
        "spinor_normalization": spinor_normalization,
        "subgroup_metric": subgroup_metric,
        "subgroup_determinant": float(subgroup_determinant),
        "causal_classification": float(
            facet_pattern
            != ("timelike", "spacelike", "spacelike", "spacelike", "spacelike")
            or triangle_types != {FaceCausalType.SPACELIKE}
        ),
    }


def _regularized_complex(value: complex, epsilon: float) -> complex:
    magnitude = abs(value)
    if magnitude >= epsilon:
        return value
    if magnitude == 0.0:
        return complex(epsilon)
    return epsilon * value / magnitude


def coherent_endpoint_value(
    endpoint: CHCoherentEndpoint,
    transformed_spinor: np.ndarray,
    gamma: float,
    pole_epsilon: float,
) -> complex:
    """CH coherent state in the homogeneous-function realization.

    This is Eq. (2.23) for SU(2) endpoints and Eq. (2.24) for discrete
    SU(1,1) endpoints in Simao--Steinhaus conventions.
    """

    spin = endpoint.spin
    z = np.asarray(transformed_spinor, dtype=complex)
    if endpoint.tetrahedron_type is CHTetrahedronType.SPACELIKE:
        norm = float(np.vdot(z, z).real)
        inner = np.vdot(z, endpoint.spinor)
        exponent = spin * (1j * gamma - 1.0) - 1.0
        return complex(
            np.sqrt(2.0 * spin + 1.0)
            * np.exp(exponent * np.log(norm))
            * inner ** int(round(2.0 * spin))
        )

    sheet = int(endpoint.sheet)
    pseudo_norm = float(np.vdot(z, _SIGMA3 @ z).real)
    positive_norm = sheet * pseudo_norm
    if positive_norm <= 0.0:
        return 0.0j
    inner = sheet * np.vdot(endpoint.spinor, _SIGMA3 @ z)
    inner = _regularized_complex(complex(inner), pole_epsilon)
    exponent = spin * (1j * gamma + 1.0) - 1.0
    return complex(
        np.sqrt(2.0 * spin - 1.0)
        * np.exp(exponent * np.log(positive_norm))
        * inner ** -int(round(2.0 * spin))
    )


def _coherent_endpoint_values(
    endpoint: CHCoherentEndpoint,
    transformed_spinors: np.ndarray,
    gamma: float,
    pole_epsilon: float,
) -> np.ndarray:
    """Vectorized equivalent of :func:`coherent_endpoint_value`."""

    spin = endpoint.spin
    spinors = np.asarray(transformed_spinors, dtype=complex)
    if endpoint.tetrahedron_type is CHTetrahedronType.SPACELIKE:
        norms = np.sum(np.abs(spinors) ** 2, axis=1).real
        inner = np.conjugate(spinors) @ endpoint.spinor
        exponent = spin * (1j * gamma - 1.0) - 1.0
        return (
            np.sqrt(2.0 * spin + 1.0)
            * np.exp(exponent * np.log(norms))
            * inner ** int(round(2.0 * spin))
        )

    sheet = int(endpoint.sheet)
    pseudo_norms = (np.abs(spinors[:, 0]) ** 2 - np.abs(spinors[:, 1]) ** 2).real
    positive_norms = sheet * pseudo_norms
    support = positive_norms > 0.0
    result = np.zeros(len(spinors), dtype=complex)
    if not np.any(support):
        return result
    selected = spinors[support]
    inner = sheet * (
        np.conjugate(endpoint.spinor[0]) * selected[:, 0]
        - np.conjugate(endpoint.spinor[1]) * selected[:, 1]
    )
    magnitudes = np.abs(inner)
    small = magnitudes < pole_epsilon
    if np.any(small):
        phases = np.ones(np.count_nonzero(small), dtype=complex)
        nonzero = magnitudes[small] > 0.0
        phases[nonzero] = inner[small][nonzero] / magnitudes[small][nonzero]
        inner[small] = pole_epsilon * phases
    exponent = spin * (1j * gamma + 1.0) - 1.0
    result[support] = (
        np.sqrt(2.0 * spin - 1.0)
        * np.exp(exponent * np.log(positive_norms[support]))
        * inner ** -int(round(2.0 * spin))
    )
    return result


def _face_value(
    face: CHCoherentFace,
    groups: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    spinor: np.ndarray,
    gamma: float,
    pole_epsilon: float,
) -> complex:
    left = coherent_endpoint_value(
        face.left,
        groups[face.left.node].T @ spinor,
        gamma,
        pole_epsilon,
    )
    right = coherent_endpoint_value(
        face.right,
        groups[face.right.node].T @ spinor,
        gamma,
        pole_epsilon,
    )
    value = complex(np.conjugate(left) * right)
    if not np.isfinite(value.real) or not np.isfinite(value.imag):
        raise FloatingPointError(
            "non-finite CH face kernel; lower the cutoff or inspect the floor"
        )
    return value


def _face_values(
    face: CHCoherentFace,
    groups: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    spinors: np.ndarray,
    gamma: float,
    pole_epsilon: float,
) -> np.ndarray:
    left_spinors = np.asarray(spinors) @ groups[face.left.node]
    right_spinors = np.asarray(spinors) @ groups[face.right.node]
    left = _coherent_endpoint_values(
        face.left, left_spinors, gamma, pole_epsilon
    )
    right = _coherent_endpoint_values(
        face.right, right_spinors, gamma, pole_epsilon
    )
    values = np.conjugate(left) * right
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            "non-finite CH face kernel; lower the cutoff or inspect the floor"
        )
    return values


def _su2_from_uniform(values: Sequence[float]) -> np.ndarray:
    first, second, third = (float(value) for value in values)
    alpha = np.sqrt(1.0 - first) * np.exp(2j * np.pi * second)
    beta = np.sqrt(first) * np.exp(2j * np.pi * third)
    return np.array(
        [[alpha, beta], [-np.conjugate(beta), np.conjugate(alpha)]],
        dtype=complex,
    )


def _su2_left_coset_from_uniform(values: Sequence[float]) -> np.ndarray:
    """Normalized representative of the left coset of SU(2) by U(1)."""

    first, second = (float(value) for value in values)
    alpha = np.sqrt(1.0 - first)
    beta = np.sqrt(first) * np.exp(2j * np.pi * second)
    return np.array(
        [[alpha, beta], [-np.conjugate(beta), alpha]],
        dtype=complex,
    )


@lru_cache(maxsize=32)
def _rapidity_inverse_table(cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(0.0, cutoff, 16385)
    cdf = np.sinh(2.0 * grid) - 2.0 * grid
    cdf /= cdf[-1]
    grid.setflags(write=False)
    cdf.setflags(write=False)
    return grid, cdf


def _rapidity_from_unit(value: float, cutoff: float) -> float:
    grid, cdf = _rapidity_inverse_table(float(cutoff))
    return float(np.interp(value, cdf, grid))


def _sl2c_from_uniform(values: Sequence[float], cutoff: float) -> np.ndarray:
    values = tuple(float(value) for value in values)
    if len(values) != _KAK_COORDINATES:
        raise ValueError("minimal Cartan sampling requires six unit coordinates")
    left = _su2_from_uniform(values[:3])
    right = _su2_left_coset_from_uniform(values[3:5])
    rapidity = _rapidity_from_unit(values[5], cutoff)
    boost = np.diag([np.exp(rapidity / 2.0), np.exp(-rapidity / 2.0)])
    return left @ boost @ right


def _groups_from_row(
    row: Sequence[float], regulator: CHIntegrationRegulator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    free_nodes = [node for node in K5_NODES if node != regulator.gauge_fixed_node]
    row = np.asarray(row, dtype=float)
    if row.shape != (_KAK_COORDINATES * len(free_nodes),):
        raise ValueError("group sample has the wrong dimension")
    groups = [_IDENTITY2.copy() for _ in K5_NODES]
    for index, node in enumerate(free_nodes):
        groups[node] = _sl2c_from_uniform(
            row[
                _KAK_COORDINATES * index : _KAK_COORDINATES * (index + 1)
            ],
            regulator.rapidity_cutoff,
        )
    return tuple(groups)  # type: ignore[return-value]


def _cp1_from_unit(first: float, second: float) -> np.ndarray:
    return np.array(
        [
            np.sqrt(first),
            np.sqrt(1.0 - first) * np.exp(2j * np.pi * second),
        ],
        dtype=complex,
    )


def _cp1_sobol(points: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    exponent = _power_of_two_exponent(points, "CP1 Sobol points")
    values = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(exponent)
    spinors = np.vstack([_cp1_from_unit(*row) for row in values])
    return spinors, np.full(points, 1.0 / points)


def _cp1_product_quadrature(
    polar_points: int, azimuth_points: int
) -> tuple[np.ndarray, np.ndarray]:
    if polar_points < 2 or azimuth_points < 3:
        raise ValueError("CP1 product quadrature needs at least 2x3 points")
    cosine, polar_weights = np.polynomial.legendre.leggauss(polar_points)
    spinors = []
    weights = []
    for value, weight in zip(cosine, polar_weights, strict=True):
        first = 0.5 * (1.0 + value)
        for index in range(azimuth_points):
            spinors.append(_cp1_from_unit(first, index / azimuth_points))
            weights.append(0.5 * weight / azimuth_points)
    return np.vstack(spinors), np.asarray(weights)


def coherent_state_norm_quadrature(
    endpoint: CHCoherentEndpoint,
    *,
    gamma: float = 1.2,
    pole_epsilon: float = 1e-12,
    polar_points: int = 64,
    azimuth_points: int = 128,
) -> float:
    """Numerically check one source-normalized coherent-state norm."""

    spinors, weights = _cp1_product_quadrature(polar_points, azimuth_points)
    values = _coherent_endpoint_values(
        endpoint,
        spinors,
        gamma,
        pole_epsilon,
    )
    return float(weights @ np.abs(values) ** 2)


def _power_of_two_exponent(points: int, name: str) -> int:
    if points < 2 or points & (points - 1):
        raise ValueError(f"{name} must be a power of two")
    return int(round(log2(points)))


def _standard_error(values: Sequence[complex]) -> float:
    values = np.asarray(values, dtype=complex)
    if len(values) < 2:
        return float("inf")
    centered = values - np.mean(values)
    return float(np.sqrt(np.sum(np.abs(centered) ** 2) / (len(values) * (len(values) - 1))))


def _coefficient_for_groups(
    boundary: CHMixedCausalBoundary,
    groups: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    regulator: CHIntegrationRegulator,
    cp1_spinors: np.ndarray,
    cp1_weights: np.ndarray,
) -> tuple[complex, float]:
    coefficient = 1.0 + 0.0j
    nonzero = 0
    total = 0
    for face in boundary.faces:
        values = _face_values(
            face,
            groups,
            cp1_spinors,
            boundary.gamma,
            regulator.pole_epsilon,
        )
        coefficient *= complex(cp1_weights @ values)
        nonzero += int(np.count_nonzero(values))
        total += len(values)
    return coefficient, nonzero / total


def _endpoint_subgroup_matrix(endpoint: CHCoherentEndpoint) -> np.ndarray:
    first, second = endpoint.spinor
    if endpoint.tetrahedron_type is CHTetrahedronType.SPACELIKE:
        return np.array(
            [[first, -np.conjugate(second)], [second, np.conjugate(first)]],
            dtype=complex,
        )
    if endpoint.sheet == 1:
        return np.array(
            [[first, np.conjugate(second)], [second, np.conjugate(first)]],
            dtype=complex,
        )
    return np.array(
        [[np.conjugate(second), first], [np.conjugate(first), second]],
        dtype=complex,
    )


def _sample_endpoint_density(
    endpoint: CHCoherentEndpoint,
    group: np.ndarray,
    first: float,
    second: float,
) -> np.ndarray:
    """Sample the normalized density ``|D(g) Psi_endpoint|^2 dmu_CP1``."""

    phase = np.exp(2j * np.pi * second)
    if endpoint.tetrahedron_type is CHTetrahedronType.SPACELIKE:
        overlap = first ** (1.0 / (2.0 * endpoint.spin + 1.0))
        reference = np.array(
            [np.sqrt(overlap), phase * np.sqrt(1.0 - overlap)],
            dtype=complex,
        )
    else:
        radial = first ** (1.0 / (2.0 * endpoint.spin - 1.0))
        dominant = 1.0 / (2.0 - radial)
        if endpoint.sheet == 1:
            reference = np.array(
                [np.sqrt(dominant), phase * np.sqrt(1.0 - dominant)],
                dtype=complex,
            )
        else:
            reference = np.array(
                [phase * np.sqrt(1.0 - dominant), np.sqrt(dominant)],
                dtype=complex,
            )
    coherent = _endpoint_subgroup_matrix(endpoint) @ reference
    spinor = np.linalg.solve(group.T, coherent)
    return spinor / np.linalg.norm(spinor)


def _joint_integrand_sample(
    boundary: CHMixedCausalBoundary,
    regulator: CHIntegrationRegulator,
    row: Sequence[float],
) -> tuple[complex, bool]:
    free_groups = len(K5_NODES) - 1
    group_dimension = _KAK_COORDINATES * free_groups
    expected_dimension = group_dimension + 2 * len(K5_EDGES)
    row = np.asarray(row, dtype=float)
    if row.shape != (expected_dimension,):
        raise ValueError("joint CH sample has the wrong dimension")
    groups = _groups_from_row(row[:group_dimension], regulator)
    value = 1.0 + 0.0j
    for face_index, face in enumerate(boundary.faces):
        offset = group_dimension + 2 * face_index
        proposal = (
            face.left
            if face.left.tetrahedron_type is CHTetrahedronType.TIMELIKE
            or face.right.tetrahedron_type is CHTetrahedronType.SPACELIKE
            else face.right
        )
        spinor = _sample_endpoint_density(
            proposal,
            groups[proposal.node],
            row[offset],
            row[offset + 1],
        )
        proposal_value = coherent_endpoint_value(
            proposal,
            groups[proposal.node].T @ spinor,
            boundary.gamma,
            regulator.pole_epsilon,
        )
        proposal_density = abs(proposal_value) ** 2
        if proposal_density == 0.0:
            return 0.0j, False
        value *= _face_value(
            face,
            groups,
            spinor,
            boundary.gamma,
            regulator.pole_epsilon,
        ) / proposal_density
        if value == 0.0j:
            return 0.0j, False
    return value, True


def estimate_ch_coefficient_joint_sobol(
    boundary: CHMixedCausalBoundary,
    regulator: CHIntegrationRegulator = CHIntegrationRegulator(),
    *,
    points: int = 2048,
    replicas: int = 4,
    seed: int = 731,
) -> CHComplexEstimate:
    """Direct 44-dimensional scrambled-Sobol coefficient estimate.

    Each Sobol point carries four complete KAK group coordinates and ten
    independent projective spinors. The normalized ``U(1)`` stabilizer has
    already been quotiented from each KAK chart. No conditional face integral
    or Fubini factorization is shared with the second benchmark path.
    """

    exponent = _power_of_two_exponent(points, "joint Sobol points")
    if replicas < 2:
        raise ValueError("at least two replicas are needed for an error estimate")
    free_groups = len(K5_NODES) - 1
    dimension = _KAK_COORDINATES * free_groups + 2 * len(K5_EDGES)
    volume_factor = regulator.radial_volume**free_groups
    replica_values: list[complex] = []
    support: list[float] = []
    for replica in range(replicas):
        rows = qmc.Sobol(
            d=dimension,
            scramble=True,
            seed=seed + 1009 * replica,
        ).random_base2(exponent)
        samples: list[complex] = []
        nonzero = 0
        for row in rows:
            sample, supported = _joint_integrand_sample(boundary, regulator, row)
            samples.append(sample)
            nonzero += int(supported)
        replica_values.append(volume_factor * complex(np.mean(samples)))
        support.append(nonzero / points)
    statistical_error = _standard_error(replica_values)
    return CHComplexEstimate(
        value=complex(np.mean(replica_values)),
        standard_error=statistical_error,
        statistical_error=statistical_error,
        quadrature_error=0.0,
        replica_values=tuple(replica_values),
        samples_per_replica=points,
        cp1_points=points,
        method="joint-44d-importance-scrambled-sobol",
        seed=seed,
        nonzero_fraction=float(np.mean(support)),
        integrand_evaluations=replicas * points * len(K5_EDGES),
    )


def estimate_ch_coefficient_qmc(
    boundary: CHMixedCausalBoundary,
    regulator: CHIntegrationRegulator = CHIntegrationRegulator(),
    *,
    group_points: int = 256,
    cp1_points: int = 64,
    replicas: int = 4,
    seed: int = 731,
) -> CHComplexEstimate:
    """Nested, independently scrambled QMC estimate of the full coefficient.

    This path uses a separate Sobol scramble for the four group variables and
    for each of the ten face integrals.  It shares only the pointwise coherent
    state formulas with the product-rule path below.
    """

    group_exponent = _power_of_two_exponent(group_points, "group Sobol points")
    _power_of_two_exponent(cp1_points, "CP1 Sobol points")
    if replicas < 2:
        raise ValueError("at least two replicas are needed for an error estimate")
    free_groups = len(K5_NODES) - 1
    volume_factor = regulator.radial_volume**free_groups
    replica_values: list[complex] = []
    support: list[float] = []
    for replica in range(replicas):
        group_rows = qmc.Sobol(
            d=_KAK_COORDINATES * free_groups,
            scramble=True,
            seed=seed + 1009 * replica,
        ).random_base2(group_exponent)
        cp1_sets = [
            _cp1_sobol(
                cp1_points,
                seed + 7919 * replica + 101 * face_index,
            )
            for face_index in range(len(K5_EDGES))
        ]
        samples: list[complex] = []
        replica_support: list[float] = []
        for row in group_rows:
            groups = _groups_from_row(row, regulator)
            coefficient = 1.0 + 0.0j
            nonzero = 0
            total = 0
            for face, (spinors, weights) in zip(
                boundary.faces, cp1_sets, strict=True
            ):
                values = _face_values(
                    face,
                    groups,
                    spinors,
                    boundary.gamma,
                    regulator.pole_epsilon,
                )
                coefficient *= complex(weights @ values)
                nonzero += int(np.count_nonzero(values))
                total += len(values)
            samples.append(coefficient)
            replica_support.append(nonzero / total)
        replica_values.append(volume_factor * complex(np.mean(samples)))
        support.append(float(np.mean(replica_support)))
    statistical_error = _standard_error(replica_values)
    return CHComplexEstimate(
        value=complex(np.mean(replica_values)),
        standard_error=statistical_error,
        statistical_error=statistical_error,
        quadrature_error=0.0,
        replica_values=tuple(replica_values),
        samples_per_replica=group_points,
        cp1_points=cp1_points,
        method="nested-independent-scrambled-sobol",
        seed=seed,
        nonzero_fraction=float(np.mean(support)),
        integrand_evaluations=(
            replicas * group_points * cp1_points * len(K5_EDGES)
        ),
    )


def estimate_ch_coefficient_factorized(
    boundary: CHMixedCausalBoundary,
    regulator: CHIntegrationRegulator = CHIntegrationRegulator(),
    *,
    group_points: int = 128,
    polar_points: int = 6,
    azimuth_points: int = 12,
    replicas: int = 4,
    seed: int = 1949,
) -> CHComplexEstimate:
    """Independent Fubini-factorized pseudorandom/product estimate.

    CP1 integration is performed face by face before multiplying the ten face
    kernels.  The returned uncertainty combines group-sampling variation with
    the observed change from a half-order CP1 product rule.
    """

    if group_points < 2 or replicas < 2:
        raise ValueError("product integration needs at least two points and replicas")
    if polar_points < 4 or azimuth_points < 6:
        raise ValueError("the refined CP1 rule needs at least 4x6 points")
    fine_spinors, fine_weights = _cp1_product_quadrature(
        polar_points, azimuth_points
    )
    coarse_spinors, coarse_weights = _cp1_product_quadrature(
        max(2, polar_points // 2), max(3, azimuth_points // 2)
    )
    free_groups = len(K5_NODES) - 1
    volume_factor = regulator.radial_volume**free_groups
    replica_values: list[complex] = []
    coarse_replica_values: list[complex] = []
    support: list[float] = []
    for replica in range(replicas):
        rows = np.random.default_rng(seed + 1009 * replica).random(
            (group_points, _KAK_COORDINATES * free_groups)
        )
        fine_samples: list[complex] = []
        coarse_samples: list[complex] = []
        replica_support: list[float] = []
        for row in rows:
            groups = _groups_from_row(row, regulator)
            fine_coefficient, fraction = _coefficient_for_groups(
                boundary, groups, regulator, fine_spinors, fine_weights
            )
            coarse_coefficient, _ = _coefficient_for_groups(
                boundary, groups, regulator, coarse_spinors, coarse_weights
            )
            fine_samples.append(fine_coefficient)
            coarse_samples.append(coarse_coefficient)
            replica_support.append(fraction)
        replica_values.append(volume_factor * complex(np.mean(fine_samples)))
        coarse_replica_values.append(
            volume_factor * complex(np.mean(coarse_samples))
        )
        support.append(float(np.mean(replica_support)))
    value = complex(np.mean(replica_values))
    statistical_error = _standard_error(replica_values)
    quadrature_error = float(abs(value - np.mean(coarse_replica_values)))
    standard_error = float(np.hypot(statistical_error, quadrature_error))
    return CHComplexEstimate(
        value=value,
        standard_error=standard_error,
        statistical_error=statistical_error,
        quadrature_error=quadrature_error,
        replica_values=tuple(replica_values),
        samples_per_replica=group_points,
        cp1_points=len(fine_spinors),
        method="fubini-pseudorandom-groups-legendre-cp1",
        seed=seed,
        nonzero_fraction=float(np.mean(support)),
        integrand_evaluations=(
            replicas
            * group_points
            * len(K5_EDGES)
            * (len(fine_spinors) + len(coarse_spinors))
        ),
    )


def benchmark_ch_coefficient(
    boundary: CHMixedCausalBoundary,
    regulator: CHIntegrationRegulator = CHIntegrationRegulator(),
    *,
    group_points: int = 256,
    cp1_points: int = 64,
    polar_points: int = 6,
    azimuth_points: int = 12,
    replicas: int = 4,
    qmc_seed: int = 731,
    product_seed: int = 1949,
    sigma_threshold: float = 4.0,
) -> CHCoefficientBenchmarkReport:
    """Compare two independent full-integral estimators with uncertainties."""

    if sigma_threshold <= 0.0:
        raise ValueError("sigma_threshold must be positive")
    qmc_estimate = estimate_ch_coefficient_qmc(
        boundary,
        regulator,
        group_points=group_points,
        cp1_points=cp1_points,
        replicas=replicas,
        seed=qmc_seed,
    )
    product_estimate = estimate_ch_coefficient_factorized(
        boundary,
        regulator,
        group_points=group_points,
        polar_points=polar_points,
        azimuth_points=azimuth_points,
        replicas=replicas,
        seed=product_seed,
    )
    difference = abs(qmc_estimate.value - product_estimate.value)
    combined_error = float(
        np.hypot(qmc_estimate.standard_error, product_estimate.standard_error)
    )
    if combined_error > 0.0:
        z_score = difference / combined_error
    else:
        z_score = 0.0 if difference == 0.0 else float("inf")
    scale = max(
        abs(qmc_estimate.value),
        abs(product_estimate.value),
        np.finfo(float).tiny,
    )
    return CHCoefficientBenchmarkReport(
        boundary_name=boundary.name,
        channel=boundary.channel,
        regulator=regulator,
        qmc=qmc_estimate,
        product=product_estimate,
        absolute_difference=float(difference),
        relative_difference=float(difference / scale),
        combined_standard_error=combined_error,
        z_score=float(z_score),
        consistent=bool(z_score <= sigma_threshold),
        interface_counts=boundary.interface_counts,
        max_closure_residual=max_closure_residual(boundary),
        area_quantization_residual=area_quantization_residual(boundary),
    )


def benchmark_mixed_causal_coefficients(
    channels: Sequence[int] = tuple(range(6)),
    regulator: CHIntegrationRegulator = CHIntegrationRegulator(),
    **benchmark_options: float,
) -> CHCoefficientVectorBenchmark:
    """Benchmark a complete selected vector of mixed-causal channel values."""

    channels = tuple(int(channel) for channel in channels)
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("channels must be a nonempty sequence without duplicates")
    reports = tuple(
        benchmark_ch_coefficient(
            mixed_causal_reference_boundary(channel),
            regulator,
            **benchmark_options,
        )
        for channel in channels
    )
    qmc_coefficients = np.array(
        [report.qmc.value for report in reports], dtype=complex
    )
    product_coefficients = np.array(
        [report.product.value for report in reports], dtype=complex
    )
    denominator = max(
        float(np.linalg.norm(qmc_coefficients)), np.finfo(float).tiny
    )
    return CHCoefficientVectorBenchmark(
        channels=channels,
        reports=reports,
        qmc_coefficients=qmc_coefficients,
        product_coefficients=product_coefficients,
        max_z_score=max(report.z_score for report in reports),
        relative_shape_error=float(
            np.linalg.norm(qmc_coefficients - product_coefficients) / denominator
        ),
        all_consistent=all(report.consistent for report in reports),
    )


def scan_ch_regulators(
    boundary: CHMixedCausalBoundary,
    *,
    rapidity_cutoffs: Sequence[float] = (0.6, 0.8, 1.0),
    pole_epsilon: float = 1e-12,
    gauge_fixed_node: int = 0,
    group_points: int = 128,
    polar_points: int = 6,
    azimuth_points: int = 12,
    replicas: int = 4,
) -> CHRegulatorScan:
    """Scan the rapidity cutoff at a fixed numerical denominator floor."""

    points = []
    for cutoff in rapidity_cutoffs:
        regulator = CHIntegrationRegulator(
            rapidity_cutoff=float(cutoff),
            pole_epsilon=pole_epsilon,
            gauge_fixed_node=gauge_fixed_node,
        )
        estimate = estimate_ch_coefficient_factorized(
            boundary,
            regulator,
            group_points=group_points,
            polar_points=polar_points,
            azimuth_points=azimuth_points,
            replicas=replicas,
        )
        points.append(
            CHRegulatorScanPoint(
                rapidity_cutoff=regulator.rapidity_cutoff,
                pole_epsilon=regulator.pole_epsilon,
                estimate=estimate,
            )
        )
    differences = tuple(
        float(abs(right.estimate.value - left.estimate.value))
        for left, right in zip(points, points[1:])
    )
    return CHRegulatorScan(
        channel=boundary.channel,
        gauge_fixed_node=gauge_fixed_node,
        points=tuple(points),
        successive_differences=differences,
    )


def _complex_payload(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def load_bundled_ch_reference() -> dict[str, object]:
    """Load and verify the immutable six-channel internal reference run."""

    resource = resources.files("timelike_foam").joinpath(
        "data/ch_mixed_causal_reference.json"
    )
    raw = resource.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != CH_REFERENCE_ARCHIVE_SHA256:
        raise ValueError("mixed-causal CH reference archive digest mismatch")
    payload = json.loads(raw)
    if payload.get("schema") != "timelike-foam-ch-mixed-causal-reference-v1":
        raise ValueError("unsupported mixed-causal CH reference schema")
    return payload


def _estimate_payload(estimate: CHComplexEstimate) -> dict[str, object]:
    return {
        "value": _complex_payload(estimate.value),
        "standard_error": estimate.standard_error,
        "statistical_error": estimate.statistical_error,
        "quadrature_error": estimate.quadrature_error,
        "replicas": [_complex_payload(value) for value in estimate.replica_values],
        "samples_per_replica": estimate.samples_per_replica,
        "cp1_points": estimate.cp1_points,
        "method": estimate.method,
        "seed": estimate.seed,
        "nonzero_fraction": estimate.nonzero_fraction,
        "integrand_evaluations": estimate.integrand_evaluations,
        "evidence": estimate.evidence.value,
    }


def benchmark_payload(
    benchmark: CHCoefficientVectorBenchmark,
) -> dict[str, object]:
    """Convert a benchmark to the stable, publication-facing JSON schema."""

    reports = []
    for report in benchmark.reports:
        boundary = mixed_causal_reference_boundary(report.channel)
        reports.append(
            {
                "channel": report.channel,
                "boundary_name": report.boundary_name,
                "spins": {
                    f"{left}-{right}": spin
                    for (left, right), spin in boundary.spins.items()
                },
                "geometry_coordinates": [
                    list(row) for row in boundary.geometry_coordinates
                ],
                "four_volume": boundary.four_volume,
                "area_unit": boundary.area_unit,
                "interface_counts": {
                    interface.value: count
                    for interface, count in report.interface_counts.items()
                },
                "invariant_residuals": boundary_invariant_residuals(boundary),
                "regulator": {
                    "rapidity_cutoff": report.regulator.rapidity_cutoff,
                    "pole_epsilon": report.regulator.pole_epsilon,
                    "gauge_fixed_node": report.regulator.gauge_fixed_node,
                    "haar_convention": report.regulator.haar_convention,
                    "cp1_convention": report.regulator.cp1_convention,
                },
                "qmc": _estimate_payload(report.qmc),
                "product": _estimate_payload(report.product),
                "absolute_difference": report.absolute_difference,
                "relative_difference": report.relative_difference,
                "combined_standard_error": report.combined_standard_error,
                "z_score": report.z_score,
                "consistent": report.consistent,
            }
        )
    return {
        "schema": "timelike-foam-ch-mixed-causal-v1",
        "formulation": "gauge-fixed coherent Conrady-Hnybida vertex",
        "evidence": benchmark.evidence.value,
        "scope": (
            "full achronal-plus-heterochronal coherent integral at explicit "
            "rapidity and numerical denominator regulators; no parachronal faces"
        ),
        "external_validation_scope": (
            "the pinned public Mathematica repository provides critical-point "
            "and action calculations, not nonperturbative full coefficients"
        ),
        "formula_reference": CH_COHERENT_FORMULA_REFERENCE,
        "finiteness_reference": CH_FINITE_VERTEX_REFERENCE,
        "external_action_repository": CH_CRITICAL_REFERENCE_REPOSITORY,
        "external_action_commit": CH_CRITICAL_REFERENCE_COMMIT,
        "channels": list(benchmark.channels),
        "qmc_coefficients": [
            _complex_payload(value) for value in benchmark.qmc_coefficients
        ],
        "product_coefficients": [
            _complex_payload(value) for value in benchmark.product_coefficients
        ],
        "max_z_score": benchmark.max_z_score,
        "relative_shape_error": benchmark.relative_shape_error,
        "all_consistent": benchmark.all_consistent,
        "reports": reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark regulated mixed-causal CH four-simplex coefficients."
    )
    parser.add_argument("--channels", nargs="+", type=int, default=list(range(6)))
    parser.add_argument("--rapidity-cutoff", type=float, default=1.0)
    parser.add_argument("--pole-epsilon", type=float, default=1e-12)
    parser.add_argument("--gauge-fixed-node", type=int, default=0)
    parser.add_argument("--group-points", type=int, default=256)
    parser.add_argument("--cp1-points", type=int, default=64)
    parser.add_argument("--polar-points", type=int, default=6)
    parser.add_argument("--azimuth-points", type=int, default=12)
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--qmc-seed", type=int, default=731)
    parser.add_argument("--product-seed", type=int, default=1949)
    parser.add_argument("--joint-stress-points", type=int, default=0)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)

    regulator = CHIntegrationRegulator(
        rapidity_cutoff=arguments.rapidity_cutoff,
        pole_epsilon=arguments.pole_epsilon,
        gauge_fixed_node=arguments.gauge_fixed_node,
    )
    result = benchmark_mixed_causal_coefficients(
        arguments.channels,
        regulator,
        group_points=arguments.group_points,
        cp1_points=arguments.cp1_points,
        polar_points=arguments.polar_points,
        azimuth_points=arguments.azimuth_points,
        replicas=arguments.replicas,
        qmc_seed=arguments.qmc_seed,
        product_seed=arguments.product_seed,
    )
    payload = benchmark_payload(result)
    if arguments.joint_stress_points:
        payload["joint_stress"] = [
            _estimate_payload(
                estimate_ch_coefficient_joint_sobol(
                    mixed_causal_reference_boundary(channel),
                    regulator,
                    points=arguments.joint_stress_points,
                    replicas=arguments.replicas,
                )
            )
            for channel in arguments.channels
        ]
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
