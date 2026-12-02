"""Convention-exact bridge to the ``sl2cfoam-next`` production code.

The bridge pins a source revision and refuses to treat the upstream default
``rho=gamma*(j+1)`` build as equivalent to this package's ``rho=gamma*j`` EPRL
model.  It also makes the nontrivial four-valent recoupling-tree changes
explicit before complete vertex tensors are compared.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Self

import numpy as np

from .conventions import EvidenceTier
from .recoupling import (
    K5_EDGES,
    K5_NODE_EDGES,
    K5_NODES,
    admissible_intertwiners,
    four_valent_intertwiner,
    magnetic_values,
    validate_spin,
)

SL2CFOAM_NEXT_REPOSITORY = "https://github.com/qg-cpt-marseille/sl2cfoam-next"
SL2CFOAM_NEXT_COMMIT = "052e4346028870bd76f69a3034e6cae8defb8f7f"
SL2CFOAM_RHO_MAP = "gamma*j"

# Upstream node labels 1,...,5 translated to this package's 0,...,4 K5 edges.
# The order is the one used by MAP_SPINS_2,...,MAP_SPINS_5 in boosters.c.
SL2CFOAM_NODE_EDGES: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 1), (0, 2), (0, 3), (0, 4)),
    ((1, 2), (1, 3), (1, 4), (0, 1)),
    ((2, 3), (2, 4), (0, 2), (1, 2)),
    ((3, 4), (0, 3), (1, 3), (2, 3)),
    ((0, 4), (1, 4), (2, 4), (3, 4)),
)


def _doubled_spin(spin: float) -> int:
    validate_spin(spin)
    return round(2.0 * spin)


@dataclass(frozen=True)
class SL2CfoamBuildManifest:
    """Attestation for a convention-compatible external shared library."""

    commit: str
    rho_map: str
    build_flags: tuple[str, ...]
    repository: str = SL2CFOAM_NEXT_REPOSITORY

    def assert_exact_match(self) -> None:
        if self.repository != SL2CFOAM_NEXT_REPOSITORY:
            raise ValueError("unexpected sl2cfoam-next repository")
        if self.commit != SL2CFOAM_NEXT_COMMIT:
            raise ValueError(f"sl2cfoam-next commit must be {SL2CFOAM_NEXT_COMMIT}")
        if self.rho_map != SL2CFOAM_RHO_MAP or "-DRHO_GJ" not in self.build_flags:
            raise ValueError(
                "sl2cfoam-next must be built with -DRHO_GJ; its default "
                "rho=gamma*(j+1) convention is not comparable"
            )

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> SL2CfoamBuildManifest:
        manifest = cls(
            commit=str(value["commit"]),
            rho_map=str(value["rho_map"]),
            build_flags=tuple(str(flag) for flag in value["build_flags"]),  # type: ignore[union-attr]
            repository=str(value.get("repository", SL2CFOAM_NEXT_REPOSITORY)),
        )
        manifest.assert_exact_match()
        return manifest


@dataclass(frozen=True)
class IntertwinerBasisMap:
    node: int
    external_channels: tuple[float, ...]
    native_channels: tuple[float, ...]
    matrix: np.ndarray
    unitarity_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=float)
        expected = (len(self.external_channels), len(self.native_channels))
        if matrix.shape != expected:
            raise ValueError(f"basis-map shape must be {expected}, got {matrix.shape}")
        object.__setattr__(self, "matrix", matrix)


@lru_cache(maxsize=512)
def _intertwiner_basis_map_cached(
    spin_items: tuple[tuple[tuple[int, int], float], ...], node: int
) -> IntertwinerBasisMap:
    spins = dict(spin_items)
    if node not in K5_NODES:
        raise ValueError("node must be a K5 node")
    native_edges = K5_NODE_EDGES[node]
    external_edges = SL2CFOAM_NODE_EDGES[node]
    native_spins = tuple(spins[edge] for edge in native_edges)
    external_spins = tuple(spins[edge] for edge in external_edges)
    native_channels = admissible_intertwiners(native_spins)
    external_channels = admissible_intertwiners(external_spins)
    if len(native_channels) != len(external_channels):
        raise ValueError("four-valent recoupling spaces must have equal dimension")

    edge_position = {edge: index for index, edge in enumerate(native_edges)}
    permutation = tuple(edge_position[edge] for edge in external_edges)
    matrix = np.zeros((len(external_channels), len(native_channels)), dtype=float)
    magnetic_assignments = itertools.product(
        *(magnetic_values(spin) for spin in native_spins)
    )
    for magnetic in magnetic_assignments:
        external_magnetic = tuple(magnetic[index] for index in permutation)
        for external_index, external_channel in enumerate(external_channels):
            external_value = four_valent_intertwiner(
                external_spins, external_channel, external_magnetic
            )
            if external_value == 0.0:
                continue
            for native_index, native_channel in enumerate(native_channels):
                matrix[external_index, native_index] += (
                    external_value
                    * four_valent_intertwiner(native_spins, native_channel, magnetic)
                )
    residual = float(np.max(np.abs(matrix @ matrix.T - np.eye(len(external_channels)))))
    if residual > 1e-11:
        raise ValueError(f"non-unitary intertwiner basis map: residual={residual}")
    return IntertwinerBasisMap(
        node=node,
        external_channels=external_channels,
        native_channels=native_channels,
        matrix=matrix,
        unitarity_residual=residual,
    )


def intertwiner_basis_map(
    boundary_spins: Mapping[tuple[int, int], float], node: int
) -> IntertwinerBasisMap:
    """Map the native K5 recoupling tree to the upstream node-leg order."""

    if set(boundary_spins) != set(K5_EDGES):
        raise ValueError("K5 boundary spins must label all ten canonical edges")
    items = tuple((edge, float(boundary_spins[edge])) for edge in K5_EDGES)
    return _intertwiner_basis_map_cached(items, node)


def to_sl2cfoam_vertex_tensor(
    native_tensor: np.ndarray,
    boundary_spins: Mapping[tuple[int, int], float],
) -> tuple[np.ndarray, tuple[tuple[float, ...], ...]]:
    """Change all five native intertwiner axes to ``sl2cfoam-next`` axes."""

    result = np.asarray(native_tensor, dtype=complex)
    maps = tuple(intertwiner_basis_map(boundary_spins, node) for node in K5_NODES)
    expected = tuple(len(item.native_channels) for item in maps)
    if result.shape != expected:
        raise ValueError(f"native vertex tensor shape must be {expected}")
    for axis, item in enumerate(maps):
        result = np.tensordot(item.matrix, result, axes=(1, axis))
        result = np.moveaxis(result, 0, axis)
    return result, tuple(item.external_channels for item in maps)


@dataclass(frozen=True)
class CrossValidationReport:
    relative_l2_error: float
    max_absolute_error: float
    best_fit_scale: complex
    shape_relative_l2_error: float
    absolute_tolerance: float
    shape_tolerance: float
    passed: bool
    evidence: EvidenceTier = EvidenceTier.TRUNCATED


def compare_amplitudes(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    absolute_tolerance: float,
    shape_tolerance: float,
) -> CrossValidationReport:
    """Compare absolute normalization and regulator-independent tensor shape."""

    candidate_array = np.asarray(candidate, dtype=complex)
    reference_array = np.asarray(reference, dtype=complex)
    if candidate_array.shape != reference_array.shape:
        raise ValueError("candidate and reference must have the same shape")
    reference_norm = float(np.linalg.norm(reference_array))
    if reference_norm == 0.0:
        raise ValueError("reference must not be the zero tensor")
    delta = candidate_array - reference_array
    relative = float(np.linalg.norm(delta) / reference_norm)
    denominator = complex(np.vdot(candidate_array, candidate_array))
    scale = (
        complex(np.vdot(candidate_array, reference_array) / denominator)
        if abs(denominator) > 0.0
        else complex(np.nan)
    )
    shape_error = float(
        np.linalg.norm(scale * candidate_array - reference_array) / reference_norm
    )
    return CrossValidationReport(
        relative_l2_error=relative,
        max_absolute_error=float(np.max(np.abs(delta))),
        best_fit_scale=scale,
        shape_relative_l2_error=shape_error,
        absolute_tolerance=absolute_tolerance,
        shape_tolerance=shape_tolerance,
        passed=relative <= absolute_tolerance and shape_error <= shape_tolerance,
    )


@dataclass(frozen=True)
class SL2CfoamReferenceArchive:
    """Immutable low-spin values emitted by a pinned production build."""

    path: Path
    manifest: SL2CfoamBuildManifest
    gamma: float
    booster_cases: tuple[Mapping[str, object], ...]
    vertex_cases: tuple[Mapping[str, object], ...]

    @classmethod
    def load(cls, path: str | Path) -> SL2CfoamReferenceArchive:
        archive_path = Path(path)
        payload = json.loads(archive_path.read_text(encoding="utf-8"))
        return cls._from_payload(payload, archive_path)

    @classmethod
    def bundled(cls) -> SL2CfoamReferenceArchive:
        """Load the digest-protected reference shipped in wheels and sdists."""

        resource = resources.files("timelike_foam").joinpath(
            "data/sl2cfoam_next_rho_gj_low_spin.json"
        )
        payload = json.loads(resource.read_text(encoding="utf-8"))
        return cls._from_payload(
            payload, Path("timelike_foam:data/sl2cfoam_next_rho_gj_low_spin.json")
        )

    @classmethod
    def _from_payload(
        cls, payload: dict[str, object], archive_path: Path
    ) -> SL2CfoamReferenceArchive:
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported sl2cfoam reference schema")
        expected_digest = payload.pop("payload_sha256", None)
        actual_digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if expected_digest != actual_digest:
            raise ValueError("sl2cfoam reference archive digest mismatch")
        manifest = SL2CfoamBuildManifest.from_mapping(payload["producer"])  # type: ignore[arg-type]
        return cls(
            path=archive_path,
            manifest=manifest,
            gamma=float(payload["gamma"]),
            booster_cases=tuple(payload["boosters"]),  # type: ignore[arg-type]
            vertex_cases=tuple(payload["vertices"]),  # type: ignore[arg-type]
        )

    def booster(
        self,
        boundary_spins: Sequence[float],
        bulk_spins: Sequence[float],
    ) -> tuple[np.ndarray, tuple[float, ...], tuple[float, ...]]:
        key = (
            tuple(float(value) for value in boundary_spins),
            tuple(float(value) for value in bulk_spins),
        )
        for case in self.booster_cases:
            if key == (
                tuple(float(value) for value in case["boundary_spins"]),  # type: ignore[union-attr]
                tuple(float(value) for value in case["bulk_spins"]),  # type: ignore[union-attr]
            ):
                boundary_channels = tuple(
                    float(value) for value in case["boundary_channels"]
                )  # type: ignore[union-attr]
                bulk_channels = tuple(float(value) for value in case["bulk_channels"])  # type: ignore[union-attr]
                values = np.asarray(case["values"], dtype=float)
                return values, boundary_channels, bulk_channels
        raise KeyError(f"booster case not found: {key}")

    def vertex(
        self,
        boundary_spins: Sequence[float],
        shell_cutoff: int,
    ) -> tuple[np.ndarray, tuple[tuple[float, ...], ...]]:
        key = tuple(float(value) for value in boundary_spins)
        for case in self.vertex_cases:
            if key == tuple(
                float(value) for value in case["boundary_spins"]
            ) and shell_cutoff == int(case["shell_cutoff"]):  # type: ignore[union-attr]
                shape = tuple(int(value) for value in case["shape"])  # type: ignore[union-attr]
                values = np.asarray(case["values"], dtype=float).reshape(shape)
                channels = tuple(
                    tuple(float(channel) for channel in node_channels)
                    for node_channels in case["channels"]  # type: ignore[union-attr]
                )
                return values, channels
        raise KeyError(f"vertex case not found: spins={key}, Dl={shell_cutoff}")


class _CConfig(ctypes.Structure):
    _fields_ = [
        ("verbosity", ctypes.c_int),
        ("accuracy", ctypes.c_int),
        ("max_two_spin", ctypes.c_int),
        ("max_MB_mem_per_thread", ctypes.c_size_t),
    ]


class _CVertexTensor(ctypes.Structure):
    _fields_ = [
        ("num_keys", ctypes.c_uint8),
        ("dims", ctypes.c_size_t * 5),
        ("strides", ctypes.c_ssize_t * 5),
        ("dim", ctypes.c_size_t),
        ("d", ctypes.POINTER(ctypes.c_double)),
        ("tag", ctypes.c_void_p),
    ]


class SL2CfoamNextBackend:
    """Thin ctypes adapter for an attested ``RHO_GJ`` production build.

    Indirect shared-library dependencies must be discoverable by the dynamic
    loader (normally through ``LD_LIBRARY_PATH``) before Python starts.
    ``sl2cfoam-next`` owns global mutable configuration, so one backend should
    be active per process and it must not be shared across threads.
    """

    def __init__(
        self,
        library_path: str | Path,
        data_root: str | Path,
        gamma: float,
        manifest: SL2CfoamBuildManifest,
        *,
        accuracy: int = 2,
        max_two_spin: int = 20,
    ) -> None:
        manifest.assert_exact_match()
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        if accuracy not in (0, 1, 2):
            raise ValueError("accuracy must be 0, 1, or 2")
        self.manifest = manifest
        self.gamma = float(gamma)
        self._closed = False
        self._library = ctypes.CDLL(str(Path(library_path).resolve()))
        self._configure_signatures()
        config = _CConfig(0, accuracy, max_two_spin, 0)
        root = str(Path(data_root).resolve()).encode()
        self._library.sl2cfoam_init_conf(root, self.gamma, ctypes.byref(config))

    def _configure_signatures(self) -> None:
        library = self._library
        library.sl2cfoam_init_conf.argtypes = [
            ctypes.c_char_p,
            ctypes.c_double,
            ctypes.POINTER(_CConfig),
        ]
        library.sl2cfoam_b4.argtypes = [ctypes.c_int] * 8
        library.sl2cfoam_b4.restype = ctypes.POINTER(ctypes.c_double)
        library.sl2cfoam_vector_free.argtypes = [ctypes.c_void_p]
        library.sl2cfoam_vertex_fullrange.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        library.sl2cfoam_vertex_fullrange.restype = ctypes.POINTER(_CVertexTensor)
        library.sl2cfoam_vertex_free.argtypes = [ctypes.POINTER(_CVertexTensor)]
        library.sl2cfoam_free.argtypes = []

    def _assert_open(self) -> None:
        if self._closed:
            raise RuntimeError("sl2cfoam-next backend is closed")

    def booster(
        self,
        boundary_spins: Sequence[float],
        bulk_spins: Sequence[float],
    ) -> tuple[np.ndarray, tuple[float, ...], tuple[float, ...]]:
        self._assert_open()
        boundary = tuple(float(value) for value in boundary_spins)
        bulk = tuple(float(value) for value in bulk_spins)
        if len(boundary) != 4 or len(bulk) != 4:
            raise ValueError("B4 requires four boundary and four bulk spins")
        boundary_channels = admissible_intertwiners(boundary)
        bulk_channels = admissible_intertwiners(bulk)
        pointer = self._library.sl2cfoam_b4(
            *(_doubled_spin(value) for value in (*boundary, *bulk))
        )
        if not pointer:
            raise RuntimeError("sl2cfoam_b4 returned a null pointer")
        try:
            values = np.ctypeslib.as_array(
                pointer, shape=(len(boundary_channels) * len(bulk_channels),)
            ).copy()
        finally:
            self._library.sl2cfoam_vector_free(pointer)
        return (
            values.reshape((len(boundary_channels), len(bulk_channels)), order="F"),
            boundary_channels,
            bulk_channels,
        )

    def vertex_tensor(
        self,
        boundary_spins: Mapping[tuple[int, int], float],
        shell_cutoff: int,
    ) -> tuple[np.ndarray, tuple[tuple[float, ...], ...]]:
        self._assert_open()
        if set(boundary_spins) != set(K5_EDGES):
            raise ValueError("K5 boundary spins must label all ten canonical edges")
        if shell_cutoff < 0:
            raise ValueError("shell_cutoff must be nonnegative")
        doubled = (ctypes.c_int * 10)(
            *(_doubled_spin(boundary_spins[edge]) for edge in K5_EDGES)
        )
        pointer = self._library.sl2cfoam_vertex_fullrange(doubled, int(shell_cutoff), 1)
        if not pointer:
            raise RuntimeError("sl2cfoam_vertex_fullrange returned a null pointer")
        try:
            tensor = pointer.contents
            c_shape = tuple(int(value) for value in tensor.dims)
            values = np.ctypeslib.as_array(tensor.d, shape=(int(tensor.dim),)).copy()
            # Upstream stores axes (i5,i4,i3,i2,i1), column-major.
            physical = values.reshape(c_shape, order="F").transpose(4, 3, 2, 1, 0)
        finally:
            self._library.sl2cfoam_vertex_free(pointer)
        channels = tuple(
            admissible_intertwiners(
                tuple(boundary_spins[edge] for edge in SL2CFOAM_NODE_EDGES[node])
            )
            for node in K5_NODES
        )
        return physical, channels

    def close(self) -> None:
        if not self._closed:
            self._library.sl2cfoam_free()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
