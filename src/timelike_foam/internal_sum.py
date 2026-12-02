"""Coupled internal representation/intertwiner sums on two vertices.

For a fixed two-complex, the internal state sum is evaluated as

``A = sum_lambda w(lambda) c_L(lambda)^dagger G(lambda)^-1 c_R(lambda)``.

``lambda`` labels the four triangles of the shared tetrahedron, ``c_L`` and
``c_R`` are complete shared-intertwiner coefficient vectors, and ``G`` is the
Gram matrix of the declared intertwiner basis.  Representation and intertwiner
sums are therefore accumulated together, rather than extrapolating separately
evaluated fixed-channel amplitudes.

Two concrete adapters are provided:

* a canonical SU(2) Lorentzian EPRL spacelike-tetrahedron control, with four
  independently summed shared spins and every admissible shared-node
  intertwiner;
* the currently implemented timelike CH paired-discrete sector, where all four
  faces carry a common ``k`` and both nonorthogonal pair channels are resolved
  with the inverse Gram matrix.

The CH restriction is explicit: it is a diagonal equal-``k`` slice, not the
unimplemented four-label SU(1,1) recoupling problem.  Every result is Tier B and
retains all face, principal-series, radial, quadrature, and finite-section
cutoffs used by its backend.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeAlias

import numpy as np

from .conventions import BoundaryRole, EvidenceTier, OrientationData
from .eprl import EPRLVertexResult, eprl_boundary_coefficients
from .geometry import SharedTimelikeTetrahedron
from .intertwiners import TimelikeIntertwinerBasis
from .recoupling import (
    K5_EDGES,
    K5_NODE_EDGES,
    K5_NODES,
    admissible_intertwiners,
    validate_spin,
)
from .vertex import VertexSourceBackend

_FourLabels: TypeAlias = tuple[float, float, float, float]
_DiagnosticValue: TypeAlias = float | int | str


def _readonly_complex(values: np.ndarray | Sequence[complex]) -> np.ndarray:
    array = np.array(values, dtype=complex, copy=True)
    array.setflags(write=False)
    return array


def _finite_complex(value: complex) -> bool:
    return bool(np.isfinite(value.real) and np.isfinite(value.imag))


def _stable_complex_sum(values: Sequence[complex] | np.ndarray) -> complex:
    flattened = tuple(complex(value) for value in np.asarray(values).flat)
    return complex(
        math.fsum(value.real for value in flattened),
        math.fsum(value.imag for value in flattened),
    )


_IDENTITY_REPR = re.compile(r"\bat 0x[0-9a-fA-F]+>")


def _vertex_source_comparison_key(source: VertexSourceBackend) -> tuple[object, ...]:
    """Return a cutoff-independent, value-based identity for a vertex source.

    External source adapters should expose ``comparison_key``.  A stable value
    representation remains a compatibility fallback, but Python's default
    identity representation is rejected because its memory address would make
    physically identical regulator cases compare unequal.
    """

    explicit_key = getattr(source, "comparison_key", None)
    if callable(explicit_key):
        explicit_key = explicit_key()
    source_type = (type(source).__module__, type(source).__qualname__)
    if explicit_key is not None:
        return ("explicit", source_type, explicit_key)

    source_repr = repr(source)
    if _IDENTITY_REPR.search(source_repr):
        raise ValueError(
            "vertex sources used in regulator scans must define a stable "
            "comparison_key; the fallback repr contains an object identity"
        )
    return ("value-repr", source_type, source_repr)


@dataclass(frozen=True)
class InternalRepresentationConfiguration:
    """Four shared-triangle labels and their nested cutoff shell."""

    labels: _FourLabels
    shell: int
    label_kind: str

    def __post_init__(self) -> None:
        labels = tuple(float(value) for value in self.labels)
        if len(labels) != 4:
            raise ValueError("a shared tetrahedron has exactly four face labels")
        if any(not np.isfinite(value) or value < 0.0 for value in labels):
            raise ValueError(
                "internal representation labels must be finite and nonnegative"
            )
        if self.shell < 0:
            raise ValueError("an internal representation shell must be nonnegative")
        if not self.label_kind:
            raise ValueError("label_kind must declare the representation convention")
        object.__setattr__(self, "labels", labels)


@dataclass(frozen=True)
class InternalSectorAmplitude:
    """One representation sector before it is added to the shell sum."""

    configuration: InternalRepresentationConfiguration
    left_coefficients: np.ndarray
    right_coefficients: np.ndarray
    gram_inverse: np.ndarray
    channel_names: tuple[str, ...]
    representation_weight: complex
    backend_name: str
    diagnostics: Mapping[str, _DiagnosticValue] = field(default_factory=dict)
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def __post_init__(self) -> None:
        left = _readonly_complex(self.left_coefficients)
        right = _readonly_complex(self.right_coefficients)
        gram_inverse = _readonly_complex(self.gram_inverse)
        if left.ndim != 1 or right.shape != left.shape:
            raise ValueError(
                "left and right intertwiner coefficients must be equal vectors"
            )
        if left.size == 0:
            raise ValueError("an internal sector must contain at least one intertwiner")
        if gram_inverse.shape != (left.size, left.size):
            raise ValueError("the inverse Gram matrix does not match the channel space")
        if len(self.channel_names) != left.size:
            raise ValueError("one channel name is required per intertwiner coefficient")
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            raise ValueError("intertwiner coefficients must be finite")
        if not np.all(np.isfinite(gram_inverse)):
            raise ValueError("the inverse Gram matrix must be finite")
        hermitian_residual = float(
            np.max(np.abs(gram_inverse - gram_inverse.conj().T))
        )
        if hermitian_residual > 1e-10:
            raise ValueError("the inverse Gram matrix must be Hermitian")
        minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(gram_inverse)))
        if minimum_eigenvalue <= 0.0:
            raise ValueError("the finite intertwiner Gram metric must be positive")
        weight = complex(self.representation_weight)
        if not _finite_complex(weight):
            raise ValueError("the representation weight must be finite")
        if not self.backend_name:
            raise ValueError("backend_name must identify the sector evaluator")
        object.__setattr__(self, "left_coefficients", left)
        object.__setattr__(self, "right_coefficients", right)
        object.__setattr__(self, "gram_inverse", gram_inverse)
        object.__setattr__(self, "representation_weight", weight)

    @property
    def contribution_matrix(self) -> np.ndarray:
        """Individual ``(i,j)`` inverse-Gram terms in the sector sum."""

        return (
            self.representation_weight
            * np.outer(self.left_coefficients.conj(), self.right_coefficients)
            * self.gram_inverse
        )

    @property
    def amplitude(self) -> complex:
        return _stable_complex_sum(self.contribution_matrix)

    @property
    def absolute_term_sum(self) -> float:
        return math.fsum(
            float(value) for value in np.abs(self.contribution_matrix).flat
        )

    @property
    def left_norm(self) -> float:
        norm2 = (
            self.left_coefficients.conj()
            @ self.gram_inverse
            @ self.left_coefficients
        )
        return float(np.sqrt(max(float(norm2.real), 0.0)))

    @property
    def right_norm(self) -> float:
        norm2 = (
            self.right_coefficients.conj()
            @ self.gram_inverse
            @ self.right_coefficients
        )
        return float(np.sqrt(max(float(norm2.real), 0.0)))

    @property
    def gram_condition_number(self) -> float:
        return float(np.linalg.cond(self.gram_inverse))


class InternalSectorBackend(Protocol):
    """Backend seam for one complete shared-representation sector."""

    @property
    def formulation(self) -> str: ...

    @property
    def face_amplitude_convention(self) -> str: ...

    @property
    def name(self) -> str: ...

    def evaluate(
        self, configuration: InternalRepresentationConfiguration
    ) -> InternalSectorAmplitude | None: ...


@dataclass(frozen=True)
class InternalSectorRecord:
    labels: _FourLabels
    shell: int
    channels: int
    channel_pairs: int
    nonzero_channel_terms: int
    contribution: complex
    absolute_term_sum: float
    representation_weight: complex
    left_norm: float
    right_norm: float
    gram_condition_number: float
    diagnostics: Mapping[str, _DiagnosticValue]


@dataclass(frozen=True)
class InternalSkippedSectorRecord:
    labels: _FourLabels
    shell: int
    label_kind: str
    reason: str


@dataclass(frozen=True)
class InternalShellRecord:
    shell: int
    configurations: int
    skipped_configurations: int
    cumulative_configurations: int
    channel_pairs: int
    nonzero_channel_terms: int
    shell_amplitude: complex
    partial_amplitude: complex
    shell_absolute_sum: float
    cumulative_absolute_sum: float
    relative_increment: float
    l1_increment_fraction: float
    cancellation_ratio: float
    phase_change: float


@dataclass(frozen=True)
class InternalSumExtrapolation:
    value: complex
    last_partial_difference: float
    shells_used: int = 3
    method: str = "complex Aitken delta-squared"


@dataclass(frozen=True)
class TwoVertexInternalSumResult:
    amplitude: complex
    sectors: tuple[InternalSectorRecord, ...]
    skipped_sectors: tuple[InternalSkippedSectorRecord, ...]
    shells: tuple[InternalShellRecord, ...]
    formulation: str
    backend_name: str
    representation_label_kind: str
    face_amplitude_convention: str
    backend_metadata: Mapping[str, object]
    relative_tolerance: float
    l1_tolerance: float
    tail_tolerance: float
    stable_shells: int
    converged: bool
    tail_absolute_estimate: float | None
    tail_relative_estimate: float | None
    tail_ratio_bound: float | None
    extrapolation: InternalSumExtrapolation | None
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    @property
    def last_shell_relative_change(self) -> float:
        return self.shells[-1].relative_increment

    @property
    def last_shell_l1_fraction(self) -> float:
        return self.shells[-1].l1_increment_fraction


@dataclass(frozen=True)
class InternalRegulatorCase:
    """One nested-shell calculation in an ordered regulator scan."""

    label: str
    configurations: tuple[InternalRepresentationConfiguration, ...]
    backend: InternalSectorBackend

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("a regulator case requires a nonempty label")
        if not self.configurations:
            raise ValueError("a regulator case requires representation sectors")


@dataclass(frozen=True)
class InternalRegulatorRecord:
    """Successive-cutoff comparison for one complete internal sum."""

    label: str
    amplitude: complex
    absolute_change: float | None
    relative_change: float | None
    shell_converged: bool
    last_shell_relative_change: float
    last_shell_l1_fraction: float
    shell_tail_relative_estimate: float | None


@dataclass(frozen=True)
class InternalRegulatorScan:
    """Ordered regulator comparisons, separate from spin-shell convergence."""

    records: tuple[InternalRegulatorRecord, ...]
    results: tuple[TwoVertexInternalSumResult, ...]
    relative_tolerance: float
    stable_steps: int
    stabilized: bool
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    def __post_init__(self) -> None:
        if len(self.records) != len(self.results):
            raise ValueError("regulator records and internal-sum results must align")

    @property
    def path_converged(self) -> bool:
        """Whether the final shell result and this one regulator path pass."""

        return bool(self.stabilized and self.records[-1].shell_converged)


def rectangular_internal_configurations(
    values_by_face: Sequence[Sequence[float]],
    *,
    label_kind: str,
) -> tuple[InternalRepresentationConfiguration, ...]:
    """Build nested rectangular shells using the maximum per-face index."""

    if len(values_by_face) != 4:
        raise ValueError("values_by_face must contain four shared faces")
    normalized: list[tuple[float, ...]] = []
    for values in values_by_face:
        row = tuple(float(value) for value in values)
        if not row:
            raise ValueError("every shared face requires at least one label")
        if any(not np.isfinite(value) or value < 0.0 for value in row):
            raise ValueError("representation grids must be finite and nonnegative")
        if any(right <= left for left, right in zip(row, row[1:], strict=False)):
            raise ValueError("each representation grid must be strictly increasing")
        normalized.append(row)
    configurations = []
    ranges = tuple(range(len(row)) for row in normalized)
    for indices in itertools.product(*ranges):
        labels = tuple(
            normalized[face][indices[face]] for face in range(4)
        )
        configurations.append(
            InternalRepresentationConfiguration(
                labels=labels,  # type: ignore[arg-type]
                shell=max(indices),
                label_kind=label_kind,
            )
        )
    return tuple(sorted(configurations, key=lambda item: (item.shell, item.labels)))


def eprl_internal_configurations(
    minimum_spins: Sequence[float] = (0.5, 0.5, 0.5, 0.5),
    *,
    shell_cutoff: int,
) -> tuple[InternalRepresentationConfiguration, ...]:
    """Four independent SU(2) grids with parity-preserving integer shells."""

    if len(minimum_spins) != 4:
        raise ValueError("minimum_spins must contain four values")
    if shell_cutoff < 0:
        raise ValueError("shell_cutoff must be nonnegative")
    grids = []
    for spin in minimum_spins:
        validate_spin(float(spin))
        grids.append(tuple(float(spin) + shell for shell in range(shell_cutoff + 1)))
    return rectangular_internal_configurations(grids, label_kind="SU(2) j")


def paired_ch_internal_configurations(
    k_values: Sequence[float],
) -> tuple[InternalRepresentationConfiguration, ...]:
    """Equal-``k`` CH sectors supported by the paired-discrete backend."""

    values = tuple(float(value) for value in k_values)
    if not values:
        raise ValueError("at least one CH k value is required")
    if any(
        value <= 1.0 or abs(2.0 * value - round(2.0 * value)) > 1e-10
        for value in values
    ):
        raise ValueError("CH discrete k values must be half-integers greater than 1")
    if any(right <= left for left, right in zip(values, values[1:], strict=False)):
        raise ValueError("CH k values must be strictly increasing")
    return tuple(
        InternalRepresentationConfiguration(
            labels=(value, value, value, value),
            shell=index,
            label_kind="SU(1,1) paired-discrete k",
        )
        for index, value in enumerate(values)
    )


def _aitken_extrapolation(
    partial_sums: Sequence[complex],
) -> InternalSumExtrapolation | None:
    if len(partial_sums) < 3:
        return None
    first, second, third = partial_sums[-3:]
    denominator = third - 2.0 * second + first
    scale = max(abs(first), abs(second), abs(third), 1e-300)
    if abs(denominator) <= 1e-14 * scale:
        return None
    value = first - (second - first) ** 2 / denominator
    if not _finite_complex(value):
        return None
    return InternalSumExtrapolation(
        value=complex(value),
        last_partial_difference=float(abs(value - third)),
    )


def sum_internal_sectors(
    configurations: Sequence[InternalRepresentationConfiguration],
    backend: InternalSectorBackend,
    *,
    relative_tolerance: float = 1e-3,
    l1_tolerance: float = 1e-2,
    tail_tolerance: float = 1e-2,
    stable_shells: int = 2,
) -> TwoVertexInternalSumResult:
    """Evaluate nested representation shells and all intertwiners together.

    ``converged`` is deliberately conservative. It requires the complex shell
    increment, its cancellation-insensitive L1 fraction, and a geometric L1
    tail bound to satisfy their thresholds over the final ``stable_shells``
    records. The tail estimate uses the largest recent shell ratio and is
    omitted when that window does not decrease. Numerically zero trailing
    shells are not treated as proof of exact termination: without an analytic
    finite-support declaration they may be selection-rule gaps before later
    nonzero shells, so they remain flagged for manual inspection.
    """

    if (
        relative_tolerance <= 0.0
        or l1_tolerance <= 0.0
        or tail_tolerance <= 0.0
    ):
        raise ValueError("convergence tolerances must be positive")
    if stable_shells < 1:
        raise ValueError("stable_shells must be positive")
    ordered = tuple(sorted(configurations, key=lambda item: (item.shell, item.labels)))
    if not ordered:
        raise ValueError(
            "at least one internal representation configuration is required"
        )
    if len({item.labels for item in ordered}) != len(ordered):
        raise ValueError("internal representation configurations must be unique")
    label_kinds = {item.label_kind for item in ordered}
    if len(label_kinds) != 1:
        raise ValueError("one internal sum cannot mix representation label kinds")
    shell_values = sorted({item.shell for item in ordered})
    if shell_values != list(range(shell_values[-1] + 1)):
        raise ValueError("representation shells must be contiguous and start at zero")

    sector_records: list[InternalSectorRecord] = []
    skipped_sector_records: list[InternalSkippedSectorRecord] = []
    shell_records: list[InternalShellRecord] = []
    completed_shell_amplitudes: list[complex] = []
    completed_shell_absolute_sums: list[float] = []
    cumulative_configurations = 0
    previous_partial = 0.0 + 0.0j

    for shell in shell_values:
        sector_contributions: list[complex] = []
        sector_absolute_sums: list[float] = []
        shell_configurations = 0
        shell_skipped = 0
        shell_channel_pairs = 0
        shell_nonzero_terms = 0
        for configuration in (item for item in ordered if item.shell == shell):
            sector = backend.evaluate(configuration)
            if sector is None:
                shell_skipped += 1
                reason_getter = getattr(backend, "skip_reason", None)
                reason = (
                    str(reason_getter(configuration))
                    if callable(reason_getter)
                    else "no admissible channel returned by backend"
                )
                skipped_sector_records.append(
                    InternalSkippedSectorRecord(
                        labels=configuration.labels,
                        shell=configuration.shell,
                        label_kind=configuration.label_kind,
                        reason=reason,
                    )
                )
                continue
            if sector.configuration != configuration:
                raise ValueError(
                    "a backend returned the wrong representation configuration"
                )
            if sector.backend_name != backend.name:
                raise ValueError("a sector backend name disagrees with its evaluator")
            contribution_matrix = sector.contribution_matrix
            contribution = _stable_complex_sum(contribution_matrix)
            absolute = math.fsum(
                float(value) for value in np.abs(contribution_matrix).flat
            )
            nonzero = int(np.count_nonzero(np.abs(contribution_matrix) > 1e-300))
            sector_contributions.append(contribution)
            sector_absolute_sums.append(absolute)
            shell_configurations += 1
            shell_channel_pairs += contribution_matrix.size
            shell_nonzero_terms += nonzero
            sector_records.append(
                InternalSectorRecord(
                    labels=configuration.labels,
                    shell=shell,
                    channels=sector.left_coefficients.size,
                    channel_pairs=contribution_matrix.size,
                    nonzero_channel_terms=nonzero,
                    contribution=contribution,
                    absolute_term_sum=absolute,
                    representation_weight=sector.representation_weight,
                    left_norm=sector.left_norm,
                    right_norm=sector.right_norm,
                    gram_condition_number=sector.gram_condition_number,
                    diagnostics=dict(sector.diagnostics),
                )
            )

        shell_amplitude = _stable_complex_sum(sector_contributions)
        shell_absolute = math.fsum(sector_absolute_sums)
        completed_shell_amplitudes.append(shell_amplitude)
        completed_shell_absolute_sums.append(shell_absolute)
        partial = _stable_complex_sum(completed_shell_amplitudes)
        cumulative_absolute = math.fsum(completed_shell_absolute_sums)
        cumulative_configurations += shell_configurations
        amplitude_scale = max(abs(partial), abs(previous_partial), 1e-300)
        relative_increment = float(abs(shell_amplitude) / amplitude_scale)
        l1_fraction = float(
            shell_absolute / max(cumulative_absolute, 1e-300)
        )
        cancellation = float(abs(partial) / max(cumulative_absolute, 1e-300))
        if shell == 0 or abs(previous_partial) == 0.0 or abs(partial) == 0.0:
            phase_change = 0.0
        else:
            phase_change = float(abs(np.angle(partial / previous_partial)))
        shell_records.append(
            InternalShellRecord(
                shell=shell,
                configurations=shell_configurations,
                skipped_configurations=shell_skipped,
                cumulative_configurations=cumulative_configurations,
                channel_pairs=shell_channel_pairs,
                nonzero_channel_terms=shell_nonzero_terms,
                shell_amplitude=complex(shell_amplitude),
                partial_amplitude=complex(partial),
                shell_absolute_sum=shell_absolute,
                cumulative_absolute_sum=cumulative_absolute,
                relative_increment=relative_increment,
                l1_increment_fraction=l1_fraction,
                cancellation_ratio=cancellation,
                phase_change=phase_change,
            )
        )
        previous_partial = partial

    recent = shell_records[-stable_shells:]
    tail_estimate: float | None = None
    tail_relative: float | None = None
    tail_ratio_bound: float | None = None
    if len(shell_records) >= stable_shells + 1:
        tail_window = shell_records[-(stable_shells + 1) :]
        if all(record.shell_absolute_sum > 0.0 for record in tail_window):
            ratios = tuple(
                right.shell_absolute_sum / left.shell_absolute_sum
                for left, right in zip(tail_window, tail_window[1:], strict=False)
            )
            if ratios and all(0.0 <= ratio < 1.0 for ratio in ratios):
                tail_ratio_bound = float(max(ratios))
                tail_estimate = float(
                    shell_records[-1].shell_absolute_sum
                    * tail_ratio_bound
                    / (1.0 - tail_ratio_bound)
                )
                tail_relative = float(
                    tail_estimate / max(cumulative_absolute, 1e-300)
                )
    converged = bool(
        len(shell_records) >= stable_shells + 1
        and all(record.configurations > 0 for record in recent)
        and all(record.shell_absolute_sum > 0.0 for record in recent)
        and all(record.relative_increment <= relative_tolerance for record in recent)
        and all(record.l1_increment_fraction <= l1_tolerance for record in recent)
        and tail_relative is not None
        and tail_relative <= tail_tolerance
    )
    extrapolation = _aitken_extrapolation(
        tuple(record.partial_amplitude for record in shell_records)
    )
    return TwoVertexInternalSumResult(
        amplitude=complex(partial),
        sectors=tuple(sector_records),
        skipped_sectors=tuple(skipped_sector_records),
        shells=tuple(shell_records),
        formulation=backend.formulation,
        backend_name=backend.name,
        representation_label_kind=next(iter(label_kinds)),
        face_amplitude_convention=backend.face_amplitude_convention,
        backend_metadata=dict(getattr(backend, "metadata", {})),
        relative_tolerance=relative_tolerance,
        l1_tolerance=l1_tolerance,
        tail_tolerance=tail_tolerance,
        stable_shells=stable_shells,
        converged=converged,
        tail_absolute_estimate=tail_estimate,
        tail_relative_estimate=tail_relative,
        tail_ratio_bound=tail_ratio_bound,
        extrapolation=extrapolation,
    )


def scan_internal_regulators(
    cases: Sequence[InternalRegulatorCase],
    *,
    shell_relative_tolerance: float = 1e-3,
    shell_l1_tolerance: float = 1e-2,
    shell_tail_tolerance: float = 1e-2,
    shell_stable_shells: int = 2,
    regulator_relative_tolerance: float = 1e-2,
    regulator_stable_steps: int = 2,
) -> InternalRegulatorScan:
    """Compare complete internal sums along an ordered regulator path.

    A scan point may change the representation cutoff, the EPRL radial,
    quadrature, principal-series, or ``l`` cutoffs, or the CH finite-section
    cutoff.  Callers must vary one declared regulator path at a time if they
    want the successive differences to have a clean interpretation.

    ``stabilized`` concerns only the successive complete amplitudes.  It does
    not override a failed representation-shell diagnostic, and it is never a
    proof that a noncompact or refinement limit exists.
    """

    ordered = tuple(cases)
    if not ordered:
        raise ValueError("at least one regulator case is required")
    if len({case.label for case in ordered}) != len(ordered):
        raise ValueError("regulator case labels must be unique")
    if regulator_relative_tolerance <= 0.0:
        raise ValueError("regulator_relative_tolerance must be positive")
    if regulator_stable_steps < 1:
        raise ValueError("regulator_stable_steps must be positive")

    first_case = ordered[0]
    comparison_key = (
        first_case.backend.name,
        first_case.backend.formulation,
        first_case.backend.face_amplitude_convention,
        frozenset(item.label_kind for item in first_case.configurations),
        getattr(first_case.backend, "regulator_comparison_key", None),
    )
    for case in ordered[1:]:
        case_key = (
            case.backend.name,
            case.backend.formulation,
            case.backend.face_amplitude_convention,
            frozenset(item.label_kind for item in case.configurations),
            getattr(case.backend, "regulator_comparison_key", None),
        )
        if case_key != comparison_key:
            raise ValueError(
                "regulator cases must preserve formulation, physical data, "
                "representation kind, and face-weight convention"
            )

    results: list[TwoVertexInternalSumResult] = []
    records: list[InternalRegulatorRecord] = []
    previous: complex | None = None
    for case in ordered:
        result = sum_internal_sectors(
            case.configurations,
            case.backend,
            relative_tolerance=shell_relative_tolerance,
            l1_tolerance=shell_l1_tolerance,
            tail_tolerance=shell_tail_tolerance,
            stable_shells=shell_stable_shells,
        )
        if previous is None:
            absolute_change = None
            relative_change = None
        else:
            absolute_change = float(abs(result.amplitude - previous))
            scale = max(abs(result.amplitude), abs(previous), 1e-300)
            relative_change = float(absolute_change / scale)
        results.append(result)
        records.append(
            InternalRegulatorRecord(
                label=case.label,
                amplitude=result.amplitude,
                absolute_change=absolute_change,
                relative_change=relative_change,
                shell_converged=result.converged,
                last_shell_relative_change=result.last_shell_relative_change,
                last_shell_l1_fraction=result.last_shell_l1_fraction,
                shell_tail_relative_estimate=result.tail_relative_estimate,
            )
        )
        previous = result.amplitude

    changes = [
        record.relative_change
        for record in records
        if record.relative_change is not None
    ]
    recent = changes[-regulator_stable_steps:]
    stabilized = bool(
        len(changes) >= regulator_stable_steps
        and all(change <= regulator_relative_tolerance for change in recent)
    )
    return InternalRegulatorScan(
        records=tuple(records),
        results=tuple(results),
        relative_tolerance=regulator_relative_tolerance,
        stable_steps=regulator_stable_steps,
        stabilized=stabilized,
    )


def _validate_eprl_external_data(
    shared_node: int,
    external_spins: Mapping[tuple[int, int], float],
    external_intertwiners: Mapping[int, float],
) -> None:
    if shared_node not in K5_NODES:
        raise ValueError("a shared EPRL node must be one of the five K5 nodes")
    shared_edges = set(K5_NODE_EDGES[shared_node])
    expected_edges = set(K5_EDGES) - shared_edges
    if set(external_spins) != expected_edges:
        raise ValueError("external EPRL spins must label the six nonshared K5 faces")
    for spin in external_spins.values():
        validate_spin(float(spin))
    expected_nodes = set(K5_NODES) - {shared_node}
    if set(external_intertwiners) != expected_nodes:
        raise ValueError("external EPRL intertwiners must label four boundary nodes")
    for intertwiner in external_intertwiners.values():
        validate_spin(float(intertwiner))


@dataclass(frozen=True)
class EPRLTwoVertexInternalBackend:
    """Four-spin, all-shared-intertwiner Lorentzian EPRL adapter."""

    left_external_spins: Mapping[tuple[int, int], float]
    right_external_spins: Mapping[tuple[int, int], float]
    left_external_intertwiners: Mapping[int, float]
    right_external_intertwiners: Mapping[int, float]
    gamma: float = 1.2
    left_shared_node: int = 0
    right_shared_node: int = 0
    face_amplitude_power: float = 1.0
    l_cut: int = 0
    principal_j_max_padding: float = 4.0
    radial_cutoff: float = 0.8
    quadrature_points: int = 12
    integrator: str = "gauss"
    free_edges: tuple[tuple[int, int], ...] | None = None
    reuse_identical_vertices: bool = True
    name: str = "two-vertex-eprl-internal-sum"
    formulation: str = (
        "Lorentzian EPRL spacelike-tetrahedron control on a fixed two-vertex complex"
    )

    def __post_init__(self) -> None:
        _validate_eprl_external_data(
            self.left_shared_node,
            self.left_external_spins,
            self.left_external_intertwiners,
        )
        _validate_eprl_external_data(
            self.right_shared_node,
            self.right_external_spins,
            self.right_external_intertwiners,
        )
        if self.left_shared_node != self.right_shared_node:
            raise ValueError(
                "relabel both EPRL vertices to the same shared K5 node before gluing"
            )
        if self.gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if self.l_cut < 0:
            raise ValueError("l_cut must be nonnegative")
        if self.principal_j_max_padding < 0.0:
            raise ValueError("principal_j_max_padding must be nonnegative")
        if self.radial_cutoff <= 0.0 or self.quadrature_points < 2:
            raise ValueError("the EPRL radial cutoff and quadrature are invalid")
        if self.integrator not in {"gauss", "trapezoid"}:
            raise ValueError("integrator must be 'gauss' or 'trapezoid'")
        if not np.isfinite(self.face_amplitude_power):
            raise ValueError("face_amplitude_power must be finite")

    @property
    def face_amplitude_convention(self) -> str:
        return (
            f"product_f (2*j_f+1)^{self.face_amplitude_power:g}; "
            "shared-edge weight 1"
        )

    @property
    def regulator_comparison_key(self) -> tuple[object, ...]:
        """Physical inputs held fixed while numerical cutoffs are scanned."""

        return (
            self.gamma,
            self.left_shared_node,
            self.right_shared_node,
            tuple(sorted(self.left_external_spins.items())),
            tuple(sorted(self.right_external_spins.items())),
            tuple(sorted(self.left_external_intertwiners.items())),
            tuple(sorted(self.right_external_intertwiners.items())),
            self.face_amplitude_power,
        )

    @property
    def metadata(self) -> Mapping[str, object]:
        def edge_key(edge: tuple[int, int]) -> str:
            return f"{edge[0]}-{edge[1]}"

        return {
            "spacetime_signature": "+---",
            "simplicity_map": "(rho,k)=(gamma*j,j)",
            "gamma": self.gamma,
            "left_shared_node": self.left_shared_node,
            "right_shared_node": self.right_shared_node,
            "left_external_spins": {
                edge_key(edge): float(spin)
                for edge, spin in sorted(self.left_external_spins.items())
            },
            "right_external_spins": {
                edge_key(edge): float(spin)
                for edge, spin in sorted(self.right_external_spins.items())
            },
            "left_external_intertwiners": {
                str(node): float(channel)
                for node, channel in sorted(
                    self.left_external_intertwiners.items()
                )
            },
            "right_external_intertwiners": {
                str(node): float(channel)
                for node, channel in sorted(
                    self.right_external_intertwiners.items()
                )
            },
            "shared_intertwiner_basis": "canonical orthonormal SU(2) recoupling",
            "dual_pairing": "conjugate left coefficient vector",
            "l_cut": self.l_cut,
            "principal_j_max_padding": self.principal_j_max_padding,
            "radial_cutoff": self.radial_cutoff,
            "quadrature_points": self.quadrature_points,
            "integrator": self.integrator,
        }

    def _boundary_data(
        self,
        labels: _FourLabels,
        *,
        side: str,
    ) -> tuple[dict[tuple[int, int], float], dict[int, float], int]:
        if side == "left":
            node = self.left_shared_node
            spins = dict(self.left_external_spins)
            intertwiners = dict(self.left_external_intertwiners)
        elif side == "right":
            node = self.right_shared_node
            spins = dict(self.right_external_spins)
            intertwiners = dict(self.right_external_intertwiners)
        else:
            raise ValueError("side must be left or right")
        for edge, spin in zip(K5_NODE_EDGES[node], labels, strict=True):
            spins[edge] = spin
        return spins, intertwiners, node

    @staticmethod
    def _external_channels_admissible(
        spins: Mapping[tuple[int, int], float],
        intertwiners: Mapping[int, float],
        shared_node: int,
    ) -> bool:
        for node, intertwiner in intertwiners.items():
            if node == shared_node:
                continue
            legs = tuple(spins[edge] for edge in K5_NODE_EDGES[node])
            if intertwiner not in admissible_intertwiners(legs):
                return False
        return True

    def _vertex_vector(
        self,
        spins: Mapping[tuple[int, int], float],
        external_intertwiners: Mapping[int, float],
        shared_node: int,
        channels: tuple[float, ...],
        j_max: float,
    ) -> tuple[np.ndarray, tuple[EPRLVertexResult, ...]]:
        intertwiners = dict(external_intertwiners)
        intertwiners[shared_node] = channels[0]
        return eprl_boundary_coefficients(
            spins,
            intertwiners,
            shared_node,
            channels,
            gamma=self.gamma,
            l_cut=self.l_cut,
            free_edges=self.free_edges,
            gauge_fixed_node=shared_node,
            j_max=j_max,
            radial_cutoff=self.radial_cutoff,
            quadrature_points=self.quadrature_points,
            integrator=self.integrator,
        )

    def skip_reason(
        self,
        configuration: InternalRepresentationConfiguration,
    ) -> str:
        """Explain an EPRL sector rejected by boundary admissibility."""

        left_spins, left_intertwiners, left_node = self._boundary_data(
            configuration.labels, side="left"
        )
        right_spins, right_intertwiners, right_node = self._boundary_data(
            configuration.labels, side="right"
        )
        if not self._external_channels_admissible(
            left_spins, left_intertwiners, left_node
        ):
            return "left external intertwiner data are inadmissible"
        if not self._external_channels_admissible(
            right_spins, right_intertwiners, right_node
        ):
            return "right external intertwiner data are inadmissible"
        left_channels = admissible_intertwiners(
            tuple(left_spins[edge] for edge in K5_NODE_EDGES[left_node])
        )
        right_channels = admissible_intertwiners(
            tuple(right_spins[edge] for edge in K5_NODE_EDGES[right_node])
        )
        if not left_channels:
            return "left shared tetrahedron has no admissible intertwiner"
        if not right_channels:
            return "right shared tetrahedron has no admissible intertwiner"
        return "EPRL sector was not evaluated"

    def evaluate(
        self,
        configuration: InternalRepresentationConfiguration,
    ) -> InternalSectorAmplitude | None:
        if configuration.label_kind != "SU(2) j":
            raise ValueError("the EPRL backend requires SU(2) j labels")
        for spin in configuration.labels:
            validate_spin(spin)
        left_spins, left_intertwiners, left_node = self._boundary_data(
            configuration.labels, side="left"
        )
        right_spins, right_intertwiners, right_node = self._boundary_data(
            configuration.labels, side="right"
        )
        if not self._external_channels_admissible(
            left_spins, left_intertwiners, left_node
        ) or not self._external_channels_admissible(
            right_spins, right_intertwiners, right_node
        ):
            return None
        left_channels = admissible_intertwiners(
            tuple(left_spins[edge] for edge in K5_NODE_EDGES[left_node])
        )
        right_channels = admissible_intertwiners(
            tuple(right_spins[edge] for edge in K5_NODE_EDGES[right_node])
        )
        if not left_channels or not right_channels:
            return None
        if left_channels != right_channels:
            raise ValueError(
                "shared EPRL recoupling channels differ; provide an explicit basis map"
            )
        j_max = (
            max(*left_spins.values(), *right_spins.values())
            + self.l_cut
            + self.principal_j_max_padding
        )
        left, left_results = self._vertex_vector(
            left_spins, left_intertwiners, left_node, left_channels, j_max
        )
        identical = bool(
            self.reuse_identical_vertices
            and left_node == right_node
            and left_spins == right_spins
            and left_intertwiners == right_intertwiners
        )
        if identical:
            right = left.copy()
            right_results = left_results
        else:
            right, right_results = self._vertex_vector(
                right_spins,
                right_intertwiners,
                right_node,
                right_channels,
                j_max,
            )
        weight = complex(
            np.prod(
                [
                    (2.0 * spin + 1.0) ** self.face_amplitude_power
                    for spin in configuration.labels
                ]
            )
        )
        return InternalSectorAmplitude(
            configuration=configuration,
            left_coefficients=left,
            right_coefficients=right,
            gram_inverse=np.eye(len(left_channels), dtype=complex),
            channel_names=tuple(f"i={channel:g}" for channel in left_channels),
            representation_weight=weight,
            backend_name=self.name,
            diagnostics={
                "gamma": self.gamma,
                "l_cut": self.l_cut,
                "principal_j_max": j_max,
                "radial_cutoff": self.radial_cutoff,
                "quadrature_points": self.quadrature_points,
                "left_l_configurations": sum(
                    result.l_configurations for result in left_results
                ),
                "right_l_configurations": sum(
                    result.l_configurations for result in right_results
                ),
                "left_recoupling_terms": sum(
                    result.recoupling_terms for result in left_results
                ),
                "right_recoupling_terms": sum(
                    result.recoupling_terms for result in right_results
                ),
                "right_vertex_reused": int(identical),
            },
        )


@dataclass(frozen=True)
class PairedCHTwoVertexInternalBackend:
    """Equal-``k`` timelike CH sum with a nonorthogonal channel metric."""

    left_source: VertexSourceBackend
    right_source: VertexSourceBackend
    left_orientation: OrientationData
    right_orientation: OrientationData
    section_cutoff: int
    gamma: float = 1.2
    face_amplitude_power: float = 1.0
    name: str = "two-vertex-paired-ch-internal-sum"
    formulation: str = "paired-discrete CH on a fixed timelike two-vertex complex"

    def __post_init__(self) -> None:
        if self.section_cutoff < 2:
            raise ValueError("the CH finite-section cutoff must be at least two")
        if self.gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if not np.isfinite(self.face_amplitude_power):
            raise ValueError("face_amplitude_power must be finite")
        roles = {
            self.left_orientation.boundary_role,
            self.right_orientation.boundary_role,
        }
        if roles != {BoundaryRole.INCOMING, BoundaryRole.OUTGOING}:
            raise ValueError("CH gluing requires opposite shared-boundary roles")

    @property
    def face_amplitude_convention(self) -> str:
        return (
            f"product_f (2*k_f-1)^{self.face_amplitude_power:g}; "
            "shared-edge weight 1; equal-k paired sector"
        )

    @property
    def regulator_comparison_key(self) -> tuple[object, ...]:
        """Physical source and orientation data held fixed in cutoff scans."""

        return (
            self.gamma,
            _vertex_source_comparison_key(self.left_source),
            _vertex_source_comparison_key(self.right_source),
            self.left_orientation,
            self.right_orientation,
            self.face_amplitude_power,
        )

    @property
    def metadata(self) -> Mapping[str, object]:
        def orientation_payload(orientation: OrientationData) -> dict[str, object]:
            return {
                "boundary_role": orientation.boundary_role.value,
                "face_coorientations": list(orientation.face_coorientations),
                "tetrahedron_handedness": orientation.tetrahedron_handedness,
                "normal_time_orientation": orientation.normal_time_orientation,
                "simplex_branch": orientation.simplex_branch,
                "wedge_orientations": list(orientation.wedge_orientations),
                "globally_time_orientable": orientation.globally_time_orientable,
            }

        return {
            "spacetime_signature": "+---",
            "gamma": self.gamma,
            "left_source": getattr(
                self.left_source, "name", type(self.left_source).__name__
            ),
            "right_source": getattr(
                self.right_source, "name", type(self.right_source).__name__
            ),
            "left_boundary_role": self.left_orientation.boundary_role.value,
            "right_boundary_role": self.right_orientation.boundary_role.value,
            "left_orientation": orientation_payload(self.left_orientation),
            "right_orientation": orientation_payload(self.right_orientation),
            "sheet_pattern": "D+,D-,D+,D-",
            "shared_intertwiner_basis": "two nonorthogonal paired SU(1,1) channels",
            "section_cutoff": self.section_cutoff,
            "implemented_representation_domain": "equal-k diagonal only",
        }

    def evaluate(
        self,
        configuration: InternalRepresentationConfiguration,
    ) -> InternalSectorAmplitude:
        if configuration.label_kind != "SU(1,1) paired-discrete k":
            raise ValueError("the paired CH backend requires discrete k labels")
        k = configuration.labels[0]
        if any(abs(value - k) > 1e-12 for value in configuration.labels):
            raise NotImplementedError(
                "the current CH intertwiner backend supports only equal-k faces"
            )
        tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=k, gamma=self.gamma)
        basis = TimelikeIntertwinerBasis.paired_discrete_series(
            tetrahedron, self.section_cutoff
        )
        left = self.left_source.evaluate(
            tetrahedron, basis, self.left_orientation
        )
        right = self.right_source.evaluate(
            tetrahedron, basis, self.right_orientation
        )
        invariance = basis.invariance_residuals()
        weight = complex(
            np.prod(
                [
                    (2.0 * value - 1.0) ** self.face_amplitude_power
                    for value in configuration.labels
                ]
            )
        )
        diagnostics: dict[str, _DiagnosticValue] = {
            "gamma": self.gamma,
            "section_cutoff": self.section_cutoff,
            "max_intertwiner_invariance_residual": max(invariance.values()),
            "basis_gram_condition_number": float(np.linalg.cond(basis.gram)),
        }
        for side, amplitude in (("left", left), ("right", right)):
            if "max_tail_probability" in amplitude.diagnostics:
                diagnostics[f"{side}_max_tail_probability"] = amplitude.diagnostics[
                    "max_tail_probability"
                ]
        return InternalSectorAmplitude(
            configuration=configuration,
            left_coefficients=left.coefficients,
            right_coefficients=right.coefficients,
            gram_inverse=basis.gram_inverse,
            channel_names=basis.channel_names,
            representation_weight=weight,
            backend_name=self.name,
            diagnostics=diagnostics,
        )


def reference_eprl_internal_backend(
    *,
    gamma: float = 1.2,
    face_amplitude_power: float = 1.0,
    l_cut: int = 0,
    principal_j_max_padding: float = 3.0,
    radial_cutoff: float = 0.5,
    quadrature_points: int = 6,
    integrator: str = "gauss",
) -> EPRLTwoVertexInternalBackend:
    """Low-spin symmetric fixture with admissible ``j=1/2+n`` shells."""

    shared_node = 0
    external_edges = set(K5_EDGES) - set(K5_NODE_EDGES[shared_node])
    external_spins = {edge: 1.5 for edge in external_edges}
    external_intertwiners = {node: 1.0 for node in K5_NODES if node != shared_node}
    return EPRLTwoVertexInternalBackend(
        left_external_spins=external_spins,
        right_external_spins=external_spins,
        left_external_intertwiners=external_intertwiners,
        right_external_intertwiners=external_intertwiners,
        gamma=gamma,
        left_shared_node=shared_node,
        right_shared_node=shared_node,
        face_amplitude_power=face_amplitude_power,
        l_cut=l_cut,
        principal_j_max_padding=principal_j_max_padding,
        radial_cutoff=radial_cutoff,
        quadrature_points=quadrature_points,
        integrator=integrator,
    )


def reference_paired_ch_internal_backend(
    *,
    section_cutoff: int = 6,
    mismatch: float = 0.025,
    gamma: float = 1.2,
    face_amplitude_power: float = 1.0,
) -> PairedCHTwoVertexInternalBackend:
    from .experiment import reference_orientations, reference_sources

    left_orientation, right_orientation = reference_orientations()
    left_source, right_source = reference_sources(mismatch)
    return PairedCHTwoVertexInternalBackend(
        left_source=left_source,
        right_source=right_source,
        left_orientation=left_orientation,
        right_orientation=right_orientation,
        section_cutoff=section_cutoff,
        gamma=gamma,
        face_amplitude_power=face_amplitude_power,
    )


def _complex_payload(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def internal_sum_payload(result: TwoVertexInternalSumResult) -> dict[str, object]:
    """Stable JSON representation for ledgers and command-line runs."""

    return {
        "schema": "timelike-foam-two-vertex-internal-sum-v1",
        "formulation": result.formulation,
        "backend": result.backend_name,
        "evidence": result.evidence.value,
        "representation_label_kind": result.representation_label_kind,
        "contraction_convention": "sum_lambda w(lambda) c_L^dagger G^-1 c_R",
        "face_amplitude_convention": result.face_amplitude_convention,
        "backend_metadata": dict(result.backend_metadata),
        "amplitude": _complex_payload(result.amplitude),
        "converged": result.converged,
        "relative_tolerance": result.relative_tolerance,
        "l1_tolerance": result.l1_tolerance,
        "tail_tolerance": result.tail_tolerance,
        "stable_shells": result.stable_shells,
        "tail_absolute_estimate": result.tail_absolute_estimate,
        "tail_relative_estimate": result.tail_relative_estimate,
        "tail_ratio_bound": result.tail_ratio_bound,
        "extrapolation": (
            None
            if result.extrapolation is None
            else {
                "value": _complex_payload(result.extrapolation.value),
                "last_partial_difference": (
                    result.extrapolation.last_partial_difference
                ),
                "shells_used": result.extrapolation.shells_used,
                "method": result.extrapolation.method,
            }
        ),
        "shells": [
            {
                "shell": record.shell,
                "configurations": record.configurations,
                "skipped_configurations": record.skipped_configurations,
                "cumulative_configurations": record.cumulative_configurations,
                "channel_pairs": record.channel_pairs,
                "nonzero_channel_terms": record.nonzero_channel_terms,
                "shell_amplitude": _complex_payload(record.shell_amplitude),
                "partial_amplitude": _complex_payload(record.partial_amplitude),
                "shell_absolute_sum": record.shell_absolute_sum,
                "cumulative_absolute_sum": record.cumulative_absolute_sum,
                "relative_increment": record.relative_increment,
                "l1_increment_fraction": record.l1_increment_fraction,
                "cancellation_ratio": record.cancellation_ratio,
                "phase_change": record.phase_change,
            }
            for record in result.shells
        ],
        "sectors": [
            {
                "labels": list(record.labels),
                "shell": record.shell,
                "channels": record.channels,
                "channel_pairs": record.channel_pairs,
                "nonzero_channel_terms": record.nonzero_channel_terms,
                "contribution": _complex_payload(record.contribution),
                "absolute_term_sum": record.absolute_term_sum,
                "representation_weight": _complex_payload(
                    record.representation_weight
                ),
                "left_norm": record.left_norm,
                "right_norm": record.right_norm,
                "gram_condition_number": record.gram_condition_number,
                "diagnostics": dict(record.diagnostics),
            }
            for record in result.sectors
        ],
        "skipped_sectors": [
            {
                "labels": list(record.labels),
                "shell": record.shell,
                "label_kind": record.label_kind,
                "reason": record.reason,
            }
            for record in result.skipped_sectors
        ],
    }


def internal_regulator_scan_payload(
    scan: InternalRegulatorScan,
) -> dict[str, object]:
    """Stable JSON representation of a multi-regulator convergence scan."""

    return {
        "schema": "timelike-foam-two-vertex-regulator-scan-v1",
        "evidence": scan.evidence.value,
        "relative_tolerance": scan.relative_tolerance,
        "stable_steps": scan.stable_steps,
        "stabilized": scan.stabilized,
        "path_converged": scan.path_converged,
        "records": [
            {
                "label": record.label,
                "amplitude": _complex_payload(record.amplitude),
                "absolute_change": record.absolute_change,
                "relative_change": record.relative_change,
                "shell_converged": record.shell_converged,
                "last_shell_relative_change": (
                    record.last_shell_relative_change
                ),
                "last_shell_l1_fraction": record.last_shell_l1_fraction,
                "shell_tail_relative_estimate": (
                    record.shell_tail_relative_estimate
                ),
            }
            for record in scan.records
        ],
        "results": [internal_sum_payload(result) for result in scan.results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sum two-vertex internal representations and intertwiners"
    )
    parser.add_argument("--backend", choices=("ch", "eprl"), default="ch")
    parser.add_argument("--shell-cutoff", type=int)
    parser.add_argument("--gamma", type=float, default=1.2)
    parser.add_argument("--minimum-k", type=float, default=1.5)
    parser.add_argument("--k-step", type=float, default=0.5)
    parser.add_argument(
        "--minimum-spins",
        type=float,
        nargs=4,
        default=(0.5, 0.5, 0.5, 0.5),
        metavar=("J0", "J1", "J2", "J3"),
    )
    parser.add_argument("--section-cutoff", type=int, default=6)
    parser.add_argument("--face-amplitude-power", type=float, default=1.0)
    parser.add_argument("--mismatch", type=float, default=0.025)
    parser.add_argument("--l-cut", type=int, default=0)
    parser.add_argument("--principal-j-max-padding", type=float, default=3.0)
    parser.add_argument("--radial-cutoff", type=float, default=0.5)
    parser.add_argument("--quadrature-points", type=int, default=6)
    parser.add_argument(
        "--integrator", choices=("gauss", "trapezoid"), default="gauss"
    )
    parser.add_argument("--relative-tolerance", type=float, default=1e-3)
    parser.add_argument("--l1-tolerance", type=float, default=1e-2)
    parser.add_argument("--tail-tolerance", type=float, default=1e-2)
    parser.add_argument("--stable-shells", type=int, default=2)
    parser.add_argument("--require-convergence", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)

    if arguments.backend == "ch":
        shell_cutoff = 3 if arguments.shell_cutoff is None else arguments.shell_cutoff
        if shell_cutoff < 0:
            raise ValueError("shell_cutoff must be nonnegative")
        configurations = paired_ch_internal_configurations(
            tuple(
                arguments.minimum_k + arguments.k_step * shell
                for shell in range(shell_cutoff + 1)
            )
        )
        backend: InternalSectorBackend = reference_paired_ch_internal_backend(
            section_cutoff=arguments.section_cutoff,
            mismatch=arguments.mismatch,
            gamma=arguments.gamma,
            face_amplitude_power=arguments.face_amplitude_power,
        )
    else:
        shell_cutoff = 1 if arguments.shell_cutoff is None else arguments.shell_cutoff
        configurations = eprl_internal_configurations(
            arguments.minimum_spins,
            shell_cutoff=shell_cutoff,
        )
        backend = reference_eprl_internal_backend(
            gamma=arguments.gamma,
            face_amplitude_power=arguments.face_amplitude_power,
            l_cut=arguments.l_cut,
            principal_j_max_padding=arguments.principal_j_max_padding,
            radial_cutoff=arguments.radial_cutoff,
            quadrature_points=arguments.quadrature_points,
            integrator=arguments.integrator,
        )
    result = sum_internal_sectors(
        configurations,
        backend,
        relative_tolerance=arguments.relative_tolerance,
        l1_tolerance=arguments.l1_tolerance,
        tail_tolerance=arguments.tail_tolerance,
        stable_shells=arguments.stable_shells,
    )
    payload = internal_sum_payload(result)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result.converged or not arguments.require_convergence else 2


if __name__ == "__main__":
    raise SystemExit(main())
