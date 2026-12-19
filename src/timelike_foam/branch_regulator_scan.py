"""Branch selection under removal of the paired CH regulators.

The orientation-transport manuscript exposes a 2x2 matrix of branch-resolved
two-vertex amplitudes ``A[sigma_L, sigma_R]`` but does not claim a branch
selection, because no scan removed the CH regulators. This module performs that
scan for the bundled reduced CH source on the equal-``k`` paired-discrete slice.

Two regulators are removed:

* the SU(1,1) finite-section cutoff ``N`` of every discrete-series face, by two
  independent routes: a Richardson fit in ``1/N`` and a direct section-free
  evaluation (identity shared-intertwiner metric and packets converged to
  machine precision);
* the representation-shell cutoff ``k_max`` of the internal face sum.

The branch-selection observables are scale-free ratios of the four complete
(shell-summed, inverse-Gram glued) branch amplitudes, so they do not depend on
the distributional ``N**2`` normalization of the pair singlets. The scan is a
Tier B statement about the reduced source. It does not replace the full
mixed-causal CH vertex, generic four-label sums, or geometrically derived
channel actions.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply

from .conventions import CHSeries, EvidenceTier
from .experiment import reference_sources
from .geometry import SharedTimelikeTetrahedron
from .representations import (
    coherent_tail_bound,
    discrete_series_generators,
    perelomov_coherent_state,
)
from .vertex import CoherentCHVertexSource

BRANCH_ORDER = (1, -1)
REFERENCE_LEFT_ACTIONS = (0.73, 1.11)
REFERENCE_RIGHT_ACTIONS = (0.69, 1.05)


class ActionScaling(str, Enum):
    """How the external channel actions depend on the face label ``k``.

    ``fixed`` keeps the manuscript's k-independent reference actions.
    ``area`` scales them linearly with ``k`` (Regge actions are linear in the
    face areas), which is the semiclassically relevant case but is an input of
    this scan, not a derived CH stationary phase.
    """

    FIXED = "fixed"
    AREA = "area"


@dataclass(frozen=True)
class BranchScanSettings:
    """Physical data held fixed while the numerical regulators are removed."""

    gamma: float = 1.2
    mismatch: float = 0.025
    face_amplitude_power: float = 1.0
    action_scaling: ActionScaling = ActionScaling.FIXED
    reference_k: float = 1.5
    left_actions: tuple[float, float] = REFERENCE_LEFT_ACTIONS
    right_actions: tuple[float, float] = REFERENCE_RIGHT_ACTIONS

    def __post_init__(self) -> None:
        if self.gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if not isfinite(self.face_amplitude_power):
            raise ValueError("face_amplitude_power must be finite")
        if self.reference_k < 1.0:
            raise ValueError("reference_k must be at least 1")
        object.__setattr__(self, "action_scaling", ActionScaling(self.action_scaling))
        for actions in (self.left_actions, self.right_actions):
            if len(actions) != 2 or not all(isfinite(value) for value in actions):
                raise ValueError("channel actions must be two finite numbers")

    def actions(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        factor = 1.0
        if self.action_scaling is ActionScaling.AREA:
            factor = k / self.reference_k
        return (
            factor * np.asarray(self.left_actions, dtype=float),
            factor * np.asarray(self.right_actions, dtype=float),
        )

    def payload(self) -> dict[str, object]:
        return {
            "gamma": self.gamma,
            "mismatch": self.mismatch,
            "face_amplitude_power": self.face_amplitude_power,
            "face_weight": f"product over four shared faces of (2*k-1)^{self.face_amplitude_power:g}",
            "action_scaling": self.action_scaling.value,
            "reference_k": self.reference_k,
            "left_actions": list(self.left_actions),
            "right_actions": list(self.right_actions),
        }


def shell_labels(k_max: float) -> tuple[float, ...]:
    """Paired-discrete labels ``k=3/2, 2, ..., k_max``."""

    if k_max < 1.5 or abs(2.0 * k_max - round(2.0 * k_max)) > 1e-12:
        raise ValueError("k_max must be a half-integer >= 3/2")
    count = round(2.0 * (k_max - 1.5)) + 1
    return tuple(1.5 + 0.5 * index for index in range(count))


def paired_section_gram(cutoff: int) -> np.ndarray:
    """Exact Gram matrix of the two normalized paired channels at cutoff ``N``.

    Each channel is ``N**-1`` times a sum of ``N**2`` basis tensors; the two
    channels share the ``N`` tensors with ``p=q``. This equals
    ``TimelikeIntertwinerBasis.paired_discrete_series(...).gram`` without
    building the ``N**4`` ambient vectors.
    """

    if cutoff < 2:
        raise ValueError("cutoff must be at least 2")
    overlap = 1.0 / float(cutoff)
    return np.array([[1.0, overlap], [overlap, 1.0]], dtype=complex)


def _packets(
    k: float,
    cutoff: int,
    source: CoherentCHVertexSource,
    series: Sequence[CHSeries],
) -> list[np.ndarray]:
    packets = []
    for face_series, zeta, rapidity in zip(
        series, source.zetas, source.rapidities, strict=True
    ):
        state = perelomov_coherent_state(k, zeta, cutoff, face_series)
        generator = discrete_series_generators(k, cutoff, face_series).k1
        # Same action as SU11Generators.boost(rapidity) @ state, without forming
        # the dense N x N exponential.
        state = expm_multiply(csr_matrix(-1j * float(rapidity) * generator), state)
        packets.append(state / np.linalg.norm(state))
    return packets


@lru_cache(maxsize=4096)
def _cached_channel_coefficients(
    k: float,
    cutoff: int,
    source: CoherentCHVertexSource,
    gamma: float,
) -> tuple[complex, complex]:
    values = _paired_channel_coefficients(k, cutoff, source, gamma)
    return complex(values[0]), complex(values[1])


def paired_channel_coefficients(
    k: float,
    cutoff: int,
    source: CoherentCHVertexSource,
    gamma: float = 1.2,
) -> np.ndarray:
    """Factorized covariant coefficients of the reduced source at cutoff ``N``.

    Identical to :func:`timelike_foam.benchmark.factorized_reduced_coefficients`
    but without building the dense ``N**4`` intertwiner basis. Results are
    cached because every branch and every scan setting reuses them.
    """

    return np.asarray(
        _cached_channel_coefficients(float(k), int(cutoff), source, float(gamma)),
        dtype=complex,
    )


def _paired_channel_coefficients(
    k: float,
    cutoff: int,
    source: CoherentCHVertexSource,
    gamma: float = 1.2,
) -> np.ndarray:
    tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=k, gamma=gamma)
    series = tuple(face.series for face in tetrahedron.faces)
    plus = tuple(i for i, s in enumerate(series) if s is CHSeries.DISCRETE_PLUS)
    minus = tuple(i for i, s in enumerate(series) if s is CHSeries.DISCRETE_MINUS)
    packets = _packets(k, cutoff, source, series)

    def pair(left: int, right: int) -> complex:
        return complex(np.dot(packets[left], packets[right]))

    direct = pair(plus[0], minus[0]) * pair(plus[1], minus[1]) / cutoff
    crossed = pair(plus[0], minus[1]) * pair(plus[1], minus[0]) / cutoff
    return np.asarray(source.channel_source, dtype=complex) * np.array(
        [direct, crossed], dtype=complex
    )


def _sector_coefficients(
    k: float,
    cutoff: int,
    gamma: float,
    sources: tuple[CoherentCHVertexSource, CoherentCHVertexSource],
) -> tuple[np.ndarray, np.ndarray, float]:
    left = paired_channel_coefficients(k, cutoff, sources[0], gamma)
    right = paired_channel_coefficients(k, cutoff, sources[1], gamma)
    tail = max(
        coherent_tail_bound(k, zeta, cutoff)
        for source in sources
        for zeta in source.zetas
    )
    return left, right, tail


def _branch_contract(
    left: np.ndarray,
    right: np.ndarray,
    metric_inverse: np.ndarray,
    left_actions: np.ndarray,
    right_actions: np.ndarray,
) -> np.ndarray:
    matrix = np.zeros((2, 2), dtype=complex)
    for i, sigma_left in enumerate(BRANCH_ORDER):
        phased_left = np.exp(1j * sigma_left * left_actions) * left
        for j, sigma_right in enumerate(BRANCH_ORDER):
            phased_right = np.exp(1j * sigma_right * right_actions) * right
            matrix[i, j] = phased_left.conj() @ metric_inverse @ phased_right
    return matrix


@dataclass(frozen=True)
class BranchShellTerm:
    k: float
    matrix: np.ndarray
    max_tail_probability: float

    @property
    def l1(self) -> float:
        return float(np.sum(np.abs(self.matrix)))


def branch_shell_terms(
    settings: BranchScanSettings,
    k_max: float,
    section_cutoff: int | None,
    *,
    limit_packet_cutoff: int = 96,
) -> tuple[BranchShellTerm, ...]:
    """Renormalized per-shell branch matrices.

    With a finite ``section_cutoff`` the exact finite-section Gram inverse is
    used and the amplitude is multiplied by the distributional factor ``N**2``.
    With ``section_cutoff=None`` the section-free limit is evaluated: the
    shared-intertwiner metric is the identity and the pair singlets are
    normalized by ``N`` at a packet cutoff whose omitted tail is reported.
    """

    if section_cutoff is not None and section_cutoff < 2:
        raise ValueError("section_cutoff must be at least 2")
    if limit_packet_cutoff < 8:
        raise ValueError("limit_packet_cutoff must be at least 8")
    sources = reference_sources(settings.mismatch)
    terms: list[BranchShellTerm] = []
    for k in shell_labels(k_max):
        cutoff = limit_packet_cutoff if section_cutoff is None else section_cutoff
        left, right, tail = _sector_coefficients(k, cutoff, settings.gamma, sources)
        if section_cutoff is None:
            metric_inverse = np.eye(2, dtype=complex)
        else:
            metric_inverse = np.linalg.inv(paired_section_gram(cutoff))
        scale = float(cutoff) ** 2
        weight = (2.0 * k - 1.0) ** (4.0 * settings.face_amplitude_power)
        left_actions, right_actions = settings.actions(k)
        matrix = scale * weight * _branch_contract(
            left, right, metric_inverse, left_actions, right_actions
        )
        terms.append(BranchShellTerm(k=k, matrix=matrix, max_tail_probability=tail))
    return tuple(terms)


@dataclass(frozen=True)
class BranchSelectionObservables:
    """Scale-free summaries of a branch matrix in order ``(+1,-1)``.

    ``compatibility_contrast`` is ``(|A++|+|A--|-|A+-|-|A-+|)/sum|A|``: positive
    values mean globally consistent branch pairs dominate. ``diagonal_asymmetry``
    is ``(|A++|-|A--|)/(|A++|+|A--|)``: it measures selection of one global
    orientation over the other.
    """

    weights: np.ndarray
    compatibility_contrast: float
    diagonal_asymmetry: float

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> BranchSelectionObservables:
        magnitudes = np.abs(np.asarray(matrix, dtype=complex))
        if magnitudes.shape != (2, 2):
            raise ValueError("branch matrix must have shape (2,2)")
        total = float(np.sum(magnitudes))
        if total == 0.0 or not isfinite(total):
            raise ValueError("branch matrix must be finite and nonzero")
        diagonal = magnitudes[0, 0] + magnitudes[1, 1]
        off_diagonal = magnitudes[0, 1] + magnitudes[1, 0]
        asymmetry = (
            0.0
            if diagonal == 0.0
            else float((magnitudes[0, 0] - magnitudes[1, 1]) / diagonal)
        )
        return cls(
            weights=magnitudes / total,
            compatibility_contrast=float((diagonal - off_diagonal) / total),
            diagonal_asymmetry=asymmetry,
        )

    def vector(self) -> np.ndarray:
        return np.concatenate(
            (
                [self.compatibility_contrast, self.diagonal_asymmetry],
                self.weights.ravel(),
            )
        )

    def distance(self, other: BranchSelectionObservables) -> float:
        return float(np.max(np.abs(self.vector() - other.vector())))

    def payload(self) -> dict[str, object]:
        return {
            "compatibility_contrast": self.compatibility_contrast,
            "diagonal_asymmetry": self.diagonal_asymmetry,
            "weights": self.weights.tolist(),
        }


@dataclass(frozen=True)
class BranchRegulatorPoint:
    """Complete branch matrix at one ``(N, k_max)`` regulator point."""

    section_cutoff: int | None
    k_max: float
    matrix: np.ndarray
    observables: BranchSelectionObservables
    last_shell_l1_fraction: float
    cumulative_l1: float
    max_tail_probability: float

    def payload(self) -> dict[str, object]:
        return {
            "section_cutoff": self.section_cutoff,
            "k_max": self.k_max,
            "matrix": [
                [{"real": float(v.real), "imag": float(v.imag)} for v in row]
                for row in self.matrix
            ],
            "observables": self.observables.payload(),
            "last_shell_l1_fraction": self.last_shell_l1_fraction,
            "cumulative_l1": self.cumulative_l1,
            "max_tail_probability": self.max_tail_probability,
        }


def _points_from_terms(
    terms: Sequence[BranchShellTerm],
    section_cutoff: int | None,
    k_maxes: Sequence[float],
) -> list[BranchRegulatorPoint]:
    points: list[BranchRegulatorPoint] = []
    for k_max in k_maxes:
        selected = [term for term in terms if term.k <= k_max + 1e-12]
        matrix = np.sum([term.matrix for term in selected], axis=0)
        cumulative = float(sum(term.l1 for term in selected))
        points.append(
            BranchRegulatorPoint(
                section_cutoff=section_cutoff,
                k_max=float(k_max),
                matrix=matrix,
                observables=BranchSelectionObservables.from_matrix(matrix),
                last_shell_l1_fraction=selected[-1].l1 / cumulative,
                cumulative_l1=cumulative,
                max_tail_probability=max(t.max_tail_probability for t in selected),
            )
        )
    return points


@dataclass(frozen=True)
class SectionExtrapolation:
    """Removal of ``N`` at fixed ``k_max`` by two independent routes."""

    k_max: float
    richardson: BranchSelectionObservables
    richardson_systematic: float
    section_free: BranchSelectionObservables
    route_difference: float
    last_step_change: float

    def payload(self) -> dict[str, object]:
        return {
            "k_max": self.k_max,
            "richardson_quadratic_in_inverse_N": self.richardson.payload(),
            "richardson_linear_vs_quadratic": self.richardson_systematic,
            "section_free_limit": self.section_free.payload(),
            "richardson_vs_section_free": self.route_difference,
            "last_finite_N_step_change": self.last_step_change,
        }


def _extrapolate_observables(
    points: Sequence[BranchRegulatorPoint],
) -> tuple[BranchSelectionObservables, float]:
    x = np.asarray([1.0 / float(point.section_cutoff or 0) for point in points])
    y = np.asarray([point.observables.vector() for point in points])
    quadratic = np.array([np.polyfit(x, y[:, i], 2)[-1] for i in range(y.shape[1])])
    linear = np.array([np.polyfit(x[-3:], y[-3:, i], 1)[-1] for i in range(y.shape[1])])
    weights = quadratic[2:].reshape(2, 2)
    observables = BranchSelectionObservables(
        weights=weights,
        compatibility_contrast=float(quadratic[0]),
        diagonal_asymmetry=float(quadratic[1]),
    )
    return observables, float(np.max(np.abs(quadratic - linear)))


@dataclass(frozen=True)
class BranchRegulatorRemovalResult:
    settings: BranchScanSettings
    section_cutoffs: tuple[int, ...]
    k_maxes: tuple[float, ...]
    grid: tuple[BranchRegulatorPoint, ...]
    section_free: tuple[BranchRegulatorPoint, ...]
    section_extrapolations: tuple[SectionExtrapolation, ...]
    joint_path: tuple[BranchRegulatorPoint, ...]
    tolerance: float
    limit_packet_cutoff: int
    limit_packet_check: float
    section_converged: bool
    shell_converged: bool
    joint_path_converged: bool
    evidence: EvidenceTier = EvidenceTier.TRUNCATED
    scope: dict[str, object] = field(default_factory=dict)

    @property
    def converged(self) -> bool:
        return self.section_converged and self.shell_converged and self.joint_path_converged

    @property
    def limit(self) -> BranchRegulatorPoint:
        """Section-free point at the largest shell cutoff."""

        return self.section_free[-1]

    @property
    def shell_last_step_change(self) -> float:
        return self.section_free[-1].observables.distance(
            self.section_free[-2].observables
        )

    @property
    def joint_path_last_step_change(self) -> float:
        return self.joint_path[-1].observables.distance(
            self.joint_path[-2].observables
        )

    def verdict(self) -> str:
        if not self.converged:
            return "branch observables not regulator-stable at the stated tolerance"
        contrast = self.limit.observables.compatibility_contrast
        asymmetry = self.limit.observables.diagonal_asymmetry
        margin = max(self.tolerance, self.shell_last_step_change)
        parts = []
        if contrast > margin:
            parts.append("compatible branch pairs dominate")
        elif contrast < -margin:
            parts.append("incompatible branch pairs dominate")
        else:
            parts.append("no compatibility preference beyond the regulator margin")
        if abs(asymmetry) > margin:
            parts.append(
                "one global orientation is favoured "
                f"(sigma={'+1' if asymmetry > 0 else '-1'})"
            )
        else:
            parts.append("the two compatible orientations are not distinguished")
        return "; ".join(parts)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "timelike-foam-branch-regulator-scan-v1",
            "settings": self.settings.payload(),
            "section_cutoffs": list(self.section_cutoffs),
            "k_maxes": list(self.k_maxes),
            "tolerance": self.tolerance,
            "limit_packet_cutoff": self.limit_packet_cutoff,
            "limit_packet_check": self.limit_packet_check,
            "section_converged": self.section_converged,
            "shell_converged": self.shell_converged,
            "joint_path_converged": self.joint_path_converged,
            "converged": self.converged,
            "shell_last_step_change": self.shell_last_step_change,
            "joint_path_last_step_change": self.joint_path_last_step_change,
            "verdict": self.verdict(),
            "limit": self.limit.payload(),
            "section_extrapolations": [
                item.payload() for item in self.section_extrapolations
            ],
            "section_free": [point.payload() for point in self.section_free],
            "joint_path": [point.payload() for point in self.joint_path],
            "grid": [point.payload() for point in self.grid],
            "evidence": self.evidence.value,
            "scope": self.scope,
        }


def scan_branch_regulator_removal(
    settings: BranchScanSettings | None = None,
    *,
    section_cutoffs: Sequence[int] = (8, 12, 16, 24, 32, 48),
    k_maxes: Sequence[float] = (3.0, 6.0, 12.0, 24.0),
    tolerance: float = 1e-2,
    limit_packet_cutoff: int = 96,
) -> BranchRegulatorRemovalResult:
    """Remove ``N`` and ``k_max`` and test convergence of branch selection.

    Convergence criteria, each at ``tolerance`` in the max-norm of all branch
    observables:

    * section: at every ``k_max`` the last finite-``N`` step and the gap between
      the Richardson extrapolation and the section-free limit are small;
    * shell: in the section-free limit, the last ``k_max`` step and the last
      shell's share of the cumulative L1 norm are small;
    * joint path: along the diagonal ``(N_i, k_max_i)`` both regulators move
      together and the last step is small.
    """

    settings = settings or BranchScanSettings()
    cutoffs = tuple(sorted({int(value) for value in section_cutoffs}))
    shells = tuple(sorted({float(value) for value in k_maxes}))
    if len(cutoffs) < 4:
        raise ValueError("at least four section cutoffs are required")
    if len(shells) < 2:
        raise ValueError("at least two shell cutoffs are required")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    grid: list[BranchRegulatorPoint] = []
    by_cutoff: dict[int, list[BranchRegulatorPoint]] = {}
    for cutoff in cutoffs:
        terms = branch_shell_terms(settings, shells[-1], cutoff)
        points = _points_from_terms(terms, cutoff, shells)
        by_cutoff[cutoff] = points
        grid.extend(points)

    free_terms = branch_shell_terms(
        settings, shells[-1], None, limit_packet_cutoff=limit_packet_cutoff
    )
    section_free = _points_from_terms(free_terms, None, shells)
    check_terms = branch_shell_terms(
        settings, shells[-1], None, limit_packet_cutoff=2 * limit_packet_cutoff
    )
    check_points = _points_from_terms(check_terms, None, shells)
    limit_check = max(
        a.observables.distance(b.observables)
        for a, b in zip(section_free, check_points, strict=True)
    )

    extrapolations: list[SectionExtrapolation] = []
    for index, k_max in enumerate(shells):
        column = [by_cutoff[cutoff][index] for cutoff in cutoffs]
        richardson, systematic = _extrapolate_observables(column)
        extrapolations.append(
            SectionExtrapolation(
                k_max=k_max,
                richardson=richardson,
                richardson_systematic=systematic,
                section_free=section_free[index].observables,
                route_difference=richardson.distance(section_free[index].observables),
                last_step_change=column[-1].observables.distance(
                    column[-2].observables
                ),
            )
        )
    section_converged = limit_check < tolerance and all(
        item.route_difference < tolerance and item.last_step_change < tolerance
        for item in extrapolations
    )

    shell_change = section_free[-1].observables.distance(section_free[-2].observables)
    shell_converged = (
        shell_change < tolerance and section_free[-1].last_shell_l1_fraction < tolerance
    )

    path_length = min(len(cutoffs), len(shells))
    joint_cutoffs = cutoffs[-path_length:]
    joint_path = tuple(
        by_cutoff[cutoff][index] for index, cutoff in enumerate(joint_cutoffs)
    ) + (section_free[-1],)
    joint_change = joint_path[-1].observables.distance(joint_path[-2].observables)
    joint_converged = (
        joint_change < tolerance and joint_path[-1].last_shell_l1_fraction < tolerance
    )

    return BranchRegulatorRemovalResult(
        settings=settings,
        section_cutoffs=cutoffs,
        k_maxes=shells,
        grid=tuple(grid),
        section_free=tuple(section_free),
        section_extrapolations=tuple(extrapolations),
        joint_path=joint_path,
        tolerance=tolerance,
        limit_packet_cutoff=limit_packet_cutoff,
        limit_packet_check=limit_check,
        section_converged=section_converged,
        shell_converged=shell_converged,
        joint_path_converged=joint_converged,
        scope={
            "vertex_source": "bundled reduced coherent CH boundary source",
            "full_CH_vertex": False,
            "representation_domain": "equal-k paired-discrete D+,D-,D+,D- diagonal",
            "generic_four_label_sum": False,
            "channel_actions": "external inputs, not derived CH stationary phases",
            "regulators_removed": ["SU(1,1) finite section N", "shell cutoff k_max"],
            "series": [CHSeries.DISCRETE_PLUS.value, CHSeries.DISCRETE_MINUS.value],
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Remove the paired CH regulators and test branch selection"
    )
    parser.add_argument("--action-scaling", choices=[s.value for s in ActionScaling], default="fixed")
    parser.add_argument("--face-amplitude-power", type=float, default=1.0)
    parser.add_argument("--section-cutoffs", type=int, nargs="+", default=[8, 12, 16, 24, 32, 48])
    parser.add_argument("--k-maxes", type=float, nargs="+", default=[3.0, 6.0, 12.0, 24.0])
    parser.add_argument("--tolerance", type=float, default=1e-2)
    parser.add_argument("--require-convergence", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    settings = BranchScanSettings(
        face_amplitude_power=args.face_amplitude_power,
        action_scaling=ActionScaling(args.action_scaling),
    )
    result = scan_branch_regulator_removal(
        settings,
        section_cutoffs=args.section_cutoffs,
        k_maxes=args.k_maxes,
        tolerance=args.tolerance,
    )
    limit = result.limit.observables
    print("Branch selection under CH regulator removal (reduced source)")
    print(f"settings: {json.dumps(settings.payload())}")
    for item in result.section_extrapolations:
        print(
            f"k_max={item.k_max:g}: C_free={item.section_free.compatibility_contrast:+.6f} "
            f"C_rich={item.richardson.compatibility_contrast:+.6f} "
            f"route gap={item.route_difference:.2e} last N step={item.last_step_change:.2e}"
        )
    print(
        f"limit k_max={result.limit.k_max:g}: C={limit.compatibility_contrast:+.6f} "
        f"D={limit.diagonal_asymmetry:+.6f} shell step={result.shell_last_step_change:.2e} "
        f"joint step={result.joint_path_last_step_change:.2e}"
    )
    print(
        f"section={result.section_converged} shell={result.shell_converged} "
        f"joint={result.joint_path_converged} -> {result.verdict()}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result.payload(), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    if args.require_convergence and not result.converged:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
