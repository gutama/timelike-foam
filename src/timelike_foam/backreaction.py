"""Matter determinant backreaction on one- and two-hinge finite complexes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .conventions import EvidenceTier, SpacetimeSignature
from .curvature import ReggeHinge, regge_action, spin_holonomy
from .matter_graph import graph_dirac


def _log_abs_determinant(matrix: np.ndarray) -> float:
    return float(np.linalg.slogdet(np.asarray(matrix, dtype=complex))[1])


def _two_hinge_matrix(
    deficit_1: float,
    deficit_2: float,
    mass: float,
    shared: bool,
) -> np.ndarray:
    normal_1 = (1.0, 0.0, 0.0, 0.0)
    normal_2 = (0.0, 1.0, 0.0, 0.0)
    holonomy_1 = spin_holonomy(
        deficit_1, normal_1, normal_2, SpacetimeSignature.EUCLIDEAN
    )
    holonomy_2 = spin_holonomy(
        deficit_2, normal_1, normal_2, SpacetimeSignature.EUCLIDEAN
    )
    identity = np.eye(4, dtype=complex)
    edges: tuple[tuple[int, int], ...]
    links: tuple[np.ndarray, ...]
    if shared:
        vertices = tuple(range(6))
        edges = ((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 0))
        links = (identity, identity, holonomy_1, identity, identity, holonomy_2, identity)
    else:
        vertices = tuple(range(8))
        edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4))
        links = (identity, identity, holonomy_1, identity, identity, identity, holonomy_2, identity)
    return graph_dirac(vertices, edges, links, mass)


def two_hinge_interaction(
    deficit_1: float,
    deficit_2: float,
    *,
    mass: float = 0.4,
    shared: bool = True,
) -> float:
    """Connected determinant interaction by inclusion-exclusion."""

    def value(first: float, second: float) -> float:
        return _log_abs_determinant(_two_hinge_matrix(first, second, mass, shared))

    return float(
        value(deficit_1, deficit_2)
        - value(deficit_1, 0.0)
        - value(0.0, deficit_2)
        + value(0.0, 0.0)
    )


@dataclass(frozen=True)
class TwoHingeBackreaction:
    shared_interaction: float
    disconnected_interaction: float
    factorization_residual: float
    evidence: EvidenceTier = EvidenceTier.MODEL


def compare_two_hinge_backreaction(
    deficit_1: float,
    deficit_2: float,
    mass: float = 0.4,
) -> TwoHingeBackreaction:
    shared = two_hinge_interaction(deficit_1, deficit_2, mass=mass, shared=True)
    disconnected = two_hinge_interaction(
        deficit_1, deficit_2, mass=mass, shared=False
    )
    return TwoHingeBackreaction(
        shared_interaction=shared,
        disconnected_interaction=disconnected,
        factorization_residual=float(abs(disconnected)),
    )


@dataclass(frozen=True)
class CoupledEffectiveAction:
    regge: float
    matter: float
    total_euclidean: float
    lorentzian_weight: complex
    determinant: complex
    evidence: EvidenceTier = EvidenceTier.MODEL


def coupled_effective_action(
    hinges: Sequence[ReggeHinge],
    dirac_matrix: np.ndarray,
    *,
    newton_constant: float = 1.0,
) -> CoupledEffectiveAction:
    """Combine a finite Regge action with an exact finite fermion determinant.

    ``S_E,eff = S_Regge - log|det D|`` is reported separately from the
    Lorentzian fixed-complex weight ``exp(i S_Regge) det D``.
    """

    determinant = complex(np.linalg.det(np.asarray(dirac_matrix, dtype=complex)))
    gravity = regge_action(hinges, newton_constant)
    matter = float(-np.log(abs(determinant)))
    return CoupledEffectiveAction(
        regge=gravity,
        matter=matter,
        total_euclidean=gravity + matter,
        lorentzian_weight=complex(np.exp(1j * gravity) * determinant),
        determinant=determinant,
    )


def deficit_gradient(
    evaluator: object,
    deficits: Sequence[float],
    step: float = 1e-6,
) -> np.ndarray:
    """Central-difference gradient for a scalar coupled-action evaluator."""

    values = np.asarray(deficits, dtype=float)
    if step <= 0:
        raise ValueError("finite-difference step must be positive")
    gradient = np.zeros_like(values)
    for index in range(len(values)):
        plus, minus = values.copy(), values.copy()
        plus[index] += step
        minus[index] -= step
        gradient[index] = (float(evaluator(plus)) - float(evaluator(minus))) / (2.0 * step)  # type: ignore[operator]
    return gradient

