"""End-to-end two-vertex geometry, amplitude, matter, and curvature workflow."""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import json

import numpy as np
from scipy.linalg import expm

from .backreaction import CoupledEffectiveAction, coupled_effective_action
from .complex import SimplicialTwoVertexComplex, TwoVertexComplex
from .conventions import EvidenceTier
from .curvature import ReggeHinge
from .experiment import reference_orientations, reference_sources
from .geometry import SharedTimelikeTetrahedron
from .gluing import GluingResult, glue_two_vertices
from .intertwiners import TimelikeIntertwinerBasis
from .lorentz import PAULI, validate_sl2c_lorentz
from .matter_graph import GraphDiracMatterWeight, MatterGraph, fundamental_cycle_holonomies


@dataclass(frozen=True)
class ResearchStackConfig:
    cutoff: int = 4
    gamma: float = 1.2
    k: float = 1.5
    mismatch: float = 0.025
    fermion_mass: float = 0.7
    hinge_area: float = 1.0
    deficit: float = 0.2
    newton_constant: float = 1.0


@dataclass(frozen=True)
class ResearchStackResult:
    gluing: GluingResult
    coupled_action: CoupledEffectiveAction
    matter_graph_betti_1: int
    fundamental_holonomies: int
    lorentz_metric_residual: float
    same_complex: bool
    evidence: EvidenceTier = EvidenceTier.MODEL


def calculate_research_stack(config: ResearchStackConfig = ResearchStackConfig()) -> ResearchStackResult:
    """Run all layers on the canonical two-four-simplex carrier.

    The reduced CH source remains a controlled stand-in unless the caller swaps
    it for ``OpenCHTensorVertexSource`` or ``ArchivedCHVertexSource``. Geometry,
    graph matter, Regge data, and gluing nevertheless share one combinatorial
    complex in this workflow.
    """

    if config.cutoff < 2:
        raise ValueError("cutoff must be at least 2")
    tetrahedron = SharedTimelikeTetrahedron.paired_discrete(
        k=config.k, gamma=config.gamma
    )
    basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, config.cutoff)
    left_orientation, right_orientation = reference_orientations()
    foam = TwoVertexComplex(
        left_vertex="v_left",
        right_vertex="v_right",
        shared_tetrahedron=tetrahedron,
        left_orientation=left_orientation,
        right_orientation=right_orientation,
    )
    carrier = SimplicialTwoVertexComplex()

    # Put one nontrivial SL(2,C) rotation on a chord of the same primal
    # 1-skeleton used by the matter determinant.
    rotation = expm(-0.5j * config.deficit * PAULI[2])
    link_map = {carrier.edges[-1]: rotation}
    matter_graph = MatterGraph.from_two_complex(
        carrier,
        mass=config.fermion_mass,
        links=link_map,
    )
    matter_weight = GraphDiracMatterWeight(matter_graph)

    left_source, right_source = reference_sources(config.mismatch)
    left = left_source.evaluate(tetrahedron, basis, foam.left_orientation)
    right = right_source.evaluate(tetrahedron, basis, foam.right_orientation)
    gluing = glue_two_vertices(left, right, basis, matter_weight)

    hinge = ReggeHinge(
        label=tuple(carrier.shared_tetrahedron[:3]),
        area=config.hinge_area,
        dihedral_angles=(2.0 * np.pi - config.deficit,),
    )
    coupled = coupled_effective_action(
        (hinge,), matter_graph.dirac_matrix, newton_constant=config.newton_constant
    )
    validation = validate_sl2c_lorentz(rotation)
    cycles = fundamental_cycle_holonomies(matter_graph)
    return ResearchStackResult(
        gluing=gluing,
        coupled_action=coupled,
        matter_graph_betti_1=matter_graph.first_betti_number,
        fundamental_holonomies=len(cycles),
        lorentz_metric_residual=validation.metric_residual,
        same_complex=(
            set(matter_graph.vertices) == set(carrier.vertices)
            and set(matter_graph.edges) == set(carrier.edges)
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the integrated two-vertex geometry/matter/curvature stack"
    )
    parser.add_argument("--cutoff", type=int, default=4)
    parser.add_argument("--deficit", type=float, default=0.2)
    parser.add_argument("--mass", type=float, default=0.7)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    result = calculate_research_stack(
        ResearchStackConfig(
            cutoff=args.cutoff,
            deficit=args.deficit,
            fermion_mass=args.mass,
        )
    )
    payload = {
        "gluing_amplitude": {
            "real": result.gluing.total_amplitude.real,
            "imag": result.gluing.total_amplitude.imag,
            "absolute": abs(result.gluing.total_amplitude),
        },
        "regge_action": result.coupled_action.regge,
        "matter_effective_action": result.coupled_action.matter,
        "matter_graph_betti_1": result.matter_graph_betti_1,
        "fundamental_holonomies": result.fundamental_holonomies,
        "lorentz_metric_residual": result.lorentz_metric_residual,
        "same_complex": result.same_complex,
        "evidence": result.evidence.value,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print("Integrated timelike-foam research stack")
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
