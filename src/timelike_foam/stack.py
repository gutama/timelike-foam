"""End-to-end two-vertex geometry, amplitude, matter, and curvature workflow."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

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
from .matter_graph import (
    GraphDiracMatterWeight,
    MatterGraph,
    fundamental_cycle_holonomies,
)
from .reconstruction import (
    GluedLorentzianSimplexPair,
    edge_squared_data,
)


@dataclass(frozen=True)
class ResearchStackConfig:
    cutoff: int = 4
    gamma: float = 1.2
    k: float = 1.5
    mismatch: float = 0.025
    fermion_mass: float = 0.7
    hinge_area: float | None = None
    deficit: float = 0.2
    newton_constant: float = 1.0
    geometry_tolerance: float = 1e-9


@dataclass(frozen=True)
class ResearchStackResult:
    geometry: GluedLorentzianSimplexPair
    gluing: GluingResult
    coupled_action: CoupledEffectiveAction
    matter_graph_betti_1: int
    fundamental_holonomies: int
    lorentz_metric_residual: float
    same_complex: bool
    evidence: EvidenceTier = EvidenceTier.MODEL


_REFERENCE_CARRIER = SimplicialTwoVertexComplex()


def reference_two_vertex_geometry(
    carrier: SimplicialTwoVertexComplex = _REFERENCE_CARRIER,
    *,
    tolerance: float = 1e-9,
) -> GluedLorentzianSimplexPair:
    """A generic non-null reference geometry for the integrated stack.

    This is a regression fixture, not a restriction on the public reconstruction
    API. The shared vertices span a timelike tetrahedron, and the two apexes are
    deliberately asymmetric so the tests do not rely on a regular simplex.
    """

    points = {
        0: np.array([0.35, -0.25, 0.45, 0.95]),
        1: np.array([0.0, 0.0, 0.0, 0.0]),
        2: np.array([1.25, 0.15, -0.05, 0.0]),
        3: np.array([0.2, 1.15, 0.25, 0.0]),
        4: np.array([-0.15, 0.35, 1.05, 0.0]),
        5: np.array([-0.4, 0.55, -0.3, -1.2]),
    }
    try:
        left_coordinates = np.vstack([points[label] for label in carrier.left_simplex])
        right_coordinates = np.vstack([points[label] for label in carrier.right_simplex])
    except KeyError as error:
        raise ValueError(
            "the built-in reference geometry is defined for the canonical labels 0..5"
        ) from error
    return carrier.reconstruct_geometry(
        edge_squared_data(carrier.left_simplex, left_coordinates),
        edge_squared_data(carrier.right_simplex, right_coordinates),
        tolerance=tolerance,
        relative_tolerance=tolerance,
    )


def calculate_research_stack(
    config: ResearchStackConfig = ResearchStackConfig(),
    *,
    geometry: GluedLorentzianSimplexPair | None = None,
) -> ResearchStackResult:
    """Run all layers on the canonical two-four-simplex carrier.

    The reduced CH source remains a controlled stand-in unless the caller swaps
    it for ``OpenCHTensorVertexSource`` or ``ArchivedCHVertexSource``. Geometry,
    graph matter, Regge data, and gluing nevertheless share one combinatorial
    complex in this workflow. A supplied reconstructed geometry must use the
    canonical carrier, pass every shared metric constraint, and place the two
    apexes on opposite sides; otherwise the stack rejects it before amplitudes
    are evaluated.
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
    if geometry is None:
        geometry = reference_two_vertex_geometry(
            carrier, tolerance=config.geometry_tolerance
        )
    else:
        if geometry.shared_tetrahedron != carrier.shared_tetrahedron:
            raise ValueError("reconstructed geometry does not use the stack carrier")
        if geometry.left.simplex.labels != carrier.left_simplex:
            raise ValueError("left reconstructed simplex does not match the stack carrier")
        if geometry.right.simplex.labels != carrier.right_simplex:
            raise ValueError("right reconstructed simplex does not match the stack carrier")
        geometry.shape_matching.require_match()
        if not geometry.alignment.opposite_sides:
            raise ValueError("reconstructed simplex apexes must lie on opposite sides")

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

    label_a, label_b, label_c = carrier.shared_tetrahedron[:3]
    hinge_label = (label_a, label_b, label_c)
    hinge_area = (
        geometry.left.simplex.triangle(hinge_label).area
        if config.hinge_area is None
        else config.hinge_area
    )
    hinge = ReggeHinge(
        label=hinge_label,
        area=hinge_area,
        dihedral_angles=(2.0 * np.pi - config.deficit,),
    )
    coupled = coupled_effective_action(
        (hinge,), matter_graph.dirac_matrix, newton_constant=config.newton_constant
    )
    validation = validate_sl2c_lorentz(rotation)
    cycles = fundamental_cycle_holonomies(matter_graph)
    return ResearchStackResult(
        geometry=geometry,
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
        "geometry": {
            "left_four_volume": result.geometry.left.simplex.four_volume,
            "right_four_volume": result.geometry.right.simplex.four_volume,
            "shared_tetrahedron": result.geometry.shared_tetrahedron,
            "shared_triangle_metric_constraints": (
                result.geometry.shape_matching.triangle_metric_constraints
            ),
            "independent_shared_edge_constraints": (
                result.geometry.shape_matching.independent_edge_constraints
            ),
            "shape_matching_residual": result.geometry.shape_matching.max_residual,
            "alignment_metric_residual": result.geometry.alignment.metric_residual,
            "shared_bivector_residual": (
                result.geometry.alignment.shared_triangle_bivector_residual
            ),
            "opposite_sides": result.geometry.alignment.opposite_sides,
        },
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
