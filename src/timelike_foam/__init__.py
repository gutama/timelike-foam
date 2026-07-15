"""Finite-complex timelike spin-foam research framework.

The package keeps three statements separate:

* the contraction law is exact in the chosen finite boundary space;
* the bundled SU(1,1) representation is a cutoff approximation;
* full CH coefficients retain explicit backend provenance and regulators.
"""

from .conventions import (
    BoundaryRole,
    CHSeries,
    EvidenceTier,
    FaceCausalType,
    OrientationData,
    SpacetimeSignature,
)
from .complex import SimplicialTwoVertexComplex, TwoVertexComplex
from .branches import BranchGluingMatrix, calculate_branch_gluing_matrix
from .benchmark import benchmark_reduced_source
from .geometry import CHFaceLabel, SharedTimelikeTetrahedron
from .gluing import GluingResult, glue_two_vertices
from .intertwiners import TimelikeIntertwinerBasis
from .orientation import TimelikeBoundaryAntipode
from .null_controls import coordinate_inversion_null_control
from .ch import (
    ArchivedCHVertexSource,
    CHCoefficientArchive,
    CHContinuousQuadrature,
    CHFiniteSection,
    CHNodeTensor,
    CHVertexTensorNetwork,
    OpenCHTensorVertexSource,
    finite_ch_section,
)
from .eprl import (
    BoosterConvergenceReport,
    EPRLVertexResult,
    EPRLVertexTensorResult,
    PrincipalSeriesBoost,
    PrincipalSeriesGenerators,
    booster_b4,
    compute_eprl_vertex,
    compute_eprl_vertex_tensor,
    estimate_booster_convergence,
    principal_series_generators,
    principal_series_residuals,
    y_gamma,
)
from .sl2cfoam import (
    SL2CFOAM_NEXT_COMMIT,
    SL2CFOAM_NEXT_REPOSITORY,
    CrossValidationReport,
    IntertwinerBasisMap,
    SL2CfoamBuildManifest,
    SL2CfoamNextBackend,
    SL2CfoamReferenceArchive,
    compare_amplitudes,
    intertwiner_basis_map,
    to_sl2cfoam_vertex_tensor,
)
from .lorentz import (
    bivector_exp,
    bivector_log,
    classify_bivector,
    curvature_from_versor,
    lorentz_from_sl2c,
    validate_sl2c_lorentz,
    versor_from_curvature,
    versor_from_sl2c,
)
from .matter_graph import (
    FieldEquationResult,
    GraphDiracMatterWeight,
    MatterGraph,
    solve_induced_field_equation,
)
from .curvature import ReggeHinge, hinge_link_dirac, pontryagin_pairing, regge_action
from .backreaction import (
    CoupledEffectiveAction,
    TwoHingeBackreaction,
    compare_two_hinge_backreaction,
    coupled_effective_action,
)
from .reconstruction import (
    EdgeShapeConstraint,
    GluedLorentzianSimplexPair,
    LorentzianSimplex,
    ShapeMatchingResult,
    ShapeMatchingError,
    SharedTetrahedronAlignment,
    SharedTetrahedronShapeMatchingResult,
    SimplexReconstructionResult,
    compare_shared_tetrahedron_shape,
    compare_shared_triangle_shape,
    edge_squared_data,
    eprl_bivector_from_spinor,
    reconstruct_glued_lorentzian_simplices,
    reconstruct_lorentzian_simplex,
)
from .stack import (
    ResearchStackConfig,
    ResearchStackResult,
    calculate_research_stack,
    reference_two_vertex_geometry,
)
from .vertex import (
    BranchResolvedCHVertexSource,
    CoherentCHVertexSource,
    VertexBoundaryAmplitude,
)

__all__ = [
    "BoundaryRole",
    "BranchGluingMatrix",
    "BranchResolvedCHVertexSource",
    "CHFaceLabel",
    "CHSeries",
    "CoherentCHVertexSource",
    "EvidenceTier",
    "FaceCausalType",
    "GluingResult",
    "OrientationData",
    "SpacetimeSignature",
    "SharedTimelikeTetrahedron",
    "TimelikeIntertwinerBasis",
    "TimelikeBoundaryAntipode",
    "TwoVertexComplex",
    "SimplicialTwoVertexComplex",
    "VertexBoundaryAmplitude",
    "glue_two_vertices",
    "calculate_branch_gluing_matrix",
    "benchmark_reduced_source",
    "coordinate_inversion_null_control",
    "ArchivedCHVertexSource",
    "CHCoefficientArchive",
    "CHContinuousQuadrature",
    "CHFiniteSection",
    "CHNodeTensor",
    "CHVertexTensorNetwork",
    "OpenCHTensorVertexSource",
    "finite_ch_section",
    "EPRLVertexResult",
    "EPRLVertexTensorResult",
    "BoosterConvergenceReport",
    "PrincipalSeriesBoost",
    "PrincipalSeriesGenerators",
    "booster_b4",
    "compute_eprl_vertex",
    "compute_eprl_vertex_tensor",
    "estimate_booster_convergence",
    "principal_series_generators",
    "principal_series_residuals",
    "y_gamma",
    "SL2CFOAM_NEXT_COMMIT",
    "SL2CFOAM_NEXT_REPOSITORY",
    "CrossValidationReport",
    "IntertwinerBasisMap",
    "SL2CfoamBuildManifest",
    "SL2CfoamNextBackend",
    "SL2CfoamReferenceArchive",
    "compare_amplitudes",
    "intertwiner_basis_map",
    "to_sl2cfoam_vertex_tensor",
    "bivector_exp",
    "bivector_log",
    "classify_bivector",
    "curvature_from_versor",
    "lorentz_from_sl2c",
    "validate_sl2c_lorentz",
    "versor_from_curvature",
    "versor_from_sl2c",
    "GraphDiracMatterWeight",
    "MatterGraph",
    "FieldEquationResult",
    "solve_induced_field_equation",
    "ReggeHinge",
    "hinge_link_dirac",
    "pontryagin_pairing",
    "regge_action",
    "CoupledEffectiveAction",
    "TwoHingeBackreaction",
    "compare_two_hinge_backreaction",
    "coupled_effective_action",
    "EdgeShapeConstraint",
    "GluedLorentzianSimplexPair",
    "LorentzianSimplex",
    "ShapeMatchingResult",
    "ShapeMatchingError",
    "SharedTetrahedronAlignment",
    "SharedTetrahedronShapeMatchingResult",
    "SimplexReconstructionResult",
    "compare_shared_tetrahedron_shape",
    "compare_shared_triangle_shape",
    "edge_squared_data",
    "eprl_bivector_from_spinor",
    "reconstruct_glued_lorentzian_simplices",
    "reconstruct_lorentzian_simplex",
    "ResearchStackConfig",
    "ResearchStackResult",
    "calculate_research_stack",
    "reference_two_vertex_geometry",
]
