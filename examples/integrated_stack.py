"""Minimal end-to-end geometry/amplitude/matter/curvature calculation."""

from timelike_foam import ResearchStackConfig, calculate_research_stack


result = calculate_research_stack(
    ResearchStackConfig(cutoff=4, deficit=0.2, fermion_mass=0.7)
)

print("total gluing amplitude:", result.gluing.total_amplitude)
print("Regge action:", result.coupled_action.regge)
print("matter effective action:", result.coupled_action.matter)
print("one shared complex:", result.same_complex)
