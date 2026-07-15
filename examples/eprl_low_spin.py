"""Low-spin gauge-fixed Lorentzian EPRL reference calculation."""

from timelike_foam.eprl import compute_eprl_vertex
from timelike_foam.recoupling import K5_EDGES, K5_NODES


spins = {edge: 0.5 for edge in K5_EDGES}
intertwiners = {node: 0.0 for node in K5_NODES}

result = compute_eprl_vertex(
    spins,
    intertwiners,
    gamma=0.4,
    l_cut=0,
    j_max=3.5,
    radial_cutoff=0.8,
    quadrature_points=24,
)

print("A_v:", result.amplitude)
print("gauge-fixed node:", result.gauge_fixed_node)
print("boosted nodes:", result.boosted_nodes)
print("regulator:", result.convergence)
