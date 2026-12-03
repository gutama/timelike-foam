"""Construct spacetime tetrahedra across all three geometries in CW(E, B)."""

from timelike_foam import (
    BargmannNullSystem,
    TetrahedronCWAlgebra,
    TetrahedronFourFaceCW,
    reference_spacetime_tetrahedron,
    scan_tetrahedron_contraction,
    tetrahedron_bipartite_reflection,
    tetrahedron_gaussian_state,
    tetrahedron_matter_probe,
)

for kappa in (1.0, 0.0, -1.0):
    tet = reference_spacetime_tetrahedron(kappa)
    cw = TetrahedronCWAlgebra.create(kappa, include_bargmann_partner=True)
    four_face = TetrahedronFourFaceCW.create(kappa)
    probe = tetrahedron_matter_probe(tet, holonomy_angle=0.5)
    gauss = tetrahedron_gaussian_state(probe.focusing.focusing_operator, thermal_scale=0.5)
    print(
        f"kappa={kappa:+.1f} ({tet.causal_type.value:9s}): "
        f"inertia={tet.edge_gram_inertia}, "
        f"closure={tet.closure_residual:.2e}, "
        f"vol^2={tet.volume_trivector_square:+.5f}, "
        f"CW max err={max(cw.algebra_residuals().values()):.2e}, "
        f"4-face err={max(four_face.closure_algebra_residuals().values()):.2e}, "
        f"|det(I-U)|={abs(probe.spectral_obstruction):.4e}, "
        f"H-defect={probe.metric_defect:.4f}, "
        f"Gaussian state={gauss.is_positive_state}"
    )

bargmann = BargmannNullSystem.lorentzian_plus_minus()
scan = scan_tetrahedron_contraction(sign=-1)
rp_pi = tetrahedron_bipartite_reflection(t_cross_02=1.0, t_cross_13=-1.0)
rp_0 = tetrahedron_bipartite_reflection(t_cross_02=1.0, t_cross_13=1.0)

print(
    "Bargmann (+---) null fiber metric: endpoint residual "
    f"{bargmann.null_fiber_metric_endpoint_residual():.2e}, distance at eps=1e-3 "
    f"{bargmann.null_fiber_metric_limit_residual(1e-3):.2e} (= 2 eps)"
)
print(f"Lorentzian -> null contraction slopes: rotor={scan.fitted_rotor_slope:.3f}, bivector={scan.fitted_bivector_slope:.3f}")
print(f"Tetrahedral 4-cycle RP: pi-flux={rp_pi.reflection_positive} (min={rp_pi.minimum_eigenvalue:+.3f}), "
      f"0-flux={rp_0.reflection_positive} (min={rp_0.minimum_eigenvalue:+.3f})")
