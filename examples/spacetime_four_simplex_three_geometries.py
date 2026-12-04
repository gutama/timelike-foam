"""Construct spacetime four-simplices across all three 4D geometries in Cl_kappa and CW(E, B)."""

from math import acos

from timelike_foam import (
    FourSimplexCWAlgebra,
    FourSimplexFiveFacetCW,
    four_simplex_bipartite_reflection,
    four_simplex_coherent_boundary,
    four_simplex_matter_probe,
    galilean_mixed_facet_four_simplex,
    null_facet_lorentzian_four_simplex,
    reference_spacetime_four_simplex,
    regular_euclidean_four_simplex,
    scan_four_simplex_contraction,
)

for kappa in (1.0, 0.0, -1.0):
    sim = reference_spacetime_four_simplex(kappa)
    _, wick = sim.wick_partner()
    cw = FourSimplexCWAlgebra.create(kappa, include_bargmann_partner=True)
    five_facet = FourSimplexFiveFacetCW.create(kappa)
    bnd = four_simplex_coherent_boundary(sim)
    probe = four_simplex_matter_probe(sim, holonomy_angle=0.5)
    sch_str = (
        f"{sim.schlafli_variation().relative_analytic_residual:.2e} (relative)"
        if kappa != 0.0
        else "n/a (null)"
    )
    print(
        f"kappa={kappa:+.1f} ({sim.causal_type.value:13s}): "
        f"inertia={sim.edge_gram_inertia}, "
        f"triv_close={sim.facet_trivector_closure_residual:.2e}, "
        f"FTGC={sim.ftgc_volume_residual([0.5, -1.1, 0.3, 2.0]):.2e}, "
        f"Schlafli={sch_str}, "
        f"Wick_3={wick.facet_wick_residual:.2e}, "
        f"bnd_area^2={bnd.max_area_squared_matching_residual:.2e} "
        f"(cw={bnd.cw_harmonic_evidence.value}, unitary={bnd.unitary_complete}, tier={bnd.evidence.value}), "
        f"CW_5D={max(cw.algebra_residuals().values()):.2e}, "
        f"5-facet={max(five_facet.closure_algebra_residuals().values()):.2e}, "
        f"K5_lift={probe.spin_lift_residual:.2e}, "
        f"Gauss={probe.gaussian_state.is_positive_state if probe.gaussian_state is not None else None}"
    )

reg = regular_euclidean_four_simplex(1.0)
print(
    f"Regular Euclidean 4-simplex: interior dihedral={reg.dihedrals[0].interior_angle:.6f} "
    f"(arccos(1/4)={acos(0.25):.6f}), Schlafli={reg.schlafli_variation().relative_analytic_residual:.2e} (relative)"
)

gal = galilean_mixed_facet_four_simplex()
gal_bnd = four_simplex_coherent_boundary(gal)
print(
    "Carroll-null mixed-facet 4-simplex (kappa=0): "
    f"facets={[f.causal_type.value for f in gal.facets]}, "
    f"bnd_area^2={gal_bnd.max_area_squared_matching_residual:.2e}, "
    f"d^2={gal_bnd.boundary_of_boundary_cancellation_residual:.2e}, tier={gal_bnd.evidence.value}"
)

nf = null_facet_lorentzian_four_simplex()
nf_bnd = four_simplex_coherent_boundary(nf)
print(
    "Null-facet Lorentzian 4-simplex (kappa=-1): "
    f"facets={[f.causal_type.value for f in nf.facets]}, "
    f"FTGC={nf.ftgc_volume_residual([0.3, -0.4, 0.5, -0.6]):.2e}, "
    f"bnd_area^2={nf_bnd.max_area_squared_matching_residual:.2e}, "
    f"cw={nf_bnd.cw_harmonic_evidence.value}, unitary_complete={nf_bnd.unitary_complete}, "
    f"tier={nf_bnd.evidence.value}"
)

scan = scan_four_simplex_contraction(sign=-1)
rp_pi = four_simplex_bipartite_reflection(t_cross_02=1.0, t_cross_13=-1.0)
rp_0 = four_simplex_bipartite_reflection(t_cross_02=1.0, t_cross_13=1.0, even_only=True)
print(
    f"Lorentzian -> Carroll-null contraction slopes: rotor={scan.fitted_rotor_slope:.3f}, "
    f"bivector={scan.fitted_bivector_slope:.3f}, trivector={scan.fitted_trivector_slope:.3f}"
)
print(
    f"K5 4-cycle RP: pi-flux={rp_pi.reflection_positive} (min={rp_pi.minimum_eigenvalue:+.3f}), "
    f"0-flux even={rp_0.reflection_positive} (min={rp_0.minimum_eigenvalue:+.3f})"
)
