"""Construct coherent intertwiners peaked on classical tetrahedral geometry across all three causal regimes."""

from __future__ import annotations

import numpy as np

from timelike_foam import (
    coherent_intertwiner_for_tetrahedron,
    compare_paired_ch_coherent_projection,
    cw_coherent_intertwiner,
    equal_area_timelike_disphenoid,
    reference_spacetime_tetrahedron,
    regular_spacelike_tetrahedron,
    scan_coherent_contraction,
    unitary_null_coherent_intertwiner,
    unitary_spacelike_coherent_intertwiner,
    unitary_timelike_coherent_intertwiner,
)

print("=== 1. Spacelike (kappa = +1): CW Fischer projection == exact SU(2) Livine-Speziale ===")
reg = regular_spacelike_tetrahedron(1.0)
broken_reg = [f.intrinsic_flux.copy() for f in reg.faces]
broken_reg[0] = -broken_reg[0]
for spin in (1, 2, 3):
    cw = cw_coherent_intertwiner(reg, (spin,) * 4)
    su2 = unitary_spacelike_coherent_intertwiner(reg, (float(spin),) * 4)
    su2_br = unitary_spacelike_coherent_intertwiner(broken_reg, (float(spin),) * 4, kappa=1.0)
    print(
        f"  l={spin}: ||Pi|F>||^2={su2.norm_squared:.6f} "
        f"(|CW-SU2|={abs(cw.projection_ratio - su2.norm_squared):.2e}), "
        f"<n0.n1>={su2.pairwise_expectations[(0, 1)]:+.5f} "
        f"(x l/(l+1) = {su2.pairwise_expectations[(0, 1)] * spin / (spin + 1):+.5f}, classical=-0.33333), "
        f"broken/closed={su2_br.norm_squared / su2.norm_squared:.5f} (= 4^-{spin})"
    )

print("\n=== 2. Timelike (kappa = -1): Finite CW compact dihedral spectrum vs unitary SU(1,1) ===")
disp = equal_area_timelike_disphenoid(0.35, kappa=-1.0)
cw_t = cw_coherent_intertwiner(disp, (2, 2, 2, 2))
print(
    f"  Classical hyperbolic dihedrals: (0,1)={cw_t.classical_dihedrals[(0, 1)].real:+.4f}, "
    f"(0,2)={cw_t.classical_dihedrals[(0, 2)].real:+.4f}"
)
for spin in (1, 2, 3, 4):
    cw_l = cw_coherent_intertwiner(disp, (spin,) * 4)
    assert cw_l.pairwise_expectations is not None
    print(
        f"  CW Krein continuation (l={spin}):    (0,1)={cw_l.pairwise_expectations[(0, 1)].real:+.4f}, "
        f"(0,2)={cw_l.pairwise_expectations[(0, 2)].real:+.4f} "
        f"[spectrum in [{-1.0 - 1.0 / spin:+.3f}, +1], residual={cw_l.constraint_residual:.2e}]"
    )
for k_val in (2.0, 4.0, 8.0):
    su11 = unitary_timelike_coherent_intertwiner(disp, (k_val,) * 4)
    print(
        f"  Unitary SU(1,1) (k={k_val:3.1f}):       (0,1)={su11.pairwise_expectations[(0, 1)]:+.4f}, "
        f"(0,2)={su11.pairwise_expectations[(0, 2)]:+.4f}, "
        f"max_err={su11.max_invariant_error:.4f}, "
        f"closure={su11.closure_identity_residual:.2e}, "
        f"tail_bound={su11.quadrature_metadata['rapidity_tail_bound']:.2e}"
    )
ch_cmp = compare_paired_ch_coherent_projection(disp, k=2.0, cutoff=8)
print(
    f"  Paired CH scan (k=2, N=8->16):  paired (0,1)={ch_cmp.paired_pairwise_expectations[(0, 1)]:+.4f} -> "
    f"{ch_cmp.refined_paired_pairwise_expectations[(0, 1)]:+.4f} "
    f"(stable={ch_cmp.paired_cutoff_stable}, tier={ch_cmp.evidence.name}); "
    f"group average (0,1)={ch_cmp.full_su11_report.pairwise_expectations[(0, 1)]:+.4f}"
)
mixed = coherent_intertwiner_for_tetrahedron(reference_spacetime_tetrahedron(-1.0), spins=(1, 1, 1, 1))
print(f"  Mixed timelike-face tet:        CW res={mixed.cw_intertwiner.constraint_residual:.2e}, unitary={mixed.unitary_limitation}")

print("\n=== 3. Null (kappa = 0): O(c^-2) contraction + unitary ISO(2) Bargmann intertwiner ===")
null_tet = reference_spacetime_tetrahedron(0.0)
for sign in (1, -1):
    scan = scan_coherent_contraction(null_tet.intrinsic_coordinates, (2, 2, 2, 2), speeds=(10.0, 20.0, 40.0, 80.0), sign=sign)
    print(f"  CW contraction (sign={sign:+d}): slope={scan.fitted_slope:.4f} (expected -2.0)")
for sigma in (2.0, 10.0, 40.0):
    iso2 = unitary_null_coherent_intertwiner(null_tet, sharpness=sigma)
    print(
        f"  Unitary ISO(2) (sigma={sigma:4.1f}):    norm={iso2.norm_squared:.4f}, "
        f"max_err(P,X)={iso2.max_invariant_error:.4e}, "
        f"closure (pointwise by construction)={iso2.closure_identity_residual:.2e}"
    )
broken_null = [f.intrinsic_flux.copy() for f in null_tet.faces]
broken_null[0] = np.array([broken_null[0][0], -broken_null[0][1], -broken_null[0][2]])
n_ok = unitary_null_coherent_intertwiner(null_tet, sharpness=20.0)
n_br = unitary_null_coherent_intertwiner(broken_null, sharpness=20.0)
n_fix0 = unitary_null_coherent_intertwiner(null_tet, sharpness=10.0, gauge_fix_null_boost=True)
n_fix1 = unitary_null_coherent_intertwiner(
    null_tet.apply_stabilizer_rotor("01", 0.35),
    sharpness=10.0,
    gauge_fix_null_boost=True,
)
print(
    f"  Broken transverse closure ratio (sigma=20): {n_br.norm_squared / n_ok.norm_squared:.3e}; "
    f"canonical Bargmann null-boost diff={abs(n_fix0.norm_squared - n_fix1.norm_squared):.2e}"
)
