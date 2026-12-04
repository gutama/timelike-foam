"""Assemble a hinge star, derive holonomy, solve coupled backreaction, and take the Carroll limit."""

from timelike_foam import (
    HingeBackreactionConfig,
    HingeStarComplex,
    carroll_schlafli_variation,
    compare_vacuum_and_matter_hinge_star,
    scan_carroll_backreaction_contraction,
)


def main() -> None:
    print("=== 1-5. Three-geometry hinge star: vacuum vs pure-fermion vs coupled backreaction ===")
    cpx3 = HingeStarComplex(apex_count=3)
    for kappa in (-1.0, 0.0, 1.0):
        cmp = compare_vacuum_and_matter_hinge_star(cpx3, kappa=kappa)
        cpl = cmp.coupled
        ev = cpl.evaluation
        star = ev.star
        print(
            f"kappa={kappa:+.1f} ({star.causal_type.value:13s}): "
            f"vac_eps={cmp.vacuum.evaluation.star.deficit:+.2e}, "
            f"cpl_eps={star.deficit:.6f} (hol_ang={star.holonomy_angle:+.6f}, "
            f"lift_res={star.spin_lift_residual:.2e}), "
            f"drim_norm={cmp.rim_edge_shift_norm_coupled:.5f}, "
            f"dArea_max={cmp.max_boundary_area_shift_coupled:.5f}, "
            f"dMargin={cmp.focusing_margin_shift_coupled:+.5f}, "
            f"morse=({cmp.morse_index_vacuum},{cmp.morse_index_coupled}), "
            f"gauss={ev.gaussian_state.is_positive_state if ev.gaussian_state else None}, "
            f"|grad|={ev.gradient_norm:.2e}"
        )

    curved_cfg = HingeBackreactionConfig(boundary_reference_deficit=0.25)
    cmp_curved = compare_vacuum_and_matter_hinge_star(cpx3, kappa=-1.0, config=curved_cfg)
    print(
        f"\nCurved boundary (ref_deficit=0.25, kappa=-1): "
        f"vac={cmp_curved.vacuum.evaluation.star.deficit:.6f}, "
        f"pure_fermion={cmp_curved.pure_fermion.evaluation.star.deficit:.6f} "
        f"(shift={cmp_curved.deficit_shift_fermion:+.6f}, screening), "
        f"coupled={cmp_curved.coupled.evaluation.star.deficit:.6f} "
        f"(shift={cmp_curved.deficit_shift_coupled:+.6f}, focusing enhancement)"
    )

    print("\n=== 6. Controlled O(c^-2) Carroll limit vs naive unrescaled limit ===")
    for sign in (-1, 1):
        study = scan_carroll_backreaction_contraction(cpx3, speeds=(2.0, 4.0, 8.0, 16.0, 32.0), sign=sign)
        sch = carroll_schlafli_variation(study.carroll_limit.evaluation.star.simplices[0])
        direction = "Lorentzian -> Carroll" if sign < 0 else "Euclidean -> Carroll"
        print(
            f"\n{direction} (n=3): intrinsic Carroll eps*={study.carroll_limit.evaluation.star.deficit:.8f}, "
            f"Carroll Schlafli rel={sch.relative_analytic_residual:.2e}, "
            f"ISO(3) shear inv={sch.shear_invariance_residual:.2e}"
        )
        print(
            f"  Controlled slopes: deficit={study.fitted_deficit_slope:.3f}, "
            f"rim={study.fitted_rim_slope:.3f}, action={study.fitted_action_slope:.3f}, "
            f"margin={study.fitted_focusing_margin_slope:.3f}"
        )
        print(
            f"  Naive unrescaled:  deficit_slope={study.fitted_naive_deficit_slope:.3f}, "
            f"H_min_slope={study.fitted_naive_hessian_slope:.3f}, "
            f"c=32 naive eps*={study.naive_points[-1].deficit:.6f}, "
            f"H_min={study.naive_points[-1].min_hessian_eigenvalue:.5f}"
        )

    cpx4 = HingeStarComplex(apex_count=4)
    study4 = scan_carroll_backreaction_contraction(cpx4, speeds=(2.0, 4.0, 8.0, 16.0), sign=-1)
    print(
        f"\nLorentzian -> Carroll (n=4): controlled slopes "
        f"(deficit={study4.fitted_deficit_slope:.3f}, action={study4.fitted_action_slope:.3f}), "
        f"naive unrescaled failures={study4.naive_failed_count}/{len(study4.naive_points)}"
    )
    for ctrl, naive in zip(study4.controlled_points, study4.naive_points, strict=True):
        detail = f"eps*={naive.deficit:.4f}" if naive.failure_reason is None else naive.failure_reason
        print(
            f"  c={ctrl.speed:>4.0f}: controlled eps*={ctrl.deficit:.4f} | naive {naive.status}: {detail}"
        )


if __name__ == "__main__":
    main()
