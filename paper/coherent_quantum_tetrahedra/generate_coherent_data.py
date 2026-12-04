"""Reproduce the numerical tables and figures in the accompanying paper.

Run with timelike-foam at commit 12594b4d7e6781be27e20f137d96352b4257294a
on PYTHONPATH (see README.md). No data are taken from the plot or hard-coded.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import iv

from timelike_foam.closure_invariants import (
    compact_coupling_count,
    face_spin_carrier,
    null_chiral_invariant_space,
)
from timelike_foam.coherent_intertwiners import (
    carrier_fischer_metric,
    compare_paired_ch_coherent_projection,
    cw_coherent_intertwiner,
    equal_area_timelike_disphenoid,
    regular_spacelike_tetrahedron,
    scan_coherent_contraction,
    unitary_null_coherent_intertwiner,
    unitary_spacelike_coherent_intertwiner,
    unitary_timelike_coherent_intertwiner,
)
from timelike_foam.spacetime_tetrahedron import (
    SpacetimeTetrahedron,
    reference_spacetime_tetrahedron,
)

ROOT = Path(__file__).resolve().parent
COMMIT = "12594b4d7e6781be27e20f137d96352b4257294a"


def unitary_row(rep):
    # Only converged, nonzero examples pass through this helper.
    assert rep.norm_status == "computed" and rep.norm_squared > 0
    assert rep.quadrature_converged is not False
    return {
        "norm": rep.norm_squared,
        "log_norm": rep.log_norm_squared,
        "closure_residual": rep.closure_identity_residual,
        "max_error": rep.max_invariant_error,
        "moments": {f"{f},{g}": value for (f, g), value in rep.pairwise_expectations.items()},
        "classical": {f"{f},{g}": value for (f, g), value in rep.classical_invariants.items()},
        "metadata": dict(rep.quadrature_metadata),
        "evidence": rep.evidence.name,
        "chiral": None if rep.chiral_expectations is None else {f"{f},{g}": v for (f, g), v in rep.chiral_expectations.items()},
        "classical_chiral": None if rep.classical_chiral is None else {f"{f},{g}": v for (f, g), v in rep.classical_chiral.items()},
    }


def singular_diagnostic():
    """Equal unit radii: integrate the exact regular branches away from endpoints.

    This is a cutoff illustration, NOT a definition of a regulated physical state.
    Rotation-averaged coherent weight at M=0 and sigma=2 is positive.
    """
    target = np.array([0., np.pi, np.pi/2, -np.pi/2])
    sigma = 2.0

    def numerator(a):
        total = 0.0
        for sign in (-1.0, 1.0):
            u = sign*a
            for s in (-1.0, 1.0):
                angles = np.array([0., u, np.pi+u/2+s*a/2, np.pi+u/2-s*a/2])
                assert abs(np.exp(1j*angles).sum()) < 1e-12
                z = abs(np.exp(1j*(angles-target)).sum())
                total += iv(0, sigma*z)**2 / iv(0, 2*sigma)**4
        return total / (2*np.pi)

    eps = np.logspace(-1, -6, 6)
    vals = [quad(lambda a: numerator(a)/np.sin(a), e, np.pi-e,
                 epsabs=1e-10, epsrel=1e-10, limit=300)[0] for e in eps]
    coef = numerator(0.) + numerator(np.pi)
    slope = float(np.polyfit(np.log(1/eps[-3:]), vals[-3:], 1)[0])
    return {"sigma": sigma, "radii": [1]*4, "target_angles": target.tolist(),
            "epsilon": eps.tolist(), "partial_integral": vals,
            "analytic_log_coefficient": coef, "last_three_fit": slope}


def compute():
    regular = regular_spacelike_tetrahedron(1.)
    dis = equal_area_timelike_disphenoid(0.35, kappa=-1.)
    null = reference_spacetime_tetrahedron(0.)
    data = {"schema": "timelike-foam-coherent-geometries-v1", "commit": COMMIT,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
            "reference_coordinates": {"regular": regular.intrinsic_coordinates.tolist(),
                                      "disphenoid": dis.intrinsic_coordinates.tolist(),
                                      "asymmetric": null.intrinsic_coordinates.tolist()}}
    compact = []
    finite = []
    su11 = []
    null_rows = []
    for l in (1, 2, 3, 4):
        cw = cw_coherent_intertwiner(regular, (l,)*4)
        su = unitary_spacelike_coherent_intertwiner(regular, (float(l),)*4)
        b = [f.intrinsic_flux.copy() for f in regular.faces]
        b[0] *= -1
        broken = unitary_spacelike_coherent_intertwiner(b, (float(l),)*4, kappa=1.)
        assert cw.pairwise_expectations is not None
        row = unitary_row(su)
        row.update(l=l, cw_ratio=cw.projection_ratio,
                   cw_norm_difference=abs(cw.projection_ratio-su.norm_squared),
                   cw_moment_difference=max(abs(cw.pairwise_expectations[p]-v) for p,v in su.pairwise_expectations.items()),
                   broken_ratio=broken.norm_squared/su.norm_squared)
        compact.append(row)
        tim = cw_coherent_intertwiner(dis, (l,)*4)
        assert tim.pairwise_expectations is not None
        finite.append({"l": l, "same": tim.pairwise_expectations[(0, 1)].real,
                       "opposite": tim.pairwise_expectations[(0, 2)].real,
                       "closure_residual": tim.relative_constraint_residual,
                       "classical_same": tim.classical_dihedrals[(0,1)].real,
                       "classical_opposite": tim.classical_dihedrals[(0,2)].real})
    for k in (2, 4, 6, 8, 12, 16):
        rep = unitary_timelike_coherent_intertwiner(dis, (float(k),)*4)
        row = unitary_row(rep)
        row["k"] = k
        row["casimir_normalized_error"] = max(abs(v*k/(k-1)-rep.classical_invariants[p]) for p,v in rep.pairwise_expectations.items())
        su11.append(row)
    for s in (2, 5, 10, 20, 40, 80):
        rep = unitary_null_coherent_intertwiner(null, sharpness=float(s))
        row = unitary_row(rep)
        row["sigma"] = s
        row["radii"] = list(rep.labels)
        null_rows.append(row)
    data.update(compact=compact, finite_timelike=finite, su11=su11, iso2=null_rows)
    data["dimensions"] = [{"l": l,"compact": compact_coupling_count((l,)*4),
                           "null": null_chiral_invariant_space((l,)*4).dimension} for l in range(1,8)]
    data["contraction"] = []
    for sign in (1, -1):
        scan = scan_coherent_contraction(null.intrinsic_coordinates,(2,)*4,
                                       speeds=(10.,20.,40.,80.),sign=sign)
        data["contraction"].append({"sign": sign,"points": scan.points,"slope": scan.fitted_slope})
    data["transport"] = []
    for kappa in (1e-8, 1e-12, -1e-8, -1e-12):
        rep = cw_coherent_intertwiner(reference_spacetime_tetrahedron(kappa),(2,)*4)
        # Independently evaluate the raw returned carrier vector with the
        # metric, rather than reuse the unit-curvature diagnostic.
        g = np.array([[1.]])
        for _ in range(4):
            g = np.kron(g, carrier_fischer_metric(kappa,face_spin_carrier(kappa,2)))
        actual = float(np.vdot(rep.carrier_vector,g@rep.carrier_vector).real)
        assert rep.cartesian_resolved and rep.cartesian_log_scale == 0.
        data["transport"].append({"kappa": kappa,"norm_ratio": actual/rep.projected_metric_norm,
                                  "roundtrip": rep.transport_roundtrip_residual})
    zeros = unitary_timelike_coherent_intertwiner(dis, (2.,2.,2.,2.5))
    poor = unitary_timelike_coherent_intertwiner(dis,(2.,)*4,eta_max=.1)
    data["selection_and_grid_controls"] = {"forbidden_norm": zeros.norm_squared,"forbidden_status": zeros.norm_status,
                                            "underresolved_status": poor.norm_status,"underresolved_tier": poor.evidence.name}
    pairs = compare_paired_ch_coherent_projection(dis,k=2.,cutoff=4,refined_cutoff=8)
    pairs2 = compare_paired_ch_coherent_projection(dis,k=2.,cutoff=8,refined_cutoff=16)
    data["paired"] = {"cutoff": [4,8,16], "moment": [pairs.paired_pairwise_expectations[(0,1)],
                       pairs2.paired_pairwise_expectations[(0,1)],pairs2.refined_paired_pairwise_expectations[(0,1)]],
                      "norm": [pairs.paired_projection_norm_squared,pairs2.paired_projection_norm_squared,pairs2.refined_paired_projection_norm_squared],
                      "product_tail_bound_N8": pairs2.max_coherent_tail_bound,"drift_N8_N16": pairs2.paired_cutoff_drift,
                      "evidence": pairs2.evidence.name}
    b = [f.intrinsic_flux.copy() for f in null.faces]
    b[0][1:] *= -1
    broken = unitary_null_coherent_intertwiner(b,sharpness=20.)
    data["null_broken_ratio"] = broken.norm_squared / next(row["norm"] for row in null_rows if row["sigma"]==20)
    fixed = unitary_null_coherent_intertwiner(null,gauge_fix_null_boost=True)
    shifted = unitary_null_coherent_intertwiner(null.apply_stabilizer_rotor("01",.35),gauge_fix_null_boost=True)
    data["null_gauge_norm_diff"] = abs(fixed.norm_squared-shifted.norm_squared)
    tri = SpacetimeTetrahedron.from_intrinsic_coordinates(np.eye(4,3)[[3,0,1,2]], kappa=0.)
    data["null_rigid_triangle"] = unitary_row(unitary_null_coherent_intertwiner(tri,sharpness=10.))
    singular = SpacetimeTetrahedron.from_intrinsic_coordinates(dis.intrinsic_coordinates,kappa=0.)
    try:
        unitary_null_coherent_intertwiner(singular)
    except NotImplementedError as e:
        data["null_singular_diagnostic"] = str(e)
    else:
        raise AssertionError("singular linkage not rejected")
    data["singular_cutoff"] = singular_diagnostic()
    return data


def plot(data):
    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                        "axes.labelsize": 10, "axes.titlesize": 11,
                        "axes.spines.top": False, "axes.spines.right": False,
                        "pdf.fonttype": 42, "figure.dpi": 180})
    blue, red, teal, gray = "#27578b", "#ad5234", "#2c827d", "#666666"
    fig, ax = plt.subplots(2,2,figsize=(8.15,6.05),layout="constrained")
    a = ax[0,0]
    t, u = data["finite_timelike"],data["su11"]
    a.axhspan(-1,1,color="#e7ecf2",alpha=.7,label="compact limit")
    for key,pair,color,mark in [("same","0,1",blue,"o"),("opposite","0,2",red,"s")]:
        a.plot([r["l"] for r in t],[r[key] for r in t],"--",color=color,marker=mark,mfc="white",label=f"CW ({pair})")
        a.plot([r["k"] for r in u],[r["moments"][pair] for r in u],"-",color=color,marker=mark,label=f"SU(1,1) ({pair})")
        a.axhline(t[0]["classical_"+key],color=color,ls=":",lw=1.2)
    a.set(xlabel="label $l$ or $k$",ylabel="normalized dihedral moment",title="(a) Compact spectral obstruction")
    a.set_xticks([1,4,8,12,16])
    a.legend(fontsize=7.4,loc="center right",ncol=1,frameon=False)
    a = ax[0,1]
    for row,color,mark in zip(data["contraction"],(blue,red),("o","s")):
        x=np.array([abs(v[0]) for v in row["points"]])
        y=np.array([v[1] for v in row["points"]])
        a.loglog(x,y,marker=mark,color=color,ls="-" if row["sign"]>0 else "--",mfc="white",label=f"$\\kappa{'>' if row['sign']>0 else '<'}0$")
    a.loglog(x,y[0]*x/x[0],":",color=gray,label="$O(|\\kappa|)$")
    a.set(xlabel="$|\\kappa|$",ylabel="distance to $\\mathcal{I}_{0}^{\\mathrm{lim}}$",title="(b) Fixed-spin contraction, $l=2$")
    a.legend(frameon=False,fontsize=8)
    a = ax[1,0]
    n=data["iso2"]
    a.loglog([r["sigma"] for r in n],[r["max_error"] for r in n],"o-",color=teal,label="null: $P,X$")
    a.loglog([r["sigma"] for r in n],[.08/r["sigma"] for r in n],":",color=gray,label="$0.08/\\sigma$")
    a.set(xlabel="packet sharpness $\\sigma$",ylabel="max absolute moment error",title="(c) Regular null peaking")
    a.legend(frameon=False,fontsize=8)
    a = ax[1,1]
    s=data["singular_cutoff"]
    x=np.log(1/np.array(s["epsilon"]))
    y=np.array(s["partial_integral"])
    a.plot(x,y,"o-",color=red,label="partial integral")
    a.plot(x,y[-1]+s["analytic_log_coefficient"]*(x-x[-1]),":",color=gray,label="analytic log slope")
    a.set(xlabel="$\\log(1/\\epsilon)$",ylabel="partial coarea integral",title="(d) Singular equal-radius null level")
    a.legend(frameon=False,fontsize=8)
    for a in ax.flat:
        a.grid(True,alpha=.18)
    fig.savefig(ROOT/"figures"/"coherent_geometries.pdf",bbox_inches="tight")
    fig.savefig(ROOT/"figures"/"coherent_geometries.png",bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-only", action="store_true",
                        help="redraw the figure from the committed ledger without recomputing it")
    (ROOT/"figures").mkdir(exist_ok=True)
    if parser.parse_args().figure_only:
        plot(json.loads((ROOT/"data"/"coherent_results.json").read_text()))
        raise SystemExit(0)
    (ROOT/"data").mkdir(exist_ok=True)
    result = compute()
    # Strict JSON: every stored value is finite. Missing data is null.
    (ROOT/"data"/"coherent_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    plot(result)
    print("Generated",ROOT/"data"/"coherent_results.json")
