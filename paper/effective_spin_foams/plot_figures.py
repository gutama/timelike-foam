"""Draw the manuscript figures from the committed ledgers (no recomputation)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
main = json.loads((REPO / "examples" / "effective_spin_foam_benchmark.json").read_text())
supp = json.loads((HERE / "data" / "paper_normalisation.json").read_text())

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
COLORS = {"euclidean_0.2": "#2365a2", "euclidean_-0.4": "#6a9fd4",
          "lorentzian_-0.25": "#aa3d43", "lorentzian_-0.6": "#d98a2b",
          "lorentzian_spacelike_0.2": "#2f8a57", "lorentzian_spacelike_-0.2": "#8cc98f"}
LABELS = {"euclidean_0.2": r"Euclidean, $\varepsilon_c=0.2$", "euclidean_-0.4": r"Euclidean, $\varepsilon_c=-0.4$",
          "lorentzian_-0.25": r"timelike, $\varepsilon_c=-0.25$", "lorentzian_-0.6": r"timelike, $\varepsilon_c=-0.6$",
          "lorentzian_spacelike_0.2": r"spacelike, $\varepsilon_c=0.2$",
          "lorentzian_spacelike_-0.2": r"spacelike, $\varepsilon_c=-0.2$"}


def clean(r: dict) -> bool:
    return r["excluded"] == 0 and r["sigma_over_step"] >= 1.0 and abs(r["u"]) <= 0.1 and r["coherence"] > 0.05


def resolved(r: dict) -> bool:
    return r["excluded"] == 0 and r["sigma_over_step"] >= 1.0 and r["coherence"] > 0.05


def main_scans() -> dict:
    eu, lo, sp = main["delta3_euclidean"], main["delta3_lorentzian_timelike"], main["delta3_lorentzian_spacelike"]
    cr = main["crossover"]
    return {
        "euclidean_0.2": (eu[0], cr["delta3_euclidean"][0]),
        "euclidean_-0.4": (eu[1], cr["delta3_euclidean"][1]),
        "lorentzian_-0.25": (lo[0], cr["delta3_lorentzian_timelike"][0]),
        "lorentzian_-0.6": (lo[1], cr["delta3_lorentzian_timelike"][1]),
        "lorentzian_spacelike_0.2": (sp[0], cr["delta3_lorentzian_spacelike"][0]),
        "lorentzian_spacelike_-0.2": (sp[1], cr["delta3_lorentzian_spacelike"][1]),
    }


def supp_scans() -> dict:
    return {k: (supp["scans"][k], supp["crossover"][k]) for k in COLORS}


def window_panel(ax, scans, title):
    """Coherence against x / x_half (closed form); all shapes collapse onto 2^(-(x/x_half)^2) at small u."""

    xs = np.linspace(0, 3, 300)
    ax.plot(xs, 2.0 ** (-(xs**2)), color="0.2", lw=1, zorder=2, label=r"$2^{-(x/x_{1/2})^2}$")
    for key, (scan, cross) in scans.items():
        xh = cross["x_half_closed_form"]
        rows = [r for r in scan["rows"] if r["coherence"] > 1e-3]
        x = np.array([r["x"] / xh for r in rows])
        c = np.array([r["coherence"] for r in rows])
        ok = np.array([clean(r) for r in rows])
        ax.scatter(x[ok], c[ok], s=14, color=COLORS[key], label=LABELS[key], zorder=3)
        ax.scatter(x[~ok], c[~ok], s=14, facecolors="none", edgecolors=COLORS[key], lw=0.8, zorder=3)
    ax.axhline(0.5, color="0.6", lw=.6, ls=":")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$x/x_{1/2}$, with $x_{1/2}=(\ln 2/\alpha s)^{1/2}$")
    ax.set_ylabel(r"coherence $|\sum\mathcal{A}|/\sum|\mathcal{A}|$")
    ax.set_title(title, loc="left", fontweight="bold")


fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained", sharey=True)
window_panel(axes[0], main_scans(), r"(a) $\alpha=1$")
window_panel(axes[1], supp_scans(), r"(b) $\alpha=6$ (published width)")
axes[1].set_ylabel("")
axes[0].legend(frameon=False, fontsize=7, loc="upper right")
fig.savefig(FIG / "coherence_window.pdf")

# Exact sums against the closed form, every resolved row with no excluded label.
fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
for scans in (main_scans(), supp_scans()):
    for key, (scan, _) in scans.items():
        eps = abs(scan["classical_deficit"])
        rows = [r for r in scan["rows"] if resolved(r)]
        if not rows:
            continue
        u = np.array([abs(r["u"]) for r in rows])
        small = u <= 0.1
        cg = np.array([r["gauss_coherence"] for r in rows])
        ce = np.array([r["coherence"] for r in rows])
        ig = np.array([r["gauss_mean_deficit"][1] / eps for r in rows])
        ie = np.array([r["mean_deficit"][1] / eps for r in rows])
        for ax, g, e in ((axes[0], cg, ce), (axes[1], ig, ie)):
            ax.scatter(g[small], e[small], s=12, color=COLORS[key], zorder=3)
            ax.scatter(g[~small], e[~small], s=12, marker="^", facecolors="none", edgecolors=COLORS[key], lw=0.8, zorder=3)
axes[0].plot([0, 1], [0, 1], color="0.4", lw=.7)
axes[0].scatter([], [], s=12, color="0.3", label=r"$|u|\leq0.1$")
axes[0].scatter([], [], s=12, marker="^", facecolors="none", edgecolors="0.3", label=r"$|u|>0.1$")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[0].set_xlabel("closed-form coherence")
axes[0].set_ylabel("exact coherence")
axes[0].set_title("(a) coherence", loc="left", fontweight="bold")
axes[1].plot([-0.55, 0.55], [-0.55, 0.55], color="0.4", lw=.7)
axes[1].set_xlabel(r"closed-form $\mathrm{Im}\langle\varepsilon\rangle/|\varepsilon_c|=u/(1+u^2)\,\mathrm{sgn}\,\varepsilon_c$")
axes[1].set_ylabel(r"exact $\mathrm{Im}\langle\varepsilon\rangle/|\varepsilon_c|$")
axes[1].set_title(r"(b) imaginary part, both $\alpha$", loc="left", fontweight="bold")
fig.savefig(FIG / "closed_form_check.pdf")

# Deficit spread: area dependence at two widths, and gamma dependence at fixed area.
fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
ax = axes[0]
obs = main["observable"]
a = np.array([r["label"] for r in obs["rows"]], float)
d = np.array([r["deficit_spread"] for r in obs["rows"]])
ax.loglog(a, d, "o", color=COLORS["lorentzian_-0.6"], label=r"$\alpha=1$")
aa = np.geomspace(5e2, 5e4, 50)
ax.loglog(aa, obs["closed_form_coefficient"] * np.sqrt(0.1 / aa), color=COLORS["lorentzian_-0.6"], lw=1)
obs6 = supp["observable"]
a6 = np.array([r["label"] for r in obs6["rows"]], float)
d6 = np.array([r["deficit_spread"] for r in obs6["rows"]])
ax.loglog(a6, d6, "s", color="#7b4d9e", label=r"$\alpha=6$")
ax.loglog(aa, obs6["closed_form_coefficient"] * np.sqrt(0.1 / aa), color="#7b4d9e", lw=1, ls="--")
ax.set_xlabel(r"hinge area $a/\ell_P^2$")
ax.set_ylabel(r"$\Delta\varepsilon$")
ax.legend(frameon=False)
ax.set_title(r"(a) $\gamma=0.1$", loc="left", fontweight="bold")
ax = axes[1]
gs = main["observable_gamma_scan"]
g = np.array([r["gamma"] for r in gs])
coef = np.array([r["spread_coefficient"] for r in gs])
coh = np.array([r["coherence"] for r in gs])
ok = coh > 1e-3
ax.semilogx(g[ok], coef[ok], "o", color=COLORS["lorentzian_-0.6"], label="exact sum")
ax.semilogx(g[~ok], coef[~ok], "o", mfc="none", color=COLORS["lorentzian_-0.6"], label=r"coherence $<10^{-3}$")
ax.semilogx(g, [r["gauss_spread_coefficient"] for r in gs], color="0.3", lw=1, label="closed form")
ax.set_ylim(0.35, 0.39)
ax.set_xticks(g)
ax.set_xticklabels([f"{v:g}" for v in g])
ax.minorticks_off()
ax.set_xlabel(r"$\gamma$")
ax.set_ylabel(r"$\Delta\varepsilon\,(a/\gamma\ell_P^2)^{1/2}$")
ax.legend(frameon=False, fontsize=8)
ax.set_title(r"(b) $a=10^4\ell_P^2$, $\alpha=1$", loc="left", fontweight="bold")
fig.savefig(FIG / "deficit_spread.pdf")
print("figures written to", FIG)
