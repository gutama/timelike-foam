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
          "lorentzian_-0.25": "#aa3d43", "lorentzian_-0.6": "#d98a2b"}
LABELS = {"euclidean_0.2": r"Euclidean, $\varepsilon_c=0.2$", "euclidean_-0.4": r"Euclidean, $\varepsilon_c=-0.4$",
          "lorentzian_-0.25": r"Lorentzian, $\varepsilon_c=-0.25$", "lorentzian_-0.6": r"Lorentzian, $\varepsilon_c=-0.6$"}


def main_scans() -> dict:
    eu, lo = main["delta3_euclidean"], main["delta3_lorentzian_timelike"]
    cr = main["crossover"]
    return {
        "euclidean_0.2": (eu[0], cr["delta3_euclidean"][0]),
        "euclidean_-0.4": (eu[1], cr["delta3_euclidean"][1]),
        "lorentzian_-0.25": (lo[0], cr["delta3_lorentzian_timelike"][0]),
        "lorentzian_-0.6": (lo[1], cr["delta3_lorentzian_timelike"][1]),
    }


def panel(ax, scans, title):
    xs = np.linspace(0, 60, 400)
    for key, (scan, cross) in scans.items():
        rows = [r for r in scan["rows"] if r["coherence"] > 1e-3]
        x = np.array([r["x"] for r in rows])
        c = np.array([r["coherence"] for r in rows])
        excl = np.array([r["excluded"] > 0 for r in rows])
        ax.scatter(x[~excl], c[~excl], s=14, color=COLORS[key], label=LABELS[key], zorder=3)
        ax.scatter(x[excl], c[excl], s=14, facecolors="none", edgecolors=COLORS[key], zorder=3)
        xh = cross["x_half"]
        ax.plot(xs, np.exp(-np.log(2) * (xs / xh) ** 2), color=COLORS[key], lw=1, alpha=.8)
    ax.axhline(0.5, color="0.6", lw=.6, ls=":")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"flatness variable $x$")
    ax.set_ylabel(r"coherence $|\sum\mathcal{A}|/\sum|\mathcal{A}|$")
    ax.set_title(title, loc="left", fontweight="bold")


fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained", sharey=True)
panel(axes[0], main_scans(), r"(a) $\alpha=1$")
panel(axes[1], {k: (supp["scans"][k], supp["crossover"][k]) for k in COLORS}, r"(b) $\alpha=6$ (published width)")
axes[1].set_ylabel("")
axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.savefig(FIG / "coherence_window.pdf")

fig, ax = plt.subplots(figsize=(4.2, 3.1), layout="constrained")
obs = main["observable"]
a = np.array([r["label"] for r in obs["rows"]], float)
d = np.array([r["deficit_spread"] for r in obs["rows"]])
ax.loglog(a, d, "o", color=COLORS["lorentzian_-0.6"], label=r"$\alpha=1$")
aa = np.geomspace(5e2, 5e4, 50)
c1 = np.mean([r["spread_coefficient"] for r in obs["rows"]])
ax.loglog(aa, c1 * np.sqrt(0.1 / aa), color=COLORS["lorentzian_-0.6"], lw=1)
a6 = np.array([r["label"] for r in supp["observable_rows"]], float)
d6 = np.array([r["deficit_spread"] for r in supp["observable_rows"]])
c6 = np.mean([r["spread_coefficient"] for r in supp["observable_rows"]])
ax.loglog(a6, d6, "s", color="#7b4d9e", label=r"$\alpha=6$")
ax.loglog(aa, c6 * np.sqrt(0.1 / aa), color="#7b4d9e", lw=1, ls="--")
ax.set_xlabel(r"hinge area $a/\ell_P^2$")
ax.set_ylabel(r"$\Delta\varepsilon$")
ax.legend(frameon=False)
ax.set_title(r"Timelike hinge, $\varepsilon_c=-0.6$, $\gamma=0.1$", fontsize=9)
fig.savefig(FIG / "deficit_spread.pdf")
print("figures written to", FIG)
