"""Draw the manuscript figures from the committed numerical results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / "examples"
VAC = json.loads((EXAMPLES / "effective_cosmology_benchmark.json").read_text())
DUST = json.loads((EXAMPLES / "effective_dust_cosmology_benchmark.json").read_text())
BLUE, RED, INK, GREY = "#00658C", "#B3451B", "#182F46", "#687B8A"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 8.6,
        "axes.labelsize": 9.1,
        "axes.titlesize": 9.4,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GREY,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.25,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
        "axes.axisbelow": True,
    }
)


def panels(height):
    fig, axes = plt.subplots(1, 2, figsize=(6.32, height), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#DCE5EB", lw=0.55)
    return fig, axes


def draw_scan():
    fig, (a, b) = panels(2.6)
    a.set_title(r"(a)  Positive $\Lambda$,  $\varepsilon=20$", loc="left", fontweight="bold")
    b.set_title(r"(b)  Dust,  $\varepsilon=10^{-5}$", loc="left", fontweight="bold")
    a.set(
        xlabel=r"Initial squared edge  $\Lambda \ell_1^2$",
        xlim=(36, 104),
        ylabel=r"Magnitude ratio  $|Z_1|/|Z_{\rm ref}|$",
    )
    b.set(xlabel=r"Mean edge relative to onset  $\bar \ell/\ell_{\rm c}$", xlim=(0.55, 1.55))
    a.set_xticks([40, 50, 60, 70, 80, 90, 100])
    b.set_xticks([0.6, 0.8, 1, 1.2, 1.4])
    for ax, threshold in ((a, VAC["thresholds"][-1]["scan_onset_l1_squared"]), (b, 1)):
        ax.axvline(threshold, ls="--", lw=1, color=GREY)
        ax.set_yscale("log")
        ax.set_ylim(0.72, 190)
        ax.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        ax.yaxis.set_minor_locator(NullLocator())
    for measure, marker, color, label in (
        ("published", "o", BLUE, "Area measure"),
        ("height", "s", RED, "Height measure"),
    ):
        vac = [
            r for r in VAC["size_scan"] if r["measure"] == measure and r["eps"] == 20 and 40 <= r["l1_squared"] <= 100
        ]
        dust = [
            r
            for r in DUST["onset_scan"]
            if r["l1_over_l2"] == 0.8 and r["eps"] == 1e-5 and 0.6 <= r["mean_over_onset"] <= 1.5
        ]
        for ax, x, y in (
            (a, [r["l1_squared"] for r in vac], [r["ratio"] for r in vac]),
            (b, [r["mean_over_onset"] for r in dust], [r["ratio_" + measure] for r in dust]),
        ):
            ax.plot(
                x,
                y,
                marker=marker,
                color=color,
                ms=3.6,
                label=label,
                mfc="white",
                ls="-" if measure == "published" else ":",
            )
    b.legend(loc="upper right", handlelength=1.45, borderaxespad=0.3)
    a.text(64.5, 107, "114.2", color=BLUE, va="center")
    b.text(0.932, 40, "29.56", color=BLUE, ha="right")
    fig.savefig(HERE / "onset.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def draw_dust():
    fig, (a, b) = panels(2.35)
    a.set_title("(a)  Expansion speed", loc="left", fontweight="bold")
    b.set_title("(b)  One-loop prefactor", loc="left", fontweight="bold")
    data = DUST["collapse"]
    x = np.array([r["size"] for r in data])
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlim(0.0008, 0.64)
        ax.set_xticks([0.001, 0.01, 0.1, 0.5], ["0.001", "0.01", "0.1", "0.5"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r"Initial edge  $\ell/\ell_{\max}$")
        ax.axvline(DUST["spheres"][-1]["onset_size"], color=GREY, ls="--", lw=0.9)
    a.plot(x, [r["speed_over_gr"] for r in data], "o-", color=BLUE, ms=3.5)
    a.set(ylabel=r"$v/v_{\rm GR}$", ylim=(0, 1.07))
    a.text(0.016, 0.605, "0.539", ha="right", color=BLUE)
    b.plot(x, [r["one_loop_magnitude"] for r in data], "o-", color=BLUE, ms=3.5, label=r"$\mathcal{P}_{64}$")
    b.plot(
        x, [r["magnitude_times_root_speed"] for r in data], "s:", color=RED, ms=3.1, label=r"$\mathcal{P}_{64}\sqrt{v}$"
    )
    b.set(ylim=(0.7, 1.87))
    b.legend(loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.2, borderaxespad=0.3)
    fig.savefig(HERE / "collapse.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def draw_refinement():
    data = json.loads((HERE / "refinement_checks.json").read_text())
    fig, (a, b) = panels(2.68)
    a.set_title("(a)  Expansion at equal source", loc="left", fontweight="bold")
    b.set_title(r"(b)  Onset of the $k=-1$ sector", loc="left", fontweight="bold")
    x = np.array([r["x"] for r in data["curves"]])
    level = np.array([r["level"] for r in data["curves"]])
    adaptive = np.array([r["adaptive"] for r in data["curves"]])
    a.set(
        xscale="log",
        xlabel=r"Equivalent dust radius  $x$",
        ylabel=r"$U/U_{\rm GR}$",
        ylim=(0.595, 1.036),
        xlim=(0.027, 0.90),
    )
    a.axhline(1, color=GREY, lw=0.7, ls=":")
    a.plot(x, [r["fixed"] for r in data["curves"]], ls="--", color=RED)
    for i in range(4):
        ix = level == i
        a.plot(x[ix], adaptive[ix], color=BLUE, lw=1.9)
        a.text(np.sqrt(x[ix][0] * x[ix][-1]), 1.006, str(i), ha="center", color=BLUE, fontsize=8)
    a.set_xticks([0.03, 0.1, 0.3, 0.8], ["0.03", "0.1", "0.3", "0.8"])
    a.xaxis.set_minor_locator(NullLocator())
    a.text(0.032, 0.92, "Adaptive", color=BLUE, fontsize=8)
    a.text(0.1, 0.737, "Fixed 600-cell", color=RED, fontsize=8)
    b.set(
        yscale="log",
        xlabel="Spatial refinement level",
        ylabel=r"Threshold radius  $x_{-1}$",
        ylim=(0.00018, 0.27),
        xlim=(-0.15, 3.15),
    )
    b.set_xticks(range(4))
    b.set_yticks([0.001, 0.01, 0.1], ["0.001", "0.01", "0.1"])
    b.yaxis.set_minor_locator(NullLocator())
    for key, color, marker in (("total", BLUE, "o"), ("scaled", RED, "s")):
        b.plot(
            range(4),
            [r["slow_onset_" + key] for r in data["sectors"]],
            color=color,
            marker=marker,
            mfc="white",
            ms=4,
            ls="-" if key == "total" else "--",
        )
    b.text(0.15, 0.075, r"$g=N_e/720$", color=RED)
    b.text(0.56, 0.0015, r"$g=1$", color=BLUE)
    fig.savefig(HERE / "refinement.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw_scan()
    draw_dust()
    draw_refinement()
