"""Draw docs/effective_dust_cosmology.svg from the committed ledger."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from timelike_foam.effective_cosmology import CELL_600
from timelike_foam.effective_dust_cosmology import (
    LIGHT,
    continuum_radius,
    expansion_speed,
)

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "examples" / "effective_dust_cosmology_benchmark.json"
BLUE, ORANGE, GREY = "#0072B2", "#B35900", "#6B6B6B"


def main() -> None:
    data = json.loads(LEDGER.read_text())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "effective-dust-cosmology",
        }
    )
    fig, (speed, onset, edge) = plt.subplots(1, 3, figsize=(10.4, 3.3), layout="constrained")
    start = data["spheres"][2]["onset_size"]

    sizes = np.geomspace(1e-3, 1, 200)
    nu = np.sqrt(CELL_600.scale_ratio_square)
    speed.plot(sizes, [expansion_speed(CELL_600, s) for s in sizes[:-1]] + [0.0], color=BLUE, lw=1.4)
    relativity = nu * np.sqrt(continuum_radius(CELL_600) * nu / sizes - 1)
    speed.plot(sizes, relativity, color=ORANGE, lw=1.4, ls="--")
    speed.axhline(LIGHT, color=GREY, lw=0.8, ls=":")
    speed.axvline(start, color=GREY, lw=0.8, ls="--")
    speed.text(0.9, LIGHT + 0.12, "light-like limit", color="#555555", fontsize=7.5, ha="right")
    speed.text(0.0012, 2.35, "600-cell", color=BLUE, fontsize=7.5)
    speed.text(0.026, 4.6, "general relativity", color=ORANGE, fontsize=7.5)
    speed.text(start * 1.12, 0.15, "extra saddles\nto the left", color="#555555", fontsize=7.5)
    speed.set_xscale("log")
    speed.set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    speed.set(xlabel=r"size $l/l_{\max}$", ylabel=r"expansion speed $dl/d\tau$", ylim=(0, 6.2), xlim=(1e-3, 1.1))
    speed.set_title("Speed near the big bang", loc="left")

    onset.axvline(1, color=GREY, lw=0.8, ls="--")
    for growth, marker, colour, label in (
        (0.8, "o", BLUE, r"$l_1=0.8\,l_2$"),
        (0.0, "s", ORANGE, r"$l_1=0$ (big bang)"),
    ):
        rows = [r for r in data["onset_scan"] if r["l1_over_l2"] == growth and r["eps"] == 1e-5]
        onset.plot(
            [r["mean_over_onset"] for r in rows],
            [r["ratio_published"] for r in rows],
            marker=marker,
            color=colour,
            ms=3.5,
            lw=1.0,
            mfc="white",
            label=label,
        )
    onset.set_yscale("log")
    onset.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    onset.minorticks_off()
    onset.set(xlabel="mean size of the step / onset size", ylabel="|discrete sum| / |refined sum|", ylim=(0.8, 50))
    onset.set_title("One step, published measure", loc="left")
    onset.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.3)

    for power, marker, colour, label in (
        (0.0, "o", BLUE, "flat weight"),
        (1.0, "s", ORANGE, r"weight $l$"),
        (2.0, "^", "#4D4D4D", r"weight $l^2$"),
    ):
        rows = [r for r in data["zero_size_edge"] if r["power"] == power and r["measure"] == "published"]
        eps, ratio = [r["eps"] for r in rows], [r["ratio"] for r in rows]
        edge.plot(eps, ratio, marker=marker, color=colour, ms=4, lw=1.2, mfc="white")
        edge.text(eps[0] * 1.16, ratio[0] * (0.18 if power == 0 else 7), label, color=colour, fontsize=7.5)
    edge.set_xscale("log")
    edge.set_yscale("log")
    edge.set_xticks([0.15, 0.3, 1, 3], ["0.15", "0.3", "1", "3"])
    edge.minorticks_off()
    edge.set(
        xlabel=r"$\ell_P^2/l_{\max}^2$",
        ylabel="|endpoint window| / |recollapse window|",
        ylim=(6e-10, 0.05),
        xlim=(0.125, 3.6),
    )
    edge.set_title("Two steps from 0.5 back to 0.5", loc="left")

    output = ROOT / "docs" / "effective_dust_cosmology.svg"
    fig.savefig(output, metadata={"Date": None})
    # Matplotlib inserts trailing spaces in multiline SVG path data.
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))


if __name__ == "__main__":
    main()
