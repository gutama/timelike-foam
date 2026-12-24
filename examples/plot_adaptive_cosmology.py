"""Draw docs/adaptive_cosmology.svg from the model and the committed ledger."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from timelike_foam.adaptive_cosmology import evolve

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "examples" / "adaptive_cosmology_benchmark.json"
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
            "svg.hashsalt": "adaptive-cosmology",
        }
    )
    fig, (dust, late, onset) = plt.subplots(1, 3, figsize=(10.4, 3.3), layout="constrained")
    for ax, matter, sizes, title, label in (
        (dust, "dust", np.geomspace(0.03, 0.85, 160), "Dust, towards the big bang", "size / largest size"),
        (late, "lambda", np.geomspace(2.0, 10.0, 120), "Cosmological constant, late times", r"size $\sqrt{\Lambda}\,a$"),
    ):
        fixed = evolve(sizes, matter=matter)
        path = evolve(sizes, matter=matter, limit=0.5)
        ax.axhline(1, color=GREY, lw=0.8, ls=":")
        ax.plot(sizes, [p.ratio for p in fixed], color=ORANGE, lw=1.4, ls="--")
        for level in range(4):
            part = [p for p in path if p.level == level]
            ax.plot([p.size for p in part], [p.ratio for p in part], color=BLUE, lw=1.8)
            middle = part[len(part) // 2]
            ax.text(middle.size, 1.012, str(level), color=BLUE, fontsize=7.5, ha="center")
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set(xlabel=label, ylabel="speed / general relativity", ylim=(0.6, 1.05))
        ax.set_title(title, loc="left")
    dust.set_xticks([0.03, 0.1, 0.3, 0.8], ["0.03", "0.1", "0.3", "0.8"])
    late.set_xticks([2, 3, 5, 10], ["2", "3", "5", "10"])
    dust.text(0.085, 0.72, "600-cell throughout", color=ORANGE, fontsize=7.5)
    dust.text(0.031, 0.93, "refined (level above)", color=BLUE, fontsize=7.5)

    rows = data["meshes"]
    levels = [r["level"] for r in rows]
    for name, marker, colour, text, at in (
        ("trapezoid", "s", ORANGE, "fixed step per trapezoid", (0.9, 0.1)),
        ("total", "o", BLUE, "fixed step of the total", (0.35, 0.0009)),
    ):
        onset.plot(levels, [r[f"onset_size_{name}"] for r in rows], marker=marker, color=colour, lw=1.2, ms=4, mfc="white")
        onset.text(*at, text, color=colour, fontsize=7.5)
    onset.set_yscale("log")
    onset.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    onset.minorticks_off()
    onset.set_xticks(levels)
    onset.set(xlabel="refinement level", ylabel="size / largest size", ylim=(2e-4, 1))
    onset.set_title("Slow false solutions exist below", loc="left")

    output = ROOT / "docs" / "adaptive_cosmology.svg"
    fig.savefig(output, metadata={"Date": None})
    # Matplotlib inserts trailing spaces in multiline SVG path data.
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))


if __name__ == "__main__":
    main()
