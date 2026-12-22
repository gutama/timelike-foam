"""Draw docs/effective_cosmology.svg from the committed ledger."""

import json
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "examples" / "effective_cosmology_benchmark.json"
GROWTH = 1.15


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
            "svg.hashsalt": "effective-cosmology",
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")

    neck = data["thresholds"][2]["neck_l2"]
    mean = (1 + sqrt(GROWTH)) / 2  # middle of the step, relative to its first slice
    for eps, marker, colour in ((0.2, "o", "#0072B2"), (2.0, "s", "#B35900"), (20.0, "^", "#444444")):
        rows = [r for r in data["size_scan"] if r["eps"] == eps]
        x = [mean * sqrt(r["l1_squared"] / neck) for r in rows]
        left.plot(x, [r["ratio"] for r in rows], marker, color=colour, ms=4, mfc="none", label=f"{eps:g}")
    threshold = sqrt(data["thresholds"][2]["alias_l2"] / neck)
    left.axvline(threshold, color="#6B6B6B", lw=0.8, ls="--")
    left.text(threshold - 0.15, 10.2, f"predicted: {threshold:.1f}", ha="right", color="#555555", fontsize=7.5)
    left.set(xlabel="size of universe / size at bounce", ylabel="|spin foam sum| / |Regge integral|", ylim=(0, 14))
    left.set_title("Discrete areas change large universes", loc="left")
    left.legend(title=r"$\Lambda\ell_P^2$", frameon=False, fontsize=7.5, title_fontsize=7.5, loc="upper left")

    rows = data["refinement_direct"]
    steps = [r["steps"] for r in rows]
    for key, marker, colour, text, at in (
        ("correction_free", "s", "#B35900", "independent steps", (5.6, 11.5)),
        ("correction_uniform", "o", "#0072B2", "equal steps", (9, 1.9)),
    ):
        right.plot(steps, [-r[key] for r in rows], marker=marker, color=colour, lw=1.2, ms=4)
        right.text(*at, text, color=colour, fontsize=7.5)
    right.set_xscale("log", base=2)
    right.set_xticks(steps, [str(k) for k in steps])
    right.minorticks_off()
    right.set(xlabel="time steps", ylabel=r"$-\mathrm{Im}\langle V\rangle\,/\,\Lambda\ell_P^2$  (units of $\Lambda^{-2}$)", ylim=(0, 17))
    right.set_title("Quantum part of the four-volume", loc="left")
    fig.savefig(ROOT / "docs" / "effective_cosmology.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
