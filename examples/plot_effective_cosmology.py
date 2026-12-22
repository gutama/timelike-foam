"""Draw docs/effective_cosmology.svg from the committed ledger."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "examples" / "effective_cosmology_benchmark.json"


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
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 3.25), layout="constrained")

    threshold = data["thresholds"][2]["scan_onset_l1_squared"]
    left.axvline(threshold, color="#6B6B6B", lw=0.8, ls="--")
    left.text(threshold - 3, 9, f"onset at {threshold:.2f}", ha="right", color="#555555", fontsize=7.5)
    for name, marker, colour, label in (
        ("published", "o", "#0072B2", "published area measure"),
        ("height", "s", "#B35900", "height measure"),
    ):
        rows = [r for r in data["size_scan"] if r["measure"] == name and r["eps"] == 20.0]
        left.plot(
            [r["l1_squared"] for r in rows],
            [r["ratio"] for r in rows],
            marker=marker,
            color=colour,
            ms=3.5,
            lw=1.0,
            mfc="white",
            label=label,
        )
    left.set_yscale("log")
    left.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    left.minorticks_off()
    left.set(
        xlabel=r"initial $\Lambda l_1^2$  (15% growth in $l^2$)",
        ylabel="|discrete sum| / |Regge integral|",
        xlim=(0, 155),
        ylim=(0.8, 160),
    )
    left.set_title(r"One step at $\Lambda\ell_P^2=20$", loc="left")
    left.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.3)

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
    right.set(
        xlabel="time steps",
        ylabel=r"$-\mathrm{Im}\langle V\rangle\,/\,\Lambda\ell_P^2$  (units of $\Lambda^{-2}$)",
        ylim=(0, 17),
    )
    right.set_title("One-loop volume on the expanding branch", loc="left")
    output = ROOT / "docs" / "effective_cosmology.svg"
    fig.savefig(output, metadata={"Date": None})
    # Matplotlib inserts trailing spaces in multiline SVG path data.
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))


if __name__ == "__main__":
    main()
