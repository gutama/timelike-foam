"""Plot the summed Δ₃ amplitude and its prediction. Requires matplotlib."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from . import delta3_spin_sum as x
else:
    import delta3_spin_sum as x

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#122c41", "#42586b", "#e1e6eb"
COLORS = {"A": "#257de0", "B": "#f47230", "LLL": "#00b894", "UUU": "#f2a600"}
# Vertical label offsets in points where two lines end close together.
NUDGE = {("narrow", "A"): -6, ("narrow", "B"): 6, ("wide", "A"): 3, ("wide", "B"): -3}
MARKERS = {"A": "o", "B": "s", "LLL": "^", "UUU": "D"}


def main():
    runs = json.loads(x.LEDGER.read_text())["runs"]
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "delta3", "font.size": 11}
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
    fig.subplots_adjust(top=0.76, left=0.08, right=0.92, bottom=0.13, wspace=0.28)
    fig.text(
        0.03,
        0.92,
        "Curvature suppresses the summed amplitude as J grows",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.03,
        0.865,
        "|Σ Z / Z at s = J|.  Markers: exact sums.  Lines join predictions, nothing fitted.",
        color=MUTED,
    )
    titles = {
        "wide": "Larger deficits (log scale)",
        "narrow": "Nearly flat (linear scale)",
    }
    for ax, (family, title) in zip(axes, titles.items(), strict=True):
        spins = [int(j) for j in runs[family]]
        for shape in x.SHAPES:
            rim = x.rim_lengths(family, shape)
            exact, line = [
                [
                    abs(complex(*run["shapes"][shape][key]))
                    for run in runs[family].values()
                ]
                for key in ("sum", "predicted_sum")
            ]
            color = COLORS[shape]
            ax.plot(spins, line, color=color, lw=2)
            ax.plot(
                spins,
                exact,
                MARKERS[shape],
                color=color,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=1.5,
            )
            ax.annotate(
                f"{shape}  {x.deficit(rim):+.2f}",
                (spins[-1], line[-1]),
                xytext=(9, NUDGE.get((family, shape), 0)),
                textcoords="offset points",
                va="center",
                color=INK,
            )
        if family == "wide":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 6)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK)
        ax.set_xlabel("Boundary spin J", color=INK)
        ax.set_xticks(spins)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, which="both", labelcolor=MUTED)
        ax.text(
            1.02, 1.03, "deficit (rad)", transform=ax.transAxes, color=MUTED, fontsize=9
        )
    path = ROOT / "docs/delta3_spin_sum.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "".join(line.rstrip() + "\n" for line in path.read_text().splitlines())
    )


if __name__ == "__main__":
    main()
