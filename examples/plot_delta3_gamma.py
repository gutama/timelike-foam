"""Plot the summed Δ₃ amplitude at several γ. Requires matplotlib."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from . import delta3_gamma as g
else:
    import delta3_gamma as g

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#122c41", "#42586b", "#e1e6eb"
STYLE = {
    "1/5": ("#257de0", "o"),
    "1/3": ("#f47230", "s"),
    "1/2": ("#00b894", "^"),
    "3/5": ("#f2a600", "D"),
}


def main():
    runs = json.loads(g.LEDGER.read_text())["runs"]
    # The original experiment has the same quantity at larger J for γ = 1/2.
    runs["1/2"] |= json.loads(g.x.LEDGER.read_text())["runs"]["wide"]
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "delta3", "font.size": 11}
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(
        top=0.79, left=0.08, right=0.94, bottom=0.09, wspace=0.2, hspace=0.25
    )
    fig.text(
        0.03,
        0.945,
        "Curved amplitudes decay more slowly at smaller γ",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.03,
        0.905,
        "|Σ Z / Z at s = J|.  Markers: exact sums.  Lines join predictions, "
        "nothing fitted.",
        color=MUTED,
    )
    for ax, shape in zip(axes.flat, g.x.SHAPES, strict=True):
        for key, (color, marker) in STYLE.items():
            spins = sorted(map(int, runs[key]))
            exact, line = [
                [
                    abs(complex(*r["shapes"][shape][k]))
                    for r in (runs[key][str(j)] for j in spins)
                ]
                for k in ("sum", "predicted_sum")
            ]
            ax.plot(spins, line, color=color, lw=2)
            ax.plot(
                spins,
                exact,
                marker,
                color=color,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=f"γ = {key}",
            )
        deficit = g.x.deficit(g.x.rim_lengths("wide", shape))
        ax.set_title(
            f"{shape}   deficit {deficit:+.2f} rad",
            loc="left",
            fontsize=12,
            weight="bold",
            color=INK,
        )
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, which="both", labelcolor=MUTED)
    for ax in axes[1]:
        ax.set_xlabel("Boundary spin J", color=INK)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.022, 0.895),
        ncol=4,
        frameon=False,
        labelcolor=INK,
    )
    path = ROOT / "docs/delta3_gamma.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "".join(line.rstrip() + "\n" for line in path.read_text().splitlines())
    )


if __name__ == "__main__":
    main()
