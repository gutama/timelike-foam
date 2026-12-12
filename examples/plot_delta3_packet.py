"""Plot the two committed Delta3 records. Requires matplotlib."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = json.loads((ROOT / "examples/delta3_packet.json").read_text())
    fixed = json.loads((ROOT / "examples/delta3_integrals.json").read_text())
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "delta3", "font.size": 11}
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(
        top=0.79, left=0.08, right=0.97, hspace=0.40, wspace=0.15, bottom=0.12
    )
    fig.text(
        0.037,
        0.935,
        "How much survives the internal spin sum?",
        fontsize=19,
        weight="bold",
        color="#122c41",
    )
    for name, ax in zip(rows["28"]["shapes"], axes.flat, strict=True):
        x = list(map(int, rows))
        values = [r["shapes"][name] for r in rows.values()]
        deficit = fixed["28"][name]["deficit"]
        ax.set_title(
            f"{name}    /    deficit {deficit:+.3f} rad",
            loc="left",
            fontsize=12,
            weight="bold",
            color="#122c41",
            pad=9,
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6eb", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.set_xticks(x)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, labelcolor="#42586b", pad=5)
        for field, label, color, style in [
            ("fixed", "Fixed boundary spins", "#79889d", "s--"),
            ("quadratic", "Packet Gaussian", "#c2651f", "^:"),
            ("selected", "Direct packet sum", "#007469", "o-"),
        ]:
            ax.plot(
                x,
                [v[field] for v in values],
                style,
                lw=2,
                markersize=6,
                color=color,
                label=label,
            )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.028, 0.91),
        ncol=3,
        frameon=False,
    )
    fig.text(0.52, 0.025, "Geometric spin J", ha="center", color="#122c41")
    path = ROOT / "docs/delta3_packet.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "".join(line.rstrip() + "\n" for line in path.read_text().splitlines())
    )


if __name__ == "__main__":
    main()
