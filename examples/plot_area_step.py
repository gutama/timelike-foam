"""Draw docs/area_step.svg from the committed ledger."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "examples" / "area_step_benchmark.json"
COLOURS = {0: "#0072B2", 1: "#B35900", 2: "#007A5A"}
GREY = "#6B6B6B"


def main() -> None:
    data = json.loads(LEDGER.read_text())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "area-step",
        }
    )
    fig, (ratio, need) = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")
    ratio.axhline(1, color=GREY, lw=0.8, ls=":")
    for row, marker in zip(data["sums"][:3], "^so", strict=True):
        level = row["level"]
        points = row["independent"]
        ratio.plot(
            [p["spread"] for p in points],
            [p["ratio"] for p in points],
            color=COLOURS[level],
            marker=marker,
            ms=4,
            lw=1.2,
            mfc="white",
            label=f"level {level}, {data['faces'][level]['faces']:,} faces",
        )
    ratio.set_yscale("log")
    ratio.set_yticks([0.5, 1, 3, 10, 30], ["0.5", "1", "3", "10", "30"])
    ratio.minorticks_off()
    ratio.set(xlabel="spread of single face areas (steps)", ylabel="|sum| / |integral|")
    ratio.set_title("Independent faces recover the integral", loc="left")
    ratio.legend(frameon=False, fontsize=7.5, loc="upper right")

    levels = [r["level"] for r in data["faces"]]
    need.plot(levels, [r["spread_needed"] for r in data["faces"]], color=COLOURS[0], marker="o", ms=4, lw=1.2, mfc="white")
    need.set_xticks(levels)
    need.set(xlabel="refinement level", ylabel="spread needed (steps)", ylim=(0, 1.1))
    need.set_title("Spread that makes the total step uniform to 10%", loc="left")

    output = ROOT / "docs" / "area_step.svg"
    fig.savefig(output, metadata={"Date": None})
    # Matplotlib inserts trailing spaces in multiline SVG path data.
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))


if __name__ == "__main__":
    main()
