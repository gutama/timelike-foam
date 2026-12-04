"""Generate the numerical ledger and figure for the orientation continuation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/timelike-foam-matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from timelike_foam import (
    InternalRegulatorCase,
    eprl_internal_configurations,
    internal_sum_payload,
    paired_ch_internal_configurations,
    reference_eprl_internal_backend,
    reference_paired_ch_internal_backend,
    reference_two_vertex_geometry,
    scan_internal_regulators,
    sum_internal_sectors,
)
from timelike_foam.orientation_experiment import calculate_orientation_controls

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "figures"
REMOTE_MAIN = "e8d14221b1ce471401966082b8e06245e829b88e"


def _complex_payload(value: complex) -> dict[str, float]:
    return {
        "real": float(value.real),
        "imag": float(value.imag),
        "absolute": float(abs(value)),
    }


def _shell_payload(result: object) -> list[dict[str, float | int]]:
    # Evaluated and skipped sectors together cover every shell, so a shell
    # whose configurations were all skipped still gets a label.
    labels: dict[int, float] = {}
    for sector in (*result.sectors, *result.skipped_sectors):
        value = float(sector.labels[0])
        labels[sector.shell] = min(value, labels.get(sector.shell, value))
    return [
        {
            "shell": record.shell,
            "label": labels[record.shell],
            "relative_increment": record.relative_increment,
            "l1_increment_fraction": record.l1_increment_fraction,
            "shell_absolute_sum": record.shell_absolute_sum,
            "cancellation_ratio": record.cancellation_ratio,
        }
        for record in result.shells
    ]


def _regulator_scan_payload(scan: object) -> dict[str, object]:
    return {
        "stabilized": scan.stabilized,
        "path_converged": scan.path_converged,
        "records": [
            {
                "label": record.label,
                "amplitude": _complex_payload(record.amplitude),
                "relative_change": record.relative_change,
                "shell_converged": record.shell_converged,
            }
            for record in scan.records
        ],
    }


def calculate_results() -> dict[str, object]:
    orientation = calculate_orientation_controls(cutoff=16)
    geometry = reference_two_vertex_geometry()

    standard_configurations = paired_ch_internal_configurations(
        tuple(1.5 + 0.5 * shell for shell in range(4))
    )
    standard_sum = sum_internal_sectors(
        standard_configurations,
        reference_paired_ch_internal_backend(
            section_cutoff=8,
            face_amplitude_power=1.0,
        ),
    )

    diagnostic_configurations = paired_ch_internal_configurations(
        tuple(1.5 + 0.5 * shell for shell in range(22))
    )
    diagnostic_sum = sum_internal_sectors(
        diagnostic_configurations,
        reference_paired_ch_internal_backend(
            section_cutoff=8,
            face_amplitude_power=0.0,
        ),
        relative_tolerance=1e-2,
        l1_tolerance=1e-2,
        tail_tolerance=1e-2,
    )
    regulator_cases = tuple(
        InternalRegulatorCase(
            label=f"N={cutoff}",
            configurations=diagnostic_configurations,
            backend=reference_paired_ch_internal_backend(
                section_cutoff=cutoff,
                face_amplitude_power=0.0,
            ),
        )
        for cutoff in (4, 6, 8, 10)
    )
    regulator_scan = scan_internal_regulators(
        regulator_cases,
        shell_relative_tolerance=1e-2,
        shell_l1_tolerance=1e-2,
        shell_tail_tolerance=1e-2,
        regulator_relative_tolerance=1e-2,
    )

    # EPRL spacelike-sector control: the four-spin shell sum of Table 3 and
    # the three regulator paths quoted in the internal-sum discussion.
    eprl_sum = sum_internal_sectors(
        eprl_internal_configurations(shell_cutoff=1),
        reference_eprl_internal_backend(quadrature_points=4),
    )
    eprl_fixed = eprl_internal_configurations(shell_cutoff=0)
    eprl_quadrature_scan = scan_internal_regulators(
        tuple(
            InternalRegulatorCase(
                label=f"q={points}",
                configurations=eprl_fixed,
                backend=reference_eprl_internal_backend(quadrature_points=points),
            )
            for points in (4, 6, 8)
        )
    )
    eprl_padding_scan = scan_internal_regulators(
        tuple(
            InternalRegulatorCase(
                label=f"padding={padding:g}",
                configurations=eprl_fixed,
                backend=reference_eprl_internal_backend(
                    quadrature_points=6,
                    principal_j_max_padding=padding,
                ),
            )
            for padding in (2.0, 3.0, 4.0)
        )
    )
    eprl_radial_scan = scan_internal_regulators(
        tuple(
            InternalRegulatorCase(
                label=f"R={cutoff:g}",
                configurations=eprl_fixed,
                backend=reference_eprl_internal_backend(
                    quadrature_points=4,
                    radial_cutoff=cutoff,
                ),
            )
            for cutoff in (0.4, 0.5, 0.6)
        )
    )

    return {
        "schema": "timelike-foam-orientation-continuation-v1",
        "source": {
            "repository": "https://github.com/gutama/timelike-foam",
            "remote_main_commit": REMOTE_MAIN,
            "formulation": "fixed Lorentzian two-vertex spin foam",
            "evidence_boundary": (
                "finite-cutoff controls; no regulator-independent CH amplitude "
                "or continuum claim"
            ),
        },
        "orientation_controls": orientation,
        "geometry": {
            "left_edge_gram_inertia": [1, 3, 0],
            "right_edge_gram_inertia": [1, 3, 0],
            "left_edge_gram_determinant": geometry.left.edge_gram_determinant,
            "right_edge_gram_determinant": geometry.right.edge_gram_determinant,
            "max_edge_square_residual": max(
                geometry.left.max_edge_square_residual,
                geometry.right.max_edge_square_residual,
            ),
            "shape_matching": geometry.shape_matching.matches,
            "triangle_metric_constraints": (
                geometry.shape_matching.triangle_metric_constraints
            ),
            "independent_edge_constraints": (
                geometry.shape_matching.independent_edge_constraints
            ),
            "shape_matching_max_residual": geometry.shape_matching.max_residual,
            "lorentz_metric_residual": geometry.alignment.metric_residual,
            "shared_vertex_residual": geometry.alignment.shared_vertex_residual,
            "shared_triangle_bivector_residual": (
                geometry.alignment.shared_triangle_bivector_residual
            ),
            "alignment_determinant": geometry.alignment.determinant,
            "alignment_orthochronous": geometry.alignment.orthochronous,
            "opposite_apex_sides": geometry.alignment.opposite_sides,
        },
        "internal_sums": {
            "standard_p1_N8": {
                "result": internal_sum_payload(standard_sum),
                "shells": _shell_payload(standard_sum),
            },
            "diagnostic_p0_N8": {
                "result": internal_sum_payload(diagnostic_sum),
                "shells": _shell_payload(diagnostic_sum),
            },
            "finite_section_scan_p0": _regulator_scan_payload(regulator_scan),
            "eprl_p1_shells01": {
                "result": internal_sum_payload(eprl_sum),
                "shells": _shell_payload(eprl_sum),
            },
            "eprl_quadrature_scan": _regulator_scan_payload(eprl_quadrature_scan),
            "eprl_principal_padding_scan": _regulator_scan_payload(
                eprl_padding_scan
            ),
            "eprl_radial_scan": _regulator_scan_payload(eprl_radial_scan),
        },
    }


def _matrix(payload: list[list[dict[str, float]]]) -> np.ndarray:
    return np.array(
        [[entry["real"] + 1j * entry["imag"] for entry in row] for row in payload]
    )


def render_figure(results: dict[str, object]) -> None:
    controls = results["orientation_controls"]
    branch = _matrix(controls["branch_gluing"]["amplitudes"])
    antipode = _matrix(controls["boundary_antipode"]["amplitudes"])
    standard_shells = results["internal_sums"]["standard_p1_N8"]["shells"]
    diagnostic_shells = results["internal_sums"]["diagnostic_p0_N8"]["shells"]
    regulator = results["internal_sums"]["finite_section_scan_p0"]["records"]

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.dpi": 160,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 6.7), constrained_layout=True)

    image = axes[0, 0].imshow(np.abs(branch), cmap="viridis", vmin=0.0, vmax=0.9)
    axes[0, 0].set_title(r"(a) Reduced-source $|A_{\sigma_L\sigma_R}|$")
    axes[0, 0].set_xticks((0, 1), ("+", "-"))
    axes[0, 0].set_yticks((0, 1), ("+", "-"))
    axes[0, 0].set_xlabel(r"$\sigma_R$")
    axes[0, 0].set_ylabel(r"$\sigma_L$")
    for row in range(2):
        for column in range(2):
            axes[0, 0].text(
                column,
                row,
                f"{abs(branch[row, column]):.3f}",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
    figure.colorbar(image, ax=axes[0, 0], shrink=0.82)

    difference = np.abs(branch - antipode)
    image = axes[0, 1].imshow(difference, cmap="magma", vmin=0.0)
    axes[0, 1].set_title(r"(b) Boundary-antipode change $|A-A^{\mathrm{J}}|$")
    axes[0, 1].set_xticks((0, 1), ("+", "-"))
    axes[0, 1].set_yticks((0, 1), ("+", "-"))
    axes[0, 1].set_xlabel(r"$\sigma_R$")
    axes[0, 1].set_ylabel(r"$\sigma_L$")
    for row in range(2):
        for column in range(2):
            axes[0, 1].text(
                column,
                row,
                f"{difference[row, column]:.3f}",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
    figure.colorbar(image, ax=axes[0, 1], shrink=0.82)

    for shells, color, label in (
        (standard_shells, "tab:red", r"$p=1$, $N=8$"),
        (diagnostic_shells, "tab:blue", r"$p=0$, $N=8$"),
    ):
        labels = [record["label"] for record in shells]
        axes[1, 0].semilogy(
            labels,
            [record["relative_increment"] for record in shells],
            marker="o",
            color=color,
            label=label + " relative",
        )
        axes[1, 0].semilogy(
            labels,
            [record["l1_increment_fraction"] for record in shells],
            marker="x",
            linestyle="--",
            color=color,
            label=label + " L1",
        )
    axes[1, 0].axhline(1e-2, color="black", linewidth=0.8, linestyle=":")
    axes[1, 0].set_title("(c) Paired-CH representation shells")
    axes[1, 0].set_xlabel(r"equal face label $k$")
    axes[1, 0].set_ylabel("increment diagnostic")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=7, ncol=2)

    amplitudes = np.array(
        [
            record["amplitude"]["real"]
            + 1j * record["amplitude"]["imag"]
            for record in regulator
        ]
    )
    axes[1, 1].plot(amplitudes.real, amplitudes.imag, marker="o", color="tab:purple")
    for record, amplitude in zip(regulator, amplitudes, strict=True):
        axes[1, 1].annotate(
            record["label"],
            (amplitude.real, amplitude.imag),
            xytext=(4, 5),
            textcoords="offset points",
        )
    axes[1, 1].axhline(0.0, color="black", linewidth=0.6)
    axes[1, 1].axvline(0.0, color="black", linewidth=0.6)
    axes[1, 1].set_title("(d) Finite-section path at $p=0$")
    axes[1, 1].set_xlabel(r"$\operatorname{Re}\mathcal{A}$")
    axes[1, 1].set_ylabel(r"$\operatorname{Im}\mathcal{A}$")
    axes[1, 1].grid(alpha=0.25)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / "orientation_and_convergence.pdf")
    figure.savefig(FIGURE_DIR / "orientation_and_convergence.png", dpi=220)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure-only",
        action="store_true",
        help="redraw the figure from the committed ledger without recomputing it",
    )
    if parser.parse_args().figure_only:
        ledger = DATA_DIR / "continuation_results.json"
        render_figure(json.loads(ledger.read_text(encoding="utf-8")))
        return
    results = calculate_results()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "continuation_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    render_figure(results)


if __name__ == "__main__":
    main()
