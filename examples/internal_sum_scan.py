"""Fast paired-CH example separating shell and finite-section convergence."""

from timelike_foam import (
    InternalRegulatorCase,
    paired_ch_internal_configurations,
    reference_paired_ch_internal_backend,
    scan_internal_regulators,
)


def main() -> None:
    configurations = paired_ch_internal_configurations(
        tuple(1.5 + 0.5 * shell for shell in range(22))
    )
    cases = tuple(
        InternalRegulatorCase(
            label=f"section-{cutoff}",
            configurations=configurations,
            backend=reference_paired_ch_internal_backend(
                section_cutoff=cutoff,
                # This diagnostic choice makes the diagonal k shells decay;
                # it is not a claim that p=0 is the physical face measure.
                face_amplitude_power=0.0,
            ),
        )
        for cutoff in (4, 6, 8, 10)
    )
    scan = scan_internal_regulators(
        cases,
        shell_relative_tolerance=1e-2,
        shell_l1_tolerance=1e-2,
        regulator_relative_tolerance=1e-2,
    )
    for record in scan.records:
        print(
            record.label,
            record.amplitude,
            "shell_converged=",
            record.shell_converged,
            "regulator_change=",
            record.relative_change,
        )
    print("regulator_stabilized=", scan.stabilized)
    print("path_converged=", scan.path_converged)


if __name__ == "__main__":
    main()
