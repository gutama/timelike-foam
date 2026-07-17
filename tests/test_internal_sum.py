from __future__ import annotations

import contextlib
import io
import json
import unittest
from dataclasses import replace

import numpy as np

from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.internal_sum import (
    InternalRegulatorCase,
    InternalRepresentationConfiguration,
    InternalSectorAmplitude,
    eprl_internal_configurations,
    internal_regulator_scan_payload,
    internal_sum_payload,
    main,
    paired_ch_internal_configurations,
    rectangular_internal_configurations,
    reference_eprl_internal_backend,
    reference_paired_ch_internal_backend,
    scan_internal_regulators,
    sum_internal_sectors,
)
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.recoupling import admissible_intertwiners


class GeometricBackend:
    name = "geometric-test-backend"
    formulation = "finite geometric-series fixture"
    face_amplitude_convention = "test weight"

    def __init__(self, ratio: float = 0.01, scale: float = 1.0) -> None:
        self.ratio = ratio
        self.scale = scale

    def evaluate(
        self, configuration: InternalRepresentationConfiguration
    ) -> InternalSectorAmplitude:
        return InternalSectorAmplitude(
            configuration=configuration,
            left_coefficients=np.array([1.0 + 0.0j]),
            right_coefficients=np.array(
                [self.scale * self.ratio**configuration.shell + 0.0j]
            ),
            gram_inverse=np.eye(1, dtype=complex),
            channel_names=("i=0",),
            representation_weight=1.0 + 0.0j,
            backend_name=self.name,
        )


class HarmonicBackend(GeometricBackend):
    name = "harmonic-test-backend"
    formulation = "finite harmonic-series fixture"

    def evaluate(
        self, configuration: InternalRepresentationConfiguration
    ) -> InternalSectorAmplitude:
        return InternalSectorAmplitude(
            configuration=configuration,
            left_coefficients=np.array([1.0 + 0.0j]),
            right_coefficients=np.array(
                [1.0 / (configuration.shell + 1.0) + 0.0j]
            ),
            gram_inverse=np.eye(1, dtype=complex),
            channel_names=("i=0",),
            representation_weight=1.0 + 0.0j,
            backend_name=self.name,
        )


class TerminatingBackend(GeometricBackend):
    name = "terminating-test-backend"
    formulation = "exactly terminating fixture"

    def evaluate(
        self, configuration: InternalRepresentationConfiguration
    ) -> InternalSectorAmplitude:
        scale = 1.0 if configuration.shell == 0 else 0.0
        return InternalSectorAmplitude(
            configuration=configuration,
            left_coefficients=np.array([1.0 + 0.0j]),
            right_coefficients=np.array([scale + 0.0j]),
            gram_inverse=np.eye(1, dtype=complex),
            channel_names=("i=0",),
            representation_weight=1.0 + 0.0j,
            backend_name=self.name,
        )


class SkippingBackend(GeometricBackend):
    name = "skipping-test-backend"
    formulation = "selection-rule fixture"

    def evaluate(
        self, configuration: InternalRepresentationConfiguration
    ) -> InternalSectorAmplitude | None:
        if configuration.shell == 1:
            return None
        return super().evaluate(configuration)

    def skip_reason(self, configuration: InternalRepresentationConfiguration) -> str:
        return f"selection rule excludes shell {configuration.shell}"


class AllSkippingBackend(SkippingBackend):
    name = "all-skipping-test-backend"

    def evaluate(
        self, configuration: InternalRepresentationConfiguration
    ) -> None:
        return None


def geometric_configurations(
    shells: int,
) -> tuple[InternalRepresentationConfiguration, ...]:
    return tuple(
        InternalRepresentationConfiguration(
            labels=(float(shell),) * 4,
            shell=shell,
            label_kind="test",
        )
        for shell in range(shells)
    )


class InternalSumTests(unittest.TestCase):
    def test_rectangular_shells_include_all_four_face_combinations(self) -> None:
        configurations = rectangular_internal_configurations(
            ((0.5, 1.5),) * 4,
            label_kind="SU(2) j",
        )
        self.assertEqual(len(configurations), 16)
        self.assertEqual(sum(item.shell == 0 for item in configurations), 1)
        self.assertEqual(sum(item.shell == 1 for item in configurations), 15)

    def test_shell_sum_reports_l1_tail_and_aitken_extrapolation(self) -> None:
        result = sum_internal_sectors(
            geometric_configurations(4),
            GeometricBackend(),
            relative_tolerance=2e-2,
            l1_tolerance=2e-2,
            stable_shells=2,
        )
        expected = sum(0.01**shell for shell in range(4))
        self.assertAlmostEqual(result.amplitude.real, expected, places=14)
        self.assertTrue(result.converged)
        self.assertIsNotNone(result.tail_absolute_estimate)
        self.assertIsNotNone(result.tail_relative_estimate)
        self.assertLess(result.tail_relative_estimate or 1.0, 2e-2)
        self.assertIsNotNone(result.extrapolation)
        assert result.extrapolation is not None
        self.assertAlmostEqual(result.extrapolation.value.real, 1.0 / 0.99, places=13)
        self.assertEqual(sum(record.channel_pairs for record in result.shells), 4)
        payload = internal_sum_payload(result)
        self.assertEqual(
            payload["contraction_convention"],
            "sum_lambda w(lambda) c_L^dagger G^-1 c_R",
        )
        self.assertEqual(payload["representation_label_kind"], "test")

    def test_slow_divergent_series_fails_tail_criterion(self) -> None:
        result = sum_internal_sectors(
            geometric_configurations(20),
            HarmonicBackend(),
            relative_tolerance=0.1,
            l1_tolerance=0.1,
            tail_tolerance=1e-2,
            stable_shells=2,
        )
        self.assertLess(result.last_shell_relative_change, 0.1)
        self.assertLess(result.last_shell_l1_fraction, 0.1)
        self.assertGreater(result.tail_relative_estimate or 0.0, 1e-2)
        self.assertFalse(result.converged)

    def test_zero_trailing_shells_remain_conservatively_unproven(self) -> None:
        result = sum_internal_sectors(
            geometric_configurations(4),
            TerminatingBackend(),
            stable_shells=2,
        )
        self.assertEqual(result.amplitude, 1.0 + 0.0j)
        self.assertEqual(
            tuple(record.shell_absolute_sum for record in result.shells),
            (1.0, 0.0, 0.0, 0.0),
        )
        self.assertIsNone(result.tail_absolute_estimate)
        self.assertFalse(result.converged)

    def test_skipped_representation_labels_are_auditable(self) -> None:
        result = sum_internal_sectors(
            geometric_configurations(3),
            SkippingBackend(),
            stable_shells=1,
        )
        self.assertEqual(len(result.skipped_sectors), 1)
        self.assertEqual(result.skipped_sectors[0].labels, (1.0,) * 4)
        self.assertIn("selection rule", result.skipped_sectors[0].reason)
        self.assertEqual(result.shells[1].skipped_configurations, 1)
        self.assertFalse(result.converged)

        empty_result = sum_internal_sectors(
            geometric_configurations(2),
            AllSkippingBackend(),
        )
        self.assertEqual(empty_result.amplitude, 0.0j)
        self.assertEqual(len(empty_result.skipped_sectors), 2)
        self.assertFalse(empty_result.converged)

    def test_inverse_gram_contraction_is_basis_independent(self) -> None:
        configuration = InternalRepresentationConfiguration(
            labels=(1.5,) * 4,
            shell=0,
            label_kind="test",
        )
        gram = np.array(
            [[1.3, 0.2 - 0.1j], [0.2 + 0.1j, 0.9]], dtype=complex
        )
        left = np.array([0.3 + 0.2j, -0.4 + 0.7j])
        right = np.array([0.6 - 0.5j, 0.1 + 0.9j])
        original = InternalSectorAmplitude(
            configuration=configuration,
            left_coefficients=left,
            right_coefficients=right,
            gram_inverse=np.linalg.inv(gram),
            channel_names=("a", "b"),
            representation_weight=2.5,
            backend_name="basis-test",
        )

        transform = np.array(
            [[1.0 + 0.2j, -0.3], [0.4j, 0.8 - 0.1j]], dtype=complex
        )
        transformed_gram = transform.conj().T @ gram @ transform
        transformed = InternalSectorAmplitude(
            configuration=configuration,
            left_coefficients=transform.conj().T @ left,
            right_coefficients=transform.conj().T @ right,
            gram_inverse=np.linalg.inv(transformed_gram),
            channel_names=("a-prime", "b-prime"),
            representation_weight=2.5,
            backend_name="basis-test",
        )
        self.assertAlmostEqual(original.amplitude, transformed.amplitude, places=13)

    def test_regulator_scan_is_separate_from_shell_convergence(self) -> None:
        configurations = geometric_configurations(4)
        cases = tuple(
            InternalRegulatorCase(
                label=label,
                configurations=configurations,
                backend=GeometricBackend(scale=scale),
            )
            for label, scale in (
                ("cutoff-1", 1.0),
                ("cutoff-2", 1.001),
                ("cutoff-3", 1.0011),
            )
        )
        scan = scan_internal_regulators(
            cases,
            regulator_relative_tolerance=2e-3,
            regulator_stable_steps=2,
            shell_relative_tolerance=2e-2,
            shell_l1_tolerance=2e-2,
        )
        self.assertTrue(scan.stabilized)
        self.assertTrue(scan.path_converged)
        self.assertTrue(all(record.shell_converged for record in scan.records))
        self.assertIsNone(scan.records[0].relative_change)
        self.assertLess(scan.records[-1].relative_change or 1.0, 2e-3)
        payload = internal_regulator_scan_payload(scan)
        self.assertTrue(payload["stabilized"])
        self.assertEqual(len(payload["results"]), 3)

        changed_convention = GeometricBackend()
        changed_convention.face_amplitude_convention = "different test weight"
        with self.assertRaisesRegex(ValueError, "preserve formulation"):
            scan_internal_regulators(
                (
                    cases[0],
                    InternalRegulatorCase(
                        label="changed-convention",
                        configurations=configurations,
                        backend=changed_convention,
                    ),
                )
            )

    def test_ch_regulator_source_keys_reject_identity_repr(self) -> None:
        class IdentityReprSource:
            name = "identity-repr-source"

        class ExplicitKeySource(IdentityReprSource):
            comparison_key = ("fixed-boundary-source", 1)

        reference = reference_paired_ch_internal_backend(section_cutoff=4)
        unstable = replace(reference, left_source=IdentityReprSource())
        with self.assertRaisesRegex(ValueError, "stable comparison_key"):
            _ = unstable.regulator_comparison_key

        first = replace(reference, left_source=ExplicitKeySource())
        second = replace(
            reference,
            left_source=ExplicitKeySource(),
            section_cutoff=6,
        )
        self.assertEqual(
            first.regulator_comparison_key,
            second.regulator_comparison_key,
        )

    def test_paired_ch_sum_matches_explicit_inverse_gram_gluing(self) -> None:
        configurations = paired_ch_internal_configurations((1.5, 2.0))
        backend = reference_paired_ch_internal_backend(
            section_cutoff=4,
            mismatch=0.025,
            face_amplitude_power=1.0,
        )
        result = sum_internal_sectors(configurations, backend)

        expected = 0.0 + 0.0j
        for configuration in configurations:
            k = configuration.labels[0]
            tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=k)
            basis = TimelikeIntertwinerBasis.paired_discrete_series(
                tetrahedron, cutoff=4
            )
            left = backend.left_source.evaluate(
                tetrahedron, basis, backend.left_orientation
            )
            right = backend.right_source.evaluate(
                tetrahedron, basis, backend.right_orientation
            )
            face_weight = (2.0 * k - 1.0) ** 4
            expected += face_weight * np.vdot(
                left.coefficients,
                basis.gram_inverse @ right.coefficients,
            )

        self.assertAlmostEqual(result.amplitude, expected, places=13)
        self.assertTrue(all(record.channels == 2 for record in result.sectors))
        self.assertTrue(all(record.channel_pairs == 4 for record in result.sectors))
        self.assertLess(
            max(
                float(record.diagnostics["max_intertwiner_invariance_residual"])
                for record in result.sectors
            ),
            1e-12,
        )

    def test_eprl_sum_resolves_every_shared_intertwiner(self) -> None:
        configurations = eprl_internal_configurations(shell_cutoff=0)
        backend = reference_eprl_internal_backend(
            radial_cutoff=0.5,
            quadrature_points=4,
        )
        result = sum_internal_sectors(configurations, backend)
        channels = admissible_intertwiners((0.5, 0.5, 0.5, 0.5))

        self.assertEqual(len(result.sectors), 1)
        self.assertEqual(result.sectors[0].channels, len(channels))
        self.assertEqual(result.sectors[0].channel_pairs, len(channels) ** 2)
        self.assertEqual(
            result.sectors[0].diagnostics["right_vertex_reused"], 1
        )
        self.assertGreater(result.amplitude.real, 0.0)
        self.assertLess(abs(result.amplitude.imag), 1e-40)
        self.assertAlmostEqual(result.shells[0].cancellation_ratio, 1.0, places=13)

    def test_zero_area_ch_label_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "greater than 1"):
            paired_ch_internal_configurations((1.0,))

    def test_cli_can_require_convergence_without_losing_json(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(
                [
                    "--backend",
                    "ch",
                    "--shell-cutoff",
                    "0",
                    "--section-cutoff",
                    "4",
                    "--require-convergence",
                ]
            )
        payload = json.loads(output.getvalue())
        self.assertEqual(status, 2)
        self.assertFalse(payload["converged"])
        self.assertEqual(
            payload["schema"], "timelike-foam-two-vertex-internal-sum-v1"
        )


if __name__ == "__main__":
    unittest.main()
