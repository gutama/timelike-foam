from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from timelike_foam.benchmark import factorized_reduced_coefficients
from timelike_foam.branch_regulator_scan import (
    ActionScaling,
    BranchScanSettings,
    BranchSelectionObservables,
    branch_shell_terms,
    main,
    paired_channel_coefficients,
    paired_section_gram,
    scan_branch_regulator_removal,
    shell_labels,
)
from timelike_foam.branches import calculate_branch_gluing_matrix
from timelike_foam.experiment import reference_orientations, reference_sources
from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.orientation_experiment import (
    LEFT_CHANNEL_ACTIONS,
    RIGHT_CHANNEL_ACTIONS,
)
from timelike_foam.vertex import BranchResolvedCHVertexSource

SMALL_CUTOFFS = (8, 10, 12, 16)
SMALL_SHELLS = (3.0, 4.0)


class SectorMechanicsTests(unittest.TestCase):
    def test_analytic_gram_matches_dense_basis(self) -> None:
        for cutoff in (2, 3, 5):
            tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=2.0, gamma=1.2)
            basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, cutoff)
            np.testing.assert_allclose(paired_section_gram(cutoff), basis.gram, atol=1e-14)

    def test_coefficients_match_dense_and_factorized_paths(self) -> None:
        orientation, _ = reference_orientations()
        for source in reference_sources():
            for k in (1.5, 2.5):
                tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=k, gamma=1.2)
                basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, 6)
                dense = source.evaluate(tetrahedron, basis, orientation).coefficients
                factorized = factorized_reduced_coefficients(tetrahedron, basis, source)
                fast = paired_channel_coefficients(k, 6, source)
                np.testing.assert_allclose(fast, dense, atol=1e-13)
                np.testing.assert_allclose(fast, factorized, atol=1e-13)

    def test_single_shell_reproduces_branch_gluing_matrix(self) -> None:
        cutoff = 6
        tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5, gamma=1.2)
        basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, cutoff)
        left_orientation, right_orientation = reference_orientations()
        left_base, right_base = reference_sources()
        reference = calculate_branch_gluing_matrix(
            tetrahedron,
            basis,
            BranchResolvedCHVertexSource(left_base, LEFT_CHANNEL_ACTIONS),
            BranchResolvedCHVertexSource(right_base, RIGHT_CHANNEL_ACTIONS),
            left_orientation,
            right_orientation,
        )
        settings = BranchScanSettings(face_amplitude_power=0.0)
        (term,) = branch_shell_terms(settings, 1.5, cutoff)
        np.testing.assert_allclose(term.matrix, reference.amplitudes, atol=1e-12)

    def test_face_weight_is_product_over_four_faces(self) -> None:
        unweighted = branch_shell_terms(BranchScanSettings(face_amplitude_power=0.0), 2.0, 6)
        weighted = branch_shell_terms(BranchScanSettings(face_amplitude_power=1.0), 2.0, 6)
        for plain, heavy in zip(unweighted, weighted, strict=True):
            np.testing.assert_allclose(
                heavy.matrix, (2.0 * plain.k - 1.0) ** 4 * plain.matrix, rtol=1e-13
            )

    def test_section_free_limit_is_large_cutoff_limit(self) -> None:
        settings = BranchScanSettings()
        free = branch_shell_terms(settings, 2.0, None, limit_packet_cutoff=40)
        finite = branch_shell_terms(settings, 2.0, 400)
        for a, b in zip(free, finite, strict=True):
            # Remaining difference is the O(1/N) shared-channel overlap.
            np.testing.assert_allclose(a.matrix, b.matrix, rtol=1e-2)

    def test_shell_labels(self) -> None:
        self.assertEqual(shell_labels(2.5), (1.5, 2.0, 2.5))
        with self.assertRaises(ValueError):
            shell_labels(1.0)
        with self.assertRaises(ValueError):
            shell_labels(2.3)


class ObservableTests(unittest.TestCase):
    def test_observables_are_scale_free(self) -> None:
        matrix = np.array([[2.0 + 1.0j, 0.5], [0.4j, 1.5]])
        base = BranchSelectionObservables.from_matrix(matrix)
        scaled = BranchSelectionObservables.from_matrix((3.7 - 2.1j) * matrix)
        self.assertLess(base.distance(scaled), 1e-14)
        self.assertAlmostEqual(float(np.sum(base.weights)), 1.0)
        magnitudes = np.abs(matrix)
        expected = (
            magnitudes[0, 0] + magnitudes[1, 1] - magnitudes[0, 1] - magnitudes[1, 0]
        ) / magnitudes.sum()
        self.assertAlmostEqual(base.compatibility_contrast, expected)
        self.assertAlmostEqual(
            base.diagonal_asymmetry,
            (magnitudes[0, 0] - magnitudes[1, 1]) / (magnitudes[0, 0] + magnitudes[1, 1]),
        )

    def test_zero_matrix_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BranchSelectionObservables.from_matrix(np.zeros((2, 2)))

    def test_action_reversal_exchanges_both_branch_labels(self) -> None:
        forward = BranchScanSettings(action_scaling=ActionScaling.AREA)
        reversed_actions = BranchScanSettings(
            action_scaling=ActionScaling.AREA,
            left_actions=tuple(-a for a in forward.left_actions),  # type: ignore[arg-type]
            right_actions=tuple(-a for a in forward.right_actions),  # type: ignore[arg-type]
        )
        a = sum(t.matrix for t in branch_shell_terms(forward, 3.0, 10))
        b = sum(t.matrix for t in branch_shell_terms(reversed_actions, 3.0, 10))
        np.testing.assert_allclose(b, a[::-1, ::-1], atol=1e-12)


class RemovalScanTests(unittest.TestCase):
    def scan(self, **settings: object):  # type: ignore[no-untyped-def]
        return scan_branch_regulator_removal(
            BranchScanSettings(**settings),  # type: ignore[arg-type]
            section_cutoffs=SMALL_CUTOFFS,
            k_maxes=SMALL_SHELLS,
            tolerance=2e-2,
            limit_packet_cutoff=32,
        )

    def test_fixed_actions_section_removal_routes_agree(self) -> None:
        result = self.scan(face_amplitude_power=0.0)
        self.assertTrue(result.section_converged)
        for item in result.section_extrapolations:
            self.assertLess(item.route_difference, 1e-3)
        self.assertLess(result.limit_packet_check, 1e-10)
        self.assertGreater(result.limit.observables.compatibility_contrast, 0.0)
        payload = result.payload()
        self.assertEqual(payload["schema"], "timelike-foam-branch-regulator-scan-v1")
        self.assertFalse(payload["scope"]["full_CH_vertex"])  # type: ignore[index]
        json.dumps(payload)

    def test_area_scaled_actions_increase_compatibility_contrast(self) -> None:
        fixed = self.scan(face_amplitude_power=0.0)
        area = self.scan(face_amplitude_power=0.0, action_scaling="area")
        self.assertGreater(
            area.limit.observables.compatibility_contrast,
            fixed.limit.observables.compatibility_contrast,
        )

    def test_unconverged_shells_do_not_claim_selection(self) -> None:
        result = scan_branch_regulator_removal(
            BranchScanSettings(face_amplitude_power=1.0, action_scaling="area"),
            section_cutoffs=SMALL_CUTOFFS,
            k_maxes=(2.0, 3.0),
            tolerance=1e-2,
            limit_packet_cutoff=32,
        )
        self.assertFalse(result.shell_converged)
        self.assertFalse(result.converged)
        self.assertIn("not regulator-stable", result.verdict())

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            scan_branch_regulator_removal(section_cutoffs=(8, 10, 12))
        with self.assertRaises(ValueError):
            scan_branch_regulator_removal(k_maxes=(3.0,))
        with self.assertRaises(ValueError):
            BranchScanSettings(gamma=0.0)
        with self.assertRaises(ValueError):
            BranchScanSettings(action_scaling="quadratic")  # type: ignore[arg-type]

    def test_cli_writes_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.json"
            with contextlib.redirect_stdout(io.StringIO()):
                status = main(
                    [
                        "--face-amplitude-power",
                        "0",
                        "--section-cutoffs",
                        "8",
                        "10",
                        "12",
                        "16",
                        "--k-maxes",
                        "3",
                        "4",
                        "--tolerance",
                        "0.02",
                        "--output",
                        str(path),
                    ]
                )
            self.assertEqual(status, 0)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("verdict", payload)


if __name__ == "__main__":
    unittest.main()
