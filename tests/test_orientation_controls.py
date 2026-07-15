from __future__ import annotations

import unittest

import numpy as np

from timelike_foam.benchmark import benchmark_reduced_source
from timelike_foam.branches import calculate_branch_gluing_matrix
from timelike_foam.experiment import reference_orientations, reference_sources
from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.null_controls import coordinate_inversion_null_control
from timelike_foam.orientation import TimelikeBoundaryAntipode
from timelike_foam.vertex import BranchResolvedCHVertexSource


class OrientationControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5, gamma=1.2)
        self.basis = TimelikeIntertwinerBasis.paired_discrete_series(
            self.tetrahedron, cutoff=6
        )
        self.left_orientation, self.right_orientation = reference_orientations()
        self.left_source, self.right_source = reference_sources(mismatch=0.04)

    def test_boundary_antipode_is_involutive_on_physical_data(self) -> None:
        antipode = TimelikeBoundaryAntipode()
        once = antipode.apply(
            self.tetrahedron, self.right_source, self.right_orientation
        )
        twice = antipode.apply(once.tetrahedron, once.source, once.orientation)
        self.assertEqual(
            tuple(face.series for face in twice.tetrahedron.faces),
            tuple(face.series for face in self.tetrahedron.faces),
        )
        self.assertEqual(twice.source.zetas, self.right_source.zetas)
        self.assertEqual(twice.source.rapidities, self.right_source.rapidities)
        self.assertEqual(twice.source.channel_source, self.right_source.channel_source)
        self.assertEqual(
            twice.orientation.face_coorientations,
            self.right_orientation.face_coorientations,
        )
        self.assertEqual(
            twice.orientation.tetrahedron_handedness,
            self.right_orientation.tetrahedron_handedness,
        )
        branch_source = BranchResolvedCHVertexSource(
            self.right_source, (0.69, 1.05)
        )
        branch_twice = branch_source.boundary_antipode().boundary_antipode()
        self.assertEqual(branch_twice.base.zetas, branch_source.base.zetas)
        self.assertEqual(branch_twice.channel_actions, branch_source.channel_actions)

    def test_branch_matrix_is_nontrivial(self) -> None:
        left = BranchResolvedCHVertexSource(self.left_source, (0.73, 1.11))
        right = BranchResolvedCHVertexSource(self.right_source, (0.69, 1.05))
        result = calculate_branch_gluing_matrix(
            self.tetrahedron,
            self.basis,
            left,
            right,
            self.left_orientation,
            self.right_orientation,
        )
        self.assertEqual(result.amplitudes.shape, (2, 2))
        self.assertGreater(np.ptp(np.abs(result.amplitudes)), 1e-5)

    def test_internal_coordinate_inversion_is_null(self) -> None:
        result = coordinate_inversion_null_control(base_samples=32, seed=9)
        self.assertLess(result.algebraic_max_residual, 1e-12)
        self.assertLess(result.integral_difference, 1e-13)

    def test_dense_and_factorized_sources_agree(self) -> None:
        result = benchmark_reduced_source(
            self.tetrahedron,
            self.basis,
            self.left_source,
            self.left_orientation,
        )
        self.assertLess(result.factorized_max_residual, 1e-13)

    def test_boundary_antipode_changes_glued_amplitude(self) -> None:
        left = BranchResolvedCHVertexSource(self.left_source, (0.73, 1.11))
        right = BranchResolvedCHVertexSource(self.right_source, (0.69, 1.05))
        original = calculate_branch_gluing_matrix(
            self.tetrahedron,
            self.basis,
            left,
            right,
            self.left_orientation,
            self.right_orientation,
        )
        antipoded = TimelikeBoundaryAntipode().apply(
            self.tetrahedron, self.right_source, self.right_orientation
        )
        anti_basis = TimelikeIntertwinerBasis.paired_discrete_series(
            antipoded.tetrahedron, cutoff=6
        )
        changed = calculate_branch_gluing_matrix(
            antipoded.tetrahedron,
            anti_basis,
            left,
            right.boundary_antipode(),
            self.left_orientation,
            antipoded.orientation,
        )
        self.assertGreater(
            np.max(np.abs(original.amplitudes - changed.amplitudes)), 1e-5
        )


if __name__ == "__main__":
    unittest.main()
