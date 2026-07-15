from __future__ import annotations

import unittest

import numpy as np

from timelike_foam.experiment import reference_orientations, reference_sources
from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.gluing import glue_two_vertices
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.matter import MatrixDeterminantMatterWeight


class MatterWeightTests(unittest.TestCase):
    def test_exact_matrix_determinant_multiplies_gluing(self) -> None:
        tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5)
        basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, cutoff=4)
        left_orientation, right_orientation = reference_orientations()
        source, _ = reference_sources(mismatch=0.0)
        left = source.evaluate(tetrahedron, basis, left_orientation)
        right = source.evaluate(tetrahedron, basis, right_orientation)
        unweighted = glue_two_vertices(left, right, basis)
        matrix = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
        matter = MatrixDeterminantMatterWeight(matrix, mass=2.0)
        weighted = glue_two_vertices(left, right, basis, matter)
        expected = np.linalg.det(matrix + 2.0 * np.eye(2))
        self.assertAlmostEqual(
            abs(weighted.total_amplitude - expected * unweighted.total_amplitude),
            0.0,
            places=13,
        )


if __name__ == "__main__":
    unittest.main()
