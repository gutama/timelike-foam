from __future__ import annotations

import unittest

import numpy as np

from timelike_foam.experiment import reference_orientations, reference_sources
from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.gluing import glue_two_vertices
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.vertex import VertexBoundaryAmplitude


class GluingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5)
        self.basis = TimelikeIntertwinerBasis.paired_discrete_series(
            self.tetrahedron, cutoff=5
        )
        self.left_orientation, self.right_orientation = reference_orientations()

    def test_matched_gluing_saturates_cauchy_schwarz(self) -> None:
        source, _ = reference_sources(mismatch=0.0)
        left = source.evaluate(self.tetrahedron, self.basis, self.left_orientation)
        right = source.evaluate(self.tetrahedron, self.basis, self.right_orientation)
        result = glue_two_vertices(left, right, self.basis)
        self.assertAlmostEqual(result.normalized_overlap, 1.0, places=13)

    def test_mismatch_reduces_overlap(self) -> None:
        left_source, right_source = reference_sources(mismatch=0.08)
        left = left_source.evaluate(
            self.tetrahedron, self.basis, self.left_orientation
        )
        right = right_source.evaluate(
            self.tetrahedron, self.basis, self.right_orientation
        )
        result = glue_two_vertices(left, right, self.basis)
        self.assertLess(result.normalized_overlap, 1.0 - 1e-8)

    def test_gluing_is_basis_independent(self) -> None:
        left_source, right_source = reference_sources(mismatch=0.04)
        left = left_source.evaluate(
            self.tetrahedron, self.basis, self.left_orientation
        )
        right = right_source.evaluate(
            self.tetrahedron, self.basis, self.right_orientation
        )
        original = glue_two_vertices(left, right, self.basis)

        transform = np.array([[1.0, 0.25j], [0.3, 1.1]], dtype=complex)
        changed = self.basis.transformed(transform)
        # Covariant coefficients transform as I'^dagger psi = M^dagger c.
        left_changed = VertexBoundaryAmplitude(
            coefficients=transform.conj().T @ left.coefficients,
            orientation=left.orientation,
            cutoff=left.cutoff,
            backend_name=left.backend_name,
            evidence=left.evidence,
        )
        right_changed = VertexBoundaryAmplitude(
            coefficients=transform.conj().T @ right.coefficients,
            orientation=right.orientation,
            cutoff=right.cutoff,
            backend_name=right.backend_name,
            evidence=right.evidence,
        )
        transformed = glue_two_vertices(left_changed, right_changed, changed)
        self.assertAlmostEqual(
            abs(original.total_amplitude - transformed.total_amplitude), 0.0, places=12
        )

    def test_same_boundary_roles_are_rejected(self) -> None:
        source, _ = reference_sources(mismatch=0.0)
        left = source.evaluate(self.tetrahedron, self.basis, self.left_orientation)
        with self.assertRaises(ValueError):
            glue_two_vertices(left, left, self.basis)


if __name__ == "__main__":
    unittest.main()
