from __future__ import annotations

import unittest

import numpy as np

from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.intertwiners import TimelikeIntertwinerBasis


class IntertwinerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5)
        self.basis = TimelikeIntertwinerBasis.paired_discrete_series(
            self.tetrahedron, cutoff=4
        )

    def test_known_gram_matrix(self) -> None:
        expected = np.array([[1.0, 0.25], [0.25, 1.0]], dtype=complex)
        np.testing.assert_allclose(self.basis.gram, expected, atol=1e-14)

    def test_resolution_is_projector(self) -> None:
        projector = self.basis.projector()
        np.testing.assert_allclose(projector @ projector, projector, atol=1e-13)
        np.testing.assert_allclose(projector.conj().T, projector, atol=1e-13)

    def test_paired_channels_are_invariant(self) -> None:
        residuals = self.basis.invariance_residuals()
        self.assertLess(max(residuals.values()), 1e-12)


if __name__ == "__main__":
    unittest.main()
