from __future__ import annotations

import unittest

from timelike_foam.geometry import SharedTimelikeTetrahedron


class GeometryTests(unittest.TestCase):
    def test_reference_area_satisfies_ch_formula(self) -> None:
        tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5, gamma=1.2)
        self.assertLess(
            max(abs(value) for value in tetrahedron.area_formula_residuals()),
            1e-14,
        )

    def test_timelike_tetrahedron_requires_spacelike_normal(self) -> None:
        with self.assertRaises(ValueError):
            SharedTimelikeTetrahedron.paired_discrete(
                k=1.5, normal=(1.0, 0.0, 0.0, 0.0)
            )

    def test_zero_area_endpoint_is_not_reference_default(self) -> None:
        with self.assertRaises(ValueError):
            SharedTimelikeTetrahedron.paired_discrete(k=1.0)


if __name__ == "__main__":
    unittest.main()

