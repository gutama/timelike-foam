from __future__ import annotations

import unittest

import numpy as np

from timelike_foam.conventions import CHSeries
from timelike_foam.representations import (
    algebra_residuals,
    coherent_tail_bound,
    discrete_series_generators,
    perelomov_coherent_state,
)


class RepresentationTests(unittest.TestCase):
    def test_discrete_series_algebra_on_interior(self) -> None:
        for series in (CHSeries.DISCRETE_PLUS, CHSeries.DISCRETE_MINUS):
            generators = discrete_series_generators(1.0, 7, series)
            residuals = algebra_residuals(generators)
            self.assertLess(max(residuals.values()), 1e-11)

    def test_coherent_packets_are_normalized(self) -> None:
        for series in (CHSeries.DISCRETE_PLUS, CHSeries.DISCRETE_MINUS):
            state = perelomov_coherent_state(1.0, 0.2 + 0.1j, 8, series)
            self.assertAlmostEqual(float(np.linalg.norm(state)), 1.0, places=13)

    def test_tail_bound_decreases(self) -> None:
        values = [coherent_tail_bound(1.0, 0.3 + 0.1j, cutoff) for cutoff in (3, 5, 8)]
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])


if __name__ == "__main__":
    unittest.main()

