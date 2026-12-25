"""Checks on the step of the total timelike area. See docs/AREA_STEP.md."""

import itertools
import json
import unittest
from math import exp, log, pi

import numpy as np

from examples import area_step_benchmark as bench
from timelike_foam.adaptive_cosmology import dust_step_sum, refined_sphere
from timelike_foam.area_step import (
    label_weight,
    log_label_count,
    sector_weight,
    spread_needed,
    uniform_winding_misfit,
)


class LabelCountTests(unittest.TestCase):
    def test_matches_direct_enumeration(self):
        faces, spread = 4, 0.5
        for total in range(-1, 6):
            direct = 0.0
            for labels in itertools.product(range(-7, 9), repeat=faces - 1):
                full = np.array([*labels, total - sum(labels)])
                direct += exp(-float(((full - total / faces) ** 2).sum()) / (2 * spread**2))
            self.assertAlmostEqual(log_label_count(faces, spread, total / faces), log(direct), places=9)

    def test_dual_sum(self):
        """Poisson summation: windings with sum m cost exp(-2 pi^2 s^2 (|k|^2 - m^2/M))."""
        faces, spread = 3, 0.45
        weight = np.zeros(2)
        for k in itertools.product(range(-6, 7), repeat=faces):
            if sum(k) in (0, 1):
                weight[sum(k)] += exp(-2 * pi**2 * spread**2 * (sum(x * x for x in k) - sum(k) ** 2 / faces))
        self.assertAlmostEqual(sector_weight(faces, spread, 1), weight[1] / weight[0], places=6)

    def test_limits(self):
        total = np.arange(1440)
        locked = label_weight(720, 0.0)(total)
        self.assertEqual(list(np.flatnonzero(locked)), [0, 720])
        self.assertAlmostEqual(float(locked.mean()), 1.0)
        free = label_weight(720, 1.0)(total)
        self.assertLess(float(np.abs(free - 1).max()), 1e-5)

    def test_a_whole_step_on_every_face_is_never_suppressed(self):
        self.assertAlmostEqual(sector_weight(720, 1.0, 720), 1.0, places=9)
        self.assertLess(sector_weight(720, 1.0, 1), 1e-5)

    def test_small_spreads(self):
        """The narrow peak at multiples of the face count is resolved down to the smallest spread."""
        for faces, spread in ((720, 0.2), (720, 0.25), (44880, 0.3)):
            total = np.array([0, 1, 2, 5, 25, 60, 175])
            exact = np.array([log_label_count(faces, spread, n / faces) for n in total])
            weight = label_weight(faces, spread)(total)
            np.testing.assert_allclose(weight / weight[0], np.exp(exact - exact[0]), rtol=1e-5)
        with self.assertRaises(ValueError):
            label_weight(0, 0.0)

    def test_spread_needed(self):
        for level in range(4):
            faces = refined_sphere(level).edges
            weight = label_weight(faces, spread_needed(faces, 0.1))(np.arange(faces))
            self.assertAlmostEqual(float(weight.max()) - 1, 0.1, delta=0.01)

    def test_misfit(self):
        self.assertAlmostEqual(uniform_winding_misfit(refined_sphere(0), 1.0), 0.0, places=9)
        self.assertGreater(uniform_winding_misfit(refined_sphere(1), 1e6), 80)


class AmplitudeTests(unittest.TestCase):
    def test_locked_faces_give_a_coarser_step(self):
        """Locking all faces is the same as keeping every 720th term."""
        s = refined_sphere(0)
        args = (s, 0.6, 0.75, 0.01, "total")
        every = dust_step_sum(*args, cutoff=2e4, weight=lambda n: np.where(n % 720 == 0, 720.0, 0.0))
        locked = dust_step_sum(*args, cutoff=2e4, weight=label_weight(720, 0.0))
        self.assertAlmostEqual(abs(every - locked), 0.0, places=12)
        self.assertGreater(abs(locked / dust_step_sum(*args, cutoff=2e4)), 1.5)

    def test_ledger(self):
        data = json.loads(bench.LEDGER.read_text())
        fresh = json.loads(json.dumps([bench.faces(level) for level in (0, 1)]))
        self.assertEqual(bench.mismatches(fresh, data["faces"][:2]), [])
        for row in data["sums"]:
            last = row["independent"][-1]
            self.assertEqual(last["spread"], 1.0)
            self.assertAlmostEqual(last["ratio"] / row["single_step"], 1.0, delta=3e-4)


if __name__ == "__main__":
    unittest.main()
