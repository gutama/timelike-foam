"""Checks on the dust-filled effective cosmology. See docs/EFFECTIVE_DUST_COSMOLOGY.md."""

import json
import unittest
from math import log, pi, sqrt

import numpy as np

from examples import effective_dust_cosmology_benchmark as bench
from timelike_foam.effective_cosmology import (
    CELL_5,
    CELL_16,
    CELL_600,
    alias_threshold,
    shell,
)
from timelike_foam.effective_dust_cosmology import (
    LIGHT,
    alias_size,
    alias_speed,
    continuum_radius,
    dust_mass,
    edge_contribution,
    expansion_speed,
    lifetime,
    one_loop_dust,
    solve_dust,
)

MASS = dust_mass(CELL_600)


class DustShellTests(unittest.TestCase):
    def test_dust_adds_minus_mass_times_height(self) -> None:
        args = (CELL_600, 0.3, 0.4, 0.2, 0.0, 0)
        empty, full = shell(*args), shell(*args, MASS)
        self.assertAlmostEqual(float(full.action - empty.action), -MASS * 0.2)
        self.assertAlmostEqual(float(full.d_h - empty.d_h), -MASS)
        self.assertEqual(float(full.d_l1), float(empty.d_l1))

    def test_one_step_is_the_continuous_equation_at_the_mean_size(self) -> None:
        for l0 in (0.0, 0.2):
            speed = expansion_speed(CELL_600, (l0 + 0.5) / 2)
            out = shell(CELL_600, l0, 0.5, (0.5 - l0) / speed, 0.0, 0, MASS)
            self.assertLess(abs(float(out.d_h)), 1e-9 * MASS)

    def test_false_solution_solves_the_shifted_equation_only_below_onset(self) -> None:
        onset = alias_size(CELL_600)
        self.assertAlmostEqual(onset, CELL_600.rest_deficit / (CELL_600.rest_deficit + 2 * pi))
        speed = expansion_speed(CELL_600, 0.8 * onset, -1)
        mean, height = 0.8 * onset, 0.1 * onset
        out = shell(CELL_600, mean - speed * height / 2, mean + speed * height / 2, height, 0.0, -1, MASS)
        self.assertLess(abs(float(out.d_h)), 1e-9 * MASS)
        with self.assertRaises(ValueError):
            expansion_speed(CELL_600, 1.01 * onset, -1)

    def test_onset_speed_is_the_same_as_for_a_cosmological_constant(self) -> None:
        for sphere in (CELL_5, CELL_16, CELL_600):
            # Just above the Lambda threshold a one-step solution sits at the alias speed.
            size, v = sqrt(alias_threshold(sphere)), alias_speed(sphere)
            h = 1e-4 * size
            out = shell(sphere, size - v * h / 2, size + v * h / 2, h, 1.0)
            static = shell(sphere, size, size, h, 1.0)
            self.assertLess(abs(float(out.d_h)), 1e-5 * abs(float(static.d_h)))


class DustEvolutionTests(unittest.TestCase):
    def test_lifetime_and_size_approach_general_relativity(self) -> None:
        errors = [abs(lifetime(s) / (pi * continuum_radius(s)) - 1) for s in (CELL_5, CELL_16, CELL_600)]
        self.assertEqual(errors, sorted(errors, reverse=True))
        self.assertLess(errors[-1], 0.004)

    def test_speed_stays_bounded_at_the_big_bang(self) -> None:
        speeds = [expansion_speed(CELL_600, size) for size in (1e-1, 1e-2, 1e-4)]
        self.assertEqual(speeds, sorted(speeds))
        self.assertLess(speeds[-1], LIGHT)
        self.assertGreater(speeds[-1], 0.999 * LIGHT)

    def test_time_is_minus_the_mass_derivative_of_the_action(self) -> None:
        base = solve_dust(CELL_600, 0.0, 0.5, 4)
        self.assertLess(base.residual, 1e-9 * MASS)
        shifted = shell(CELL_600, base.lengths[:-1], base.lengths[1:], base.heights, 0.0, 0, MASS * 1.001)
        self.assertAlmostEqual((base.action - float(shifted.action.sum())) / (0.001 * MASS), base.time, places=8)

    def test_refined_times_approach_the_continuous_ones(self) -> None:
        expanding = [solve_dust(CELL_600, 0.0, 0.5, k).time for k in (1, 4, 16)]
        self.assertLess(expanding[0], expanding[1])
        self.assertLess(expanding[1], expanding[2])
        self.assertAlmostEqual(expanding[2], 0.47669, delta=1e-3)
        turning = solve_dust(CELL_600, 0.5, 0.5, 16, recollapse=True)
        self.assertAlmostEqual(turning.time, lifetime(CELL_600) - 2 * 0.47669, delta=0.02)
        self.assertGreater(turning.lengths.max(), 0.98)

    def test_bad_ranges_are_rejected(self) -> None:
        for args, recollapse in (((0.5, 0.4, 2), False), ((0.5, 1.1, 2), False), ((0.5, 0.5, 1), True)):
            with self.assertRaises(ValueError):
                solve_dust(CELL_600, *args, recollapse=recollapse)


class DustQuantumTests(unittest.TestCase):
    def test_one_loop_amplitude_does_not_vanish_at_zero_size(self) -> None:
        scaled = [
            one_loop_dust(CELL_600, size, 0.6, 32).magnitude * sqrt(expansion_speed(CELL_600, size))
            for size in (0.3, 0.05, 0.005)
        ]
        np.testing.assert_allclose(scaled, scaled[0], rtol=0.01)

    def test_false_solution_changes_the_sum_only_below_onset(self) -> None:
        self.assertAlmostEqual(bench.onset_row((0.8, 1.1, 1e-5))["ratio_published"], 1, delta=0.01)
        self.assertGreater(bench.onset_row((0.8, 0.9, 1e-5))["ratio_published"], 5)

    def test_bounce_part_follows_the_measure_at_zero_size(self) -> None:
        ratios = []
        for eps, points, cutoff in ((3.0, 200, 4000.0), (1.0, 300, 6000.0)):
            parts = edge_contribution(CELL_600, 0.5, eps, points=points, cutoff=cutoff, powers=(0.0, 1.0))
            ratios.append(np.abs(parts[:, 0] / parts[:, 1]))
        self.assertAlmostEqual(log(ratios[0][0] / ratios[1][0]) / log(3), 0.5, delta=0.1)
        self.assertTrue(np.all(ratios[1] < ratios[0]))
        self.assertLess(ratios[1][1], 0.01 * ratios[1][0])

    def test_bad_edge_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            edge_contribution(CELL_600, 0.5, 1.0, points=10, cutoff=100.0, powers=(-1.0,))


class DustLedgerTests(unittest.TestCase):
    def test_ledger_matches_quick_rows(self) -> None:
        data = json.loads(bench.LEDGER.read_text())
        for name, part in (("spheres", bench.spheres()), ("refinement", bench.refinement())):
            self.assertEqual(bench.mismatches(json.loads(json.dumps(part)), data[name]), [])


if __name__ == "__main__":
    unittest.main()
