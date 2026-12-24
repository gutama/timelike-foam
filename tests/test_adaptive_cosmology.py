"""Checks on the adaptively refined effective cosmology. See docs/ADAPTIVE_COSMOLOGY.md."""

import json
import unittest
from itertools import pairwise
from math import pi, sqrt

import numpy as np

from examples import adaptive_cosmology_benchmark as bench
from timelike_foam.adaptive_cosmology import (
    SPHERE_VOLUME,
    alias_onset,
    clock,
    dust_step_sum,
    energy,
    evolve,
    momentum,
    q_from_energy,
    q_from_speed,
    refined_sphere,
    rest_energy,
    solution_speed,
    speed,
    step_action,
    time_ratio,
    timelike_area,
    top_speed,
)
from timelike_foam.effective_cosmology import (
    CELL_600,
    expansion_rate_ratio,
    shell,
    static_length_square,
    step_sum,
)

FLAT = 6 * pi**2


class MeshTests(unittest.TestCase):
    def test_counts_and_volume(self) -> None:
        for level in (0, 1, 2):
            s = refined_sphere(level)
            self.assertEqual(s.cells, 600 * 8**level)
            self.assertEqual(s.cell_count.sum(), s.cells)
            # A closed 3-manifold has zero Euler number: V - E + T = 0 with 2T triangles.
            vertices = {0: 120, 1: 120 + 720, 2: 120 + 720 + 5640}[level]
            self.assertEqual(vertices - s.edges + s.cells, 0)
            volume = np.einsum("t,tf,tf->", s.cell_count, s.face_area, s.face_distance) / 3
            self.assertAlmostEqual(volume, SPHERE_VOLUME, places=6)

    def test_face_areas_match_heron(self) -> None:
        s = refined_sphere(2)
        a, b, c = s.sides[:, 0], s.sides[:, 1], s.sides[:, 3]
        p = (a + b + c) / 2
        np.testing.assert_allclose(s.face_area[:, 3], np.sqrt(p * (p - a) * (p - b) * (p - c)))

    def test_face_distance_and_circumradius_give_the_face_circumradius(self) -> None:
        s = refined_sphere(1)
        a, b, c = s.sides[:, 0], s.sides[:, 1], s.sides[:, 3]
        expected = a * b * c / (4 * s.face_area[:, 3])
        np.testing.assert_allclose(np.sqrt(s.circumradius**2 - s.face_distance[:, 3] ** 2), expected)

    def test_negative_level_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refined_sphere(-1)


class StepTests(unittest.TestCase):
    def test_level_zero_is_the_shell_model(self) -> None:
        s, nu = refined_sphere(0), sqrt(CELL_600.scale_ratio_square)
        for q in (-0.05, 0.0, 0.4):
            h = 0.1 * float(clock(s, q))
            expected = shell(CELL_600, 0.3 * nu, 0.4 * nu, h, 0.7, 0, 50.0)
            action = step_action(s, 0.3, 0.4, q, mass=50.0, lam=0.7)[0]
            self.assertAlmostEqual(action / float(expected.action), 1, places=8)
            self.assertAlmostEqual(float(timelike_area(s, 0.3, 0.4, q)) / (720 * float(expected.timelike_area)), 1)

    def test_height_equation_is_the_derivative_of_the_action(self) -> None:
        for level in (0, 1, 2):
            s = refined_sphere(level)
            for q in (0.5 * s.q_min, 0.7 * s.mean_edge**2):
                e = 1e-5 * abs(q)
                low, high = step_action(s, 0.3, 0.4, [q - e, q + e], mass=50.0, lam=0.7)
                source = 50 + 0.7 * SPHERE_VOLUME * 0.35 * (0.3**2 + 0.4**2) / 2
                weight = 0.05 * float(1 / np.sqrt(q + s.circumradius**2) @ s.share)
                exact = weight * (0.35 * float(energy(s, q)[0]) - source)
                self.assertAlmostEqual((high - low) / (2 * e) / exact, 1, places=5)

    def test_momentum_is_the_derivative_of_the_on_shell_action(self) -> None:
        s = refined_sphere(1)
        q = q_from_speed(s, 1.5)
        mass, mean, d = float(energy(s, q)[0]), 1.0, 1e-3
        # dS at fixed dust time and equal E is p da - M dtau, and here S already contains -M dtau.
        action = float(step_action(s, mean - d, mean + d, q, mass=mass)[0])
        self.assertAlmostEqual(action / (2 * d * momentum(s, q)), 1, places=6)

    def test_rest_energy_converges_to_general_relativity(self) -> None:
        errors = [rest_energy(refined_sphere(level)) / FLAT - 1 for level in (0, 1, 2)]
        for coarse, fine in pairwise(errors):
            self.assertAlmostEqual(coarse / fine, 4, delta=0.4)
        s = refined_sphere(1)
        self.assertAlmostEqual(float(energy(s, 1e9)[0]) / rest_energy(s), 1, places=7)


class EvolutionTests(unittest.TestCase):
    def test_fixed_lattice_matches_the_earlier_model(self) -> None:
        nu2 = CELL_600.scale_ratio_square
        size = 3.0
        expected = expansion_rate_ratio(CELL_600, size * sqrt(nu2 / static_length_square(CELL_600)))
        self.assertAlmostEqual(evolve(size, matter="lambda")[0].ratio, expected, places=8)

    def test_refining_keeps_the_speed_close_to_general_relativity(self) -> None:
        for matter, size in (("dust", 0.12), ("lambda", 5.0)):
            fixed = evolve(size, matter=matter)[0]
            adaptive = evolve(size, matter=matter, limit=0.5, levels=2)[0]
            self.assertEqual(adaptive.level, 2)
            self.assertLessEqual(adaptive.speed * refined_sphere(2).mean_edge, 0.5)
            self.assertLess(abs(1 - adaptive.ratio), 0.03)
            self.assertGreater(abs(1 - fixed.ratio), 0.14)

    def test_a_level_past_its_turning_point_is_not_selected(self) -> None:
        with self.assertRaises(ValueError):
            evolve(0.99, matter="dust")
        point = evolve(0.99, matter="dust", limit=0.5, levels=1)[0]
        self.assertEqual(point.level, 1)
        self.assertGreater(point.speed, 0)
        with self.assertRaises(ValueError):
            evolve(0.99, matter="dust", limit=0.5, levels=0)

    def test_time_is_integrated_level_by_level(self) -> None:
        coarse, fine = (time_ratio(0.35, 0.8, limit=0.5, levels=1, points=n) for n in (16, 48))
        self.assertAlmostEqual(coarse, fine, places=9)
        self.assertAlmostEqual(time_ratio(0.03, 0.5), 1.09263, places=5)
        with self.assertRaises(ValueError):
            time_ratio(0.5, 0.99)

    def test_bad_requests_are_rejected(self) -> None:
        for args in ({"matter": "gas"}, {"matter": "dust", "limit": 0.01, "levels": 1}):
            with self.assertRaises(ValueError):
                evolve(0.1, **args)
        with self.assertRaises(ValueError):
            evolve(1.1, matter="dust")


class FalseSolutionTests(unittest.TestCase):
    def test_level_zero_has_the_known_onset_speed(self) -> None:
        for spacing in bench.SPACINGS:
            v, _ = alias_onset(refined_sphere(0), spacing)
            self.assertAlmostEqual(v * refined_sphere(0).mean_edge, 2.4893, places=4)
        with self.assertRaises(ValueError):
            alias_onset(refined_sphere(0), "other")

    def test_refining_moves_the_onset_in_opposite_directions(self) -> None:
        sizes = {k: [FLAT / alias_onset(refined_sphere(n), k)[1] for n in (0, 1, 2)] for k in bench.SPACINGS}
        self.assertEqual(sizes["total"], sorted(sizes["total"], reverse=True))
        self.assertEqual(sizes["trapezoid"], sorted(sizes["trapezoid"]))

    def test_fast_false_solutions_need_the_trapezoid_spacing_and_refinement(self) -> None:
        for spacing, level, exists in (("total", 1, False), ("trapezoid", 0, False), ("trapezoid", 1, True)):
            s = refined_sphere(level)
            fast = solution_speed(s, FLAT / 0.5, spacing, 1)
            self.assertEqual(fast is not None, exists)
            if fast is not None:
                self.assertGreater(fast, solution_speed(s, FLAT / 0.5))
                self.assertLess(fast, top_speed(s))


class StepSumTests(unittest.TestCase):
    def test_level_zero_ratio_matches_the_shell_sum(self) -> None:
        nu, s = sqrt(CELL_600.scale_ratio_square), refined_sphere(0)
        new = [dust_step_sum(s, 0.01, 0.012, 1e-6, "total", cutoff=2000, refine=r) for r in (1, 4)]
        old = [
            step_sum(
                CELL_600, 0.01 * nu, 0.012 * nu, 1e-6, cutoff=2000, refine=r, measure="height", lam=0.0, mass=FLAT
            ).amplitude
            for r in (1, 4)
        ]
        self.assertAlmostEqual(abs(new[0] / new[1]) / abs(old[0] / old[1]), 1, places=5)

    def test_area_steps_only_matter_with_a_false_solution(self) -> None:
        above = bench.sum_row((1, "trapezoid", 1e-4, 25, 1.03))
        below = bench.sum_row((1, "trapezoid", 1e-4, 25, 0.97))
        self.assertAlmostEqual(above["ratio_slow_steps"], 1, places=3)
        self.assertGreater(abs(above["ratio_all"] - 1), 0.1)
        self.assertGreater(below["ratio_slow_steps"], 5)

    def test_bad_slices_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dust_step_sum(refined_sphere(0), 0.2, 0.1, 1e-3, "total", cutoff=100)


class LedgerTests(unittest.TestCase):
    def test_ledger_matches_a_quick_row(self) -> None:
        data = json.loads(bench.LEDGER.read_text())
        rows = [r for r in data["histories"] if r["matter"] == "lambda" and r["size"] == 3.0]
        for row in rows:
            fixed = evolve(3.0, matter="lambda")[0]
            adaptive = evolve(3.0, matter="lambda", limit=row["limit"], levels=1)[0]
            self.assertAlmostEqual(row["fixed_ratio"], fixed.ratio, places=6)
            self.assertAlmostEqual(row["adaptive_ratio"], adaptive.ratio, places=6)
        self.assertEqual(speed(refined_sphere(0), 1.0).shape, ())
        self.assertAlmostEqual(
            float(speed(refined_sphere(1), q_from_energy(refined_sphere(1), 100.0))),
            solution_speed(refined_sphere(1), 100.0),
        )


if __name__ == "__main__":
    unittest.main()
