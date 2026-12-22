"""Checks on the effective spin foam cosmology. See docs/EFFECTIVE_COSMOLOGY.md."""

import json
import unittest
from math import acosh, pi, sqrt

import numpy as np

from examples import effective_cosmology_benchmark as bench
from timelike_foam.effective_cosmology import (
    CELL_5,
    CELL_16,
    CELL_600,
    alias_threshold,
    compose_steps,
    continuum_volume,
    one_loop_volume,
    shell,
    slice_shift_action,
    solve_evolution,
    static_length_square,
    step_sum,
    uniform_two_step_volume,
)

ENDS = bench.ENDS
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
CORNERS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / (2 * sqrt(2))  # unit edges


def frustum_angles(l1: float, l2: float, h: float) -> tuple[float, float, float]:
    """Trapezoid area, bulk angle and top boost of one frustum, from Minkowski coordinates."""
    low = np.column_stack([np.zeros(4), l1 * CORNERS])
    high = np.column_stack([np.full(4, h), l2 * CORNERS])
    centre = (low.mean(0) + high.mean(0)) / 2

    def outward(face: int) -> np.ndarray:
        keep = [i for i in range(4) if i != face]
        rows = np.array([low[keep[1]] - low[keep[0]], low[keep[2]] - low[keep[0]], high[keep[0]] - low[keep[0]]])
        normal = np.linalg.svd(rows @ ETA)[2][-1]
        normal = normal / sqrt(normal @ ETA @ normal)
        return normal if normal @ ETA @ (low[keep[0]] - centre) > 0 else -normal

    n0, n1 = outward(0), outward(1)
    u, w = low[3] - low[2], high[2] - low[2]
    v = high[3] - high[2]

    def triangle(a: np.ndarray, b: np.ndarray) -> float:
        return sqrt((a @ ETA @ b) ** 2 - (a @ ETA @ a) * (b @ ETA @ b)) / 2

    area = triangle(u, w) + triangle(v, high[3] - low[2])
    return area, pi - float(np.arccos(n0 @ ETA @ n1)), float(np.arcsinh(-n0[0]))


class Geometry(unittest.TestCase):
    def test_angles_match_minkowski_coordinates(self):
        for l1, l2, h in ((1.0, 1.0, 0.7), (1.5, 1.9, 0.6), (2.0, 1.1, 0.5)):
            with self.subTest(l1=l1, l2=l2, h=h):
                area, angle, boost = frustum_angles(l1, l2, h)
                d = l2 - l1
                self.assertAlmostEqual(area, shell(CELL_600, l1, l2, h).timelike_area, places=11)
                self.assertAlmostEqual(angle, np.arccos((8 * h * h + d * d) / (24 * h * h - d * d)), places=11)
                self.assertAlmostEqual(abs(boost), abs(np.arcsinh(d / sqrt(24 * h * h - d * d))), places=11)

    def test_derivatives_match_finite_differences(self):
        for sphere in (CELL_5, CELL_16, CELL_600):
            for winding in (0, -1):
                x, step = np.array([1.5, 1.9, 0.6]), 1e-5
                exact = shell(sphere, *x, 1.3, winding)[1:4]
                for i in range(3):
                    up, down = x.copy(), x.copy()
                    up[i] += step
                    down[i] -= step
                    slope = (shell(sphere, *up, 1.3, winding)[0] - shell(sphere, *down, 1.3, winding)[0]) / (2 * step)
                    self.assertAlmostEqual(slope / exact[i], 1.0, places=6)

    def test_neck_sizes_match_the_published_table(self):
        # Table III of arXiv:2109.00875, volume matching.
        for sphere, value in ((CELL_5, 4.230), (CELL_16, 3.616), (CELL_600, 3.061)):
            self.assertAlmostEqual(static_length_square(sphere) / sphere.scale_ratio_square, value, places=3)

    def test_continuum_volume_at_small_separation(self):
        nu = sqrt(CELL_600.scale_ratio_square)
        a = 2.5
        dt = sqrt(3) * (acosh((a + 1e-4) / sqrt(3)) - acosh(a / sqrt(3)))
        thin = continuum_volume(CELL_600, nu * a, nu * (a + 1e-4))
        self.assertAlmostEqual(thin / (2 * pi**2 * (a + 5e-5) ** 3 * dt), 1.0, places=6)


class Classical(unittest.TestCase):
    def test_volume_converges_quadratically_and_the_bounce_is_kept(self):
        for bounce in (False, True):
            v = [solve_evolution(CELL_600, *ENDS, k, bounce=bounce).volume for k in (8, 16, 32)]
            self.assertAlmostEqual((v[1] - v[0]) / (v[2] - v[1]), 4.0, delta=0.1)
        neck = solve_evolution(CELL_600, *ENDS, 32, bounce=True).lengths.min() ** 2
        self.assertAlmostEqual(neck, static_length_square(CELL_600), delta=0.002)

    def test_volume_is_minus_the_lambda_derivative_of_the_action(self):
        s = [solve_evolution(CELL_600, *ENDS, 3, lam=lam).action for lam in (1 - 1e-4, 1 + 1e-4)]
        volume = solve_evolution(CELL_600, *ENDS, 3).volume
        self.assertAlmostEqual(-(s[1] - s[0]) / 2e-4, volume, places=4)

    def test_slice_shift_cost_falls_as_the_cube_of_the_step(self):
        cost = [slice_shift_action(CELL_600, solve_evolution(CELL_600, *ENDS, k)) for k in (8, 16)]
        self.assertAlmostEqual(cost[0] / cost[1], 8.0, delta=0.2)

    def test_second_solution_survives_time_refinement(self):
        v = [solve_evolution(CELL_600, sqrt(70), sqrt(80), k, winding=-1).volume for k in (8, 16, 32)]
        self.assertAlmostEqual((v[1] - v[0]) / (v[2] - v[1]), 4.0, delta=0.1)
        with self.assertRaises(ValueError):
            solve_evolution(CELL_600, sqrt(50), sqrt(60), 2, winding=-1)

    def test_a_single_step_cannot_bounce(self):
        with self.assertRaises(ValueError):
            solve_evolution(CELL_600, *ENDS, 1, bounce=True)


class Quantum(unittest.TestCase):
    def test_discrete_sum_equals_the_integral_only_below_the_threshold(self):
        self.assertAlmostEqual(alias_threshold(CELL_600), 65.2848, places=3)
        for eps in (2.0, 20.0):
            ratios = []
            for size in (50.0, 66.0):
                l1, l2 = sqrt(size), sqrt(1.15 * size)
                foam, regge = (step_sum(CELL_600, l1, l2, eps, cutoff=9000.0, refine=r) for r in (1, 4))
                ratios.append(abs(foam.amplitude / regge.amplitude))
            self.assertAlmostEqual(ratios[0], 1.0, delta=0.03)
            self.assertGreater(ratios[1], 5.0)

    def test_winding_reproduces_the_discrete_sum(self):
        # Poisson summation: sum over n = sum over windings of the integral.
        eps, l1, l2 = 20.0, sqrt(66.0), sqrt(75.9)
        n = np.arange(1, 9000 * 8 + 1) / 8
        s, d = l1 + l2, l2 - l1
        r = 2 * n * eps / (CELL_600.edges * s)
        h = np.sqrt(r * r + d * d / 8)
        action = [shell(CELL_600, l1, l2, h, 1.0, k).action for k in (0, -1)]
        np.testing.assert_allclose((action[1] - action[0]) / eps, 2 * pi * n, rtol=1e-9)

    def test_one_loop_volume_matches_direct_integration(self):
        for bounce, widths, points in ((False, (0.05, 0.05), (400, 400)), (True, (0.6, 0.15), (900, 900))):
            direct = uniform_two_step_volume(CELL_600, *ENDS, 0.02, bounce=bounce, half_widths=widths, points=points)
            loop = one_loop_volume(CELL_600, *ENDS, 2, uniform=True, bounce=bounce)
            self.assertAlmostEqual(direct.real, loop.classical, places=3)
            self.assertAlmostEqual(direct.imag / 0.02, loop.correction, delta=0.01)

    def test_volume_correction_converges_only_with_equal_steps(self):
        equal = [one_loop_volume(CELL_600, *ENDS, k, uniform=True).correction for k in (8, 16)]
        free = [one_loop_volume(CELL_600, *ENDS, k, uniform=False).correction for k in (8, 16)]
        self.assertLess(abs(equal[1] - equal[0]), 0.005)
        self.assertGreater(abs(free[1] - free[0]), 3.0)

    def test_chain_with_one_step_is_the_single_sum(self):
        ends, sums = compose_steps(
            CELL_600, *ENDS, 20.0, 2, window=(1.4, 2.0), taper=0.05, points=12, cutoff=800.0
        )
        single = step_sum(CELL_600, *ends, 20.0, cutoff=800.0)
        self.assertAlmostEqual(abs(sums[0].amplitude / single.amplitude - 1), 0.0, places=12)
        self.assertEqual(len(sums), 2)


class Ledger(unittest.TestCase):
    def test_committed_values(self):
        ledger = json.loads(bench.LEDGER.read_text())
        self.assertEqual(bench.mismatches(json.loads(json.dumps(bench.thresholds())), ledger["thresholds"]), [])
        row = next(r for r in ledger["size_scan"] if r["eps"] == 20.0 and r["l1_squared"] == 66)
        self.assertEqual(bench.mismatches(json.loads(json.dumps(bench.size_row((66, 20.0)))), row), [])


if __name__ == "__main__":
    unittest.main()
