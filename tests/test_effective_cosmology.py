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

    def test_finite_step_threshold_uses_both_ends(self):
        onset = 2 * alias_threshold(CELL_600) / (1 + bench.GROWTH)
        self.assertAlmostEqual(onset, 60.73005258)
        for size in (60.0, onset - 1e-4, onset):
            with self.assertRaises(ValueError):
                solve_evolution(CELL_600, sqrt(size), sqrt(bench.GROWTH * size), 1, winding=-1)
        for size in (onset + 1e-4, 62.0, 64.0):
            ends = (sqrt(size), sqrt(bench.GROWTH * size))
            sol = solve_evolution(CELL_600, *ends, 1, winding=-1)
            h = sol.heights[0]
            self.assertGreater(h, (ends[1] - ends[0]) / sqrt(8))
            self.assertAlmostEqual(shell(CELL_600, *ends, h, winding=-1).d_h, 0.0, places=7)
            if size == 62.0:
                self.assertAlmostEqual(h, 1.31069758534444, places=11)

    def test_lambda_rescaling_including_multistep_seed(self):
        lam = 2.0
        for n in (1, 4):
            base = solve_evolution(CELL_600, *ENDS, n)
            scaled = solve_evolution(CELL_600, *(v / sqrt(lam) for v in ENDS), n, lam=lam)
            np.testing.assert_allclose(scaled.heights * sqrt(lam), base.heights, rtol=1e-8)
            np.testing.assert_allclose(scaled.lengths * sqrt(lam), base.lengths, rtol=1e-8)
            self.assertAlmostEqual(scaled.volume * lam**2, base.volume, places=6)

    def test_shift_cost_uses_the_solved_action(self):
        for lam, winding, ends in ((1.0, -1, (sqrt(70), sqrt(80))), (1.5, 0, ENDS)):
            sol = solve_evolution(CELL_600, *ends, 4, winding=winding, lam=lam)
            self.assertEqual((sol.lam, sol.winding), (lam, winding))

            def shifted(t, sol=sol, lam=lam, winding=winding):
                lengths, heights = sol.lengths.copy(), sol.heights.copy()
                heights[1:3] += np.array([1, -1]) * t * heights[1:3].mean()
                lengths[2] += t * (lengths[3] - lengths[1]) / 2
                return shell(CELL_600, lengths[:-1], lengths[1:], heights, lam, winding).action.sum()

            dt = 1e-3
            cost = abs(shifted(dt) + shifted(-dt) - 2 * shifted(0)) / (2 * dt**2)
            self.assertAlmostEqual(slice_shift_action(CELL_600, sol) / cost, 1.0, delta=1e-5)

    def test_coarse_grid_cannot_report_a_negative_or_monotone_bounce(self):
        # The old Newton solve returned -0.2374 on the first grid and an
        # everywhere expanding path on the second, despite small residuals.
        for x, y, steps in ((1.5, 4.5, 2), (1.25, 12.0, 4)):
            with self.assertRaises(ArithmeticError):
                solve_evolution(CELL_600, x, y, steps, uniform=True, bounce=True)
        with self.assertRaises(ArithmeticError):
            one_loop_volume(CELL_600, 1.5, 4.5, 2, uniform=True, bounce=True)
        path = solve_evolution(CELL_600, 1.5, 4.5, 8, uniform=True, bounce=True)
        self.assertGreater(path.lengths.min(), 0)
        self.assertLess(path.lengths.min(), 1.5)

    def test_invalid_evolution_inputs(self):
        for x, y, n, lam in ((0, 1.5, 1, 1), (1.5, 2, 0, 1), (1.5, 2, 2, 0), (1.5, 2, 1, np.nan)):
            with self.assertRaises(ValueError):
                solve_evolution(CELL_600, x, y, n, lam=lam)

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

    def test_discrete_measure_and_refined_integral_agree_with_independent_quadrature(self):
        # Evaluate Eq. (10) with the mean squared boundary triangle area,
        # and separately compare the height measure with its own integral.
        x, y, eps, cutoff = sqrt(62), sqrt(71.3), 20.0, 4000
        nodes, weights = np.polynomial.legendre.leggauss(12)
        n = np.arange(cutoff)[:, None] + (1 + nodes) / 2
        b = n * eps / CELL_600.edges
        h = np.hypot(2 * b / (x + y), (y - x) / sqrt(8))
        u = np.clip((n / cutoff - 0.4) / 0.6, 1e-3, 1 - 1e-3)
        taper = 1 / (1 + np.exp(np.clip(1 / (1 - u) - 1 / u, -700, 700)))
        kernel = taper * np.exp(1j * shell(CELL_600, x, y, h).action / eps)
        area_sq = np.mean([(sqrt(3) * end**2 / 4) ** 2 for end in (x, y)])
        published = (-1) ** (-0.25) / sqrt(eps) * 4 * 2**0.25 * b / (area_sq / 3 + 2 * b**2) ** 0.75
        height = np.sqrt((x + y) / h) * 4 * b / ((x + y) ** 2 * h)
        default = step_sum(CELL_600, x, y, eps, cutoff=cutoff)
        for name, density, ratio in (("published", published, 114.19723), ("height", height, 12.38163)):
            integral = ((kernel * density) @ (weights / 2)).sum() * eps / CELL_600.edges
            foam = step_sum(CELL_600, x, y, eps, cutoff=cutoff, measure=name)
            fine = step_sum(CELL_600, x, y, eps, cutoff=cutoff, refine=8, measure=name)
            self.assertLess(abs(fine.amplitude / integral - 1), 2e-5)
            self.assertAlmostEqual(abs(foam.amplitude / integral), ratio, delta=0.0001)
            if name == "published":
                self.assertEqual(default, foam)

    def test_winding_phase_matches_poisson_summation(self):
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
        for measure in bench.MEASURES:
            ends, sums = compose_steps(
                CELL_600,
                *ENDS,
                20.0,
                2,
                window=(1.4, 2.0),
                taper=0.05,
                points=12,
                cutoff=800.0,
                measure=measure,
            )
            single = step_sum(CELL_600, *ends, 20.0, cutoff=800.0, measure=measure)
            self.assertAlmostEqual(abs(sums[0].amplitude / single.amplitude - 1), 0.0, places=12)
            self.assertEqual(len(sums), 2)


class Ledger(unittest.TestCase):
    def test_committed_values(self):
        ledger = json.loads(bench.LEDGER.read_text())
        self.assertEqual(bench.mismatches(json.loads(json.dumps(bench.thresholds())), ledger["thresholds"]), [])
        for measure in bench.MEASURES:
            row = next(
                r for r in ledger["size_scan"] if r["eps"] == 20.0 and r["l1_squared"] == 62 and r["measure"] == measure
            )
            new = bench.size_row((62, 20.0, measure))
            self.assertEqual(bench.mismatches(json.loads(json.dumps(new)), row), [])


if __name__ == "__main__":
    unittest.main()
