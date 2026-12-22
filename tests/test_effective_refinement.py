"""Checks on refined effective spin foams. See docs/EFFECTIVE_REFINEMENT.md."""

import json
import unittest

import numpy as np

from examples import effective_refinement_benchmark as bench
from timelike_foam.effective_refinement import (
    _metric_directions,
    _SimplexTable,
    area_gaussian,
    bisect_edge,
    regulated_area_sum,
    subdivide_simplex,
)
from timelike_foam.effective_spin_foam import EffectiveSpinFoam, one_hinge_gaussian

HINGE = bench.HINGE


class Geometry(unittest.TestCase):
    def test_refinement_keeps_the_piecewise_flat_geometry(self):
        for name in ("timelike -0.6", "spacelike 0.2", "euclidean -0.4"):
            cplx, es, kappa = bench.delta3(name)
            target = bench.SHAPES[name][2]
            with self.subTest(name):
                c, e = subdivide_simplex(cplx, es, bench.bench.CELLS[0], [0.2] * 5)
                m = EffectiveSpinFoam(c, e, kappa=kappa)
                eps = dict(zip(m.bulk_triangles, m.deficits(m._refs)[0]))
                self.assertAlmostEqual(eps.pop(HINGE), target, places=10)
                self.assertLess(max(map(abs, eps.values())), 1e-10)
                c, e = bisect_edge(cplx, es, (0, 1), 0.3)
                m = EffectiveSpinFoam(c, e, kappa=kappa)
                eps = dict(zip(m.bulk_triangles, m.deficits(m._refs)[0]))
                self.assertAlmostEqual(eps.pop((0, 2, 6)), target, places=10)
                self.assertAlmostEqual(eps.pop((1, 2, 6)), target, places=10)
                self.assertLess(max(map(abs, eps.values())), 1e-10)

    def test_vectorised_geometry_matches_evaluate(self):
        for name in ("timelike -0.6", "spacelike 0.2"):
            cplx, es, kappa = bench.delta3(name)
            c, e, _ = bench.split_hinge(cplx, es, (0, 1), 2, kappa)
            model = EffectiveSpinFoam(c, e, kappa=kappa)
            a = model.reference_bulk_areas()
            tables = [_SimplexTable(model, k) for k in range(len(c.simplices))]
            rng = np.random.default_rng(5)
            for _ in range(3):
                x = a * (1 + 0.01 * rng.standard_normal(len(a)))
                eps = model.deficits(model._refs)[0]
                for t in tables:
                    _, hats, ok = t.evaluate(x[None, t.bulk])
                    self.assertTrue(ok[0])
                    eps[t.bulk] += (hats[0] - t.hats_ref)[t.local]
                np.testing.assert_allclose(eps, model.evaluate(x).hinge_deficits, atol=1e-10)


class Quadratic(unittest.TestCase):
    def test_delta3_reduces_to_the_one_hinge_closed_form(self):
        for name in bench.SHAPES:
            cplx, es, kappa = bench.delta3(name)
            model = EffectiveSpinFoam(cplx, es, kappa=kappa, gamma=0.1)
            one, many = one_hinge_gaussian(model), area_gaussian(model, [HINGE])
            spread = np.sqrt(abs(many.scaled_variance(0.1)) / many.coarse_area)
            self.assertAlmostEqual(spread / one.deficit_spread, 1.0, places=5)
            self.assertAlmostEqual(many.mean_coarse_deficit(0.1), one.mean_deficit, places=6)
            s, k = many.coarse_hinge(0.1)
            self.assertAlmostEqual(s / one.width_constant, 1.0, places=5)
            self.assertAlmostEqual(k / one.slope_constant, 1.0, places=5)

    def test_metric_block_is_the_full_length_regge_hessian(self):
        # Differentiate the length-Regge equations directly, without area variables.
        cplx, es, kappa = bench.delta3("timelike -0.6")
        c, e, hinges = bench.split_hinge(cplx, es, (0, 1), 3, kappa)
        g = area_gaussian(EffectiveSpinFoam(c, e, kappa=kappa), hinges)

        def equations(edge, step):
            m = EffectiveSpinFoam(c, {**e, edge: e[edge] + step}, kappa=kappa)
            return _metric_directions(m).T @ m.deficits(m._refs)[0]

        h = 1e-5
        direct = np.column_stack([(equations(x, h) - equations(x, -h)) / (2 * h) for x in c.interior_edges])
        without = g.metric_directions.T @ g.regge_hessian @ g.metric_directions
        np.testing.assert_allclose(without + g.metric_surface_curvature, direct, atol=1e-7 * np.max(np.abs(direct)))
        self.assertGreater(np.max(np.abs(without - direct)), 1e-2 * np.max(np.abs(direct)))

    def test_new_vertices_are_gauge_and_floor_ignores_gamma(self):
        cplx, es, kappa = bench.delta3("timelike -0.6")
        c, e = subdivide_simplex(cplx, es, bench.bench.CELLS[0], [0.2] * 5)
        g = area_gaussian(EffectiveSpinFoam(c, e, kappa=kappa), [HINGE])
        self.assertEqual((g.gauge_dimension, g.physical_metric_modes), (4, 1))
        self.assertLess(g.regge_asymmetry, 1e-10)
        for ag in (1e-4, 1e-3, 1e-2):
            self.assertAlmostEqual(g.scaled_variance(ag).imag / g.metric_variance(), 1.0, places=4)

    def test_only_the_product_alpha_gamma_enters(self):
        cplx, es, kappa = bench.delta3("spacelike 0.2")
        c, e = subdivide_simplex(cplx, es, bench.bench.CELLS[0], [0.2] * 5)
        first = area_gaussian(EffectiveSpinFoam(c, e, kappa=kappa, gamma=0.1, alpha=6.0), [HINGE])
        second = area_gaussian(EffectiveSpinFoam(c, e, kappa=kappa, gamma=0.6, alpha=1.0), [HINGE])
        np.testing.assert_allclose(first.unit_constraint_hessian, second.unit_constraint_hessian, rtol=1e-9)

    def test_coarse_deficit_gradient_uses_dynamical_area_weights(self):
        cplx, es, kappa = bench.delta3("timelike -0.6")
        c, e, hinges = bench.split_hinge(cplx, es, (0, 2), 2, kappa)
        model = EffectiveSpinFoam(c, e, kappa=kappa)
        g = area_gaussian(model, hinges)
        a0 = model.reference_bulk_areas()
        pick = g.hinge_weights > 0

        def coarse_eps(areas: np.ndarray) -> float:
            eps = model.evaluate(areas).hinge_deficits
            return float(np.sum(areas[pick] * eps[pick]) / np.sum(areas[pick]))

        fd = np.empty(len(a0))
        for j in range(len(a0)):
            h = 1e-6 * a0[j]
            up, dn = a0.copy(), a0.copy()
            up[j] += h
            dn[j] -= h
            fd[j] = (coarse_eps(up) - coarse_eps(dn)) / (2 * h)
        grad = g._deficit_gradient()
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-8)
        # Piece deficits are unequal after relaxation, so fixed-weight R @ w differs.
        self.assertGreater(np.linalg.norm(grad - g.regge_hessian @ g.hinge_weights), 1e-2)

    def test_gauge_fixing_invariance_on_one_to_five(self):
        cplx, es, kappa = bench.delta3("timelike -0.6")
        c, e = subdivide_simplex(cplx, es, bench.bench.CELLS[0], [0.2] * 5)
        g = area_gaussian(EffectiveSpinFoam(c, e, kappa=kappa, gamma=0.1), [HINGE])
        # On 1-to-5 the curvature E vanishes, so M = K/ag - iR is exact in the full area space.
        rng = np.random.default_rng(11)
        gf = rng.standard_normal((len(g.areas), g.gauge_dimension))
        m_full = g.unit_constraint_hessian / 0.1 - 1j * g.regge_hessian + gf @ gf.T
        inv = np.linalg.inv(m_full)
        v = g._deficit_gradient()
        self.assertAlmostEqual(complex(g.coarse_area * (v @ inv @ v)), g.scaled_variance(0.1), places=10)
        self.assertAlmostEqual(
            complex(g.coarse_deficit + 1j * (v @ inv @ g.deficits)), g.mean_coarse_deficit(0.1), places=11
        )
        win = 0.5 * float((g.deficits @ inv @ g.deficits).real) / (0.1 * g.coarse_area * g.coarse_deficit**2)
        self.assertAlmostEqual(win, g.window_constant(0.1), places=12)


class DirectSum(unittest.TestCase):
    def test_five_area_sum_matches_the_quadratic_result(self):
        cplx, es, kappa = bench.delta3("timelike -0.6")
        c, e, hinges = bench.split_hinge(cplx, es, (0, 1), 2, kappa)
        base = EffectiveSpinFoam(c, e, kappa=kappa)
        model = base.scaled(1000.0 / area_gaussian(base, hinges).coarse_area).with_parameters(gamma=0.05)
        r = regulated_area_sum(model, hinges, regulator_width=0.05, widths=4.5)
        self.assertEqual(r.excluded, 0)
        self.assertLess(abs(r.scaled_variance / r.gaussian_scaled_variance - 1), 1.5e-2)
        self.assertLess(abs(r.mean_deficit - r.gaussian_mean_deficit), 2e-3)
        with self.assertRaises(ValueError):
            regulated_area_sum(model, hinges, regulator_width=0.05, max_terms=100)
        with self.assertRaises(ValueError):
            regulated_area_sum(model, hinges, regulator_width=0.0, widths=4.5)
        # Wide regulator at small gamma bends the curved metric surface out of the tangent ellipsoid.
        narrow = base.scaled(3000.0 / area_gaussian(base, hinges).coarse_area).with_parameters(gamma=0.01)
        with self.assertRaises(ValueError):
            regulated_area_sum(narrow, hinges, regulator_width=0.06, widths=4.5)


class Ledger(unittest.TestCase):
    def test_headlines(self):
        data = json.loads(bench.LEDGER.read_text())
        self.assertAlmostEqual(data["shapes"]["timelike -0.6"]["delta3"]["spread_coefficient"], 0.36976, places=4)
        for name, shape in data["shapes"].items():
            self.assertGreater(shape["delta3"]["worst_condition"], 1.0)
            fine = shape["stellar"] + [r for rows in shape["fan"].values() for r in rows]
            for r in fine:
                self.assertEqual(r["gauge_modes"], 4 * r["interior_vertices"], name)
                self.assertGreater(r["worst_condition"], 1.0)
                self.assertTrue(r["regge_asymmetry_below_1e-9"] and r["stationarity_below_1e-8"], name)
            self.assertFalse(data["verdict"][name]["spread_can_be_held"])
            self.assertGreater(data["verdict"][name]["min_ratio_of_spreads"], 2.0)
        for r in data["direct_sums"]:
            self.assertEqual(r["excluded"], 0)
            self.assertLess(r["relative_difference"], 0.02)
            self.assertGreater(abs(complex(*r["scaled_variance"])), 9 * r["one_hinge_scaled_variance"])


if __name__ == "__main__":
    unittest.main()
