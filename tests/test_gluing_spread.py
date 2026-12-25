"""Checks on the gluing term of a triangulated cosmological step. See docs/GLUING_SPREAD.md."""

import json
import unittest
from itertools import combinations
from math import pi

import numpy as np

from examples import gluing_spread_benchmark as bench
from timelike_foam.effective_refinement import area_gaussian
from timelike_foam.gluing_spread import (
    GluedSlab,
    area_needed,
    false_speed,
    ordered_600_cell,
    vertex_dust_size,
)

FIVE = np.array(list(combinations(range(5), 4)))


class SlabTests(unittest.TestCase):
    def test_matches_the_general_expansion(self):
        """Every matrix agrees with area_gaussian on the 5-cell, where that is affordable."""
        slab, model = bench.five_cell_model(1.0, 1.0)
        full = area_gaussian(model, [model.bulk_triangles[0]])
        order = [slab.triangles.index(t) for t in model.bulk_triangles]
        grid = np.ix_(order, order)
        np.testing.assert_allclose(slab.area[order], full.areas, atol=1e-12)
        np.testing.assert_allclose(slab.source[order], full.deficits, atol=1e-12)
        np.testing.assert_allclose(slab.hessian[grid], full.regge_hessian, atol=1e-10)
        np.testing.assert_allclose(slab.gluing[grid], full.unit_constraint_hessian, atol=1e-9)
        # The leading small alpha gamma cost agrees with the full complex propagator.
        exact = full.propagator(1e-5).real / 1e-5
        single = slab.respond(np.eye(len(order)))
        np.testing.assert_allclose(slab._cost(single)[order], np.diag(exact), rtol=1e-4)

    def test_dust_on_vertices_solves_every_edge_equation(self):
        for winding in (0, -1):
            slab = GluedSlab(FIVE, 1.0, 1.25, 0.6, winding=winding)
            self.assertLess(np.abs(slab.metric.T @ slab.source).max(), 1e-12)
            self.assertLess(np.abs(slab.gluing @ slab.metric).max(), 1e-9 * np.abs(slab.gluing).max())
            self.assertLess(slab.asymmetry, 1e-12)

    def test_dust_hessian(self):
        """The dust part matches finite differences of the strut lengths reconstructed from areas."""
        bare, model = bench.five_cell_model(1.0, 1.0)
        l1 = float(np.sqrt(-model.reference_edge_squares[(0, 1)]))
        full = GluedSlab(FIVE, l1, 1.25 * l1, 0.6 * l1)
        order = [full.triangles.index(t) for t in model.bulk_triangles]
        start = model.reference_bulk_areas()
        shared = np.bincount(FIVE.ravel())

        def dust(areas):
            total = 0.0
            for local in model._simplex_edge_squares(areas):
                total -= sum(full.mass / shared[a] * np.sqrt(s) for (a, b), s in local.items() if b - a == 5)
            return total

        rng = np.random.default_rng(3)
        for _ in range(4):
            move = rng.normal(size=len(start))
            second = (dust(start + 1e-3 * move) - 2 * dust(start) + dust(start - 1e-3 * move)) / 1e-6
            vector = np.zeros(len(start))
            vector[order] = move
            self.assertAlmostEqual(vector @ (full.hessian - bare.hessian) @ vector / second, 1.0, places=3)

    def test_gluing_scales_inversely_with_area(self):
        small, large = (GluedSlab(FIVE, x, 1.25 * x, 0.6 * x) for x in (1.0, 2.0))
        np.testing.assert_allclose(4 * large.gluing, small.gluing, atol=1e-9)
        np.testing.assert_allclose(large.free_spread(), small.free_spread(), rtol=1e-8)

    def test_600_cell(self):
        cells = ordered_600_cell()
        self.assertEqual(cells.shape, (600, 4))
        self.assertTrue(np.all(np.bincount(cells.ravel()) == 20))
        slab = GluedSlab(cells, 1.0, 1.25, 0.25 / 0.408)
        self.assertEqual((int(slab.trapezoid.sum()), len(slab.triangles), len(slab.edges)), (1440, 3840, 840))
        self.assertLess(np.abs(slab.metric.T @ slab.source).max(), 1e-12)
        row = json.loads(bench.LEDGER.read_text())["steps"][2]
        self.assertAlmostEqual(area_needed(slab.free_winding()) / row["area_needed_free"], 1, places=5)
        self.assertAlmostEqual(area_needed(slab.held_winding()) / row["area_needed_held"], 1, places=5)
        self.assertAlmostEqual(slab.damping() / row["damping"], 1, places=5)
        self.assertLess(np.abs(slab.source).max(), pi)

    def test_slanted_triangles_can_be_timelike(self):
        """A tall step makes the triangles over spatial edges timelike, and they are then counted."""
        short, tall = (GluedSlab(FIVE, 1.0, 1.25, h) for h in (0.6, 1.25))
        self.assertEqual((int(short.timelike.sum()), int(tall.timelike.sum())), (20, 40))
        self.assertEqual(len(tall.held_spread()), 40)

    def test_damping_comes_from_the_dust_alone(self):
        slab = GluedSlab(FIVE, 1.0, 1.25, 0.6, winding=-1)
        shift = np.where(slab.trapezoid, slab.deficit + 2 * pi, 0.0)
        self.assertLess(np.abs(slab.gluing @ shift).max(), 1e-9 * np.abs(slab.gluing).max())
        true = GluedSlab(FIVE, 1.0, 1.25, 0.6)
        ratio = ((slab.deficit + 2 * pi) / slab.deficit) ** 2
        self.assertAlmostEqual(slab.damping() / true.damping() / ratio, 1.0, places=9)
        self.assertGreater(slab.smallest_damping(), 0)
        self.assertLess(slab.smallest_damping(), slab.damping() / 2)
        with self.assertRaises(ValueError):
            GluedSlab(FIVE, 1.0, 1.25, 0.6, mass=False).damping()


class SumTests(unittest.TestCase):
    def test_direct_label_sum(self):
        """The exact amplitude summed over one label differs from its integral as the spread predicts."""
        for mass in (False, True):
            row = bench.direct_sum(1200.0, mass=mass, fine=4)
            self.assertAlmostEqual(row["largest_difference"] / row["predicted"], 1.0, delta=2e-3)

    def test_area_needed(self):
        costs = np.full((2, 1440), 0.01)
        area = area_needed(costs)
        self.assertAlmostEqual(2 * 1440 * np.exp(-2 * pi**2 * 0.01 * area), 0.1, places=9)
        with self.assertRaises(ValueError):
            area_needed(np.array([0.1, -0.1]))

    def test_false_speed(self):
        self.assertLess(false_speed(0.999), 0.12)
        self.assertGreater(false_speed(0.9), false_speed(0.97))
        self.assertEqual(vertex_dust_size(0.0), 1.0)
        self.assertGreater(vertex_dust_size(0.9), vertex_dust_size(0.5))
        with self.assertRaises(ValueError):
            false_speed(1.1)


if __name__ == "__main__":
    unittest.main()
