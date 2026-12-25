"""Checks on free dust moving through the 4-simplices of one step. See docs/DUST_COUPLING.md."""

import json
import unittest
from itertools import combinations

import numpy as np
from scipy.optimize import root

from examples import dust_coupling_benchmark as bench
from examples.gluing_spread_benchmark import five_cell_model
from timelike_foam.gluing_spread import (
    CENTRE_DUST,
    GluedSlab,
    even_dust,
    frustum_edge_squares,
    ordered_600_cell,
    path_lengths,
)

FIVE = np.array(list(combinations(range(5), 4)))
PAIRS = list(combinations(range(5), 2))
LABELS = [[*range(j + 1), *range(j + 4, 8)] for j in range(4)]
POINT = np.array([0.1, 0.2, 0.3, 0.4])


def proper_time(squares, point):
    """Stationary proper time through four separate simplices, found numerically."""

    def total(crossings):
        stops = [np.r_[point, np.zeros(4)]]
        for k, free in enumerate(crossings.reshape(3, 3)):
            stop = np.zeros(8)
            stop[[*range(3 - k), *range(7 - k, 8)]] = [*free, 1 - free.sum()]
            stops.append(stop)
        stops.append(np.r_[np.zeros(4), point])
        time = 0.0
        for k, j in enumerate((3, 2, 1, 0)):
            step = (stops[k + 1] - stops[k])[LABELS[j]]
            time += np.sqrt(-sum(step[a] * step[b] * s for (a, b), s in zip(PAIRS, squares[j], strict=True)))
        return time

    def slope(crossings):
        return [(total(crossings + e) - total(crossings - e)) / 2e-5 for e in 1e-5 * np.eye(9)]

    # Start from the crossings of the straight path at the same barycentric point.
    found = root(slope, np.concatenate([point[:3], point[:3], point[:3]]), tol=1e-13)
    assert np.abs(slope(found.x)).max() < 1e-8
    return total(found.x)


class PathTests(unittest.TestCase):
    def test_flat_frustum(self):
        """Without mismatch the path is straight, whatever the vertex order."""
        corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(8)
        points = np.vstack([POINT, even_dust(2)[0]])
        times, _, _ = path_lengths(frustum_edge_squares(1.0, 1.25, 0.3), points)
        np.testing.assert_allclose(
            times,
            np.sqrt(0.09 - ((points @ corners) ** 2).sum(axis=1) / 16),
            rtol=1e-12,
        )

    def test_derivatives_off_the_length_geometries(self):
        squares = frustum_edge_squares(1.0, 1.25, 0.26)
        start = np.array([[squares[x[a], x[b]] for a, b in PAIRS] for x in LABELS])
        times, slopes, bends = path_lengths(squares, POINT[None])
        middle = proper_time(start, POINT)
        self.assertAlmostEqual(middle, times[0], places=12)
        rng = np.random.default_rng(1)
        for _ in range(2):
            move = rng.normal(size=40) * np.abs(start.ravel()) * 2e-3
            up, down = (proper_time(start + sign * move.reshape(4, 10), POINT) for sign in (1, -1))
            self.assertAlmostEqual((up - down) / 2 / (slopes[0] @ move), 1.0, places=2)
            self.assertAlmostEqual((up + down - 2 * middle) / (move @ bends[0] @ move), 1.0, places=2)

    def test_even_dust(self):
        points, shares = even_dust(4)
        self.assertAlmostEqual(shares.sum(), 1.0)
        self.assertAlmostEqual(shares @ points[:, 0] ** 2, 1 / 10)
        self.assertAlmostEqual(shares @ (points[:, 0] ** 2 * points[:, 1] ** 2), 1 / 210)


class SlabTests(unittest.TestCase):
    def test_solves_every_edge_equation(self):
        for dust in (CENTRE_DUST, even_dust(2)):
            for winding in (0, -1):
                slab = GluedSlab(FIVE, 1.0, 1.25, 0.6, winding=winding, dust=dust)
                self.assertLess(np.abs(slab.metric.T @ slab.source).max(), 1e-11)
                self.assertLess(slab.asymmetry, 1e-12)
        lopsided = GluedSlab(FIVE, 1.0, 1.25, 0.6, dust=(POINT[None], np.ones(1)))
        self.assertRaises(ValueError, lopsided.damping)

    def test_expansion_in_areas(self):
        """Gradient and Hessian of the dust action match paths through simplices rebuilt from free areas."""
        bare, model = five_cell_model(1.0, 1.0)
        l1 = float(np.sqrt(-model.reference_edge_squares[(0, 1)]))
        full = GluedSlab(FIVE, l1, 1.25 * l1, 0.6 * l1, dust=(POINT[None], np.ones(1)))
        order = [full.triangles.index(t) for t in model.bulk_triangles]
        start = model.reference_bulk_areas()

        def dust(areas):
            found = {tuple(sorted({v for e in x for v in e})): x for x in model._simplex_edge_squares(areas)}
            total = 0.0
            for cell in FIVE.tolist():
                names = [*cell, *(v + 5 for v in cell)]
                parts = []
                for labels in LABELS:
                    sigma = [names[i] for i in labels]
                    parts.append([found[tuple(sigma)][(sigma[a], sigma[b])] for a, b in PAIRS])
                total -= full.mass * proper_time(np.array(parts), POINT)
            return total

        middle = dust(start)
        rng = np.random.default_rng(3)
        for _ in range(2):
            move = 1e-3 * rng.normal(size=len(start))
            up, down = dust(start + move), dust(start - move)
            vector = np.zeros(len(start))
            vector[order] = move
            self.assertAlmostEqual((up - down) / 2 / (vector @ (full.source - bare.source)), 1.0, places=3)
            self.assertAlmostEqual(
                (up + down - 2 * middle) / (vector @ (full.hessian - bare.hessian) @ vector),
                1.0,
                places=2,
            )

    def test_damping_form_and_vertex_limit(self):
        near = np.array([1 - 3e-4, 1e-4, 1e-4, 1e-4])
        centre = GluedSlab(FIVE, 1.0, 1.25, 0.6, winding=-1, dust=CENTRE_DUST)
        form = centre.damping_form(np.array([CENTRE_DUST[0][0], near]))
        self.assertAlmostEqual(form[0, 0] / centre.damping(), 1.0, places=9)
        # Dust next to the vertices in all cells gives every simplex at a strut the same share.
        self.assertAlmostEqual(
            form[1, 1] / GluedSlab(FIVE, 1.0, 1.25, 0.6, winding=-1).damping(),
            1.0,
            places=2,
        )

    def test_600_cell(self):
        row = json.loads(bench.LEDGER.read_text())["pairs"][1]
        cells = ordered_600_cell()
        for name, winding in (("false", -1), ("ordinary", 0)):
            slab = GluedSlab(
                cells,
                1.0,
                1.25,
                0.25 / row[name]["speed"],
                winding=winding,
                dust=CENTRE_DUST,
            )
            self.assertAlmostEqual(slab.damping() / row[name]["damping"], 1.0, places=6)
        # Both solutions carry the same dust mass, and the false one costs more.
        self.assertGreater(row["false"]["cost"], row["ordinary"]["cost"])


if __name__ == "__main__":
    unittest.main()
