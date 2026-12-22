"""One-loop derivation of the Δ₃ neighbor tilt against the finite-spin data."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from examples import delta3_tilt as t

o, base = t.o, t.base
LEDGER = json.loads(t.LEDGER.read_text())
JETS = {name: t.shape_jets(rim) for name, rim in t.d.SHAPES.items()}


class DerivationTests(unittest.TestCase):
    def test_third_derivatives_match_the_nonlinear_integrand(self):
        """Compare a cubic form with exact exponentials and normalized spinors."""
        edges = base.lengths([o.d.LOW] * 3)
        vertices = [base.solve_vertex(c, edges) for c in base.CELLS]
        n, _, groups, _ = vertices[0]
        charts = base.shared_charts(vertices)
        cell = base.CELLS[0]
        rng = np.random.default_rng(3)

        def state(a, b, shift):
            # Bloch coordinates (u, v), then rotation vector.
            value, k = base.spinor(n[a, b]), 0
            if a >= 3:
                z, k = shift[0] + 1j * shift[1], 2
                ray = charts[cell[7 - a], cell[b]]
                value = (ray + z * base.dual(ray)) / np.sqrt(1 + abs(z) ** 2)
                value = base.dual(value) if a == 3 else value
            if a:
                r = shift[k:]
                angle = np.linalg.norm(r)
                gen = np.einsum("k,kij->ij", r, base.TAU)
                rot = np.cos(angle / 2) * np.eye(2)
                rot = rot + 2 * np.sin(angle / 2) / angle * gen
                value = rot @ value
            return groups[0][a] @ value

        x = np.polynomial.legendre.leggauss(12)[0]
        for a, b in ((0, 1), (1, 2), (0, 4), (1, 3), (3, 4)):
            left = t.leg(cell, n, charts, a, b, groups[0][a], 0)
            right = t.leg(cell, n, charts, b, a, groups[0][b], 0)
            _, w1, w2, w3 = t.log_bracket(left, right)
            v = rng.normal(size=len(w1))
            v /= np.linalg.norm(v)
            na = len(left[0])

            def f(h, a=a, b=b, v=v, na=na):
                return base.bracket(state(a, b, h * v[:na]), state(b, a, h * v[na:]))

            # Taylor coefficients of ln f along v by a least-squares polynomial.
            h = 0.1 * x
            values = np.log(np.array([f(s) / f(1e-12) for s in h]))
            fit = np.polynomial.polynomial.polyfit(h, values, 8)
            np.testing.assert_allclose(fit[1], w1 @ v, atol=1e-7)
            np.testing.assert_allclose(2 * fit[2], v @ w2 @ v, atol=1e-6)
            cubic = np.einsum("ijk,i,j,k", w3, v, v, v)
            np.testing.assert_allclose(6 * fit[3], cubic, atol=1e-4)

    def test_result_does_not_depend_on_the_gauge(self):
        # Fix the anti-self-dual element of node 4 instead, or one of each kind.
        size = t.NX + 3
        for nodes in ([(1, 4)] * 3, [(0, 3), (1, 3), (0, 3)]):
            gauge = {
                24 * v + 12 * c + 3 * (a - 1) + k
                for v, (c, a) in enumerate(nodes)
                for k in range(3)
            }
            free = np.array([i for i in range(size) if i not in gauge])
            for triple in ((0, 0, 0), (0, 2, 1)):
                ref = t.one_loop(JETS["B"], triple)
                with patch.object(t, "FREE", free):
                    np.testing.assert_allclose(
                        t.one_loop(JETS["B"], triple), ref, rtol=1e-9
                    )

    def test_variance_is_the_packet_gaussian(self):
        for name, rim in t.d.SHAPES.items():
            _, variance = t.one_loop(JETS[name], (0, 0, 0))
            split = o.magnitude_split(196, *o.gaussian_neighbors(196, rim))
            self.assertAlmostEqual(8 * variance.real, split[0], places=6)

    def test_mirror_orientations_conjugate(self):
        for triple in ((0, 0, 0), (0, 1, 2), (2, 2, 2), (3, 0, 2)):
            mirror = tuple(o.FLIP[list(triple)])
            a = t.one_loop(JETS["A"], triple)[0]
            b = t.one_loop(JETS["A"], mirror)[0]
            self.assertAlmostEqual(abs(a - b.conjugate()), 0, places=8)

    def test_ledger_prediction_reproduces(self):
        for name, jets in JETS.items():
            row = LEDGER["prediction"][name]["tilt"]
            self.assertEqual(len(row), 64)
            for i in (0, 1, 21, 42):
                self.assertAlmostEqual(t.tilt(jets, o.TRIPLES[i]), row[i], places=7)


class ComparisonTests(unittest.TestCase):
    """Statements made in docs/DELTA3_TILT.md."""

    def derived(self, name):
        return np.array(LEDGER["prediction"][name]["tilt"])

    def test_every_triple_is_close_at_the_largest_spin(self):
        for name in t.d.SHAPES:
            gap = t.measured_tilts(196, name) - self.derived(name)
            self.assertTrue(np.all((gap > -1.1) & (gap < -0.7)))

    def test_one_offset_explains_all_shapes_and_triples(self):
        data = np.concatenate([t.measured_tilts(196, n) for n in t.d.SHAPES])
        theory = np.concatenate([self.derived(n) for n in t.d.SHAPES])
        self.assertGreater(np.corrcoef(data, theory)[0, 1], 0.999)

    def test_clean_shape_has_a_one_over_j_remainder(self):
        for j in (84, 112, 140, 168, 196):
            data = t.measured_tilts(j, "UUU")
            scaled = j * (data - self.derived("UUU"))
            self.assertTrue(-230 < np.median(scaled) < -170)
            self.assertLess(scaled.std(), 8)
            self.assertGreater(np.corrcoef(data, self.derived("UUU"))[0, 1], 0.98)

    def test_free_intercept_recovers_the_derived_limit(self):
        js = np.array([84, 112, 140, 168, 196])
        data = np.array([t.measured_tilts(j, "UUU") for j in js])
        limits = np.polyfit(1 / js, data, 1)[-1]
        self.assertLess(abs(limits - self.derived("UUU")).max(), 0.6)

    def test_packet_width_moves_the_tilt_as_derived(self):
        jets = JETS["UUU"]
        rows = LEDGER["scan"]["112"]["tilt"]
        for lam in t.SCAN_PRECISIONS:
            theory = np.array([t.tilt(jets, x, lam) for x in o.TRIPLES])
            data = np.array(rows[str(lam)]["UUU"])
            self.assertTrue(-240 < 112 * np.median(data - theory) < -150)
            self.assertGreater(np.corrcoef(data, theory)[0, 1], 0.99)

    def test_only_the_l_cell_overlaps_the_split_edge(self):
        edges = LEDGER["scan"]["112"]["edges"]
        model = t.edge_model(112)
        self.assertGreater(edges["self-dual L"][1], 0.3)
        self.assertAlmostEqual(
            edges["self-dual L"][1], model["self-dual L"][1], delta=0.02
        )
        rest = [v for key, pair in edges.items() for v in pair]
        rest.remove(edges["self-dual L"][1])
        self.assertLess(max(rest), 0.03)


if __name__ == "__main__":
    unittest.main()
