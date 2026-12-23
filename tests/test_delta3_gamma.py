"""Δ₃ spin sums at γ = 1/5, 1/3, 1/2 and 3/5."""

import itertools
import json
import unittest

import numpy as np

from examples import delta3_gamma as g
from timelike_foam import recoupling as rc

x = g.x
LEDGER = json.loads(g.LEDGER.read_text())


def invariant(spins, channel):
    out = np.zeros(tuple(2 * j + 1 for j in spins))
    for idx in np.ndindex(out.shape):
        m = tuple(i - j for i, j in zip(idx, spins, strict=True))
        if sum(m) == 0:
            out[idx] = rc.four_valent_intertwiner(spins, channel, m)
    return out


class FusionTests(unittest.TestCase):
    def test_odd_step_against_explicit_y_map(self):
        # j = 3 splits as (2, 1) at γ = 1/3.
        y = np.zeros((7, 5, 3))
        for a, b in itertools.product(range(-2, 3), range(-1, 2)):
            y[a + b + 3, a + 2, b + 1] = rc.clebsch_gordan(2, a, 1, b, 3, a + b)
        plus = np.stack([invariant((2,) * 4, i) for i in range(5)])
        minus = np.stack([invariant((1,) * 4, i) for i in range(3)])
        fused = g.fusion(3, 3, (2, 1))
        for i in range(7):
            split = np.einsum(
                "abcd,aix,bjy,ckz,dlw->ijklxyzw",
                invariant((3,) * 4, i),
                *([y] * 4),
                optimize=True,
            )
            check = np.einsum(
                "ijklxyzw,pijkl,mxyzw->pm", split, plus, minus, optimize=True
            )
            np.testing.assert_allclose(fused[i], check, atol=1e-13)

    def test_half_reproduces_the_original_tensor(self):
        for s in (12, 28, 40):
            low = abs(28 - s)
            old = x.d.fusion(28, s)[low:, 3 * low // 4 :, low // 4 :]
            np.testing.assert_allclose(g.fusion(28, s, (3, 1)), old, atol=1e-14)

    def test_rejects_inadmissible_spin(self):
        for j, split in ((28, (2, 1)), (30, (3, 2)), (0, (2, 1)), (-21, (2, 1))):
            with self.assertRaises(ValueError):
                g.full_series(j, split, (j,))


class GuardTests(unittest.TestCase):
    def test_overlaps_reject_negative_spin(self):
        with self.assertRaises(ValueError):
            g.overlaps(3, -3, (2, 1))

    def test_support_of_a_vanishing_amplitude(self):
        self.assertEqual(x.support([np.zeros((3, 4, 4))]), slice(0, 0))

    def test_unplanned_spin_is_an_error(self):
        x.check_spins([28, 105], g.RUNS.values())
        with self.assertRaises(SystemExit):
            x.check_spins([29], g.RUNS.values())


class HingePhaseTests(unittest.TestCase):
    def test_formula_matches_the_critical_brackets(self):
        for split in g.SPLITS.values():
            for shape in x.SHAPES:
                rim = x.rim_lengths("wide", shape)
                for triple in ((0, 0, 0), (0, 3, 1), (2, 0, 3)):
                    point = x.ComplexPoint(rim, triple, split)
                    powers = np.rint([w[3] * sum(split) for w in point.wedges])
                    direct = np.angle(np.prod(point.last**powers))
                    gap = x.wrap(direct - x.hinge_phase(rim, triple, split))
                    self.assertAlmostEqual(float(gap), 0, places=9)

    def test_gravitational_phase_is_the_deficit(self):
        for shape in x.SHAPES:
            rim = x.rim_lengths("wide", shape)
            for a, b in g.SPLITS.values():
                gap = x.hinge_phase(rim, (0, 0, 0), (a, b)) - (a - b) * x.deficit(rim)
                self.assertAlmostEqual(float(x.wrap(gap)), 0, places=9)


class LedgerTests(unittest.TestCase):
    def test_smallest_sums(self):
        for key, j in (("1/2", 28), ("1/5", 35), ("3/5", 35)):
            split = g.SPLITS[key]
            spins = g.spin_lattice(j, split)
            values = g.full_series(j, split, spins, batch=12)
            rows = LEDGER["runs"][key][str(j)]["shapes"].values()
            for series, row in zip(values, rows, strict=True):
                total = series.sum() / series[spins.index(j)]
                np.testing.assert_allclose(total, complex(*row["sum"]), rtol=1e-7)

    def test_half_agrees_with_the_spin_sum_ledger(self):
        other = json.loads(x.LEDGER.read_text())["runs"]["wide"]
        for j, run in LEDGER["runs"]["1/2"].items():
            for shape, row in run["shapes"].items():
                for key in ("sum", "predicted_sum"):
                    np.testing.assert_allclose(
                        row[key], other[j]["shapes"][shape][key], rtol=1e-7
                    )

    def test_gravitational_rates(self):
        for key, split in g.SPLITS.items():
            for shape, row in LEDGER["rates"][key].items():
                record = x.saddle(x.rim_lengths("wide", shape), (0, 0, 0), split=split)
                x.verify(row, g.rate_row(shape, split, record))
                # c = k (γε)² with k between 0.2 and 0.32 for every γ and shape.
                self.assertTrue(0.2 < row["scaled_rate"] < 0.32)

    def test_smaller_gamma_decays_slower(self):
        for shape in x.SHAPES:
            rates = [LEDGER["rates"][key][shape]["rate"] for key in g.SPLITS]
            self.assertTrue(np.all(np.diff(rates) > 0))

    def test_sums_follow_the_prediction(self):
        for key, runs in LEDGER["runs"].items():
            self.assertEqual({int(j) for j in runs}, set(g.RUNS[key]))
            for j, run in runs.items():
                self.assertEqual(run["complete"], g.RUNS[key][int(j)])
                for shape, row in run["shapes"].items():
                    ratio = complex(*row["sum"]) / complex(*row["predicted_sum"])
                    with self.subTest(gamma=key, j=j, shape=shape):
                        self.assertLess(int(j) * abs(ratio - 1), 15)
