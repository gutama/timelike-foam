"""Full Δ₃ internal-spin sum against exact and stationary-phase references.

J = 28 is recomputed in a few seconds. The large-J statements are read from
the committed ledger. Set TIMELIKE_FOAM_SLOW=1 to recompute J = 52 and 56.
"""

import json
import os
import unittest

import numpy as np

from examples import delta3_spin_sum as x

SLOW = os.environ.get("TIMELIKE_FOAM_SLOW") == "1"
LEDGER = json.loads(x.LEDGER.read_text())


def as_complex(pairs):
    return np.array(pairs) @ [1, 1j]


def ledger_rows():
    for family, runs in LEDGER["runs"].items():
        for j, run in runs.items():
            for shape, row in run["shapes"].items():
                yield family, int(j), run, shape, row


class ExactSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spins = x.spin_lattice(28)
        cls.values = x.spin_series("wide", 28, cls.spins)

    def test_full_lattice_matches_packet_experiment(self):
        ledger = json.loads(x.p.LEDGER.read_text())["28"]["shapes"]
        self.assertEqual(self.spins, tuple(range(0, 85, 4)))
        for shape, values in zip(x.SHAPES, self.values, strict=True):
            full = values[1].sum(axis=(1, 2, 3))
            np.testing.assert_allclose(
                full / full[7], as_complex(ledger[shape]["ratios"]), rtol=0, atol=1e-10
            )

    def test_triples_match_orientation_experiment(self):
        ledger = json.loads(x.o.LEDGER.read_text())["spins"]["28"]["shapes"]
        for shape, values in zip(x.SHAPES, self.values, strict=True):
            table = np.array(ledger[shape]["orientations"])
            for spin, column in ((6, 1), (8, 3)):
                ratio = (values[0][spin] / values[0][7]).ravel()
                expected = table[:, column] + 1j * table[:, column + 1]
                np.testing.assert_allclose(ratio, expected, rtol=1e-7, atol=1e-9)

    def test_gravitational_entry_is_shared(self):
        np.testing.assert_array_equal(
            self.values[:, 0, :, 0, 0, 0], self.values[:, 1, :, 0, 0, 0]
        )

    def test_rejects_inadmissible_spin(self):
        for family, j in (("wide", 52), ("narrow", 28), ("wide", 0)):
            with self.assertRaises(ValueError):
                x.rim_spin(family, j)


class CriticalPointTests(unittest.TestCase):
    def test_derivatives_at_a_complex_point(self):
        rng = np.random.default_rng(3)

        def displaced(extra):
            point = x.ComplexPoint(x.rim_lengths("wide", "B"), (0, 2, 1))
            point.move(start)
            point.move(extra)
            return point.action(0.7, np.array([0.1, -0.2, 0.3]), 2.5)

        start = 0.05 * (rng.normal(size=x.SIZE) + 1j * rng.normal(size=x.SIZE))
        direction = rng.normal(size=x.SIZE) + 1j * rng.normal(size=x.SIZE)
        _, grad, hess = displaced(0 * start)
        h = 1e-4
        up, middle, down = [displaced(s * h * direction)[0] for s in (1, 0, -1)]
        self.assertAlmostEqual(
            abs((up - down) / (2 * h) - grad @ direction), 0, delta=1e-5
        )
        second = (up - 2 * middle + down) / h**2
        np.testing.assert_allclose(second, direction @ hess @ direction, rtol=1e-5)

    def test_small_curvature_recovers_the_quadratic_rate(self):
        for shape, row in LEDGER["rates"]["narrow"].items():
            exact, quadratic = row["action"][0], row["quadratic_action"][0]
            self.assertLess(exact, 0, shape)
            self.assertAlmostEqual(exact / quadratic, 1, delta=0.02)

    def test_zero_phase_triple_needs_no_curvature_suppression(self):
        # Two (+-) cells and one (--) cell cancel identically on LLL.
        record = x.saddle(x.rim_lengths("wide", "LLL"), (0, 0, 3))
        self.assertAlmostEqual(record["phase"], 0, places=12)
        self.assertAlmostEqual(abs(record["action"]), 0, places=12)


class LedgerTests(unittest.TestCase):
    def test_smallest_run(self):
        spins = x.spin_lattice(28)
        # Two batches must reproduce the single pass of the ledger.
        values = x.spin_series("wide", 28, spins, batch=12)
        for (matched, shared), row in zip(
            values, LEDGER["runs"]["wide"]["28"]["shapes"].values(), strict=True
        ):
            full = shared.sum(axis=(1, 2, 3))
            total = full.sum() / full[7]
            np.testing.assert_allclose(total, complex(*row["sum"]), rtol=1e-7)
            summed = (matched.sum(axis=0) / matched[7]).ravel()
            table = np.array(row["matched"])
            np.testing.assert_allclose(
                summed, table[:, 0] + 1j * table[:, 1], rtol=1e-7, atol=1e-9
            )

    def test_gravitational_predictions(self):
        for family, shapes in LEDGER["rates"].items():
            for shape, row in shapes.items():
                record = x.saddle(x.rim_lengths(family, shape), x.GRAVITATIONAL)
                for key in ("action", "prefactor", "sigma"):
                    np.testing.assert_allclose(
                        record[key], complex(*row[key]), rtol=1e-7, atol=1e-10
                    )
                for j, run in LEDGER["runs"][family].items():
                    entry = run["shapes"][shape]["matched"][0]
                    np.testing.assert_allclose(
                        x.evaluate(record, int(j)), complex(*entry[2:]), rtol=1e-7
                    )

    def test_full_sum_follows_the_prediction(self):
        """No fitted input. The relative error falls like 1/J."""
        for family, j, _, shape, row in ledger_rows():
            error = abs(complex(*row["sum"]) / complex(*row["predicted_sum"]) - 1)
            with self.subTest(family=family, j=j, shape=shape):
                self.assertLess(j * error, 12)

    def test_curved_sums_are_suppressed_and_flat_ones_grow(self):
        def sizes(family, shape):
            runs = LEDGER["runs"][family].values()
            return [abs(complex(*r["shapes"][shape]["sum"])) for r in runs]

        for shape in ("LLL", "UUU"):
            self.assertLess(sizes("wide", shape)[-1], 0.05 * sizes("wide", shape)[0])
        for shape in ("A", "B"):
            self.assertTrue(np.all(np.diff(sizes("narrow", shape)) > 0))

    @unittest.skipUnless(SLOW, "set TIMELIKE_FOAM_SLOW=1")
    def test_larger_runs(self):
        for family, j in (("narrow", 52), ("wide", 56)):
            records, spins = x.predictions(family), x.spin_lattice(j)
            values = x.spin_series(family, j, spins)
            x.verify(
                LEDGER["runs"][family][str(j)],
                x.analyze(family, j, spins, values, records),
            )

    def test_every_planned_run_is_recorded(self):
        for family, runs in x.RUNS.items():
            self.assertEqual({str(j) for j in runs}, LEDGER["runs"][family].keys())
            for j, complete in runs.items():
                run = LEDGER["runs"][family][str(j)]
                self.assertEqual(run["complete"], complete)
                self.assertEqual(tuple(run["spins"]), x.spin_lattice(j, complete))

    def test_spin_window_is_sufficient(self):
        for _, j, run, _, row in ledger_rows():
            if run["complete"] and j > 28:
                ratios = as_complex(row["ratios"])
                window = set(x.spin_lattice(j, False))
                tail = [
                    r
                    for s, r in zip(run["spins"], ratios, strict=True)
                    if s not in window
                ]
                self.assertLess(np.sum(np.abs(tail)), 1e-11)
            else:
                self.assertLess(row["edge"], 1e-7 if j == 28 else 1e-11)
