"""Per-orientation Δ₃ contributions and their large-J scaling.

The J = 28 checks recompute everything in a few seconds. The ledger checks
read the committed results up to the largest computed J. Set
TIMELIKE_FOAM_SLOW=1 to recompute J = 56 and 84 against the ledger as well.
"""

import json
import os
import unittest

import numpy as np

from examples import delta3_orientations as o

SLOW = os.environ.get("TIMELIKE_FOAM_SLOW") == "1"
LEDGER = json.loads(o.LEDGER.read_text())


def column(rows, name):
    return np.array(rows)[:, o.COLUMNS.index(name)]


class SmallSpinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.j = 28
        cls.chiral = o.chiral_matrices(cls.j)
        cls.parts = o.decompose(cls.j, cls.chiral)

    def test_streamed_matrices_match_packet_code(self):
        p, j = o.p, self.j
        ns = p.offsets(j)
        frames = [
            p.base.data(p.base.CELLS[0], p.base.lengths([r] * 3))[0] for r in p.RIMS
        ]
        phases = np.array([p.geometry(r)[1] for r in p.RIMS])
        blocks = {g: p.prepare(j, g, frames) for g in (3, 1)}
        for s in o.internal_spins(j):
            for g, mat in zip((3, 1), self.chiral[s], strict=True):
                ref = p.finish(g * j // 4, g * s // 4, blocks[g])
                ref = ref * phases[None, :, None, None] ** (
                    -g * ns[:, None, None, None]
                )
                np.testing.assert_allclose(
                    mat, ref, rtol=0, atol=1e-14 * abs(ref).max()
                )

    def test_orientations_reassemble_transfer(self):
        s = self.j
        v = o.oriented(self.j, s, *self.chiral[s])
        full = o.p.transfers(self.j, s, *self.chiral[s])
        np.testing.assert_allclose(
            v.sum(axis=0), full, rtol=0, atol=1e-12 * abs(full).max()
        )

    def test_sum_recovers_packet_ratios(self):
        ref = json.loads(o.p.LEDGER.read_text())[str(self.j)]["shapes"]
        center = self.j // 4
        for name, (shared, _, full) in self.parts.items():
            np.testing.assert_allclose(shared.sum(axis=(1, 2, 3)), full, rtol=1e-12)
            ratios = [full[0] / full[1], full[2] / full[1]]
            expected = [complex(*ref[name]["ratios"][center + k]) for k in (-1, 1)]
            np.testing.assert_allclose(ratios, expected, rtol=1e-9)

    def test_reversed_orientation_conjugates(self):
        # The rim reflection maps every triple to its reverse with conjugate ratios.
        flip = np.ix_(o.FLIP, o.FLIP, o.FLIP)
        for _, matched, _ in self.parts.values():
            for k in (0, 2):
                ratio = matched[k] / matched[1]
                np.testing.assert_allclose(
                    ratio[flip], ratio.conj(), rtol=0, atol=1e-11
                )
            np.testing.assert_allclose(
                abs(matched[1][flip]), abs(matched[1]), rtol=1e-12
            )

    def test_gravitational_step_is_the_deficit(self):
        for rim in o.d.SHAPES.values():
            deficit = 2 * np.pi - np.arccos(1 - 0.75 * np.array(rim)).sum()
            step = np.exp(1j * o.predicted_step(rim, (0, 0, 0)))
            self.assertAlmostEqual(abs(step - np.exp(4j * 0.5 * deficit)), 0, places=12)
            reverse = np.exp(1j * o.predicted_step(rim, (1, 1, 1)))
            self.assertAlmostEqual(abs(reverse - step.conj()), 0, places=12)

    def test_split_is_exact_and_separates_modes(self):
        n = o.offsets(self.j)
        wave = np.exp(0.9j * n) + 2 * np.exp(-1.3j * n)
        pos, neg = o.split(wave)
        np.testing.assert_allclose(pos + neg, wave, atol=1e-14)
        self.assertGreater(
            abs(np.vdot(np.exp(0.9j * n), pos)), 4 * abs(np.vdot(np.exp(0.9j * n), neg))
        )

    def test_ledger_entry_reproduces(self):
        result = o.analyze(self.j, self.chiral)
        o.verify(LEDGER["spins"][str(self.j)], result)


class LedgerAsymptoticsTests(unittest.TestCase):
    """Large-J statements made in docs/DELTA3_ORIENTATIONS.md."""

    spins = sorted(int(j) for j in LEDGER["spins"])

    def rows(self, j, name):
        return LEDGER["spins"][str(j)]["shapes"][name]

    def test_ledger_layout(self):
        self.assertEqual(LEDGER["columns"], list(o.COLUMNS))
        self.assertEqual(LEDGER["triples"], [o.label(t) for t in o.TRIPLES])
        self.assertGreaterEqual(self.spins[-1], 112)
        self.assertTrue(set(self.spins) <= set(o.SPINS))

    def test_phase_errors_shrink(self):
        first, last = self.spins[0], self.spins[-1]
        for name in o.d.SHAPES:
            err = [
                abs(np.array(self.rows(j, name)["orientations"])[:, 5:7])
                for j in (first, last)
            ]
            self.assertLess(np.median(err[1]), 0.5 * np.median(err[0]))
            self.assertLess(err[1].max(), 0.5 * err[0].max())
            self.assertLess(np.median(err[1]), 0.05)

    def test_orientations_share_one_magnitude(self):
        for j in self.spins:
            for name in o.d.SHAPES:
                rel = column(
                    self.rows(j, name)["orientations"], "log_relative_magnitude"
                )
                self.assertLess(abs(rel).max(), 0.05)

    def test_power_law_matches_stationary_phase_count(self):
        # 12 coherent resolutions (2j+1), 87 Gaussian directions, 3 offset sums.
        predicted = 12 - 87 / 2 + 3 / 2
        js = [j for j in self.spins if j >= 56]
        for name in o.d.SHAPES:
            logs = [self.rows(j, name)["log_gravitational"] for j in js]
            slopes = np.diff(logs) / np.diff(np.log(js))
            self.assertLess(max(abs(slopes - predicted)), 0.5)

    def test_neighbor_tilt_is_order_one_over_j(self):
        # J ln|R+/R-| stays finite, shrinks in size and is nearly universal.
        medians = []
        for j in [j for j in self.spins if j >= 84]:
            tilt = []
            for name in o.d.SHAPES:
                rows = np.array(self.rows(j, name)["orientations"])
                lower = abs(rows[:, 1] + 1j * rows[:, 2])
                upper = abs(rows[:, 3] + 1j * rows[:, 4])
                tilt.append(j * np.log(upper / lower))
            tilt = np.concatenate(tilt)
            self.assertTrue(np.all(tilt < -15) and np.all(tilt > -45))
            self.assertLess(tilt.std(), 0.1 * abs(np.median(tilt)))
            medians.append(np.median(tilt))
        self.assertTrue(np.all(np.diff(medians) > 0))

    def test_quadratic_part_matches_gaussian(self):
        for j in [j for j in self.spins if j >= 112]:
            for name, rim in o.d.SHAPES.items():
                t = np.array(self.rows(j, name)["orientations"])[0]
                ours = o.magnitude_split(j, t[1] + 1j * t[2], t[3] + 1j * t[4])
                model = o.magnitude_split(j, *o.gaussian_neighbors(j, rim))
                self.assertLess(abs(ours[0] - model[0]), 1.0)
                self.assertAlmostEqual(model[1], 0, places=9)


@unittest.skipUnless(SLOW, "set TIMELIKE_FOAM_SLOW=1 for the J = 56, 84 recomputation")
class SlowLedgerTests(unittest.TestCase):
    def test_recompute_ledger(self):
        for j in (56, 84):
            result = o.analyze(j, o.chiral_matrices(j, jobs=os.cpu_count() or 1))
            o.verify(LEDGER["spins"][str(j)], result)


if __name__ == "__main__":
    unittest.main()
