"""Independent magnetic checks for the Euclidean Delta3 channel contraction."""

import itertools
import json
import unittest

import numpy as np

from examples import delta3_integrals as d
from timelike_foam import recoupling as rc


def invariant(spins, channel):
    """Repository's magnetic invariant, independently of the Jacobi routine."""
    tensor = np.zeros(tuple(2 * j + 1 for j in spins))
    for indices in np.ndindex(tensor.shape):
        mags = tuple(m - j for m, j in zip(indices, spins, strict=True))
        if sum(mags) == 0:
            tensor[indices] = rc.four_valent_intertwiner(spins, channel, mags)
    return tensor


def brute(j, k, internal, packets):
    def tensor(i, channel):
        a = d.ORDER[i]
        legs = d.legs(i)
        spins = tuple(
            internal if min(a, h) >= 3 else k if max(a, h) < 3 else j for h in legs
        )
        tens = invariant(spins, channel)
        for axis, (h, spin) in enumerate(zip(legs, spins, strict=True)):
            if a > h:
                tens = np.flip(tens, axis=axis)
            else:
                dims = [1] * 4
                dims[axis] = 2 * spin + 1
                tens = tens * ((-1.0) ** np.arange(2 * spin + 1)).reshape(dims)
        return tens.transpose(np.argsort(legs))

    boundary = {
        d.ORDER[i]: sum(q * tensor(i, channel) for channel, q in enumerate(z))
        for i, z in packets.items()
    }
    keys = range(abs(j - internal), min(j + internal, 2 * j) + 1)
    ans = np.zeros((min(j + internal, 2 * j) + 1,) * 2, complex)
    for a, b in itertools.product(keys, repeat=2):
        ans[a, b] = rc.contract_k5_tensors(
            *[boundary[i] for i in range(3)], tensor(0, a), tensor(2, b)
        )
    return ans


class IntegralTests(unittest.TestCase):
    def test_coherent_packet(self):
        spins = (1, 2, 2, 1)
        normals = np.random.default_rng(41).normal(size=(4, 3))
        spinors = [d.base.spinor(d.base.unit(v)) for v in normals]
        states = [d.coherent(z, j) for z, j in zip(spinors, spins, strict=True)]
        ref = [
            np.einsum("abcd,a,b,c,d", invariant(spins, i), *states) for i in range(4)
        ]
        np.testing.assert_allclose(d.packet(spins, spinors), ref, atol=1e-13, rtol=0)

    def test_k5_against_magnetic_contraction(self):
        rng = np.random.default_rng(27)
        for j, k, s in [(1, 1, 0), (1, 2, 2), (2, 1, 3)]:
            packets = {
                i: rng.normal(size=6) + 1j * rng.normal(size=6) for i in (1, 3, 4)
            }
            ref = brute(j, k, s, packets)
            self.assertGreater(np.linalg.norm(ref), 1e-5)
            np.testing.assert_allclose(
                d.network(j, k, s, packets), ref, rtol=0, atol=1e-13
            )

    def test_fusion_with_explicit_y_map_and_leg_permutation(self):
        # j=4 splits as (3,1). Contract all four embeddings in the magnetic basis.
        embedding = np.zeros((9, 7, 3))
        for x, y in itertools.product(range(-3, 4), range(-1, 2)):
            embedding[x + y + 4, x + 3, y + 1] = rc.clebsch_gordan(3, x, 1, y, 4, x + y)
        plus = np.stack([invariant((3,) * 4, i) for i in range(7)])
        minus = np.stack([invariant((1,) * 4, i) for i in range(3)])
        f = d.fusion(4, 4)
        for i in (0, 1, 3, 6, 8):
            state = invariant((4,) * 4, i)
            split = np.einsum(
                "abcd,aix,bjy,ckz,dlw->ijklxyzw",
                state,
                *([embedding] * 4),
                optimize=True,
            )
            check = np.einsum(
                "ijklxyzw,pijkl,mxyzw->pm", split, plus, minus, optimize=True
            )
            np.testing.assert_allclose(check, f[i], atol=3e-14, rtol=0)
            np.testing.assert_allclose(
                state.transpose(2, 3, 1, 0), (-1) ** i * state, atol=1e-14
            )

    def test_all_smallest_benchmark_sectors(self):
        ref = json.loads(d.LEDGER.read_text())["28"]
        values = d.integrals(28)
        self.assertEqual(values.shape, (4, 22))
        self.assertLess(np.max(abs((values / values[:, 7:8]).imag)), 1e-10)
        result = d.summarize(28, values)
        d.verify(ref, result)
        self.assertEqual(result["A"]["peak_spin"], 24)
        self.assertAlmostEqual(result["A"]["ratios"][6][0], -14.8091, places=4)
        # A spin-independent phase is arbitrary on each fixed boundary.
        d.verify(ref, d.summarize(28, values * np.exp(0.71j)))
        values[1, 6] *= -1
        with self.assertRaises((ValueError, AssertionError)):
            d.verify(ref, d.summarize(28, values))

    def test_glue_three_separately_framed_cells(self):
        # Check the reuse of congruent cells against the actual vertex labellings.
        ref = json.loads(d.LEDGER.read_text())["28"]
        for name, rim in d.SHAPES.items():
            edges = d.base.lengths(rim)
            frames = [d.base.data(cell, edges)[0] for cell in d.base.CELLS]
            terms = []
            for spin in (24, 28):
                f = d.fusion(28, spin)
                cells = [d.vertex(28, 32, spin, n, f) for n in frames]
                terms.append(np.einsum("ij,jk,ki->", *cells))
            np.testing.assert_allclose(
                terms[0] / terms[1], complex(*ref[name]["ratios"][6]), rtol=1e-10
            )

    def test_cell_reflection_exchanges_open_nodes(self):
        # The rim swap is a reflection on each of the three boundary tetrahedra.
        # Derive its phase independently of the transfer matrices so this check
        # is insensitive to the eigensolver's choice of spinor representatives.
        for rim in (d.LOW, d.HIGH):
            normals = d.base.data(d.base.CELLS[0], d.base.lengths([rim] * 3))[0]
            phase = 1.0
            for a in range(3):
                axis = d.base.unit(normals[a, 3] - normals[a, 4])
                rotation = d.base.lift(2 * np.outer(axis, axis) - np.eye(3))
                for b, reflected in enumerate((0, 1, 2, 4, 3)):
                    if a == b:
                        continue
                    z = d.base.spinor(normals[a, b])
                    target = d.base.spinor(normals[a, reflected])
                    overlap = np.vdot(target, rotation @ d.base.dual(z))
                    self.assertAlmostEqual(abs(overlap), 1)
                    phase *= (overlap / abs(overlap)) ** (64 if b < 3 else 56)
            for s in (24, 28, 32):
                v = d.vertex(28, 32, s, normals, d.fusion(28, s))
                norm = np.linalg.norm(v)
                self.assertGreater(norm, 0)
                self.assertLess(np.linalg.norm(v.conj().T - phase * v) / norm, 1e-11)

    def test_full_ledger_spin_sums(self):
        ledger = json.loads(d.LEDGER.read_text())
        self.assertEqual(set(ledger), set(map(str, d.SPINS)))
        for j in d.SPINS:
            rows = ledger[str(j)]
            self.assertEqual(rows.keys(), d.SHAPES.keys())
            spins = np.arange(0, 3 * j + 1, 4)
            for name, row in rows.items():
                with self.subTest(j=j, shape=name):
                    ratios = np.array([complex(*z) for z in row["ratios"]])
                    self.assertEqual(len(ratios), len(spins))
                    self.assertLess(max(abs(ratios.imag)), 1e-10)
                    self.assertAlmostEqual(ratios[j // 4], 1)
                    self.assertEqual(spins[abs(ratios).argmax()], row["peak_spin"])
                    z = ratios * row["central_magnitude"]
                    self.assertGreater(row["central_magnitude"], 0)
                    np.testing.assert_allclose(
                        [abs(z.sum()), abs(z).sum()],
                        [row["sum_magnitude"], row["sum_of_magnitudes"]],
                        atol=0,
                        rtol=1e-12,
                    )
                    for key, series in [
                        ("coherence", z),
                        ("dimension_weighted_coherence", z * (2 * spins + 1)),
                    ]:
                        self.assertAlmostEqual(
                            abs(series.sum()) / abs(series).sum(), row[key], places=12
                        )

    def test_central_share_forces_coherence_rebound(self):
        ledger = json.loads(d.LEDGER.read_text())
        largest_at_56 = max(row["coherence"] for row in ledger["56"].values())
        for row in ledger["84"].values():
            share = row["central_magnitude"] / row["sum_of_magnitudes"]
            self.assertGreater(2 * share - 1, largest_at_56)
            self.assertGreaterEqual(row["coherence"], 2 * share - 1)

    def test_invalid_lattice_inputs(self):
        for j in (29, 28.0, 140):
            with self.assertRaisesRegex(ValueError, "benchmark spin"):
                d.summarize(j, np.ones((4, 3 * int(j) // 4 + 1)))
        d.overlaps(4, 4)  # A cached integer pair must not admit float keys.
        for pair in ((6, 4), (4, 5), (-4, 4), (4.0, 4)):
            with self.assertRaisesRegex(ValueError, "divisible by four"):
                d.overlaps(*pair)

    def test_malformed_ratio_arrays(self):
        ref = json.loads(d.LEDGER.read_text())["28"]
        # Identically malformed inputs must fail even when their difference is zero.
        for ratios in ([], [[1, 0]], [[1, 0]] * 5, [1] * 4, [[1, 0, 0]] * 4):
            ref["A"]["ratios"] = ratios
            with self.assertRaisesRegex(ValueError, "complex spin ratios"):
                d.verify(ref, ref)

    def test_invalid_or_missing_sectors(self):
        with self.assertRaises(ValueError):
            d.integrals(29)
        with self.assertRaises(ValueError):
            d.summarize(28, np.ones((4, 21)))
        with self.assertRaises(ArithmeticError):
            d.summarize(28, np.zeros((4, 22)))
