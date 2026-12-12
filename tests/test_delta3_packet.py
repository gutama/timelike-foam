"""Extrinsic-curvature selection, recoupling and internal-spin controls."""

import json
import unittest

import numpy as np
from scipy.linalg import expm

from examples import delta3_packet as p
from timelike_foam import recoupling as rc


def invariant(spins, channel):
    arr = np.zeros(tuple(int(2 * j + 1) for j in spins))
    for idx in np.ndindex(arr.shape):
        m = tuple(t - j for t, j in zip(idx, spins, strict=True))
        if sum(m) == 0:
            arr[idx] = rc.four_valent_intertwiner(spins, channel, m)
    return arr


class PacketTests(unittest.TestCase):
    def test_shifted_rim_magnetic_contraction(self):
        # Check the half-integral loop sign before the two chiralities multiply.
        n = p.base.data(p.base.CELLS[0], p.base.lengths([p.d.LOW] * 3))[0]
        for k, h in [(1.5, 0.5), (0.5, 1.5), (1, 1)]:
            r, t = p.links(1, k, h, 1)
            packs = {}
            tensors = []
            for i, a in enumerate(p.ORDER):
                spins = p.spins(i, r, t)
                legs = p.legs(i)
                dims = tuple(int(2 * j + 1) for j in spins)
                channels = rc.admissible_intertwiners(spins)
                basis = np.stack([invariant(spins, c) for c in channels])
                oriented = basis.copy()
                for axis, (other, size) in enumerate(zip(legs, dims, strict=True), 1):
                    if a > other:
                        oriented = np.flip(oriented, axis=axis)
                    else:
                        shape = [1] * 5
                        shape[axis] = size
                        oriented = oriented * (
                            (-1.0) ** np.arange(size - 1, -1, -1)
                        ).reshape(shape)
                oriented = oriented.transpose((0, *(np.argsort(legs) + 1)))
                if i < 2:
                    tensors.append(oriented)
                    continue
                rays = [
                    p.d.coherent(p.base.spinor(n[a, b]), j)
                    for b, j in zip(legs, spins, strict=True)
                ]
                coeff = np.einsum("iabcd,a,b,c,d->i", basis, *rays)
                packs[i] = p.packet(i, r, t, n)
                np.testing.assert_allclose(
                    packs[i][np.array(channels, dtype=int)], coeff, atol=1e-13
                )
                tensors.append(np.einsum("i,iabcd->abcd", coeff, oriented))
            ref = np.array(
                [
                    [rc.contract_k5_tensors(*tensors[2:], x, y) for y in tensors[1]]
                    for x in tensors[0]
                ]
            )
            val = sum(
                p.d.column(1, 1, 1, x, 2, 2) * q
                for x, q in enumerate(p.chain(1, k, h, packs))
            )
            self.assertGreater(np.linalg.norm(ref), 1e-6)
            np.testing.assert_allclose(val, ref, rtol=0, atol=1e-13)

    def test_glued_basis_change(self):
        for s in range(4):
            left = np.stack(
                [invariant((1, 1, s, 1), i).transpose(2, 0, 3, 1) for i in range(3)]
            )
            right = np.stack([invariant((s, 1, 1, 1), i) for i in range(3)])
            ref = np.einsum("iabcd,jabcd->ij", right, left)
            np.testing.assert_allclose(p.alignment(1, s), ref, atol=1e-13)

    def test_boundary_mixed_derivative(self):
        b = p.base
        edges = b.lengths(p.d.SHAPES["B"])
        vs = [b.solve_vertex(c, edges) for c in b.CELLS]
        _, _, mixed, _ = b.variations(vs, rim_shift=p.SHIFT)
        direction = np.random.default_rng(124).normal(size=b.NVAR)
        for v, (n, _, groups, _) in enumerate(vs):

            def log_shift(t, v=v, n=n, groups=groups):
                value = 0j
                for ch, weight in enumerate((3, 1)):
                    start = 24 * v + 12 * ch
                    rotations = [np.eye(2)] + [
                        expm(t * np.einsum("i,ijk->jk", vec, b.TAU))
                        for vec in direction[start : start + 12].reshape(4, 3)
                    ]
                    for a, c, sign in [(0, 1, 1), (1, 2, 1), (0, 2, -1)]:
                        spinors = [
                            groups[ch, i] @ rotations[i] @ b.spinor(n[i, h])
                            for i, h in ((a, c), (c, a))
                        ]
                        value += (
                            sign * weight * np.log(np.linalg.det(np.array(spinors)))
                        )
                return value

            h = 1e-6
            self.assertLess(
                abs(
                    (log_shift(h) - log_shift(-h)) / (2 * h)
                    - direction @ mixed[:, 1 + v]
                ),
                1e-8,
            )

    def test_synthetic_orientation_and_dual_windows(self):
        n = p.offsets(28)
        w = np.exp(-0.1 * n * n - 0.7j * n)
        a = np.exp(2j * np.pi * 5 * n / len(n))
        b = np.exp(-2j * np.pi * 2 * n / len(n))
        np.testing.assert_allclose(p.bands(a, b, w, len(n)), [1, 0, 0, 0], atol=1e-12)
        angles = np.array([2 * np.pi * 3 / len(n)] * 2)
        windows = p.band_windows(angles, np.stack([w, w], axis=1), 1)
        for i, f in enumerate((3, -3, 6, -6)):
            signal = np.exp(2j * np.pi * f * n / len(n))
            np.testing.assert_allclose(
                windows[0] @ signal, np.eye(4)[i] * (w @ signal), atol=1e-12
            )

    def test_ledger(self):
        saved = json.loads(p.LEDGER.read_text())
        self.assertEqual(set(saved), set(map(str, p.d.SPINS)))
        for j in p.d.SPINS:
            row = saved[str(j)]
            self.assertEqual(row["radius"], max(p.offsets(j)))
            for vertex in row["vertex"].values():
                for key in ("shares", "reverse_shares", "padded_shares"):
                    self.assertAlmostEqual(sum(vertex[key]), 1)
                self.assertEqual(np.argmax(vertex["reverse_shares"]), 1)
                self.assertEqual(np.argmax(vertex["shares"]), 0)
            for name, r in row["shapes"].items():
                z = np.array([complex(*pair) for pair in r["ratios"]])
                self.assertEqual(len(z), 3 * j // 4 + 1)
                self.assertAlmostEqual(z[j // 4], 1)
                self.assertAlmostEqual(p.coherence(z), r["selected"])
                self.assertAlmostEqual(
                    r["step"],
                    2 * p.base.regge(p.base.lengths(p.d.SHAPES[name]))[1][p.base.HINGE],
                )
                if j == 112:
                    self.assertGreater(
                        min(r["glued_shares"] + r["padded_glued_shares"]), 0.98
                    )
                    for step in (-1, 1):
                        self.assertLess(
                            abs(
                                np.angle(
                                    z[j // 4 + step] * np.exp(-1j * step * r["step"])
                                )
                            ),
                            0.06,
                        )

    def test_smallest_scale(self):
        ref = json.loads(p.LEDGER.read_text())["28"]
        p.verify(ref, p.analyze(28, p.sectors(28)))
        with self.assertRaises(ValueError):
            p.analyze(28, [])
