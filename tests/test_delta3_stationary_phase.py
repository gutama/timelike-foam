"""Checks on the one-face Euclidean EPRL benchmark."""

import copy
import json
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from examples import delta3_stationary_phase as foam


def displaced_action(vertices, direction, t, shift):
    """Independent nonlinear replay in shared spinor and right-exponential coordinates.

    Use differences of logarithms on a local branch. Boundary phases stay fixed.
    """
    base = foam.shared_charts(vertices)
    moved = {}
    for (rim, opposite), z in base.items():
        i = 72 + (rim - 3) * 8 + 2 * min(opposite, 3)
        u, v = t * direction[i : i + 2]
        moved[rim, opposite] = foam.unit(z + (u + 1j * v) * foam.dual(z))
    total = 0j
    for s, (cell, (n, faces, groups, _)) in enumerate(
        zip(foam.CELLS, vertices, strict=True)
    ):
        for chirality, g in enumerate(groups):
            start = 24 * s + 12 * chirality
            twists = direction[start : start + 12].reshape((4, 3))
            transforms = [np.eye(2)] + [
                expm(t * np.einsum("a,aij->ij", x, foam.TAU)) for x in twists
            ]

            def leg(a, b, displaced, cell=cell, n=n, g=g, transforms=transforms):
                frame = moved if displaced else base
                if a == 4:
                    z = frame[cell[3], cell[b]]
                elif a == 3:
                    z = foam.dual(frame[cell[4], cell[b]])
                else:
                    z = foam.spinor(n[a, b])
                return g[a] @ (transforms[a] @ z if displaced else z)

            for (a, b), (face, area, _) in zip(foam.PAIRS, faces, strict=True):
                old, new = [
                    np.linalg.det(np.stack([leg(a, b, x), leg(b, a, x)]))
                    for x in (False, True)
                ]
                ratio = area * 4 / np.sqrt(3) + (shift if face == foam.HINGE else 0.0)
                total += ratio * (1.5 if chirality == 0 else 0.5) * np.log(new / old)
    return total


class Delta3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = foam.benchmark()

    def test_topology_and_common_spin_data(self):
        c = foam.COMPLEX
        self.assertEqual(c.interior_triangles, (foam.HINGE,))
        self.assertEqual(c.interior_edges, ())
        self.assertEqual(set(c.hinge_cycles[foam.HINGE]), {0, 1, 2})
        self.assertEqual(len(c.interior_tetrahedra), 3)
        self.assertEqual(len(c.boundary_triangles), 18)
        self.assertEqual(len(c.boundary_tetrahedra), 9)
        for sample in self.result["same_spins"]:
            areas, _ = foam.regge(foam.lengths(sample["rim"]))
            for f, area in areas.items():
                expected = 32 if f[1] >= 3 else 28
                self.assertAlmostEqual(28 * area / areas[foam.HINGE], expected)
            analytic = 2 * np.pi - sum(np.arccos(1 - 0.75 * d) for d in sample["rim"])
            self.assertAlmostEqual(sample["deficit"], analytic)
        for d in (0, 8 / 3, np.nan):
            with self.assertRaises(ValueError):
                foam.lengths([1, 1, d])

    def test_stationary_branch_and_independent_spin_variation(self):
        flat = self.result["flat_continuous"]
        self.assertFalse(flat["quantized"])
        self.assertLess(flat["spin_step_defect"], 1e-10)
        curved = self.result["same_spins"] + self.result["near_flat_quantized"]
        for row in curved:
            self.assertTrue(row["quantized"])
            self.assertLess(row["product_error"], 1e-9)
            self.assertGreater(row["spin_step_defect"], 1e-3)
        for row in [flat, *curved]:
            for k in (
                "gradient_max",
                "max_face_error",
                "gauge_null_max",
                "mixed_gauge_error",
                "conjugacy_error",
                "magnitude_error",
                "step_error",
            ):
                self.assertLess(row[k], 1e-10, k)
            self.assertLess(row["real_hessian_max"], -0.01)
            self.assertGreater(row["reduced_min_singular"], 0.01)
            self.assertLess(row["schur"][0], 0)
            self.assertAlmostEqual(row["phase"], row["regge"], places=10)
            self.assertAlmostEqual(row["bulk_phase"], row["deficit"] / 2, places=10)
        self.assertGreater(self.result["same_spins"][0]["deficit"], 0)
        self.assertLess(self.result["same_spins"][1]["deficit"], 0)
        self.assertGreater(abs(self.result["delta_phase"]), 0.09)
        self.assertAlmostEqual(
            self.result["delta_phase"], self.result["delta_regge"], places=10
        )

    def test_glued_product_with_unadjusted_internal_face_and_reverse_branch(self):
        # Replay with actual shared spinors, arbitrary phase on each internal ray,
        # and just one intrinsic phase adjustment per OPEN face.
        for row in self.result["same_spins"]:
            edges = foam.lengths(row["rim"])
            vertices = [foam.solve_vertex(cell, edges) for cell in foam.CELLS]
            rays = foam.shared_charts(vertices)
            for key in rays:
                rays[key] *= np.exp(1j * (0.4 * key[0] - 0.71 * key[1]))
            products = np.ones(2, complex)
            boundary = dict.fromkeys(foam.COMPLEX.boundary_triangles, 1 + 0j)
            for cell, (n, faces, groups, _) in zip(foam.CELLS, vertices, strict=True):
                for (a, b), (f, _, intrinsic) in zip(foam.PAIRS, faces, strict=True):
                    # a<b, so only b can be 4 and only a=3,b=4 is internal.
                    x = (
                        foam.dual(rays[cell[4], cell[b]])
                        if a == 3
                        else foam.spinor(n[a, b])
                    )
                    if b == 4:
                        y = rays[cell[3], cell[a]]
                    elif b == 3:
                        y = foam.dual(rays[cell[4], cell[a]])
                    else:
                        y = foam.spinor(n[b, a])
                    if f != foam.HINGE:
                        boundary[f] *= np.vdot(foam.dual(x), intrinsic @ y)
                    j = 32 if f[1] >= 3 else 28
                    plus, minus = [
                        np.vdot(foam.dual(g[a] @ x), g[b] @ y) for g in groups
                    ]
                    products[0] *= plus ** (3 * j // 2) * minus ** (j // 2)
                    products[1] *= minus ** (3 * j // 2) * plus ** (j // 2)
            for f, z in boundary.items():
                products *= z.conjugate() ** (64 if f[1] >= 3 else 56)
            target = np.exp(1j * 28 * row["regge"])
            np.testing.assert_allclose(
                products, [target, target.conjugate()], rtol=0, atol=1e-10
            )

    def test_closed_but_shape_incompatible(self):
        control = self.result["shape_mismatch"]
        self.assertLess(control["closure"], 1e-12)
        self.assertIn("got 0", control["rejection"])

    def test_response_and_ledger(self):
        rows = self.result["response"]
        errors = [abs(row["phase"] - row["schlafli"]) for row in rows]
        self.assertLess(errors[-1], 6e-9)
        self.assertGreater(errors[0] / errors[-1], 14)
        for row in rows:
            self.assertAlmostEqual(row["phase"], row["regge"], places=9)
        ref = json.loads(Path(foam.__file__).with_suffix(".json").read_text())
        foam.verify(ref, self.result)
        ref["same_spins"][0]["deficit"] = 0.0
        with self.assertRaises(ValueError):
            foam.verify(ref, self.result)
        # A residual that loses precision must fail, even below atol.
        ref = json.loads(Path(foam.__file__).with_suffix(".json").read_text())
        for path in (("same_spins", 0, "gradient_max"), ("flat_continuous", "deficit")):
            bad = copy.deepcopy(self.result)
            *parents, leaf = path
            node = bad
            for key in parents:
                node = node[key]
            node[leaf] = 5e-10
            with self.assertRaises(ValueError):
                foam.verify(ref, bad)

    def test_hessian_and_spin_coupling_against_finite_displacements(self):
        edges = foam.lengths(self.result["same_spins"][0]["rim"])
        vertices = [foam.solve_vertex(cell, edges) for cell in foam.CELLS]
        grad, hess, mixed, _ = foam.variations(vertices)
        rng = np.random.default_rng(209)
        h = 3e-4
        for _ in range(3):
            direction = foam.unit(rng.normal(size=96))
            for shift in (0.0, 0.1):
                plus, minus = [
                    displaced_action(vertices, direction, t, shift) for t in (h, -h)
                ]
                self.assertLess(
                    abs((plus - minus) / (2 * h) - direction @ (grad + shift * mixed)),
                    1e-7,
                )
                if not shift:
                    self.assertLess(
                        abs((plus + minus) / h**2 - direction @ hess @ direction), 1e-6
                    )
