import unittest
from itertools import product

import numpy as np

from timelike_foam.closure_invariants import (
    closure_invariant_space,
    compact_coupling_count,
    face_monomials,
    face_spin_carrier,
    kappa_rescaling,
    normal_contracted_invariants,
    null_limit,
    rescaled_invariant_space,
    schrodinger_matrix,
    subspace_residual,
    wick_map,
)
from timelike_foam.conventions import EvidenceTier
from timelike_foam.spacetime_tetrahedron import TetrahedronFourFaceCW

KAPPAS = (1.0, 0.3, -0.3, -1.0)
SPINS = ((1, 1, 1, 1), (1, 1, 2, 2), (2, 2, 2, 2), (1, 2, 2, 3), (0, 1, 1, 1), (1, 1, 1, 2))


def _polynomial(coefficients, spins):
    """Tensor-monomial vector from {(per-face exponent tuples): coefficient}."""

    basis = list(product(*(face_monomials(spin) for spin in spins)))
    index = {monomial: position for position, monomial in enumerate(basis)}
    vector = np.zeros(len(basis), dtype=complex)
    for monomial, value in coefficients.items():
        vector[index[monomial]] += value
    return vector


def _linear_forms(spins):
    """Unit exponent tuples for degree-1 faces: x_a on face f."""

    return [tuple(1 if axis == a else 0 for axis in range(3)) for a in range(3)]


def _pairing_product(kappa, pairs):
    """B_kappa(x^f, x^g) B_kappa(x^h, x^k) on four degree-1 faces."""

    weights = (1.0, kappa, kappa)
    units = _linear_forms(None)
    coefficients = {}
    (f, g), (h, k) = pairs
    for a in range(3):
        for b in range(3):
            monomial = [None] * 4
            monomial[f] = monomial[g] = units[a]
            monomial[h] = monomial[k] = units[b]
            key = tuple(monomial)
            coefficients[key] = coefficients.get(key, 0.0) + weights[a] * weights[b]
    return _polynomial(coefficients, (1, 1, 1, 1))


def _determinant_times_normal(faces, normal_face):
    """det(x^f, x^g, x^h) x_0^(normal_face) on four degree-1 faces."""

    units = _linear_forms(None)
    coefficients = {}
    for perm, sign in (((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1), ((0, 2, 1), -1), ((2, 1, 0), -1), ((1, 0, 2), -1)):
        monomial = [None] * 4
        for face, axis in zip(faces, perm, strict=True):
            monomial[face] = units[axis]
        monomial[normal_face] = units[0]
        coefficients[tuple(monomial)] = coefficients.get(tuple(monomial), 0.0) + sign
    return _polynomial(coefficients, (1, 1, 1, 1))


class SchrodingerRepresentationTests(unittest.TestCase):
    def test_representation_is_a_homomorphism_on_g_kappa(self):
        degrees = {0: 2, 1: 1, 2: 1, 3: 0}
        for kappa in (1.0, 0.0, -0.7):
            four_face = TetrahedronFourFaceCW.create(kappa)
            g1, g2, g3 = (schrodinger_matrix(g, degrees) for g in four_face.total_closure)
            self.assertLess(np.linalg.norm(g3 @ g1 - g1 @ g3 - 1j * g2), 1e-12)
            self.assertLess(np.linalg.norm(g3 @ g2 - g2 @ g3 + 1j * g1), 1e-12)
            self.assertLess(np.linalg.norm(g1 @ g2 - g2 @ g1 - 1j * kappa * g3), 1e-12)
            # The total closure is the sum of the per-face representations.
            per_face = [
                [schrodinger_matrix(gen, {face: degrees[face]}) for gen in four_face.face_generators[face]]
                for face in range(4)
            ]
            dims = [len(face_monomials(degrees[face])) for face in range(4)]
            for axis, total in enumerate((g1, g2, g3)):
                summed = 0
                for face in range(4):
                    factors = [np.eye(dim) for dim in dims]
                    factors[face] = per_face[face][axis]
                    term = factors[0]
                    for factor in factors[1:]:
                        term = np.kron(term, factor)
                    summed = summed + term
                self.assertLess(np.linalg.norm(total - summed), 1e-12)

    def test_face_area_form_is_invariant(self):
        for kappa in (1.0, 0.0, -1.0, 0.4):
            four_face = TetrahedronFourFaceCW.create(kappa)
            area_form = _polynomial({((2, 0, 0),): 1.0, ((0, 2, 0),): kappa, ((0, 0, 2),): kappa}, (2,))
            for generator in four_face.face_generators[0]:
                self.assertLess(np.linalg.norm(schrodinger_matrix(generator, {0: 2}) @ area_form), 1e-14)

    def test_rejects_foreign_faces_and_degree_changes(self):
        four_face = TetrahedronFourFaceCW.create(1.0)
        with self.assertRaises(ValueError):
            schrodinger_matrix(four_face.face_generators[1][0], {0: 1})
        q = four_face.algebra.generator("q0_0")
        with self.assertRaises(ValueError):
            schrodinger_matrix(q, {0: 1})


class FaceCarrierTests(unittest.TestCase):
    def test_spin_carriers_have_constant_dimension_and_kappa_casimir(self):
        for kappa in (1.0, 0.3, 0.0, -0.3, -1.0):
            for spin in range(4):
                carrier = face_spin_carrier(kappa, spin)
                self.assertEqual(carrier.dimension, 2 * spin + 1)
                self.assertEqual(carrier.weights, tuple(range(-spin, spin + 1)))
                self.assertLess(carrier.invariance_residual, 1e-13)
                if kappa != 0.0:
                    self.assertLess(
                        np.linalg.norm(carrier.casimir - carrier.casimir_value * np.eye(carrier.dimension)), 1e-12
                    )
                else:
                    self.assertLess(np.linalg.norm(np.linalg.matrix_power(carrier.casimir, 2 * spin + 1)), 1e-12)
                self.assertIs(carrier.evidence, EvidenceTier.EXACT)
        with self.assertRaises(ValueError):
            face_spin_carrier(1.0, 1, four_face=TetrahedronFourFaceCW.create(0.5))


class InvariantSpaceTests(unittest.TestCase):
    def test_nonnull_dimensions_match_so3_coupling(self):
        for spins in SPINS:
            for kappa in KAPPAS:
                space = closure_invariant_space(kappa, spins)
                self.assertEqual(space.dimension, compact_coupling_count(spins))
                self.assertEqual(space.dimension, space.compact_dimension)
                self.assertLess(space.constraint_residual, 1e-12)
        self.assertEqual(compact_coupling_count((3, 3, 3, 3)), 7)
        self.assertEqual(closure_invariant_space(-1.0, (3, 3, 3, 3)).dimension, 7)

    def test_null_dimensions_jump(self):
        expected = {(1, 1, 1, 1): 6, (2, 2, 2, 2): 12, (3, 3, 3, 3): 18, (0, 1, 1, 1): 2, (1, 1, 1, 2): 6}
        for spins, dimension in expected.items():
            space = closure_invariant_space(0.0, spins)
            self.assertEqual(space.dimension, dimension)
            self.assertLess(space.constraint_residual, 1e-12)
        # A single face is invariant only at spin 0 off the null case, but always at kappa = 0.
        self.assertEqual(closure_invariant_space(1.0, (2,)).dimension, 0)
        self.assertEqual(closure_invariant_space(0.0, (2,)).dimension, 1)

    def test_classical_invariants_span_the_spin_one_space(self):
        pairings = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
        for kappa in KAPPAS:
            classical = np.array([_pairing_product(kappa, pair) for pair in pairings]).T
            space = closure_invariant_space(kappa, (1, 1, 1, 1)).monomial_basis
            self.assertLess(subspace_residual(classical, space), 1e-12)
            self.assertLess(subspace_residual(space, classical), 1e-12)
        # At kappa = 0 the determinant contracted with the null normal x_0 is invariant.
        null = closure_invariant_space(0.0, (1, 1, 1, 1)).monomial_basis
        for normal_face in range(4):
            faces = tuple(face for face in range(4) if face != normal_face)
            self.assertLess(subspace_residual(_determinant_times_normal(faces, normal_face)[:, None], null), 1e-12)
            off_null = closure_invariant_space(1.0, (1, 1, 1, 1)).monomial_basis
            self.assertGreater(subspace_residual(_determinant_times_normal(faces, normal_face)[:, None], off_null), 0.5)


class OneFamilyTests(unittest.TestCase):
    def test_every_nonnull_space_is_the_rescaled_compact_space(self):
        for spins in SPINS:
            for kappa in (0.3, 2.0, -0.3, -1.0):
                direct = closure_invariant_space(kappa, spins).monomial_basis
                rescaled = rescaled_invariant_space(spins, kappa)
                self.assertLess(subspace_residual(rescaled, direct), 1e-12)
                self.assertLess(subspace_residual(direct, rescaled), 1e-12)
        with self.assertRaises(ValueError):
            kappa_rescaling((1, 1), 0.0)

    def test_wick_map_exchanges_spacelike_and_timelike_invariants(self):
        for spins in SPINS:
            for kappa in (1.0, 0.3):
                wick = wick_map(spins)[:, None]
                plus = closure_invariant_space(kappa, spins).monomial_basis
                minus = closure_invariant_space(-kappa, spins).monomial_basis
                self.assertLess(subspace_residual(wick * plus, minus), 1e-12)
                self.assertLess(subspace_residual(minus, wick * plus), 1e-12)

    def test_null_limit_is_reached_from_both_sides_inside_the_null_space(self):
        for spins in ((1, 1, 1, 1), (2, 2, 2, 2), (1, 2, 2, 3), (1, 1, 1, 2)):
            report = null_limit(spins)
            self.assertEqual(report.generic_dimension, compact_coupling_count(spins))
            self.assertEqual(report.limit_basis.shape[1], report.generic_dimension)
            self.assertLess(report.limit_in_null_residual, 1e-12)
            self.assertLess(report.limit_wick_residual, 1e-12)
            self.assertGreater(report.null_excess, 0)
            distances = dict(report.convergence)
            for sign in (1.0, -1.0):
                self.assertLess(distances[sign * 1e-3], 2e-2)
                ratio = distances[sign * 1e-3] / distances[sign * 1e-2]
                self.assertAlmostEqual(ratio, 0.1, delta=0.02)  # O(kappa) approach
            self.assertLess(subspace_residual(normal_contracted_invariants(spins), closure_invariant_space(0.0, spins).monomial_basis), 1e-12)

    def test_null_space_decomposition_counts(self):
        spin_one = null_limit((1, 1, 1, 1))
        self.assertEqual((spin_one.null_dimension, spin_one.normal_contracted_rank), (6, 4))
        self.assertEqual(spin_one.unexplained_null_dimension, 0)  # limit + normal-contracted = Inv_0
        spin_two = null_limit((2, 2, 2, 2))
        self.assertEqual((spin_two.null_dimension, spin_two.limit_plus_normal_rank), (12, 8))
        self.assertEqual(spin_two.unexplained_null_dimension, 4)


if __name__ == "__main__":
    unittest.main()
