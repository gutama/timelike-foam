import unittest
from fractions import Fraction
from itertools import product

import numpy as np

from timelike_foam.clifford_weyl import CliffordWeylAlgebra, OrthosymplecticData
from timelike_foam.closure_invariants import (
    closure_invariant_space,
    compact_coupling_count,
    face_monomials,
    face_spin_carrier,
    kappa_rescaling,
    normal_contracted_invariants,
    null_chiral_invariant_space,
    null_limit,
    orthonormal_span,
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
    def test_degree_preservation_after_full_operator_cancellation(self):
        # q0_0 * (sum_a q0_a p0_a + i) is zero on all linear polynomials,
        # although its individual PBW words raise the degree.
        algebra = TetrahedronFourFaceCW.create(1.0).algebra
        q = [algebra.generator(f"q0_{a}") for a in range(3)]
        p = [algebra.generator(f"p0_{a}") for a in range(3)]
        euler = sum((q[a] * p[a] for a in range(3)), algebra.zero())
        operator = q[0] * (euler + 1j)
        np.testing.assert_array_equal(schrodinger_matrix(operator, {0: 1}), np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            schrodinger_matrix(operator, {0: 2})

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

    def test_rejects_foreign_faces_degree_changes_and_noncanonical_forms(self):
        four_face = TetrahedronFourFaceCW.create(1.0)
        with self.assertRaises(ValueError):
            schrodinger_matrix(four_face.face_generators[1][0], {0: 1})
        q = four_face.algebra.generator("q0_0")
        with self.assertRaises(ValueError):
            schrodinger_matrix(q, {0: 1})
        # Non-unit symplectic form (hbar = 2) must be rejected instead of silently failing homomorphism
        data_h2 = OrthosymplecticData.from_blocks(
            boson_names=("q0_0", "p0_0", "q0_1", "p0_1", "q0_2", "p0_2"),
            symplectic=2.0 * np.kron(np.eye(3), np.array([[0.0, 1.0], [-1.0, 0.0]])),
        )
        alg_h2 = CliffordWeylAlgebra(data_h2)
        with self.assertRaises(ValueError):
            schrodinger_matrix(alg_h2.generator("q0_0") * alg_h2.generator("p0_1"), {0: 1})


class FaceCarrierTests(unittest.TestCase):
    def test_analytic_carriers_distinguish_exactly_null_and_nearly_null(self):
        for kappa in (1e-20, -1e-20, 1e20, -1e20):
            for spin in (1, 2, 3, 4):
                carrier = face_spin_carrier(kappa, spin)
                expected = carrier.casimir_value * np.eye(carrier.dimension)
                self.assertLess(np.linalg.norm((carrier.casimir - expected) / abs(carrier.casimir_value)), 1e-12)
                self.assertLess(carrier.invariance_residual, 1e-12)
        with self.assertRaises(ValueError):
            face_spin_carrier(1e-16, 1, four_face=TetrahedronFourFaceCW.create(0.0))

    def test_spin_carriers_have_constant_dimension_and_kappa_casimir(self):
        for kappa in (1.0, 0.3, 0.0, -0.3, -1.0):
            for spin in range(4):
                carrier = face_spin_carrier(kappa, spin)
                self.assertEqual(carrier.dimension, 2 * spin + 1)
                self.assertEqual(carrier.weights, tuple(range(-spin, spin + 1)))
                self.assertLess(carrier.invariance_residual, 1e-13)
                # Casimir L_1^2 + L_2^2 + kappa L_3^2 == kappa l (l + 1) I for every kappa, including 0
                self.assertLess(
                    np.linalg.norm(carrier.casimir - carrier.casimir_value * np.eye(carrier.dimension)), 1e-12
                )
                if kappa == 0.0:
                    # L_1, L_2 themselves are nilpotent on V_l(0)
                    for gen in carrier.generators[:2]:
                        self.assertLess(np.linalg.norm(np.linalg.matrix_power(gen, 2 * spin + 1)), 1e-12)
                self.assertIs(carrier.evidence, EvidenceTier.EXACT)
        # Large-|kappa| carriers stay well-conditioned via rescaling from sgn(kappa)
        for kappa, bound in ((1e8, 1e-10), (-1e8, 1e-10), (1e12, 1e-8), (-1e12, 1e-8)):
            for spin in (2, 3):
                carrier = face_spin_carrier(kappa, spin)
                rel_cas = float(
                    np.linalg.norm(carrier.casimir - carrier.casimir_value * np.eye(carrier.dimension))
                ) / abs(carrier.casimir_value)
                self.assertLess(carrier.invariance_residual, bound)
                self.assertLess(rel_cas, bound)
        with self.assertRaises(ValueError):
            face_spin_carrier(1.0, 1, four_face=TetrahedronFourFaceCW.create(0.5))
        for bad_face in (-1, 4):
            with self.assertRaises(ValueError):
                face_spin_carrier(1.0, 1, face=bad_face)
        with self.assertRaises(ValueError):
            face_spin_carrier(float("nan"), 1)


class InvariantSpaceTests(unittest.TestCase):
    def test_public_nonnull_kernel_preserves_rank_at_extreme_scales(self):
        for spins in ((1, 1, 1, 1), (2, 2, 2, 2), (1, 1, 1, 2), (1, 2, 2, 3)):
            expected = compact_coupling_count(spins)
            for kappa in (1e-20, -1e-20, 1e-12, -1e-12, 1e12, -1e12, 1e20, -1e20):
                space = closure_invariant_space(kappa, spins)
                self.assertEqual(space.dimension, expected)
                self.assertEqual(space.solver, "compact-transport")
                self.assertLess(space.relative_constraint_residual, 1e-12)
                self.assertEqual(orthonormal_span(space.monomial_basis).shape[1], expected)
        # Independent ambient PBW action and Cartesian pairings, not just
        # the internal carrier-basis residual, even near the null endpoint.
        pairings = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
        for kappa in (1e-12, -1e-12, 1e12, -1e12, 0.3, -0.7):
            space = closure_invariant_space(kappa, (1, 1, 1, 1))
            four_face = TetrahedronFourFaceCW.create(kappa)
            for gen in four_face.total_closure:
                matrix = schrodinger_matrix(gen, {f: 1 for f in range(4)})
                self.assertLess(np.linalg.norm((matrix / max(1.0, np.linalg.norm(matrix))) @ space.monomial_basis), 1e-12)
            # At extreme scales the raw pairing columns themselves can be
            # ill-conditioned; compare to the transported compact span instead.
            if 0.1 < abs(kappa) < 1.0:
                classical = np.column_stack([_pairing_product(kappa, pair) for pair in pairings])
                self.assertLess(subspace_residual(space.monomial_basis, classical), 1e-12)

    def test_sparse_exact_null_kernel_certificates_and_higher_spin(self):
        for spin in range(1, 8):
            exact = null_chiral_invariant_space((spin,) * 4)
            # Verified finite range; not a theorem for arbitrary l.
            self.assertEqual(exact.dimension, 6 * spin)
            self.assertEqual(exact.constraint_rank + exact.dimension, len(exact.weights))
            self.assertLessEqual(exact.constraint_nnz, 4 * len(exact.weights))
            for vector in exact.vectors:
                # Check the two chiral actions directly on each sparse vector
                # without using the solver's internal row builder.
                translated = {}
                for index, coefficient in vector:
                    weight = exact.weights[index]
                    self.assertEqual(sum(weight), 0)
                    self.assertIsInstance(coefficient, Fraction)
                    for face, m in enumerate(weight):
                        if m:
                            direction = 1 if m < 0 else -1
                            target = (*weight[:face], m + direction, *weight[face + 1:])
                            translated[target] = translated.get(target, Fraction(0)) + abs(m) * coefficient
                self.assertTrue(all(value == 0 for value in translated.values()))
        for spins in ((0,), (1, 1), (2, 2), (1, 1, 0, 0)):
            self.assertEqual(null_chiral_invariant_space(spins).dimension, compact_coupling_count(spins))
            self.assertEqual(null_limit(spins).null_excess, 0)
        # Former full Kronecker intermediate would be >5 GB for spin 4;
        # the actual Cartesian output is about 19 MB.
        space = closure_invariant_space(0.0, (4, 4, 4, 4))
        self.assertEqual(space.solver, "exact-null-chiral")
        self.assertEqual(space.monomial_basis.shape, (50625, 24))
        self.assertLess(space.relative_constraint_residual, 1e-12)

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
            compact = closure_invariant_space(1.0, spins).monomial_basis
            for kappa in (0.3, 2.0, -0.3, -1.0):
                direct = closure_invariant_space(kappa, spins).monomial_basis
                rescaled = rescaled_invariant_space(spins, kappa, compact_basis=compact)
                self.assertLess(subspace_residual(rescaled, direct), 1e-12)
                self.assertLess(subspace_residual(direct, rescaled), 1e-12)
        with self.assertRaises(ValueError):
            kappa_rescaling((1, 1), 0.0)

    def test_rescaled_invariant_space_preserves_rank_at_extreme_kappa(self):
        for spins in ((0, 1, 1, 1), (1, 1, 1, 1), (2, 2, 2, 2)):
            compact = closure_invariant_space(1.0, spins).monomial_basis
            want = compact_coupling_count(spins)
            for kappa in (1e-12, -1e-12, 1e-6, 1e6, 1e12, -1e12, 1e22):
                rescaled = rescaled_invariant_space(spins, kappa, compact_basis=compact)
                self.assertEqual(rescaled.shape[1], want)
        # Direct constraint check G_a |Psi> = 0 at extreme kappa for spin 1
        compact_one = closure_invariant_space(1.0, (1, 1, 1, 1)).monomial_basis
        for kappa in (1e-20, -1e-20, 1e20, -1e20):
            rescaled = rescaled_invariant_space((1, 1, 1, 1), kappa, compact_basis=compact_one)
            four_face = TetrahedronFourFaceCW.create(kappa)
            for gen in four_face.total_closure:
                mat = schrodinger_matrix(gen, {0: 1, 1: 1, 2: 1, 3: 1})
                self.assertLess(np.linalg.norm(mat @ rescaled) / max(1.0, float(np.linalg.norm(mat))), 1e-12)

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

    def test_null_space_decomposition_counts_and_chiral_spin_two_invariants(self):
        spin_one = null_limit((1, 1, 1, 1))
        self.assertEqual((spin_one.null_dimension, spin_one.normal_contracted_rank), (6, 4))
        self.assertEqual(spin_one.unexplained_null_dimension, 0)  # limit + normal-contracted = Inv_0

        # Single-face null invariant is x_0^l itself
        single = null_limit((1,))
        self.assertEqual((single.null_dimension, single.normal_contracted_rank, single.unexplained_null_dimension), (1, 1, 0))

        spin_two = null_limit((2, 2, 2, 2))
        self.assertEqual((spin_two.null_dimension, spin_two.limit_plus_normal_rank), (12, 8))
        self.assertEqual(spin_two.unexplained_null_dimension, 4)

        # The 6 chiral two-pair ISO(2) invariants (z_a x0_b - x0_a z_b)^2 (zbar_c x0_d - x0_c zbar_d)^2
        # complete limit + normal-contracted to span all 12 dimensions of Inv_0(2, 2, 2, 2).
        def z_pow(power: int, conj: bool) -> dict[tuple[int, int, int], complex]:
            sign = -1j if conj else 1j
            if power == 0:
                return {(2, 0, 0): 1.0 + 0.0j}
            if power == 1:
                return {(1, 1, 0): 1.0 + 0.0j, (1, 0, 1): sign}
            return {(0, 2, 0): 1.0 + 0.0j, (0, 1, 1): 2.0 * sign, (0, 0, 2): -1.0 + 0.0j}

        def chiral_pair(a: int, b: int, c: int, d: int) -> np.ndarray:
            coeffs: dict[tuple[tuple[int, int, int], ...], complex] = {}
            terms = ((1.0, 2, 0), (-2.0, 1, 1), (1.0, 0, 2))
            for c1, ka, kb in terms:
                for c2, kc, kd in terms:
                    for ma, va in z_pow(ka, False).items():
                        for mb, vb in z_pow(kb, False).items():
                            for mc, vc in z_pow(kc, True).items():
                                for md, vd in z_pow(kd, True).items():
                                    monomial: list[tuple[int, int, int]] = [(0, 0, 0)] * 4
                                    monomial[a], monomial[b], monomial[c], monomial[d] = ma, mb, mc, md
                                    key = tuple(monomial)
                                    coeffs[key] = coeffs.get(key, 0.0j) + c1 * c2 * va * vb * vc * vd
            return _polynomial(coeffs, (2, 2, 2, 2))

        chiral = np.column_stack(
            [
                chiral_pair(0, 1, 2, 3),
                chiral_pair(2, 3, 0, 1),
                chiral_pair(0, 2, 1, 3),
                chiral_pair(1, 3, 0, 2),
                chiral_pair(0, 3, 1, 2),
                chiral_pair(1, 2, 0, 3),
            ]
        )
        null_two = closure_invariant_space(0.0, (2, 2, 2, 2)).monomial_basis
        self.assertLess(subspace_residual(chiral, null_two), 1e-12)
        combined = np.hstack([spin_two.limit_basis, normal_contracted_invariants((2, 2, 2, 2)), chiral])
        self.assertEqual(orthonormal_span(combined).shape[1], spin_two.null_dimension)

    def test_linear_algebra_scale_invariance_and_input_validation(self):
        # Scale-invariant orthonormal_span and subspace_residual
        e0_small = np.array([[1e-12], [0.0]], dtype=complex)
        e0 = np.array([[1.0], [0.0]], dtype=complex)
        e1 = np.array([[0.0], [1.0]], dtype=complex)
        self.assertAlmostEqual(subspace_residual(e0_small, e1), 1.0, places=12)
        self.assertAlmostEqual(subspace_residual(e0, e0_small), 0.0, places=12)
        self.assertEqual(orthonormal_span(np.zeros((0, 2))).shape, (0, 0))
        with self.assertRaises(ValueError):
            orthonormal_span(np.array([1.0, 0.0]))
        with self.assertRaises(ValueError):
            subspace_residual(np.eye(2), np.eye(3))

        # Negative / bool spins and invalid probe_kappas must raise
        for bad_spins in ((-1,), (-1, -1), (1, 1, 1, -1), (True, 1)):
            with self.assertRaises(ValueError):
                compact_coupling_count(bad_spins)
        for bad_probes in ((0.0,), (-1e-2,), (float("nan"),)):
            with self.assertRaises(ValueError):
                null_limit((1, 1, 1, 1), probe_kappas=bad_probes)

    def test_all_public_spin_and_tolerance_validators(self):
        functions = (
            compact_coupling_count, null_chiral_invariant_space,
            lambda spins: closure_invariant_space(1.0, spins),
            lambda spins: rescaled_invariant_space(spins, 1.0),
            null_limit, normal_contracted_invariants, wick_map,
            lambda spins: kappa_rescaling(spins, 1.0),
        )
        for bad in ((), (1.9, 1), (True, 1), (np.bool_(False),), (-0.3,), (-1,)):
            for fn in functions:
                with self.assertRaises(ValueError):
                    fn(bad)
        for bad in (True, 1.5, -1):
            with self.assertRaises(ValueError):
                face_monomials(bad)
            with self.assertRaises(ValueError):
                face_spin_carrier(1.0, bad)
        for bad in (float("nan"), float("inf"), -1.0, 0.0, 1.0):
            with self.assertRaises(ValueError):
                closure_invariant_space(1.0, (1, 1), tolerance=bad)
            with self.assertRaises(ValueError):
                orthonormal_span(np.eye(2), tolerance=bad)
        with self.assertRaises(RuntimeError):
            closure_invariant_space(1.0, (1, 1, 1, 1), tolerance=0.9)
        self.assertEqual(compact_coupling_count((np.int64(2), 2)), 1)


if __name__ == "__main__":
    unittest.main()
