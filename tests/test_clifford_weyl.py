import ast
import unittest
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from timelike_foam import clifford_weyl
from timelike_foam.clifford_weyl import (
    BargmannNullSystem,
    CliffordWeylAlgebra,
    ClKappaPlane,
    GeometryKind,
    OrthosymplecticData,
    PhaseSpaceKappa,
    classify_kappa,
    generalized_cos,
    generalized_sin,
    graded_reflection_gram,
    jordan_wigner_fermions,
    kappa_plane_matrix,
    majorana_reflection_map,
    verify_bergman_diamond,
    wick_rotation_residual,
)
from timelike_foam.conventions import EvidenceTier
from timelike_foam.curvature import dirac_fiber_metric, spin_plane_generator


class CliffordWeylCoreTests(unittest.TestCase):
    def test_algebra_module_does_not_import_the_physics_layer(self):
        tree = ast.parse(Path(clifford_weyl.__file__).read_text())
        relative = {
            node.module
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module
        }
        self.assertEqual(relative, {"conventions"})

    def test_graded_pbw_and_bergman_diamond_associativity(self):
        # Mixed bosonic + fermionic algebra, plus a degenerate (kappa=0) odd generator
        data = OrthosymplecticData.from_blocks(
            boson_names=("q", "p"),
            symplectic=np.array([[0.0, 1.0], [-1.0, 0.0]]),
            fermion_names=("c1", "c2", "c0"),
            metric=np.diag([1.0, -1.0, 0.0]),
            fermion_star=np.diag([1.0, -1.0, 1.0]),
        )
        alg = CliffordWeylAlgebra(data)
        triples = list(combinations_with_replacement(range(data.dimension), 3))
        all_triples = [(c, b, a) for a, b, c in triples]
        self.assertLess(verify_bergman_diamond(alg, all_triples), 1e-13)

        q, p, c1, c2, c0 = alg.generators
        self.assertLess((alg.graded_commutator(q, p) - 1j).norm(), 1e-14)
        self.assertLess((alg.graded_commutator(c1, c1) - 2.0).norm(), 1e-14)
        self.assertLess((alg.graded_commutator(c2, c2) + 2.0).norm(), 1e-14)
        self.assertLess((c0 * c0).norm(), 1e-14)
        self.assertLess((q * c1 - c1 * q).norm(), 1e-14)

    def test_products_are_exact_at_every_scale(self):
        # Coefficients are data, not noise: no absolute threshold may drop them.
        for hbar in (1e-34, 1e-15, 1.0, 1e8):
            data = OrthosymplecticData.from_blocks(
                boson_names=("q", "p"),
                symplectic=hbar * np.array([[0.0, 1.0], [-1.0, 0.0]]),
                fermion_names=("c",),
                metric=np.array([[hbar]]),
            )
            alg = CliffordWeylAlgebra(data)
            q, p, c = alg.generators
            commutator = alg.graded_commutator(q, p)
            self.assertEqual(set(commutator.terms), {()})
            self.assertAlmostEqual(commutator.scalar_part / (1j * hbar), 1.0, places=12)
            self.assertAlmostEqual((c * c).scalar_part / hbar, 1.0, places=12)
            # Exact cancellation still leaves the zero element.
            self.assertTrue(alg.graded_commutator(q, q).is_zero)
            self.assertTrue((q * p - p * q - 1j * hbar).is_zero)
            symbol = {(0, 1): 0.3, (0, 0, 1): -1.7, (0, 2): 2.0 + 0.5j}
            roundtrip = alg.to_symbol(alg.quantize_symbol(symbol))
            self.assertEqual(set(roundtrip), set(symbol))
            for word, value in symbol.items():
                self.assertAlmostEqual(abs(roundtrip[word] - value), 0.0, places=12)
        small = CliffordWeylAlgebra(OrthosymplecticData.canonical(boson_modes=1))
        q, p = small.generators
        tiny = small.graded_commutator(1e-8 * q, 1e-8 * p)
        self.assertAlmostEqual(tiny.scalar_part / 1e-16j, 1.0, places=12)
        plane = ClKappaPlane.create(1e-15)
        self.assertAlmostEqual((plane.e2 * plane.e2).scalar_part.real / 1e-15, 1.0, places=12)
        self.assertEqual(set((plane.e2 * np.int64(3)).terms), {(1,)})

    def test_coupled_oscillator_fermion_force_example(self):
        # Example 2.12 of ai.viXra:2611.0071:
        # H = Omega/2 (p^2 + q^2) + eps n + lam q (n - 1/2), n = f^+ f
        data = OrthosymplecticData(
            names=("q", "p", "f", "f+"),
            parities=(0, 0, 1, 1),
            form=np.array(
                [
                    [0.0, 1j, 0.0, 0.0],
                    [-1j, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                dtype=complex,
            ),
            star=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                dtype=complex,
            ),
        )
        alg = CliffordWeylAlgebra(data)
        q, p, f, fdag = alg.generators
        occ = fdag * f
        self.assertLess((occ * occ - occ).norm(), 1e-14)
        self.assertLess((alg.adjoint(occ) - occ).norm(), 1e-14)

        omega, eps, lam = 1.7, 0.4, 0.9
        ham = 0.5 * omega * (p * p + q * q) + eps * occ + lam * q * (occ - 0.5)
        q_dot = 1j * alg.graded_commutator(ham, q)
        p_dot = 1j * alg.graded_commutator(ham, p)
        n_dot = 1j * alg.graded_commutator(ham, occ)
        self.assertLess((q_dot - omega * p).norm(), 1e-13)
        self.assertLess((p_dot + omega * q + lam * (occ - 0.5)).norm(), 1e-13)
        self.assertLess(n_dot.norm(), 1e-13)

        # Symbol star-product matches operator Heisenberg derivative
        h_sym = alg.to_symbol(ham)
        p_sym = alg.to_symbol(p)
        comm_sym = alg.symbol_product(h_sym, p_sym)
        rev_sym = alg.symbol_product(p_sym, h_sym)
        diff_op = 1j * (alg.quantize_symbol(comm_sym) - alg.quantize_symbol(rev_sym))
        self.assertLess((diff_op - p_dot).norm(), 1e-13)

    def test_osp_quadratics_skewness_and_rank(self):
        # Proposition 2.13 of ai.viXra:2611.0071: dim osp(N|2m) = N(N-1)/2 + m(2m+1) + 2mN
        for n_fer, m_bos in ((2, 1), (3, 1), (2, 2)):
            alg = CliffordWeylAlgebra(OrthosymplecticData.canonical(boson_modes=m_bos, majorana_modes=n_fer))
            gens = alg.generators
            dim = alg.data.dimension
            basis_matrices = []
            for left in range(dim):
                for right in range(left, dim):
                    if left == right and alg.data.parities[left] == 1:
                        continue
                    quad = alg.quadratic(gens[left], gens[right])
                    mat, skew_res = alg.osp_derivation_matrix(quad)
                    self.assertLess(skew_res, 1e-13)
                    basis_matrices.append(mat.reshape(-1))
            expected_dim = n_fer * (n_fer - 1) // 2 + m_bos * (2 * m_bos + 1) + 2 * m_bos * n_fer
            rank = int(np.linalg.matrix_rank(np.column_stack(basis_matrices)))
            self.assertEqual(rank, expected_dim)

    def test_star_structure_validation_and_reversion_guard(self):
        # Invalid star map violating B(x,y) = conj(B(y*,x*)) must raise
        with self.assertRaises(ValueError):
            OrthosymplecticData(
                names=("q", "p"),
                parities=(0, 0),
                form=np.array([[0.0, 1j], [-1j, 0.0]], dtype=complex),
                star=np.diag([1.0, -1.0]).astype(complex),
            )
        # Linear Clifford reversion must refuse non-commuting Weyl generators
        alg = CliffordWeylAlgebra(OrthosymplecticData.canonical(boson_modes=1, majorana_modes=2))
        q, p, c0, c1 = alg.generators
        with self.assertRaises(ValueError):
            alg.clifford_reversion(q * p)
        self.assertLess((alg.clifford_reversion(c0 * c1) + c0 * c1).norm(), 1e-14)

    def test_graded_gaussian_wick_and_positivity_boundary(self):
        # Theorem 3.5 of ai.viXra:2611.0071: Robertson-Schrodinger (nu >= 1/2) & fermionic (|lam| <= 1)
        alg = CliffordWeylAlgebra(OrthosymplecticData.canonical(boson_modes=1, majorana_modes=2))
        q, p, c0, c1 = alg.generators

        def make_gamma(nu: float, lam: float) -> np.ndarray:
            g = np.zeros((4, 4), dtype=complex)
            g[:2, :2] = np.array([[nu, 0.5j], [-0.5j, nu]], dtype=complex)
            g[2:, 2:] = np.array([[1.0, 1j * lam], [-1j * lam, 1.0]], dtype=complex)
            return g

        # Pure boundary case nu = 1/2, lam = 1 is positive
        pure_report = alg.check_gaussian_positivity(make_gamma(0.5, 1.0))
        self.assertTrue(pure_report.is_positive_state)
        self.assertLess(pure_report.g1_relation_residual, 1e-14)
        self.assertIs(pure_report.evidence, EvidenceTier.EXACT)

        # Negative controls: nu < 1/2 or |lam| > 1 fail positivity
        self.assertFalse(alg.check_gaussian_positivity(make_gamma(0.4, 0.5)).is_positive_state)
        self.assertFalse(alg.check_gaussian_positivity(make_gamma(0.8, 1.2)).is_positive_state)

        # Wick functional descends to CW(E, B): omega(q p) - omega(p q) = i and hafnian moment omega(q^4) = 3 nu^2
        gamma_th = make_gamma(0.9, 0.6)
        self.assertAlmostEqual(
            alg.gaussian_expectation(q * p - p * q, gamma_th), 1j, places=13
        )
        self.assertAlmostEqual(
            alg.gaussian_expectation(q**4, gamma_th), 3.0 * (0.9**2), places=13
        )
        self.assertAlmostEqual(
            alg.gaussian_expectation(c0 * c1, gamma_th), 0.6j, places=13
        )


class ThreeGeometriesTests(unittest.TestCase):
    def test_one_identity_rotor_and_wick_across_kappa(self):
        for kappa in (1.0, 0.0, -1.0, 0.37, -2.3):
            plane = ClKappaPlane.create(kappa)
            self.assertLess((plane.bivector * plane.bivector + kappa).norm(), 1e-13)
            for theta in (-0.8, 0.0, 0.65, 1.4):
                c_val = generalized_cos(kappa, theta)
                s_val = generalized_sin(kappa, theta)
                self.assertAlmostEqual(c_val * c_val + kappa * s_val * s_val, 1.0, places=12)
                rot = plane.rotor(theta)
                rev = plane.algebra.clifford_reversion(rot)
                self.assertLess((rot * rev - 1.0).norm(), 1e-13)

                vec = np.array([1.3, -0.7])
                acted = plane.act_on_vector(theta, vec[0], vec[1])
                expected = kappa_plane_matrix(kappa, theta) @ vec
                self.assertLess(float(np.linalg.norm(acted - expected)), 1e-12)
                self.assertLess(wick_rotation_residual(kappa, theta), 1e-12)

        self.assertIs(classify_kappa(0.5), GeometryKind.ELLIPTIC)
        self.assertIs(classify_kappa(0.0), GeometryKind.PARABOLIC)
        self.assertIs(classify_kappa(-0.5), GeometryKind.HYPERBOLIC)

    def test_bargmann_null_pair_levy_leblond_and_dirac_fiber_metric_bridge(self):
        barg = BargmannNullSystem.canonical_bargmann()
        for name, residual in barg.car_residuals().items():
            self.assertLess(residual, 1e-14, msg=f"Bargmann CAR check {name} failed")

        # Levy-Leblond factorization D_B^2 = (|p|^2 - 2 m E) I and on-shell vanishing Krein norm
        momentum = np.array([0.4, -0.7, 0.3])
        mass = 1.3
        energy = float(np.dot(momentum, momentum) / (2.0 * mass))
        d_op = barg.levy_leblond_operator(momentum, energy, mass)
        self.assertLess(float(np.linalg.norm(d_op @ d_op)), 1e-14)
        # Off-shell factorization
        d_off = barg.levy_leblond_operator(momentum, energy + 0.5, mass)
        expected_sq = (float(np.dot(momentum, momentum)) - 2.0 * mass * (energy + 0.5)) * np.eye(4)
        self.assertLess(float(np.linalg.norm(d_off @ d_off - expected_sq)), 1e-13)

        # On-shell spinor: phi = -(sigma.p)/(sqrt(2) m) chi
        chi = np.array([0.6 + 0.2j, -0.3 + 0.5j])
        pauli = (
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
            np.array([[0.0, -1j], [1j, 0.0]], dtype=complex),
            np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
        )
        p_dot_sigma = sum(momentum[i] * pauli[i] for i in range(3))
        phi = -(p_dot_sigma @ chi) / (np.sqrt(2.0) * mass)
        psi = np.concatenate([phi, chi])
        self.assertLess(float(np.linalg.norm(d_op @ psi)), 1e-14)
        krein_norm = complex(psi.conj() @ barg.krein_j @ psi)
        self.assertLess(abs(krein_norm), 1e-14)
        null_density = complex(psi.conj() @ barg.null_density_operator @ psi)
        self.assertAlmostEqual(null_density.real, float(np.vdot(chi, chi).real), places=14)

        # Bridge to timelike-foam's (+---) Dirac matrices & dirac_fiber_metric(N)
        lorentz_null = BargmannNullSystem.lorentzian_plus_minus()
        for name, residual in lorentz_null.car_residuals().items():
            self.assertLess(residual, 1e-14, msg=f"(+---) CAR check {name} failed")
        # H(N) is linear in N: the distance to f^dagger f is exactly 2 eps, a genuine limit.
        for eps in (1e-1, 1e-4, 1e-7):
            self.assertAlmostEqual(lorentz_null.null_fiber_metric_limit_residual(eps) / (2.0 * eps), 1.0, places=8)
        self.assertLess(lorentz_null.null_fiber_metric_endpoint_residual(), 1e-15)
        with self.assertRaises(ValueError):
            lorentz_null.null_fiber_metric_limit_residual(0.0)
        with self.assertRaises(ValueError):
            dirac_fiber_metric((0.5, 0.0, 0.0, 0.5))  # the endpoint is not a positive metric
        projector_eigs = np.sort(np.linalg.eigvalsh(lorentz_null.null_density_operator))
        self.assertLess(np.abs(projector_eigs - np.array([0.0, 0.0, 1.0, 1.0])).max(), 1e-15)
        # Krein symmetry J = gamma_0 preserves every Lorentz spin generator: S^dagger J S = J
        boost = expm(0.7 * spin_plane_generator((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
        self.assertLess(
            float(np.linalg.norm(boost.conj().T @ lorentz_null.krein_j @ boost - lorentz_null.krein_j)),
            1e-13,
        )
        # Boost is NOT Hilbert-unitary
        self.assertGreater(float(np.linalg.norm(boost.conj().T @ boost - np.eye(4))), 0.5)

    def test_phase_space_three_geometries_and_positivity_boundary(self):
        for kappa, want_sg, want_gibbs in ((1.0, True, True), (0.0, True, False), (-1.0, False, False)):
            ps = PhaseSpaceKappa.create(kappa)
            self.assertEqual(ps.has_contraction_semigroup, want_sg)
            self.assertEqual(ps.has_gibbs_state, want_gibbs)
            self.assertAlmostEqual(ps.killing_value, -8.0 * kappa, places=14)
            self.assertLess(
                float(np.linalg.norm(ps.cl21_bivector @ ps.cl21_bivector + kappa * np.eye(2))),
                1e-14,
            )
            self.assertLess(ps.heisenberg_flow_residual(0.55), 1e-13)

        # Width convention: psi ~ exp(-q^2 / (2 sigma^2)); check <H_kappa> by quadrature.
        grid = np.linspace(-40.0, 40.0, 400_001)
        step = grid[1] - grid[0]
        for kappa, sigma in ((1.3, 0.7), (-1.3, 2.0), (0.0, 1.1)):
            psi = np.exp(-(grid**2) / (2.0 * sigma**2))
            psi /= np.sqrt(np.sum(psi**2) * step)
            kinetic = 0.5 * np.sum(np.gradient(psi, step) ** 2) * step
            potential = 0.5 * kappa * np.sum(grid**2 * psi**2) * step
            self.assertAlmostEqual(
                PhaseSpaceKappa.create(kappa).gaussian_energy_expectation(sigma), kinetic + potential, places=6
            )

        # Jensen witness at kappa = -1, s = 0.5, sigma = 10 exceeds 1e5 (check G3.4)
        hyp = PhaseSpaceKappa.create(-1.0)
        self.assertGreater(hyp.jensen_semigroup_lower_bound(0.5, 10.0), 1e5)

    def test_graded_reflection_twist_two_majoranas_control(self):
        # Remark 5.4 of ai.viXra:2611.0071: H = -i c1 c2 => Tr(i c1 c2 e^{-H}) = 2 sinh 1 > 0
        f_ops, fdag_ops = jordan_wigner_fermions(2)
        c_left = f_ops[0] + fdag_ops[0]
        c_right = f_ops[1] + fdag_ops[1]
        theta_c_right = majorana_reflection_map(c_right, half_modes=1)
        self.assertLess(float(np.linalg.norm(theta_c_right - c_left)), 1e-14)
        hamiltonian = -1j * (c_left @ c_right)
        report = graded_reflection_gram(
            hamiltonian,
            right_basis=[(np.eye(4, dtype=complex), 0), (c_right, 1)],
            reflected_basis=[(np.eye(4, dtype=complex), 0), (theta_c_right, 1)],
            beta=1.0,
        )
        self.assertTrue(report.reflection_positive)
        # In 4D (2 complex fermions), Tr(i c_left c_right e^{i c_left c_right}) = 4 sinh(1)
        self.assertAlmostEqual(report.gram_matrix[1, 1].real, 4.0 * np.sinh(1.0), places=12)

        # Documented Jordan-Wigner action: Theta(a_1) = +a_0, Theta(b_1) = -b_0
        b_left = -1j * (f_ops[0] - fdag_ops[0])
        b_right = -1j * (f_ops[1] - fdag_ops[1])
        theta_b_right = majorana_reflection_map(b_right, half_modes=1)
        self.assertLess(float(np.linalg.norm(theta_b_right + b_left)), 1e-14)
        with self.assertRaises(ValueError):
            majorana_reflection_map(np.eye(4, dtype=complex), half_modes=0)

    def test_dunder_guards_numpy_real_plane_and_data_validation(self):
        # NumPy real scalars keep kappa_plane_matrix real-valued
        mat_np = kappa_plane_matrix(np.float64(1.0), np.int64(0))
        self.assertTrue(np.isrealobj(mat_np))
        self.assertLess(float(np.linalg.norm(mat_np - np.eye(2))), 1e-14)

        alg = CliffordWeylAlgebra(OrthosymplecticData.canonical(boson_modes=1, majorana_modes=0))
        q, _p = alg.generators
        # NumPy scalars across forward/reverse dunders, NotImplemented -> TypeError, and bool pow guard
        self.assertLess(((q + np.int64(2)) - (q + 2)).norm(), 1e-14)
        self.assertLess(((np.int64(2) + q) - (2 + q)).norm(), 1e-14)
        self.assertLess(((q - np.int32(1)) - (q - 1)).norm(), 1e-14)
        self.assertLess(((np.float64(3.0) - q) - (3.0 - q)).norm(), 1e-14)
        self.assertLess(((np.float32(0.5) * q) - (0.5 * q)).norm(), 1e-14)
        self.assertLess(((q * np.complex128(1j)) - (1j * q)).norm(), 1e-14)
        for bad_op in (
            lambda: q + "bad",  # type: ignore[operator]
            lambda: q - "bad",  # type: ignore[operator]
            lambda: "bad" - q,  # type: ignore[operator]
            lambda: q * "bad",  # type: ignore[operator]
            lambda: "bad" * q,  # type: ignore[operator]
        ):
            with self.assertRaises(TypeError):
                bad_op()
        with self.assertRaises(ValueError):
            _ = q**True
        with self.assertRaises(ValueError):
            _ = q**False
        with self.assertRaises(ValueError):
            _ = q**-1

        # Negative mode counts and mismatched star shapes must raise
        with self.assertRaises(ValueError):
            OrthosymplecticData.canonical(-1, 0)
        with self.assertRaises(ValueError):
            OrthosymplecticData.canonical(0, -1)
        with self.assertRaises(ValueError):
            OrthosymplecticData.witt(-1, 0)
        with self.assertRaises(ValueError):
            OrthosymplecticData.witt(0, -1)
        with self.assertRaises(ValueError):
            OrthosymplecticData.from_blocks(
                boson_names=("q", "p"),
                symplectic=np.array([[0.0, 1.0], [-1.0, 0.0]]),
                boson_star=np.eye(3, dtype=complex),
            )
        with self.assertRaises(ValueError):
            OrthosymplecticData.from_blocks(
                fermion_names=("c0", "c1"),
                metric=np.eye(2),
                fermion_star=np.eye(3, dtype=complex),
            )


if __name__ == "__main__":
    unittest.main()
