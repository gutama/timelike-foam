"""Tests for coherent intertwiners peaked on classical tetrahedral geometry across three causal regimes."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
from scipy.linalg import expm

import timelike_foam as tf
from timelike_foam.closure_invariants import closure_invariant_space, face_spin_carrier
from timelike_foam.coherent_intertwiners import (
    area_matched_spins,
    carrier_fischer_metric,
    classical_dihedral_invariants,
    coherent_intertwiner_for_tetrahedron,
    compare_paired_ch_coherent_projection,
    cw_coherent_intertwiner,
    cw_coherent_intertwiner_from_fluxes,
    equal_area_timelike_disphenoid,
    face_coherent_state,
    regular_spacelike_tetrahedron,
    scan_coherent_contraction,
    unitary_null_coherent_intertwiner,
    unitary_spacelike_coherent_intertwiner,
    unitary_timelike_coherent_intertwiner,
)
from timelike_foam.conventions import CHSeries, EvidenceTier
from timelike_foam.lorentz import geometric_product, reverse
from timelike_foam.spacetime_tetrahedron import (
    SpacetimeTetrahedron,
    TetrahedronCausalType,
    reference_spacetime_tetrahedron,
)


class TestReferenceGeometriesAndFaceCoherentStates(unittest.TestCase):
    def test_regular_spacelike_tetrahedron_invariants(self) -> None:
        for kappa in (0.4, 1.0, 2.5):
            tet = regular_spacelike_tetrahedron(kappa)
            self.assertIs(tet.causal_type, TetrahedronCausalType.SPACELIKE)
            self.assertLess(tet.intrinsic_flux_closure_residual, 1e-14)
            areas = [f.metric_area for f in tet.faces]
            for area in areas[1:]:
                self.assertAlmostEqual(area, areas[0], places=13)
            dihedrals = classical_dihedral_invariants(kappa, [f.intrinsic_flux for f in tet.faces])
            for val in dihedrals.values():
                self.assertAlmostEqual(val.real, -1.0 / 3.0, places=13)
                self.assertAlmostEqual(val.imag, 0.0, places=13)
        tet1 = regular_spacelike_tetrahedron(1.0)
        self.assertAlmostEqual(tet1.faces[0].metric_area, math.sqrt(3.0) / 2.0, places=13)

    def test_equal_area_timelike_disphenoid_invariants(self) -> None:
        disp = equal_area_timelike_disphenoid(0.35, kappa=-1.0)
        self.assertIs(disp.causal_type, TetrahedronCausalType.TIMELIKE)
        self.assertGreater(disp.coordinate_volume, 0.0)
        self.assertLess(disp.intrinsic_flux_closure_residual, 1e-14)
        areas = [f.metric_area for f in disp.faces]
        for area in areas[1:]:
            self.assertAlmostEqual(area, areas[0], places=13)
        hints = [f.ch_series_hint for f in disp.faces]
        self.assertEqual(hints.count(CHSeries.DISCRETE_PLUS), 2)
        self.assertEqual(hints.count(CHSeries.DISCRETE_MINUS), 2)
        for face in disp.faces:
            self.assertEqual(face.intrinsic_flux[0] > 0.0, face.ch_series_hint is CHSeries.DISCRETE_PLUS)
        dihedrals = classical_dihedral_invariants(-1.0, [f.intrinsic_flux for f in disp.faces])
        for val in dihedrals.values():
            self.assertGreater(abs(val.real), 1.05)
            self.assertAlmostEqual(val.imag, 0.0, places=13)

    def test_simple_bivector_reversion_pairing_and_ftgc_identities(self) -> None:
        grade_idx = {g: [i for i in range(16) if i.bit_count() == g] for g in range(5)}

        def grade_part(mv: np.ndarray, grade: int) -> np.ndarray:
            out = np.zeros(16, dtype=float)
            out[grade_idx[grade]] = mv[grade_idx[grade]]
            return out

        def vec_mv(vec: np.ndarray) -> np.ndarray:
            out = np.zeros(16, dtype=float)
            for idx, bit in enumerate((1, 2, 4, 8)):
                out[bit] = float(vec[idx])
            return out

        for tet in (
            regular_spacelike_tetrahedron(0.4),
            equal_area_timelike_disphenoid(0.35, kappa=-1.0),
            reference_spacetime_tetrahedron(-1.0),
            reference_spacetime_tetrahedron(0.0),
        ):
            kap = tet.frame.kappa
            dihed = classical_dihedral_invariants(kap, [f.intrinsic_flux for f in tet.faces])
            for face in tet.faces:
                # Simplicity: B_f ^ B_f == 0
                self.assertLess(float(np.linalg.norm(grade_part(geometric_product(face.bivector, face.bivector), 4))), 1e-14)
            for (f_idx, g_idx), c_val in dihed.items():
                bf, bg = tet.faces[f_idx].bivector, tet.faces[g_idx].bivector
                # Khosravi-Taylor reversion pairing for k = 2: <B_f ~B_g>_0 = B_kappa(F_f, F_g)
                rev_pair = float(geometric_product(bf, reverse(bg))[0])
                ff, fg = tet.faces[f_idx].intrinsic_flux, tet.faces[g_idx].intrinsic_flux
                b_fg = float(ff[0] * fg[0] + kap * (ff[1] * fg[1] + ff[2] * fg[2]))
                self.assertAlmostEqual(rev_pair, b_fg, places=13)
                nf = float(geometric_product(bf, reverse(bf))[0])
                ng = float(geometric_product(bg, reverse(bg))[0])
                denom = np.sqrt(complex(nf)) * np.sqrt(complex(ng))
                if abs(denom) > 1e-12:
                    self.assertAlmostEqual(c_val, complex(rev_pair / denom), places=12)

            # FTGC flat-face volume identity: sum_f x_f ^ B_f == 3 * V_trivector (translation-invariant)
            vol_acc = np.zeros(16, dtype=float)
            shift_acc = np.zeros(16, dtype=float)
            shift = np.array([1.3, -0.7, 2.1, 0.5])
            for face in tet.faces:
                v_idx = tet.labels.index(face.vertices[0])
                vol_acc += grade_part(geometric_product(vec_mv(tet.spacetime_coordinates[v_idx]), face.bivector), 3)
                shift_acc += grade_part(
                    geometric_product(vec_mv(tet.spacetime_coordinates[v_idx] + shift), face.bivector), 3
                )
            self.assertLess(float(np.linalg.norm(vol_acc - 3.0 * tet.volume_trivector)), 1e-13)
            self.assertLess(float(np.linalg.norm(shift_acc - vol_acc)), 1e-13)
            w_sq = abs(float(geometric_product(tet.volume_trivector, tet.volume_trivector)[0]))
            if kap == 0.0:
                self.assertLess(w_sq, 1e-15)
            else:
                self.assertGreater(w_sq, 1e-6)

    def test_area_matched_spins(self) -> None:
        reg = regular_spacelike_tetrahedron(1.0)
        self.assertEqual(area_matched_spins(reg, 2.5), (2, 2, 2, 2))
        disp = equal_area_timelike_disphenoid(0.35)
        spins_d = area_matched_spins(disp, 3.0)
        self.assertEqual(len(set(spins_d)), 1)
        null_tet = reference_spacetime_tetrahedron(0.0)
        spins_n = area_matched_spins(null_tet, 4.0, minimum_spin=1)
        self.assertTrue(all(s >= 1 for s in spins_n))
        # Half-up rounding: three axis faces of area 1/2 at scale 5 give 2.5 -> 3 (round() would give 2).
        corner = SpacetimeTetrahedron.from_intrinsic_coordinates(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            kappa=1.0,
        )
        self.assertEqual(sorted(face.metric_area for face in corner.faces)[:3], [0.5, 0.5, 0.5])
        self.assertEqual(sorted(area_matched_spins(corner, 5.0)), [3, 3, 3, 4])

    def test_fischer_krein_metric_hermiticity_and_signature(self) -> None:
        for kappa in (0.4, 1.0, -0.5, -1.0):
            carrier = face_spin_carrier(kappa, 2)
            metric = carrier_fischer_metric(kappa, carrier)
            self.assertLess(float(np.linalg.norm(metric - metric.conj().T)), 1e-14)
            eigs = np.linalg.eigvalsh(metric)
            if kappa > 0.0:
                self.assertGreater(float(eigs[0]), 0.0)
            else:
                self.assertLess(float(eigs[0]), 0.0)
                self.assertGreater(float(eigs[-1]), 0.0)
            for gen in carrier.generators:
                herm_err = float(np.linalg.norm(gen.conj().T @ metric - metric @ gen))
                scale = max(1.0, float(np.linalg.norm(metric)) * float(np.linalg.norm(gen)))
                self.assertLess(herm_err / scale, 1e-13)

    def test_face_coherent_states_all_causal_types(self) -> None:
        # Spacelike north & south hemisphere fluxes (kappa > 0)
        for kappa in (0.4, 1.0):
            for flux in (np.array([0.8, 0.3, -0.5]), np.array([-0.7, 0.2, 0.6])):
                spin = 3
                st = face_coherent_state(kappa, flux, spin)
                self.assertEqual(st.face_causal_kind, "spacelike")
                self.assertLess(st.harmonic_residual, 1e-14)
                self.assertLess(st.eigenvalue_residual, 1e-14)
                self.assertIsNotNone(st.fischer_norm)
                assert st.fischer_norm is not None
                self.assertGreater(st.fischer_norm, 0.0)
                assert st.flux_expectation is not None and st.flux_dispersion is not None
                area = math.sqrt(flux[0] ** 2 + kappa * (flux[1] ** 2 + flux[2] ** 2))
                expected_vec = np.array(
                    [spin * flux[0] / area, spin * kappa * flux[1] / area, spin * kappa * flux[2] / area],
                    dtype=complex,
                )
                self.assertLess(float(np.linalg.norm(st.flux_expectation - expected_vec)), 1e-13)
                self.assertAlmostEqual(st.flux_dispersion, math.sqrt(kappa * spin), places=12)

        # Timelike face (Q < 0 at kappa = -1): exact imaginary boost eigenvalue & Krein-null norm
        st_tl = face_coherent_state(-1.0, np.array([0.3, 1.0, 0.5]), 2)
        self.assertEqual(st_tl.face_causal_kind, "timelike")
        self.assertLess(st_tl.harmonic_residual, 1e-14)
        self.assertLess(st_tl.eigenvalue_residual, 1e-14)
        self.assertAlmostEqual(st_tl.flux_eigenvalue.real, 0.0, places=14)
        self.assertGreater(st_tl.flux_eigenvalue.imag, 0.0)
        assert st_tl.fischer_norm is not None
        self.assertLess(abs(st_tl.fischer_norm), 1e-13)
        self.assertIsNone(st_tl.flux_expectation)

        # Null faces at kappa = 0 and kappa = -1
        for kap, flux in ((0.0, np.array([0.0, 0.6, -0.8])), (-1.0, np.array([1.0, 0.6, 0.8]))):
            st_null = face_coherent_state(kap, flux, 2)
            self.assertEqual(st_null.face_causal_kind, "null")
            self.assertLess(st_null.harmonic_residual, 1e-14)
            self.assertLess(st_null.eigenvalue_residual, 1e-14)
            self.assertEqual(st_null.flux_eigenvalue, 0.0j)

    def test_face_coherent_exact_stabilizer_covariance_all_regimes(self) -> None:
        t_angle = 0.31
        for tet in (
            regular_spacelike_tetrahedron(1.0),
            reference_spacetime_tetrahedron(0.0),
            equal_area_timelike_disphenoid(0.35),
        ):
            carrier = face_spin_carrier(tet.frame.kappa, 2)
            for plane, gen in zip(("01", "02", "12"), carrier.generators, strict=True):
                rot = tet.apply_stabilizer_rotor(plane, t_angle)
                unitary = expm(1j * t_angle * gen)
                for f0, f1 in zip(tet.faces, rot.faces, strict=True):
                    s0 = face_coherent_state(tet.frame.kappa, f0.intrinsic_flux, 2, carrier=carrier)
                    s1 = face_coherent_state(tet.frame.kappa, f1.intrinsic_flux, 2, carrier=carrier)
                    v0 = unitary @ s0.carrier_vector
                    v0 /= np.linalg.norm(v0)
                    v1 = s1.carrier_vector / np.linalg.norm(s1.carrier_vector)
                    self.assertLess(1.0 - abs(complex(np.vdot(v0, v1))), 1e-13)


class TestSpacelikeCoherentIntertwiners(unittest.TestCase):
    def test_cw_and_unitary_su2_exact_agreement_across_kappas(self) -> None:
        reg = regular_spacelike_tetrahedron(1.0)
        cw1 = cw_coherent_intertwiner(reg, (1, 1, 1, 1))
        self.assertAlmostEqual(cw1.projection_ratio, 8.0 / 81.0, places=13)
        self.assertLess(cw1.constraint_residual, 1e-14)

        for kappa in (0.4, 1.0, 2.5):
            tet = reference_spacetime_tetrahedron(kappa)
            for spins in ((1, 1, 1, 1), (2, 2, 2, 2), (1, 2, 2, 1)):
                cw = cw_coherent_intertwiner(tet, spins)
                unitary = unitary_spacelike_coherent_intertwiner(tet, [float(s) for s in spins])
                self.assertIs(cw.evidence, EvidenceTier.EXACT)
                self.assertIs(unitary.evidence, EvidenceTier.EXACT)
                self.assertAlmostEqual(cw.projection_ratio, unitary.norm_squared, places=13)
                self.assertLess(cw.constraint_residual, 1e-13)
                self.assertLess(unitary.closure_identity_residual, 1e-13)
                assert cw.pairwise_expectations is not None
                for pair, u_val in unitary.pairwise_expectations.items():
                    self.assertAlmostEqual(cw.pairwise_expectations[pair].real, u_val, places=12)
                    self.assertAlmostEqual(cw.pairwise_expectations[pair].imag, 0.0, places=12)

    def test_unitary_su2_half_integer_spins(self) -> None:
        reg = regular_spacelike_tetrahedron(1.0)
        r_half = unitary_spacelike_coherent_intertwiner(reg, (0.5, 0.5, 0.5, 0.5))
        r_three_half = unitary_spacelike_coherent_intertwiner(reg, (1.5, 1.5, 1.5, 1.5))
        self.assertGreater(r_half.norm_squared, 0.0)
        self.assertLess(r_half.closure_identity_residual, 1e-13)
        self.assertLess(r_three_half.closure_identity_residual, 1e-13)
        self.assertLess(r_three_half.max_invariant_error, r_half.max_invariant_error)

    def test_dihedral_convergence_and_broken_closure_suppression(self) -> None:
        reg = regular_spacelike_tetrahedron(1.0)
        errors = []
        broken_fluxes = [f.intrinsic_flux.copy() for f in reg.faces]
        broken_fluxes[0] = -broken_fluxes[0]

        for spin in (1, 2, 3, 4):
            rep_closed = unitary_spacelike_coherent_intertwiner(reg, (float(spin),) * 4)
            errors.append(rep_closed.max_invariant_error)
            # Label normalization: closure fixes each moment at -(1 + 1/l)/3 on the regular
            # tetrahedron, so the O(1/l) "error" here is the Casimir shift, exactly.
            for value in rep_closed.pairwise_expectations.values():
                self.assertAlmostEqual(value, -(1.0 + 1.0 / spin) / 3.0, places=12)
                self.assertAlmostEqual(value * spin / (spin + 1.0), -1.0 / 3.0, places=12)
            if spin <= 3:
                rep_broken = unitary_spacelike_coherent_intertwiner(broken_fluxes, (float(spin),) * 4, kappa=1.0)
                ratio = rep_broken.norm_squared / rep_closed.norm_squared
                self.assertAlmostEqual(ratio, 4.0 ** (-spin), places=12)
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[3], errors[2])

        # All-parallel fluxes have strictly zero SU(2) invariant projection
        parallel = unitary_spacelike_coherent_intertwiner(
            [(1.0, 0.0, 0.0)] * 4,
            (1.0, 1.0, 1.0, 1.0),
            kappa=1.0,
        )
        self.assertEqual(parallel.norm_squared, 0.0)
        self.assertEqual(parallel.pairwise_expectations, {})

    def test_spacelike_stabilizer_invariance(self) -> None:
        tet = reference_spacetime_tetrahedron(1.0)
        rot = tet.apply_stabilizer_rotor("01", 0.4).apply_stabilizer_rotor("12", -0.3)
        cw0 = cw_coherent_intertwiner(tet, (2, 2, 2, 2))
        cw1 = cw_coherent_intertwiner(rot, (2, 2, 2, 2))
        v0 = cw0.monomial_vector / np.linalg.norm(cw0.monomial_vector)
        v1 = cw1.monomial_vector / np.linalg.norm(cw1.monomial_vector)
        self.assertLess(1.0 - abs(complex(np.vdot(v0, v1))), 1e-13)
        self.assertAlmostEqual(cw0.projection_ratio, cw1.projection_ratio, places=13)
        u0 = unitary_spacelike_coherent_intertwiner(tet, (2.0, 2.0, 2.0, 2.0))
        u1 = unitary_spacelike_coherent_intertwiner(rot, (2.0, 2.0, 2.0, 2.0))
        self.assertAlmostEqual(u0.norm_squared, u1.norm_squared, places=13)
        for pair in u0.pairwise_expectations:
            self.assertAlmostEqual(u0.pairwise_expectations[pair], u1.pairwise_expectations[pair], places=13)


class TestTimelikeCoherentIntertwiners(unittest.TestCase):
    def test_cw_krein_positivity_invariance_and_spectral_ceiling(self) -> None:
        disp = equal_area_timelike_disphenoid(0.35, kappa=-1.0)
        rot = disp.apply_stabilizer_rotor("01", 0.25).apply_stabilizer_rotor("12", -0.3)
        cw0 = cw_coherent_intertwiner(disp, (2, 2, 2, 2))
        cw1 = cw_coherent_intertwiner(rot, (2, 2, 2, 2))
        self.assertEqual(cw0.projection_kind, "krein-continuation")
        self.assertTrue(cw0.spectral_ceiling_applies)
        self.assertLess(cw0.constraint_residual, 1e-13)
        self.assertGreater(cw0.projected_metric_norm, 0.0)
        v0 = cw0.monomial_vector / np.linalg.norm(cw0.monomial_vector)
        v1 = cw1.monomial_vector / np.linalg.norm(cw1.monomial_vector)
        self.assertLess(1.0 - abs(complex(np.vdot(v0, v1))), 1e-13)
        self.assertAlmostEqual(cw0.projection_ratio, cw1.projection_ratio, places=13)

        # Spectral ceiling witness: finite-dimensional CW continuation on Inv_{-1} is Wick-isospectral
        # to compact SO(3), with dihedral spectrum [-1 - 1/l, 1]. The positive hyperbolic cosine
        # cosh(eta_{01}) = 1.2792 is unreachable at every l; the negative one is reached only through
        # the O(1/l) Casimir overshoot below -1, which closes as l grows.
        classical_01 = cw0.classical_dihedrals[(0, 1)].real
        classical_02 = cw0.classical_dihedrals[(0, 2)].real
        self.assertGreater(classical_01, 1.25)
        self.assertLess(classical_02, -1.1)
        overshoot = []
        for spin in (1, 2, 3, 4):
            cw_s = cw_coherent_intertwiner(disp, (spin,) * 4)
            assert cw_s.pairwise_expectations is not None
            for value in cw_s.pairwise_expectations.values():
                self.assertLessEqual(value.real, 1.0 + 1e-12)
                self.assertGreaterEqual(value.real, -1.0 - 1.0 / spin - 1e-12)
            self.assertLess(cw_s.pairwise_expectations[(0, 1)].real, classical_01 - 0.25)
            overshoot.append(-1.0 - cw_s.pairwise_expectations[(0, 2)].real)
        self.assertGreater(overshoot[0], 0.4)  # (0,2) = -1.47 at l = 1: |value| > 1 at finite l
        self.assertTrue(all(overshoot[i + 1] < overshoot[i] for i in range(3)))

    def test_cw_timelike_dihedral_spectrum_is_compact(self) -> None:
        # Spectrum of (L_1 L_1 + L_2 L_2 + kappa L_3 L_3) / (kappa l^2) on Inv_kappa in the Krein metric:
        # {(J(J+1) - 2 l(l+1)) / (2 l^2) : J = 0..2l} for both signs of kappa (Wick isospectrality).
        for kappa in (1.0, -1.0):
            for spin in (1, 2, 3):
                inv = closure_invariant_space(kappa, (spin,) * 4)
                carriers = inv.carriers
                dims = [c.dimension for c in carriers]
                diag = np.diag(carrier_fischer_metric(kappa, carriers[0])).real
                weight = diag
                for _ in range(3):
                    weight = np.kron(weight, diag)

                def dihedral(vec: np.ndarray, cs: tuple = carriers, shape: list = dims, k: float = kappa) -> np.ndarray:
                    total = np.zeros_like(vec)
                    for axis in range(3):
                        t = vec.reshape(shape)
                        t = np.moveaxis(np.tensordot(cs[0].generators[axis], t, axes=(1, 0)), 0, 0)
                        t = np.moveaxis(np.tensordot(cs[1].generators[axis], t, axes=(1, 1)), 0, 1)
                        total += (k if axis == 2 else 1.0) * t.reshape(-1)
                    return total

                basis = inv.basis
                gram = basis.conj().T @ (weight[:, None] * basis)
                gram = 0.5 * (gram + gram.conj().T)
                acted = np.column_stack([dihedral(basis[:, i]) for i in range(basis.shape[1])])
                op = basis.conj().T @ (weight[:, None] * acted) / (kappa * spin * spin)
                chol_inv = np.linalg.inv(np.linalg.cholesky(gram))
                spectrum = np.linalg.eigvals(chol_inv @ op @ chol_inv.conj().T)
                self.assertLess(float(np.max(np.abs(spectrum.imag))), 1e-12)
                expected = sorted((j * (j + 1) - 2 * spin * (spin + 1)) / (2.0 * spin * spin) for j in range(2 * spin + 1))
                np.testing.assert_allclose(np.sort(spectrum.real), expected, atol=1e-12)

    def test_unitary_su11_hyperbolic_dihedral_recovery(self) -> None:
        disp = equal_area_timelike_disphenoid(0.35, kappa=-1.0)
        errors = []
        for k_val in (2.0, 4.0, 8.0):
            rep = unitary_timelike_coherent_intertwiner(disp, (k_val,) * 4)
            self.assertEqual(rep.regime, "timelike-su11")
            self.assertIs(rep.evidence, EvidenceTier.TRUNCATED)
            self.assertGreater(rep.norm_squared, 0.0)
            self.assertLess(rep.closure_identity_residual, 1e-11)
            self.assertLess(rep.quadrature_metadata["rapidity_tail_bound"], 1e-8)
            errors.append(rep.max_invariant_error)
            # Same-sheet moments pass +1 already at k = 2, which the finite CW continuation
            # (dihedral spectrum [-1 - 1/l, 1]) can never do.
            self.assertGreater(rep.pairwise_expectations[(0, 1)], 1.05)
            if k_val >= 4.0:
                self.assertLess(rep.pairwise_expectations[(0, 2)], -0.9)
        # Opposite-sheet moments pass -1 only at larger k.
        self.assertLess(rep.pairwise_expectations[(0, 2)], -1.0)
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[2], 0.12)

    def test_unitary_su11_stabilizer_invariance_broken_closure_and_same_sheet_zero(self) -> None:
        disp = equal_area_timelike_disphenoid(0.35, kappa=-1.0)
        rot = disp.apply_stabilizer_rotor("01", 0.25).apply_stabilizer_rotor("02", -0.2).apply_stabilizer_rotor("12", 0.4)
        u0 = unitary_timelike_coherent_intertwiner(disp, (3.0, 3.0, 3.0, 3.0))
        u1 = unitary_timelike_coherent_intertwiner(rot, (3.0, 3.0, 3.0, 3.0))
        self.assertAlmostEqual(u0.norm_squared, u1.norm_squared, places=11)
        for pair in u0.pairwise_expectations:
            self.assertAlmostEqual(u0.pairwise_expectations[pair], u1.pairwise_expectations[pair], places=10)

        # Broken transverse closure is exponentially suppressed as k grows
        broken = [f.intrinsic_flux.copy() for f in disp.faces]
        broken[0] = np.array([broken[0][0], -broken[0][1], -broken[0][2]])
        ratios = []
        for k_val in (2.0, 4.0, 8.0):
            r_ok = unitary_timelike_coherent_intertwiner(disp, (k_val,) * 4)
            r_br = unitary_timelike_coherent_intertwiner(broken, (k_val,) * 4, kappa=-1.0)
            ratios.append(r_br.norm_squared / r_ok.norm_squared)
        self.assertLess(ratios[1], ratios[0])
        self.assertLess(ratios[2], 0.5 * ratios[0])

        # All four faces on the same D+ sheet: exact zero without quadrature
        same_sheet = [np.array([abs(f.intrinsic_flux[0]), f.intrinsic_flux[1], f.intrinsic_flux[2]]) for f in disp.faces]
        r_zero = unitary_timelike_coherent_intertwiner(same_sheet, (2.0, 2.0, 2.0, 2.0), kappa=-1.0)
        self.assertEqual(r_zero.norm_squared, 0.0)
        self.assertIs(r_zero.evidence, EvidenceTier.EXACT)
        self.assertEqual(r_zero.pairwise_expectations, {})

    def test_unitary_su11_rejects_timelike_faces_honestly(self) -> None:
        mixed = reference_spacetime_tetrahedron(-1.0)
        with self.assertRaises(NotImplementedError):
            unitary_timelike_coherent_intertwiner(mixed, (2.0, 2.0, 2.0, 2.0))
        bundle = coherent_intertwiner_for_tetrahedron(mixed, spins=(1, 1, 1, 1))
        self.assertIs(bundle.causal_type, TetrahedronCausalType.TIMELIKE)
        self.assertLess(bundle.cw_intertwiner.constraint_residual, 1e-13)
        self.assertIsNone(bundle.unitary_intertwiner)
        self.assertIsNotNone(bundle.unitary_limitation)

    def test_compare_paired_ch_coherent_projection_bridge(self) -> None:
        disp = equal_area_timelike_disphenoid(0.35, kappa=-1.0)
        cmp_rep = compare_paired_ch_coherent_projection(disp, k=2.0, cutoff=8)
        self.assertEqual(cmp_rep.refined_cutoff, 16)
        self.assertGreater(cmp_rep.paired_projection_norm_squared, 0.0)
        self.assertEqual(len(cmp_rep.paired_pairwise_expectations), 6)
        self.assertEqual(len(cmp_rep.refined_paired_pairwise_expectations), 6)
        # The Perelomov product state is captured; the projection onto the paired basis is not.
        self.assertLess(cmp_rep.max_coherent_tail_bound, 1e-4)
        # Paired vectors are flat sections of non-normalizable pair invariants: same-sheet moments grow
        # with the cutoff (about +7.1 -> +21.6) instead of converging, so the bridge is Tier OPEN.
        coarse_01 = cmp_rep.paired_pairwise_expectations[(0, 1)]
        refined_01 = cmp_rep.refined_paired_pairwise_expectations[(0, 1)]
        self.assertGreater(refined_01, 2.0 * coarse_01)
        self.assertGreater(coarse_01, 5.0)
        self.assertLess(cmp_rep.refined_paired_projection_norm_squared, 0.5 * cmp_rep.paired_projection_norm_squared)
        self.assertGreater(cmp_rep.paired_cutoff_drift, 1.0)
        self.assertFalse(cmp_rep.paired_cutoff_stable)
        self.assertIs(cmp_rep.evidence, EvidenceTier.OPEN)
        # The cutoff-free group average stays converged and finite.
        full = cmp_rep.full_su11_report
        self.assertTrue(full.quadrature_converged)
        self.assertGreater(full.norm_squared, 0.0)
        self.assertAlmostEqual(full.pairwise_expectations[(0, 1)], 1.0524, delta=5e-4)
        with self.assertRaises(ValueError):
            compare_paired_ch_coherent_projection(disp, k=2.0, cutoff=8, refined_cutoff=8)


class TestNullCoherentIntertwinersAndContraction(unittest.TestCase):
    def test_cw_null_projection_and_o_c_minus_2_contraction(self) -> None:
        tet0 = reference_spacetime_tetrahedron(0.0)
        cw0 = cw_coherent_intertwiner(tet0, (2, 2, 2, 2))
        self.assertEqual(cw0.projection_kind, "euclidean-null-projection")
        self.assertLess(cw0.constraint_residual, 1e-14)
        self.assertIsNotNone(cw0.null_limit_fraction)
        assert cw0.null_limit_fraction is not None
        self.assertGreaterEqual(cw0.null_limit_fraction, 0.0)
        self.assertLessEqual(cw0.null_limit_fraction, 1.0 + 1e-12)

        for sign in (1, -1):
            scan = scan_coherent_contraction(
                tet0.intrinsic_coordinates,
                (2, 2, 2, 2),
                speeds=(10.0, 20.0, 40.0, 80.0),
                sign=sign,
            )
            self.assertIs(scan.evidence, EvidenceTier.EXACT)
            self.assertAlmostEqual(scan.fitted_slope, -2.0, delta=0.05)
            d_lims = [pt[1] for pt in scan.points]
            self.assertTrue(all(d_lims[i + 1] < d_lims[i] for i in range(len(d_lims) - 1)))

    def test_unitary_null_4_active_faces_convergence_and_broken_closure(self) -> None:
        tet0 = reference_spacetime_tetrahedron(0.0)
        errs = []
        for sharpness in (2.0, 10.0, 40.0):
            rep = unitary_null_coherent_intertwiner(tet0, sharpness=sharpness)
            self.assertEqual(rep.regime, "null-iso2")
            self.assertIs(rep.evidence, EvidenceTier.TRUNCATED)
            self.assertEqual(rep.quadrature_metadata["active_transverse_faces"], 4.0)
            self.assertLess(rep.closure_identity_residual, 1e-13)
            self.assertIsNotNone(rep.chiral_expectations)
            self.assertIsNotNone(rep.classical_chiral)
            errs.append(rep.max_invariant_error)
        self.assertLess(errs[1], errs[0])
        self.assertLess(errs[2], errs[1])
        self.assertLess(errs[2], 3e-3)

        # Nonzero longitudinal SO(2) weights also obey exact closure
        rep_m = unitary_null_coherent_intertwiner(tet0, sharpness=15.0, longitudinal_weights=(1, 0, -1, 2))
        self.assertGreater(rep_m.norm_squared, 0.0)
        self.assertLess(rep_m.closure_identity_residual, 1e-13)

        # Broken transverse closure is exponentially suppressed
        broken = [f.intrinsic_flux.copy() for f in tet0.faces]
        broken[0] = np.array([broken[0][0], -broken[0][1], -broken[0][2]])
        r_ok = unitary_null_coherent_intertwiner(tet0, sharpness=20.0)
        r_br = unitary_null_coherent_intertwiner(broken, sharpness=20.0)
        self.assertLess(r_br.norm_squared / r_ok.norm_squared, 1e-15)

    def test_unitary_null_3_active_faces_exact_rigid_triangle(self) -> None:
        tet_n3 = SpacetimeTetrahedron.from_intrinsic_coordinates(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            kappa=0.0,
        )
        rep = unitary_null_coherent_intertwiner(tet_n3, sharpness=10.0)
        self.assertEqual(rep.quadrature_metadata["active_transverse_faces"], 3.0)
        self.assertIs(rep.evidence, EvidenceTier.EXACT)
        self.assertLess(rep.closure_identity_residual, 1e-14)
        self.assertLess(rep.max_invariant_error, 1e-13)

        broken = [f.intrinsic_flux.copy() for f in tet_n3.faces]
        active_idx = next(i for i, f in enumerate(broken) if math.hypot(f[1], f[2]) > 1e-12)
        broken[active_idx] = np.array([broken[active_idx][0], -broken[active_idx][1], -broken[active_idx][2]])
        rep_br = unitary_null_coherent_intertwiner(broken, sharpness=15.0)
        self.assertLess(rep_br.norm_squared / rep.norm_squared, 1e-20)

    def test_unitary_null_so2_and_canonical_full_iso2_invariance(self) -> None:
        tet0 = reference_spacetime_tetrahedron(0.0)
        # Raw Bargmann frame: strictly invariant under SO(2) ("12")
        u_raw = unitary_null_coherent_intertwiner(tet0, sharpness=10.0, gauge_fix_null_boost=False)
        u_rot12 = unitary_null_coherent_intertwiner(
            tet0.apply_stabilizer_rotor("12", 0.45),
            sharpness=10.0,
            gauge_fix_null_boost=False,
        )
        self.assertAlmostEqual(u_raw.norm_squared, u_rot12.norm_squared, places=9)
        for pair in u_raw.pairwise_expectations:
            self.assertAlmostEqual(u_raw.pairwise_expectations[pair], u_rot12.pairwise_expectations[pair], places=11)

        # Canonical Bargmann center-of-flux frame: strictly invariant under ALL THREE ISO(2) planes
        u_fix = unitary_null_coherent_intertwiner(tet0, sharpness=10.0, gauge_fix_null_boost=True)
        for plane in ("01", "02", "12"):
            rot = tet0.apply_stabilizer_rotor(plane, 0.35)
            u_r = unitary_null_coherent_intertwiner(rot, sharpness=10.0, gauge_fix_null_boost=True)
            self.assertAlmostEqual(u_fix.norm_squared, u_r.norm_squared, places=11)
            for pair in u_fix.pairwise_expectations:
                self.assertAlmostEqual(u_fix.pairwise_expectations[pair], u_r.pairwise_expectations[pair], places=12)
                assert u_fix.chiral_expectations is not None and u_r.chiral_expectations is not None
                self.assertAlmostEqual(u_fix.chiral_expectations[pair], u_r.chiral_expectations[pair], places=12)

    def test_unified_dispatcher_all_three_regimes(self) -> None:
        for tet, expected_regime in (
            (regular_spacelike_tetrahedron(1.0), "spacelike-su2"),
            (reference_spacetime_tetrahedron(0.0), "null-iso2"),
            (equal_area_timelike_disphenoid(0.35), "timelike-su11"),
        ):
            bundle = coherent_intertwiner_for_tetrahedron(tet, spins=(2, 2, 2, 2), k_labels=(2.0, 2.0, 2.0, 2.0))
            self.assertIs(bundle.causal_type, tet.causal_type)
            self.assertLess(bundle.cw_intertwiner.constraint_residual, 1e-13)
            self.assertIsNotNone(bundle.unitary_intertwiner)
            assert bundle.unitary_intertwiner is not None
            self.assertEqual(bundle.unitary_intertwiner.regime, expected_regime)
            self.assertIsNone(bundle.unitary_limitation)


class TestReviewRegressions(unittest.TestCase):
    def test_near_null_cw_returned_ray_and_metric(self) -> None:
        spins = (2,) * 4
        unit_fluxes = [f.intrinsic_flux for f in regular_spacelike_tetrahedron(1.0).faces]
        unit = cw_coherent_intertwiner_from_fluxes(1.0, unit_fluxes, spins)
        for kappa in (1e-8, 1e-12, 1e-100):
            fluxes = [f / np.array([1.0, math.sqrt(kappa), math.sqrt(kappa)]) for f in unit_fluxes]
            report = cw_coherent_intertwiner_from_fluxes(kappa, fluxes, spins)
            self.assertEqual(report.projection_status, "computed")
            self.assertAlmostEqual(report.projection_ratio, unit.projection_ratio, places=12)
            assert report.unit_monomial_vector is not None and unit.unit_monomial_vector is not None
            self.assertAlmostEqual(abs(np.vdot(report.unit_monomial_vector, unit.unit_monomial_vector)), 1.0, places=12)
            self.assertTrue(math.isfinite(report.projected_metric_norm_logabs or 0.0))
            if kappa >= 1e-12:
                self.assertTrue(report.cartesian_resolved)
                assert report.transport_roundtrip_residual is not None
                self.assertLess(report.transport_roundtrip_residual, 1e-10)
                metric = np.array([[1.0]])
                for st in report.face_states:
                    metric = np.kron(metric, carrier_fischer_metric(kappa, face_spin_carrier(kappa, st.spin)))
                actual = np.vdot(report.carrier_vector, metric @ report.carrier_vector).real
                self.assertAlmostEqual(actual / report.projected_metric_norm, 1.0, places=10)
            else:
                self.assertFalse(report.cartesian_resolved)

        # The original reproducer keeps the intrinsic coordinates fixed, so
        # the unit-curvature packet itself approaches a pole as kappa -> 0.
        for sign in (1.0, -1.0):
            for kappa in (sign * 1e-8, sign * 1e-12):
                tet = reference_spacetime_tetrahedron(kappa)
                report = cw_coherent_intertwiner(tet, spins)
                self.assertTrue(report.cartesian_resolved)
                metric = np.array([[1.0]])
                for l in spins:
                    metric = np.kron(metric, carrier_fischer_metric(kappa, face_spin_carrier(kappa, l)))
                actual = np.vdot(report.carrier_vector, metric @ report.carrier_vector).real
                self.assertAlmostEqual(actual / report.projected_metric_norm, 1.0, places=10)

    def test_scale_and_strict_curvature(self) -> None:
        state = face_coherent_state(1.0, np.array([1.0, 1.0, 1.0]) * 1e-22, 2)
        self.assertEqual(state.face_causal_kind, "spacelike")
        self.assertLess(state.harmonic_residual, 1e-12)
        extreme = face_coherent_state(1e-100, [1.0, 1.0, 1.0], 4)
        self.assertLess(extreme.harmonic_residual, 1e-12)
        assert extreme.fischer_norm_logabs is not None
        self.assertTrue(math.isfinite(extreme.fischer_norm_logabs))
        with self.assertRaises(ValueError):
            carrier_fischer_metric(1e-100, face_spin_carrier(1e-100, 4))
        with self.assertRaises(ValueError):
            face_coherent_state(1e-13, [1, 1, 1], 1, carrier=face_spin_carrier(0.0, 1))
        for kappa in (1e-13, -1e-13):
            tet = reference_spacetime_tetrahedron(kappa)
            with self.assertRaises(ValueError):
                unitary_null_coherent_intertwiner(tet)
            with self.assertRaises(ValueError):
                cw_coherent_intertwiner(tet, (1,) * 4, invariant_space=closure_invariant_space(0.0, (1,) * 4))

    def test_su2_small_norm_and_grid_resolution(self) -> None:
        tet = regular_spacelike_tetrahedron(1.0)
        with self.assertRaises(ValueError):
            unitary_spacelike_coherent_intertwiner(tet, (2.0,) * 4, n_phi=4, n_theta=4)
        report = unitary_spacelike_coherent_intertwiner(tet, (2.0,) * 4, n_phi=16, n_theta=16)
        self.assertTrue(report.quadrature_converged)
        angle = 1e-4
        tiny = unitary_spacelike_coherent_intertwiner(
            [(1., 0., 0.), (1., 0., 0.), (math.cos(angle), math.sin(angle), 0.),
             (math.cos(angle), math.sin(angle), 0.)], (0.5,) * 4, kappa=1.0,
        )
        self.assertEqual(tiny.norm_status, "computed")
        self.assertAlmostEqual(tiny.norm_squared / (math.sin(angle / 2) ** 4 / 3), 1.0, places=10)
        self.assertLess(tiny.closure_identity_residual, 1e-12)

    def test_su11_selection_rules_and_convergence(self) -> None:
        tet = equal_area_timelike_disphenoid()
        forbidden = unitary_timelike_coherent_intertwiner(tet, (2., 2., 2., 2.5))
        self.assertEqual(forbidden.norm_status, "exact-zero")
        self.assertEqual(forbidden.norm_squared, 0.)
        self.assertIs(forbidden.evidence, EvidenceTier.EXACT)
        with self.assertRaises(ValueError):
            unitary_timelike_coherent_intertwiner(tet, (2., 2., 2., 2.3))
        one_three = unitary_timelike_coherent_intertwiner([(1., .1, 0.)] * 3 + [(-1., 0., .1)], (2.,) * 4, kappa=-1.)
        self.assertEqual(one_three.norm_status, "exact-zero")
        good = unitary_timelike_coherent_intertwiner(tet, (2.,) * 4)
        self.assertTrue(good.quadrature_converged)
        scaled = unitary_timelike_coherent_intertwiner([f.intrinsic_flux * 1e-8 for f in tet.faces], (2.,) * 4, kappa=-1.)
        self.assertAlmostEqual(scaled.norm_squared / good.norm_squared, 1.0, places=11)
        for kwargs in ({"eta_max": .1}, {"n_phi": 8, "n_eta": 8}):
            poor = unitary_timelike_coherent_intertwiner(tet, (2.,) * 4, **kwargs)
            self.assertIs(poor.evidence, EvidenceTier.OPEN)
            self.assertFalse(poor.quadrature_converged)

    def test_null_singular_linkage_and_scale(self) -> None:
        singular = SpacetimeTetrahedron.from_intrinsic_coordinates(equal_area_timelike_disphenoid().intrinsic_coordinates, kappa=0.)
        for grid in (32, 128):
            with self.assertRaisesRegex(NotImplementedError, "regulated"):
                unitary_null_coherent_intertwiner(singular, n_grid=grid)
        bundle = coherent_intertwiner_for_tetrahedron(singular, spins=(1,) * 4)
        self.assertIsNone(bundle.unitary_intertwiner)
        self.assertIn("regulated", bundle.unitary_limitation or "")
        with self.assertRaisesRegex(NotImplementedError, "regulated"):
            unitary_null_coherent_intertwiner([(0., 1., 0.), (0., 1., 0.), (0., -2., 0.), (1., 0., 0.)])
        empty = unitary_null_coherent_intertwiner([(0., 1., 0.), (0., 1., 0.), (0., -3., 0.), (1., 0., 0.)])
        self.assertEqual(empty.norm_status, "exact-zero")
        tet = reference_spacetime_tetrahedron(0.)
        base = unitary_null_coherent_intertwiner(tet, gauge_fix_null_boost=True)
        rotated = tet.apply_stabilizer_rotor("01", .35)
        small = unitary_null_coherent_intertwiner([f.intrinsic_flux * 1e-14 for f in rotated.faces], gauge_fix_null_boost=True)
        self.assertAlmostEqual(small.norm_squared * 1e-28 / base.norm_squared, 1.0, places=10)
        self.assertTrue(small.quadrature_converged)

    def test_noninteger_labels_are_not_truncated(self) -> None:
        tet = regular_spacelike_tetrahedron(1.)
        with self.assertRaises(ValueError):
            coherent_intertwiner_for_tetrahedron(tet, spins=(1, 1, 1, 1.5))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            area_matched_spins(tet, 2., minimum_spin=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            unitary_null_coherent_intertwiner(reference_spacetime_tetrahedron(0.), longitudinal_weights=(0, 0, 0, np.bool_(True)))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scan_coherent_contraction(tet.intrinsic_coordinates, (1, 1, 1, 1.5))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "nonzero, resolved"):
            scan_coherent_contraction(tet.intrinsic_coordinates, (2, 0, 0, 0))

    def test_allowed_one_vs_three_su11_and_regular_null_permutations(self) -> None:
        # Allowed 1-vs-3 discrete-series coupling (k_0 = 6 >= k_1 + k_2 + k_3 = 6) converges with exact closure
        fluxes_1v3 = [
            np.array([3.5, 0.0, 0.0]),
            np.array([-3.5 / 3.0, 0.3, 0.0]),
            np.array([-3.5 / 3.0, -0.15, 0.2598076211353316]),
            np.array([-3.5 / 3.0, -0.15, -0.2598076211353316]),
        ]
        allowed = unitary_timelike_coherent_intertwiner(fluxes_1v3, (6.0, 2.0, 2.0, 2.0), kappa=-1.0)
        self.assertEqual(allowed.norm_status, "computed")
        self.assertTrue(allowed.quadrature_converged)
        self.assertLess(allowed.closure_identity_residual, 1e-12)

        # Regular 4-bar ISO(2) linkage is invariant across all 24 permutations of the four faces
        tet0 = reference_spacetime_tetrahedron(0.0)
        base = [f.intrinsic_flux for f in tet0.faces]
        r0 = unitary_null_coherent_intertwiner(base, sharpness=15.0)
        self.assertTrue(r0.quadrature_converged)
        for perm in itertools.permutations(range(4)):
            rp = unitary_null_coherent_intertwiner([base[i] for i in perm], sharpness=15.0)
            self.assertAlmostEqual(rp.norm_squared / r0.norm_squared, 1.0, places=9)
            for i in range(4):
                for j in range(i + 1, 4):
                    oi, oj = perm[i], perm[j]
                    orig = (min(oi, oj), max(oi, oj))
                    self.assertAlmostEqual(rp.pairwise_expectations[(i, j)], r0.pairwise_expectations[orig], places=10)


class TestValidationAndPublicExports(unittest.TestCase):
    def test_validation_guards(self) -> None:
        reg = regular_spacelike_tetrahedron(1.0)
        disp = equal_area_timelike_disphenoid(0.35)
        tet0 = reference_spacetime_tetrahedron(0.0)

        with self.assertRaises(ValueError):
            regular_spacelike_tetrahedron(0.0)
        with self.assertRaises(ValueError):
            equal_area_timelike_disphenoid(1.0, kappa=-1.0)
        with self.assertRaises(ValueError):
            area_matched_spins(reg, -1.0)
        with self.assertRaises(ValueError):
            face_coherent_state(1.0, [0.0, 0.0, 0.0], 1)
        with self.assertRaises(ValueError):
            face_coherent_state(1.0, [1.0, 0.0, 0.0], True)
        with self.assertRaises(ValueError):
            carrier_fischer_metric(0.0, face_spin_carrier(0.0, 1))
        with self.assertRaises(ValueError):
            cw_coherent_intertwiner(reg, (1, 1, 1, True))
        with self.assertRaises(ValueError):
            cw_coherent_intertwiner(reg, (1, 1, 1, 1), invariant_space=closure_invariant_space(-1.0, (1, 1, 1, 1)))
        with self.assertRaises(ValueError):
            cw_coherent_intertwiner_from_fluxes(1.0, [[1, 0, 0]] * 3, (1, 1, 1, 1))
        with self.assertRaises(ValueError):
            unitary_spacelike_coherent_intertwiner(reg, (0.5, 1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            unitary_spacelike_coherent_intertwiner(disp, (1.0, 1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            unitary_spacelike_coherent_intertwiner(reg, (True, 1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            unitary_timelike_coherent_intertwiner(reg, (2.0, 2.0, 2.0, 2.0))
        with self.assertRaises(ValueError):
            unitary_timelike_coherent_intertwiner(disp, (0.25, 0.25, 0.25, 0.25))
        with self.assertRaises(ValueError):
            unitary_timelike_coherent_intertwiner(disp, (True, 2.0, 2.0, 2.0))
        with self.assertRaises(ValueError):
            unitary_null_coherent_intertwiner(reg, sharpness=10.0)
        with self.assertRaises(ValueError):
            unitary_null_coherent_intertwiner(tet0, sharpness=0.0)
        with self.assertRaises(ValueError):
            unitary_null_coherent_intertwiner(
                [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)],
                sharpness=10.0,
            )
        with self.assertRaises(ValueError):
            scan_coherent_contraction(tet0.intrinsic_coordinates, (1, 1, 1, 1), sign=0)

    def test_top_level_package_exports(self) -> None:
        for name in (
            "CWCoherentIntertwiner",
            "CoherentContractionReport",
            "FaceCoherentState",
            "PairedCHComparisonReport",
            "TetrahedronCoherentReport",
            "UnitaryCoherentIntertwinerReport",
            "area_matched_spins",
            "carrier_fischer_metric",
            "classical_dihedral_invariants",
            "coherent_intertwiner_for_tetrahedron",
            "compare_paired_ch_coherent_projection",
            "cw_coherent_intertwiner",
            "cw_coherent_intertwiner_from_fluxes",
            "equal_area_timelike_disphenoid",
            "face_coherent_state",
            "regular_spacelike_tetrahedron",
            "scan_coherent_contraction",
            "unitary_null_coherent_intertwiner",
            "unitary_spacelike_coherent_intertwiner",
            "unitary_timelike_coherent_intertwiner",
        ):
            self.assertTrue(hasattr(tf, name), f"missing export {name}")


if __name__ == "__main__":
    unittest.main()
