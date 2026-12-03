import unittest
from itertools import combinations

import numpy as np
from scipy.linalg import expm

from timelike_foam.conventions import CHSeries, EvidenceTier, FaceCausalType
from timelike_foam.curvature import (
    elliptic_obstruction_formula,
    hyperbolic_obstruction_formula,
)
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.lorentz import (
    bivector_invariants,
    geometric_product,
    lorentz_from_sl2c,
    lorentz_from_versor,
    random_sl2c,
)
from timelike_foam.reconstruction import LorentzianSimplex
from timelike_foam.spacetime_tetrahedron import (
    SpacetimeTetrahedron,
    TetrahedronCausalType,
    TetrahedronCWAlgebra,
    TetrahedronFourFaceCW,
    TetrahedronFrame,
    paired_spacelike_face_timelike_tetrahedron,
    reference_spacetime_tetrahedron,
    scan_tetrahedron_contraction,
    tetrahedron_bipartite_reflection,
    tetrahedron_gaussian_state,
    tetrahedron_matter_probe,
    wick_continuation_residuals,
)
from timelike_foam.stack import reference_two_vertex_geometry


class SpacetimeTetrahedronGeometryTests(unittest.TestCase):
    def test_near_null_signature_and_independent_ambient_invariants(self):
        coords = np.vstack((np.zeros(3), np.eye(3)))
        rng = np.random.default_rng(541)
        lam = lorentz_from_sl2c(random_sl2c(rng))
        for kappa in (1e-15, -1e-15, 0.0, 0.7, -0.7):
            frame = TetrahedronFrame.canonical(kappa, lorentz_matrix=lam)
            tet = SpacetimeTetrahedron.from_intrinsic_coordinates(coords, kappa, frame=frame)
            expect_inertia = (0, 3, 0) if kappa > 0 else (1, 2, 0) if kappa < 0 else (0, 2, 1)
            self.assertEqual(tet.edge_gram_inertia, expect_inertia)
            self.assertAlmostEqual(tet.edge_squares[(0, 1)], -kappa, delta=1e-30)
            self.assertAlmostEqual(tet.volume_trivector_square, kappa / 36.0, delta=1e-16)
            self.assertEqual(tet.wick_partner()[1].fixed_point_at_zero, kappa == 0.0)
            self.assertAlmostEqual(
                geometric_product(tet.volume_trivector, tet.volume_trivector)[0],
                tet.volume_trivector_square, delta=1e-12,
            )
            for face in tet.faces:
                self.assertAlmostEqual(bivector_invariants(face.bivector)[0], face.bivector_square, delta=1e-12)
            for face in tet.faces:
                if face.intrinsic_flux[0] == 0:
                    self.assertIs(face.causal_type, FaceCausalType.SPACELIKE if kappa > 0 else FaceCausalType.TIMELIKE if kappa < 0 else None)

    def test_frame_validation_and_wick_face_matching(self):
        frame = TetrahedronFrame.canonical(1.0)
        with self.assertRaises(ValueError):
            TetrahedronFrame(1.0, 2 * frame.tangent_basis, frame.normal, frame.conjugate_null, frame.origin)
        with self.assertRaises(ValueError):
            TetrahedronFrame(1.0, frame.tangent_basis, frame.normal, np.zeros(4), frame.origin)
        with self.assertRaises(ValueError):
            TetrahedronFrame.canonical(np.nan)
        with self.assertRaises(ValueError):
            TetrahedronFrame.canonical(1.0, lorentz_matrix=np.full((4, 4), np.nan))
        with self.assertRaises(ValueError):
            frame.tangent_basis[0, 0] = 0.0
        with self.assertRaises(ValueError):
            SpacetimeTetrahedron.from_intrinsic_coordinates(np.full((4, 3), np.nan), 0.0)
        tet = reference_spacetime_tetrahedron(0.7)
        partner, _ = tet.wick_partner()
        order = (3, 0, 2, 1)
        reordered = SpacetimeTetrahedron.from_intrinsic_coordinates(
            partner.intrinsic_coordinates[list(order)], partner.kappa,
            labels=tuple(partner.labels[i] for i in order),
        )
        self.assertLess(max(wick_continuation_residuals(tet, reordered)), 1e-12)
        with self.assertRaises(ValueError):
            wick_continuation_residuals(tet, reference_spacetime_tetrahedron(-0.7, labels=(1, 2, 3, 4)))

    def test_three_geometries_frame_closure_q_kappa_and_volume(self):
        cases = (
            (1.0, TetrahedronCausalType.SPACELIKE, (0, 3, 0)),
            (0.0, TetrahedronCausalType.NULL, (0, 2, 1)),
            (-1.0, TetrahedronCausalType.TIMELIKE, (1, 2, 0)),
            (0.37, TetrahedronCausalType.SPACELIKE, (0, 3, 0)),
            (-2.3, TetrahedronCausalType.TIMELIKE, (1, 2, 0)),
        )
        for kappa, want_type, want_inertia in cases:
            tet = reference_spacetime_tetrahedron(kappa)
            self.assertIs(tet.evidence, EvidenceTier.EXACT)
            self.assertIs(tet.causal_type, want_type)
            self.assertEqual(tet.edge_gram_inertia, want_inertia)
            self.assertLess(tet.frame.metric_residual(), 1e-13)
            self.assertLess(tet.closure_residual, 1e-13)
            self.assertLess(tet.intrinsic_flux_closure_residual, 1e-13)
            self.assertAlmostEqual(
                tet.volume_trivector_square,
                kappa * (tet.coordinate_volume**2),
                places=12,
            )

            for face in tet.faces:
                self.assertLess(face.simplicity_residual, 1e-13)
                self.assertLess(face.normal_orthogonality_residual, 1e-13)
                # Face-area quadratic form is literally Q_kappa(F_0, |F_perp|)
                f0, f1, f2 = face.intrinsic_flux
                q_kappa = f0 * f0 + kappa * (f1 * f1 + f2 * f2)
                self.assertAlmostEqual(-face.bivector_square, q_kappa, places=12)
                if kappa > 0.0:
                    self.assertIs(face.causal_type, FaceCausalType.SPACELIKE)
                    self.assertEqual(face.bivector_kind, "elliptic")
                elif kappa == 0.0:
                    # Bargmann pairing recovers |F_perp| even though kappa=0 drops it from B^2
                    self.assertAlmostEqual(
                        face.bargmann_null_area, float(np.hypot(f1, f2)), places=12
                    )

        # At kappa = 0, a face containing the null ray has metric_area == 0 but positive Bargmann area
        null_tet = SpacetimeTetrahedron.from_intrinsic_coordinates(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            kappa=0.0,
        )
        self.assertAlmostEqual(null_tet.metric_three_volume, 0.0, places=14)
        self.assertAlmostEqual(null_tet.bargmann_three_volume, 1.0 / 6.0, places=14)
        null_faces = [face for face in null_tet.faces if face.causal_type is None]
        self.assertEqual(len(null_faces), 2)
        for face in null_faces:
            self.assertAlmostEqual(face.metric_area, 0.0, places=14)
            self.assertGreater(face.bargmann_null_area, 0.4)
            self.assertEqual(face.bivector_kind, "parabolic")

    def test_lorentz_frame_covariance(self):
        rng = np.random.default_rng(2026)
        lam = lorentz_from_sl2c(random_sl2c(rng))
        for kappa in (1.0, 0.0, -1.0):
            ref = reference_spacetime_tetrahedron(kappa)
            boosted_frame = TetrahedronFrame.canonical(kappa, lorentz_matrix=lam, origin=(0.2, -0.3, 0.5, 0.1))
            boosted = SpacetimeTetrahedron.from_intrinsic_coordinates(
                ref.intrinsic_coordinates, kappa=kappa, frame=boosted_frame
            )
            self.assertLess(boosted.frame.metric_residual(), 1e-11)
            self.assertLess(boosted.closure_residual, 1e-11)
            for edge, val in ref.edge_squares.items():
                self.assertAlmostEqual(boosted.edge_squares[edge], val, places=10)
            for f_ref, f_b in zip(ref.faces, boosted.faces, strict=True):
                self.assertAlmostEqual(f_ref.bivector_square, f_b.bivector_square, places=10)

    def test_stabilizer_rotors_preserve_geometry_across_three_geometries(self):
        for kappa in (1.0, 0.0, -1.0, -0.4):
            tet = reference_spacetime_tetrahedron(kappa)
            for axis in ("01", "02", "12"):
                versor = tet.frame.stabilizer_rotor(axis, 0.42)
                lam = lorentz_from_versor(versor)
                # Normal N(kappa) is stabilized identically in all three geometries
                self.assertLess(float(np.linalg.norm(lam @ tet.frame.normal - tet.frame.normal)), 1e-12)
                rotated = tet.apply_stabilizer_rotor(axis, 0.42)
                rebuilt = rotated.frame.origin + rotated.intrinsic_coordinates @ rotated.frame.tangent_basis
                self.assertLess(float(np.linalg.norm(rebuilt - rotated.spacetime_coordinates)), 1e-12)
                self.assertLess(rotated.closure_residual, 1e-12)
                for edge, val in tet.edge_squares.items():
                    self.assertAlmostEqual(rotated.edge_squares[edge], val, places=11)
                for f_old, f_new in zip(tet.faces, rotated.faces, strict=True):
                    self.assertAlmostEqual(f_old.bivector_square, f_new.bivector_square, places=11)

    def test_signed_length_reconstruction_all_three_inertias_and_rejection(self):
        for kappa, want_type in (
            (1.0, TetrahedronCausalType.SPACELIKE),
            (-1.0, TetrahedronCausalType.TIMELIKE),
            (0.0, TetrahedronCausalType.NULL),
        ):
            original = reference_spacetime_tetrahedron(kappa, labels=(1, 2, 3, 4))
            rebuilt = SpacetimeTetrahedron.from_edge_squares(
                original.labels,
                original.edge_squares,
                null_heights=original.intrinsic_coordinates[:, 0] if kappa == 0.0 else None,
            )
            self.assertIs(rebuilt.causal_type, want_type)
            self.assertEqual(rebuilt.edge_gram_inertia, original.edge_gram_inertia)
            self.assertLess(rebuilt.closure_residual, 1e-12)
            for edge, val in original.edge_squares.items():
                self.assertAlmostEqual(rebuilt.edge_squares[edge], val, places=11)
            for f_orig, f_new in zip(original.faces, rebuilt.faces, strict=True):
                self.assertAlmostEqual(f_orig.metric_area, f_new.metric_area, places=10)

        # Changing Bargmann null_heights leaves all six null edge squares invariant
        null_orig = reference_spacetime_tetrahedron(0.0)
        alt_null = SpacetimeTetrahedron.from_edge_squares(
            null_orig.labels,
            null_orig.edge_squares,
            null_heights=(0.0, 2.1, -0.8, 0.4),
        )
        for edge, val in null_orig.edge_squares.items():
            self.assertAlmostEqual(alt_null.edge_squares[edge], val, places=12)
        self.assertNotAlmostEqual(alt_null.bargmann_three_volume, null_orig.bargmann_three_volume, places=3)

        # Non-Minkowski inertia (2, 1, 0) must be rejected
        bad_edges = {
            (0, 1): 1.0,
            (0, 2): 1.0,
            (0, 3): -1.0,
            (1, 2): 2.0,
            (1, 3): 0.0,
            (2, 3): 0.0,
        }
        with self.assertRaises(ValueError):
            SpacetimeTetrahedron.from_edge_squares((0, 1, 2, 3), bad_edges)

    def test_extraction_from_lorentzian_simplex_facets_including_null(self):
        geom = reference_two_vertex_geometry()
        for simp in (geom.left.simplex, geom.right.simplex):
            for facet in combinations(simp.labels, 4):
                extracted = SpacetimeTetrahedron.from_simplex_facet(simp, facet)
                self.assertEqual(extracted.causal_type.value, simp.facet_causal_character(facet))
                self.assertLess(extracted.frame.metric_residual(), 1e-12)
                self.assertLess(extracted.closure_residual, 1e-12)
                for edge, val in extracted.edge_squares.items():
                    self.assertAlmostEqual(val, simp.edge_squared(*edge), places=11)

        # Also extract a null tetrahedral facet from a nondegenerate 4-simplex
        inv_s2 = 1.0 / np.sqrt(2.0)
        null_simplex = LorentzianSimplex(
            (0, 1, 2, 3, 4),
            np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [inv_s2, 0.0, 0.0, inv_s2],
                    [0.3 * inv_s2, 1.1, 0.2, 0.3 * inv_s2],
                    [-0.2 * inv_s2, 0.1, 1.2, -0.2 * inv_s2],
                    [inv_s2, 0.2, -0.3, -inv_s2],
                ]
            ),
        )
        null_facet = SpacetimeTetrahedron.from_simplex_facet(null_simplex, (0, 1, 2, 3))
        self.assertIs(null_facet.causal_type, TetrahedronCausalType.NULL)
        self.assertEqual(null_facet.edge_gram_inertia, (0, 2, 1))
        self.assertLess(null_facet.closure_residual, 1e-13)
        self.assertLess(null_facet.frame.metric_residual(), 1e-13)

    def test_wick_duality_and_c_minus_2_contraction(self):
        sp = reference_spacetime_tetrahedron(1.0)
        partner, report = sp.wick_partner()
        self.assertIs(partner.causal_type, TetrahedronCausalType.TIMELIKE)
        self.assertFalse(report.fixed_point_at_zero)
        self.assertLess(report.plane_wick_residual, 1e-13)

        null_tet = reference_spacetime_tetrahedron(0.0)
        null_partner, null_report = null_tet.wick_partner()
        self.assertIs(null_partner.causal_type, TetrahedronCausalType.NULL)
        self.assertTrue(null_report.fixed_point_at_zero)
        self.assertLess(null_report.plane_wick_residual, 1e-13)

        # The report checks the tetrahedron itself: the partner's edge squares and
        # face invariants are the kappa forms continued to c_0 -> i c_0.
        for kappa in (1.0, 0.3, 0.0, -1.0):
            tet = reference_spacetime_tetrahedron(kappa)
            _, wick = tet.wick_partner()
            self.assertLess(wick.edge_wick_residual, 1e-13)
            self.assertLess(wick.face_wick_residual, 1e-13)
            # Negative control: a tetrahedron is not its own Wick partner unless kappa = 0.
            edge_self, face_self = wick_continuation_residuals(tet, tet)
            if kappa == 0.0:
                self.assertLess(max(edge_self, face_self), 1e-13)
            else:
                self.assertGreater(min(edge_self, face_self), 0.1)

        for sign in (-1, 1):
            scan = scan_tetrahedron_contraction(sign=sign)
            self.assertAlmostEqual(scan.fitted_rotor_slope, -2.0, delta=0.05)
            self.assertAlmostEqual(scan.fitted_bivector_slope, -2.0, delta=0.05)
            self.assertLess(scan.points[-1].rotor_action_error, scan.points[0].rotor_action_error)

    def test_shared_timelike_tetrahedron_and_intertwiner_bridge(self):
        tet = paired_spacelike_face_timelike_tetrahedron()
        self.assertIs(tet.causal_type, TetrahedronCausalType.TIMELIKE)
        hints = tuple(face.ch_series_hint for face in tet.faces)
        self.assertEqual(
            hints,
            (
                CHSeries.DISCRETE_PLUS,
                CHSeries.DISCRETE_MINUS,
                CHSeries.DISCRETE_PLUS,
                CHSeries.DISCRETE_MINUS,
            ),
        )
        shared = tet.to_shared_timelike_tetrahedron(gamma=1.2, k_override=1.5)
        shared.validate_paired_discrete_backend()
        basis = TimelikeIntertwinerBasis.paired_discrete_series(shared, cutoff=4)
        self.assertEqual(basis.dimension, 2)
        self.assertLess(max(basis.invariance_residuals().values()), 1e-13)
        # The override ignores geometry; the residuals expose the mismatch.
        for face, label, residual in zip(tet.faces, shared.faces, shared.area_formula_residuals(), strict=True):
            self.assertAlmostEqual(label.area, face.metric_area, places=14)
            self.assertAlmostEqual(residual, face.metric_area - 1.2 * np.sqrt(1.5 * 0.5), places=14)

    def test_bridge_labels_are_consistent_with_geometric_areas(self):
        tet = paired_spacelike_face_timelike_tetrahedron()
        for gamma in (1.2, 0.3, 0.05):
            shared = tet.to_shared_timelike_tetrahedron(gamma=gamma)
            for label, residual in zip(shared.faces, shared.area_formula_residuals(), strict=True):
                self.assertGreaterEqual(label.k, 1.5)  # k = 1 would label zero area
                self.assertEqual(2 * label.k, round(2 * label.k))
                # nearest admissible label: no other half-integer k >= 3/2 does better
                best = min(
                    abs(gamma * np.sqrt(k * (k - 1.0)) - label.area)
                    for k in np.arange(1.5, label.k + 2.0, 0.5)
                )
                self.assertAlmostEqual(abs(residual), best, places=14)
        fine = tet.to_shared_timelike_tetrahedron(gamma=0.05)
        self.assertLess(max(abs(r) for r in fine.area_formula_residuals()), 0.01)

        mixed = reference_spacetime_tetrahedron(-1.0)
        with self.assertRaises(ValueError):
            mixed.to_shared_timelike_tetrahedron(gamma=1.2)  # a timelike face has A < gamma/2
        shared = mixed.to_shared_timelike_tetrahedron(gamma=0.5)
        for face, label in zip(mixed.faces, shared.faces, strict=True):
            if face.causal_type is FaceCausalType.TIMELIKE:
                self.assertAlmostEqual(
                    0.5 * np.sqrt(label.continuous_s**2 + 0.25), face.metric_area, places=13
                )

    def test_discrete_hints_follow_outward_face_normals(self):
        tet = paired_spacelike_face_timelike_tetrahedron()

        def hints(tetrahedron):
            return tuple(face.ch_series_hint for face in tetrahedron.faces)

        expected = hints(tet)
        mirrored = tet.intrinsic_coordinates.copy()
        mirrored[:, 2] *= -1.0
        self.assertEqual(
            hints(SpacetimeTetrahedron.from_intrinsic_coordinates(mirrored, kappa=-1.0, labels=tet.labels)),
            expected,
        )
        points = np.vstack([tet.spacetime_coordinates, [0.2, 0.4, 0.5, 1.3]])
        for seed in range(6):
            boost = lorentz_from_sl2c(random_sl2c(np.random.default_rng(seed)))
            simplex = LorentzianSimplex((1, 2, 3, 4, 5), (boost @ points.T).T)
            self.assertEqual(hints(SpacetimeTetrahedron.from_simplex_facet(simplex, (1, 2, 3, 4))), expected)
        reversed_time = LorentzianSimplex((1, 2, 3, 4, 5), points * np.array([-1.0, 1.0, 1.0, 1.0]))
        swap = {CHSeries.DISCRETE_PLUS: CHSeries.DISCRETE_MINUS, CHSeries.DISCRETE_MINUS: CHSeries.DISCRETE_PLUS}
        self.assertEqual(
            hints(SpacetimeTetrahedron.from_simplex_facet(reversed_time, (1, 2, 3, 4))),
            tuple(swap[h] for h in expected),
        )


class SpacetimeTetrahedronCWAndMatterTests(unittest.TestCase):
    def test_combined_cw_generators_act_as_ambient_stabilizer(self):
        # Checking Lie brackets alone is insufficient: compare the actual
        # finite adjoint action on q and u with the independently embedded rotor.
        for kappa in (0.3, 0.0, -0.7):
            frame = TetrahedronFrame.canonical(kappa)
            tangent = frame.tangent_basis.T
            for with_partner in (False, True):
                cw = TetrahedronCWAlgebra.create(kappa, include_bargmann_partner=with_partner)
                alg = cw.algebra
                q_basis = np.column_stack([alg.generator(f"q{i}").linear_coefficients() for i in range(3)])
                if with_partner:
                    u0 = (1 / np.sqrt(2)) * (alg.generator("n+") - kappa * alg.generator("n-"))
                else:
                    u0 = alg.generator("u0")
                u_basis = np.column_stack([
                    u0.linear_coefficients(), alg.generator("u1").linear_coefficients(), alg.generator("u2").linear_coefficients()
                ])
                for axis, gen in zip(("01", "02", "12"), cw.total_generators, strict=True):
                    theta = 0.43
                    lam = lorentz_from_versor(frame.stabilizer_rotor(axis, theta))
                    ambient_action = np.linalg.lstsq(tangent, lam @ tangent, rcond=None)[0]
                    derivation, preserve_form = alg.osp_derivation_matrix(gen)
                    self.assertLess(preserve_form, 1e-12)
                    action = expm(1j * theta * derivation)
                    self.assertLess(np.linalg.norm(action @ q_basis - q_basis @ ambient_action), 1e-12)
                    self.assertLess(np.linalg.norm(action @ u_basis - u_basis @ ambient_action), 1e-12)

    def test_cw_stabilizer_and_four_face_closure_across_three_geometries(self):
        for kappa in (1.0, 0.0, -1.0, 0.37, -2.3):
            for with_bargmann in (False, True):
                cw_tet = TetrahedronCWAlgebra.create(kappa, include_bargmann_partner=with_bargmann)
                residuals = cw_tet.algebra_residuals()
                for name, value in residuals.items():
                    self.assertLess(value, 1e-13, msg=f"CW residual {name} failed for kappa={kappa}")

        for kappa in (1.0, 0.0, -1.0):
            four_face = TetrahedronFourFaceCW.create(kappa)
            res = four_face.closure_algebra_residuals()
            self.assertLess(res["total_closure_g_kappa"], 1e-13)
            self.assertLess(res["inter_face_commute"], 1e-13)

    def test_tetrahedron_matter_probe_across_three_geometries(self):
        theta = 0.5
        sp_probe = tetrahedron_matter_probe(reference_spacetime_tetrahedron(1.0), holonomy_angle=theta)
        null_probe = tetrahedron_matter_probe(reference_spacetime_tetrahedron(0.0), holonomy_angle=theta)
        tl_probe = tetrahedron_matter_probe(reference_spacetime_tetrahedron(-1.0), holonomy_angle=theta)

        for probe in (sp_probe, null_probe, tl_probe):
            self.assertIs(probe.evidence, EvidenceTier.MODEL)
            self.assertLess(probe.spin_lift_residual, 1e-13)
            self.assertGreater(probe.metric_defect, 0.0)
            self.assertTrue(probe.focusing.admissible)

        # Elliptic, hyperbolic, and parabolic obstruction formulas match exactly
        self.assertAlmostEqual(
            sp_probe.spectral_obstruction.real, elliptic_obstruction_formula(theta), places=12
        )
        self.assertAlmostEqual(
            tl_probe.spectral_obstruction.real, hyperbolic_obstruction_formula(theta), places=12
        )
        # Null holonomy escapes spectral obstruction while H-metric defect sees theta^2 / 2
        self.assertLess(abs(null_probe.spectral_obstruction), 1e-14)
        self.assertAlmostEqual(null_probe.metric_defect, 0.5 * theta * theta, places=12)

        # The focusing source scales with the mean face area: metric areas for
        # non-null faces, the Bargmann area only where a face is null.
        for kappa, probe in ((1.0, sp_probe), (0.0, null_probe), (-1.0, tl_probe)):
            faces = reference_spacetime_tetrahedron(kappa).faces
            scale = np.mean([f.metric_area if f.causal_type is not None else f.bargmann_null_area for f in faces])
            self.assertAlmostEqual(probe.focusing.potential[0, 0].real, 0.05 * scale, places=14)
        for f in reference_spacetime_tetrahedron(1.0).faces:
            self.assertGreater(f.bargmann_null_area, 0.0)  # nonzero off the null case: not an area to add

    def test_focusing_admissibility_to_cw_gaussian_positivity_bridge(self):
        for kappa in (1.0, 0.0, -1.0):
            test_probe = tetrahedron_matter_probe(reference_spacetime_tetrahedron(kappa), holonomy_angle=0.5)
            self.assertTrue(test_probe.focusing.admissible)
            self.assertTrue(tetrahedron_gaussian_state(test_probe.focusing.focusing_operator).is_positive_state)
        tet = reference_spacetime_tetrahedron(-1.0)
        admissible_probe = tetrahedron_matter_probe(tet, focusing_coupling=0.05)
        self.assertTrue(admissible_probe.focusing.admissible)
        report_ok = tetrahedron_gaussian_state(admissible_probe.focusing.focusing_operator, thermal_scale=0.5)
        self.assertTrue(report_ok.is_positive_state)

        # Negative control 1: sub-uncertainty thermal_scale < 1/2 fails Robertson-Schrodinger
        report_sub = tetrahedron_gaussian_state(admissible_probe.focusing.focusing_operator, thermal_scale=0.4)
        self.assertFalse(report_sub.is_positive_state)

        # Negative control 2: inadmissible focusing operator (Morse index > 0) fails positivity
        inadmissible_probe = tetrahedron_matter_probe(tet, focusing_coupling=20.0)
        self.assertFalse(inadmissible_probe.focusing.admissible)
        report_morse = tetrahedron_gaussian_state(inadmissible_probe.focusing.focusing_operator, thermal_scale=0.75)
        self.assertFalse(report_morse.is_positive_state)

        # Negative control 3: fermionic skew norm > 1 fails Theorem 3.5
        bad_skew = np.array(
            [[0.0, 1.2, 0.0, 0.0], [-1.2, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.3], [0.0, 0.0, -0.3, 0.0]]
        )
        report_fer = tetrahedron_gaussian_state(
            admissible_probe.focusing.focusing_operator, thermal_scale=0.75, fermionic_skew=bad_skew
        )
        self.assertFalse(report_fer.is_positive_state)

    def test_tetrahedron_bipartite_reflection_and_liebs_pi_flux_rule(self):
        # Tetrahedral 4-cycle 0-1-3-2-0 has length 4 = 0 mod 4:
        # 1) Canonical pi-flux sign (+, -) satisfies full A_+ (Prop 5.5(iii)) and even A_+^{0}
        pi_pos_neg_full = tetrahedron_bipartite_reflection(
            t_cross_02=1.0, t_cross_13=-1.0, density_coupling=0.25
        )
        pi_pos_neg_even = tetrahedron_bipartite_reflection(
            t_cross_02=1.0, t_cross_13=-1.0, density_coupling=0.25, even_only=True
        )
        self.assertEqual(pi_pos_neg_full.gram_matrix.shape, (16, 16))
        self.assertEqual(pi_pos_neg_even.gram_matrix.shape, (8, 8))
        self.assertTrue(pi_pos_neg_full.reflection_positive)
        self.assertTrue(pi_pos_neg_even.reflection_positive)
        self.assertGreater(pi_pos_neg_full.minimum_eigenvalue, 0.0)

        # 2) Flipped pi-flux sign (-, +) reverses the odd sector (Cor 5.3): fails full A_+, passes A_+^{0}
        pi_neg_pos_full = tetrahedron_bipartite_reflection(
            t_cross_02=-1.0, t_cross_13=1.0, density_coupling=0.25
        )
        pi_neg_pos_even = tetrahedron_bipartite_reflection(
            t_cross_02=-1.0, t_cross_13=1.0, density_coupling=0.25, even_only=True
        )
        self.assertFalse(pi_neg_pos_full.reflection_positive)
        self.assertLess(pi_neg_pos_full.minimum_eigenvalue, -1.0)
        self.assertTrue(pi_neg_pos_even.reflection_positive)
        self.assertAlmostEqual(
            pi_neg_pos_even.minimum_eigenvalue, pi_pos_neg_even.minimum_eigenvalue, places=12
        )

        # 3) Zero flux (+, +) fails already on the even subalgebra A_+^{0} (Prop 5.6)
        zero_flux_full = tetrahedron_bipartite_reflection(
            t_cross_02=1.0, t_cross_13=1.0, density_coupling=0.25
        )
        zero_flux_even = tetrahedron_bipartite_reflection(
            t_cross_02=1.0, t_cross_13=1.0, density_coupling=0.25, even_only=True
        )
        self.assertFalse(zero_flux_full.reflection_positive)
        self.assertFalse(zero_flux_even.reflection_positive)
        self.assertLess(zero_flux_even.minimum_eigenvalue, -1.0)
        # At beta=0 the trace is independent of hopping and flux.
        self.assertTrue(tetrahedron_bipartite_reflection(t_cross_13=1, beta=0).reflection_positive)

    def test_gaussian_state_input_validation(self):
        # Negative/zero/non-finite thermal_scale must raise (including double-negative (-F, -scale))
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(-np.eye(2), thermal_scale=-1.0)
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(np.eye(2), thermal_scale=0.0)
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(np.eye(2), thermal_scale=float("nan"))

        # Non-Hermitian, singular, and non-square focusing operators must raise
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(np.array([[1.0, 1.0], [0.0, 1.0]]))
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(np.diag([1.0, 0.0]))
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(1e-15 * np.array([[1.0, 1.0], [0.0, 1.0]]))
        with self.assertRaises(ValueError):
            tetrahedron_gaussian_state(np.eye(2), fermionic_skew=np.array([[0, 1j], [-1j, 0]]))

    def test_scale_invariance_and_geometry_input_validation(self):
        # 1e-4-scaled tetrahedra must construct cleanly across all three geometries and constructors
        scale = 1e-4
        for kappa, want_type in (
            (1.0, TetrahedronCausalType.SPACELIKE),
            (-1.0, TetrahedronCausalType.TIMELIKE),
            (0.0, TetrahedronCausalType.NULL),
        ):
            ref = reference_spacetime_tetrahedron(kappa)
            tiny = SpacetimeTetrahedron.from_intrinsic_coordinates(
                scale * ref.intrinsic_coordinates, kappa=kappa
            )
            self.assertIs(tiny.causal_type, want_type)
            self.assertEqual(tiny.edge_gram_inertia, ref.edge_gram_inertia)
            self.assertEqual(
                tuple(face.causal_type for face in tiny.faces),
                tuple(face.causal_type for face in ref.faces),
            )
            self.assertLess(tiny.closure_residual, 1e-13 * (scale**2))

            rebuilt = SpacetimeTetrahedron.from_edge_squares(
                tiny.labels,
                tiny.edge_squares,
                null_heights=tiny.intrinsic_coordinates[:, 0] if kappa == 0.0 else None,
            )
            self.assertIs(rebuilt.causal_type, want_type)
            self.assertEqual(rebuilt.edge_gram_inertia, tiny.edge_gram_inertia)
            for edge, val in tiny.edge_squares.items():
                self.assertAlmostEqual(rebuilt.edge_squares[edge], val, delta=1e-12 * (scale**2))

        # Scaled simplex facet extraction (including null facet)
        inv_s2 = 1.0 / np.sqrt(2.0)
        tiny_simplex = LorentzianSimplex(
            (0, 1, 2, 3, 4),
            scale
            * np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [inv_s2, 0.0, 0.0, inv_s2],
                    [0.3 * inv_s2, 1.1, 0.2, 0.3 * inv_s2],
                    [-0.2 * inv_s2, 0.1, 1.2, -0.2 * inv_s2],
                    [inv_s2, 0.2, -0.3, -inv_s2],
                ]
            ),
        )
        tiny_null_facet = SpacetimeTetrahedron.from_simplex_facet(tiny_simplex, (0, 1, 2, 3))
        self.assertIs(tiny_null_facet.causal_type, TetrahedronCausalType.NULL)
        self.assertEqual(tiny_null_facet.edge_gram_inertia, (0, 2, 1))
        self.assertLess(tiny_null_facet.closure_residual, 1e-13 * (scale**2))

        # Frame transform, Barbero-Immirzi gamma, and contraction scan validation
        frame = TetrahedronFrame.canonical(-1.0)
        with self.assertRaises(ValueError):
            frame.transform(2.0 * np.eye(4))
        with self.assertRaises(ValueError):
            frame.transform(np.eye(3))
        with self.assertRaises(ValueError):
            frame.transform(np.eye(4), translation=(0.0, 0.0, 0.0))

        paired = paired_spacelike_face_timelike_tetrahedron()
        with self.assertRaises(ValueError):
            paired.to_shared_timelike_tetrahedron(gamma=0.0, k_override=1.5)
        with self.assertRaises(ValueError):
            paired.to_shared_timelike_tetrahedron(gamma=-1.0, k_override=1.5)

        with self.assertRaises(ValueError):
            scan_tetrahedron_contraction(velocity=0.0)
        with self.assertRaises(ValueError):
            scan_tetrahedron_contraction(speeds=(4.0, 4.0))
        with self.assertRaises(ValueError):
            scan_tetrahedron_contraction(speeds=(4.0,))


if __name__ == "__main__":
    unittest.main()
