"""Tests for global shared-tetrahedron dual spin connection across Euclidean, Lorentzian, and Carroll geometries."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.linalg import block_diag, expm, logm

from timelike_foam.bulk_connection import (
    _EUCLIDEAN_GAMMA,
    _LORENTZIAN_GAMMA_UP,
    BulkDomainError,
    ComplexSpinConnection,
    _near_flat_principal_spin_lift,
    _spin4_from_skew,
    _spin13_from_lorentz_generator,
    build_complex_spin_connection,
    canonical_simplex_observer,
    carroll_spin_matrix,
    global_spin_lift,
)
from timelike_foam.bulk_geometry import (
    evaluate_carroll_bulk_regge,
    evaluate_complex_regge,
)
from timelike_foam.bulk_regge import (
    bulk_spin_connection,
    evaluate_bulk_regge,
    flat_radial_squares,
    regular_bulk_boundary,
)
from timelike_foam.conventions import EvidenceTier, FaceCausalType
from timelike_foam.curvature import (
    dirac_fiber_metric,
    euclidean_gamma_matrices,
    holonomy_metric_defect,
    lorentzian_gamma_matrices,
)
from timelike_foam.hinge_star import spinor_vector_action
from timelike_foam.lorentz import (
    MINKOWSKI_METRIC,
    PAULI,
    lorentz_from_sl2c,
    random_sl2c,
)
from timelike_foam.simplicial_complex import (
    SimplicialFourComplex,
    asymmetric_one_to_five_coordinates,
    carroll_connected_coordinates,
    mixed_causal_lorentzian_coordinates,
    nested_subdivision_complex,
    one_to_five_complex,
    pachner_two_to_four_complex,
    refinement_ladder,
    regular_one_to_five_coordinates,
)
from timelike_foam.spacetime_four_simplex import SpacetimeFourSimplex
from timelike_foam.spacetime_tetrahedron import TetrahedronCausalType


def _euclidean_vector_action(spinor: np.ndarray) -> np.ndarray:
    gamma = euclidean_gamma_matrices()
    inv_u = np.linalg.inv(spinor)
    out = np.zeros((4, 4), dtype=float)
    for col in range(4):
        moved = spinor @ gamma[col] @ inv_u
        for row in range(4):
            out[row, col] = float(np.trace(gamma[row] @ moved).real / 4.0)
    return out


class BulkConnectionTests(unittest.TestCase):
    def test_flat_identity_across_regimes_and_complexes(self) -> None:
        complexes = (*refinement_ladder(), pachner_two_to_four_complex())
        for cpx in complexes:
            coords = carroll_connected_coordinates(cpx)
            is_nested = len(cpx.simplices) > 5
            for kappa in (1.0, 0.25, 1.0 / 1024.0, -1.0, -0.25, -1.0 / 1024.0):
                tol = 1e-10 if (is_nested and abs(kappa) < 1e-2) else 1e-11
                geom = evaluate_complex_regge(cpx, coords, kappa=kappa)
                conn = build_complex_spin_connection(geom)
                self.assertIsInstance(conn, ComplexSpinConnection)
                self.assertIs(conn.evidence, EvidenceTier.EXACT)
                self.assertEqual(conn.kappa, kappa)
                self.assertIsNone(conn.carroll_shear_links)
                self.assertEqual(len(conn.fiber_metrics), len(cpx.simplices))
                self.assertLess(max(conn.shape_residual, conn.spin_residual, conn.hinge_residual), tol)
                self.assertEqual(conn.carroll_shear_defect, 0.0)
                self.assertLess(conn.max_holonomy_commutator, tol)

                for i, j in cpx.dual_edges:
                    np.testing.assert_allclose(
                        conn.rotations[(i, j)] @ conn.rotations[(j, i)], np.eye(4), atol=tol
                    )
                    np.testing.assert_allclose(
                        conn.links[(i, j)] @ conn.links[(j, i)], np.eye(4), atol=tol
                    )
                    np.testing.assert_allclose(
                        conn.rotations[(i, j)] @ conn.shared_facet_normals[(j, i)],
                        -conn.shared_facet_normals[(i, j)],
                        atol=tol,
                    )

                for s_idx in range(len(cpx.simplices)):
                    if kappa > 0.0:
                        np.testing.assert_allclose(conn.observers[s_idx], [1.0, 0.0, 0.0, 0.0], atol=1e-14)
                        np.testing.assert_allclose(conn.fiber_metrics[s_idx], np.eye(4), atol=1e-14)
                    else:
                        obs = conn.observers[s_idx]
                        self.assertGreater(float(obs[0]), 0.0)
                        self.assertAlmostEqual(float(obs @ MINKOWSKI_METRIC @ obs), 1.0, places=12)
                        h_mat = conn.fiber_metrics[s_idx]
                        np.testing.assert_allclose(h_mat, h_mat.conj().T, atol=1e-12)
                        self.assertGreater(float(np.linalg.eigvalsh(h_mat)[0]), 0.0)

                for m_loop, u_loop in conn.hinge_holonomies.values():
                    np.testing.assert_allclose(m_loop, np.eye(4), atol=tol)
                    np.testing.assert_allclose(u_loop, np.eye(4), atol=tol)

            geom0 = evaluate_carroll_bulk_regge(cpx, coords)
            conn0 = build_complex_spin_connection(geom0)
            self.assertEqual(conn0.kappa, 0.0)
            self.assertIsNotNone(conn0.carroll_shear_links)
            self.assertLess(max(conn0.shape_residual, conn0.spin_residual, conn0.hinge_residual), 1e-11)
            self.assertLess(conn0.carroll_shear_defect, 1e-22)
            self.assertLess(conn0.max_holonomy_commutator, 1e-12)
            for s_idx in range(len(cpx.simplices)):
                np.testing.assert_allclose(conn0.observers[s_idx], [1.0, 0.0, 0.0, 0.0], atol=1e-14)
                np.testing.assert_allclose(conn0.fiber_metrics[s_idx], np.eye(4), atol=1e-14)
            for i, j in cpx.dual_edges:
                np.testing.assert_allclose(conn0.links[(i, j)], np.eye(4), atol=1e-12)
                assert conn0.carroll_shear_links is not None
                np.testing.assert_allclose(conn0.carroll_shear_links[(i, j)], np.eye(4), atol=1e-12)
            for m_loop, u_loop in conn0.hinge_holonomies.values():
                np.testing.assert_allclose(m_loop, np.eye(4), atol=1e-11)
                np.testing.assert_allclose(u_loop, np.eye(4), atol=1e-11)

    def test_curved_euclidean_one_to_five_matches_bulk_regge_in_aligned_gauge(self) -> None:
        boundary = regular_bulk_boundary()
        s0 = flat_radial_squares(boundary)
        s_curved = s0 + np.array([0.002, -0.0015, 0.001, -0.0005, 0.0008])

        pr18_geom = evaluate_bulk_regge(boundary, s_curved)
        pr18_conn = bulk_spin_connection(pr18_geom)

        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()
        geom = evaluate_complex_regge(c15, coords, s_curved, kappa=1.0)
        conn = build_complex_spin_connection(geom)
        self.assertLess(max(conn.shape_residual, conn.spin_residual, conn.hinge_residual), 1e-12)
        self.assertGreater(conn.max_holonomy_commutator, 1e-4)

        # 1. Exact aligned-gauge match against bulk_regge.bulk_spin_connection
        aligned_simplices = tuple(
            SpacetimeFourSimplex.from_coordinates(
                np.vstack([pr18_geom.embeddings[idx][v] for v in sigma]),
                kappa=1.0,
                labels=sigma,
            )
            for idx, sigma in enumerate(c15.simplices)
        )
        aligned_geom = replace(geom, simplices=aligned_simplices)
        aligned_conn = build_complex_spin_connection(aligned_geom)
        for i, j in c15.dual_edges:
            np.testing.assert_allclose(
                aligned_conn.rotations[(i, j)], pr18_conn.rotations[(i, j)], atol=1e-12
            )
            np.testing.assert_allclose(
                aligned_conn.translations[(i, j)], pr18_conn.translations[(i, j)], atol=1e-12
            )
            np.testing.assert_allclose(
                aligned_conn.links[(i, j)], pr18_conn.links[(i, j)], atol=1e-12
            )

        # 2. Eigenbasis-reconstructed connection equals PR #18 up to exact Spin(4) gauge Q_i
        q_rot: list[np.ndarray] = []
        tilde_q: list[np.ndarray] = []
        for idx in range(5):
            e_sim = (geom.simplices[idx].coordinates[1:] - geom.simplices[idx].coordinates[0]).T
            e_emb = (aligned_simplices[idx].coordinates[1:] - aligned_simplices[idx].coordinates[0]).T
            q_i = e_emb @ np.linalg.inv(e_sim)
            q_rot.append(q_i)
            tilde_q.append(global_spin_lift(q_i, kappa=1.0))

        z2_signs = [1.0]
        for j in range(1, 5):
            conj_link = tilde_q[0] @ conn.links[(0, j)] @ tilde_q[j].conj().T
            z2_signs.append(
                1.0 if float(np.linalg.norm(conj_link - pr18_conn.links[(0, j)])) < 1e-12 else -1.0
            )

        for i, j in c15.dual_edges:
            np.testing.assert_allclose(
                q_rot[i] @ conn.rotations[(i, j)] @ q_rot[j].T,
                pr18_conn.rotations[(i, j)],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                tilde_q[i] @ conn.links[(i, j)] @ tilde_q[j].conj().T,
                z2_signs[i] * z2_signs[j] * pr18_conn.links[(i, j)],
                atol=1e-12,
            )
        for h in c15.interior_triangles:
            cyc = c15.hinge_cycles[h]
            s_base = cyc[0]
            u_pr18 = (
                pr18_conn.links[(cyc[0], cyc[1])]
                @ pr18_conn.links[(cyc[1], cyc[2])]
                @ pr18_conn.links[(cyc[2], cyc[0])]
            )
            np.testing.assert_allclose(
                tilde_q[s_base] @ conn.hinge_holonomies[h][1] @ tilde_q[s_base].conj().T,
                u_pr18,
                atol=1e-12,
            )

        # 3. Asymmetric curved Euclidean 1-to-5
        asym = asymmetric_one_to_five_coordinates()
        s_asym = c15.flat_interior_edge_squares(asym, 1.0)
        g_asym = evaluate_complex_regge(
            c15, asym, s_asym + np.array([0.002, -0.0015, 0.001, -0.0005, 0.0008]), kappa=1.0
        )
        c_asym = build_complex_spin_connection(g_asym)
        self.assertLess(max(c_asym.shape_residual, c_asym.spin_residual, c_asym.hinge_residual), 1e-12)
        self.assertGreater(c_asym.max_holonomy_commutator, 1e-4)
        for h_idx, h in enumerate(c15.interior_triangles):
            m_loop, u_loop = c_asym.hinge_holonomies[h]
            eps = float(g_asym.hinge_deficits[h_idx])
            self.assertAlmostEqual(float(np.trace(m_loop)), 2.0 + 2.0 * math.cos(eps), places=12)
            self.assertAlmostEqual(complex(np.trace(u_loop)).real, 4.0 * math.cos(0.5 * eps), places=12)

    def test_curved_lorentzian_mixed_causal_and_observer_equivariance(self) -> None:
        rng = np.random.default_rng(2026)
        gamma_l = lorentzian_gamma_matrices()

        for kind, cpx, delta in (
            ("1-to-5", one_to_five_complex(), np.array([0.0018, -0.0015, 0.0012, -0.0009, 0.0014])),
            ("2-to-4", pachner_two_to_four_complex(), np.array([0.01])),
        ):
            mc = mixed_causal_lorentzian_coordinates(kind)
            s_flat = cpx.flat_interior_edge_squares(mc, -1.0)
            geom = evaluate_complex_regge(cpx, mc, s_flat + delta, kappa=-1.0)
            conn = build_complex_spin_connection(geom)
            self.assertLess(max(conn.shape_residual, conn.spin_residual, conn.hinge_residual), 1e-12)
            self.assertGreater(conn.max_holonomy_commutator, 1e-6)
            for s_idx in range(len(cpx.simplices)):
                np.testing.assert_allclose(
                    conn.fiber_metrics[s_idx],
                    dirac_fiber_metric(conn.observers[s_idx].tolist()),
                    atol=1e-13,
                )

            # Check mixed causal types of shared tetrahedra and hinges
            shared_types = set()
            for i, j in cpx.dual_edges:
                tau = cpx.dual_edge_tetrahedra[(i, j)]
                f_i = next(f for f in geom.simplices[i].facets if f.vertices == tau)
                shared_types.add(f_i.causal_type)
                expected_n_sq = 1.0 if f_i.causal_type is TetrahedronCausalType.SPACELIKE else -1.0
                n_ij = conn.shared_facet_normals[(i, j)]
                self.assertAlmostEqual(float(n_ij @ MINKOWSKI_METRIC @ n_ij), expected_n_sq, places=12)
                np.testing.assert_allclose(
                    conn.rotations[(i, j)] @ conn.shared_facet_normals[(j, i)],
                    -n_ij,
                    atol=1e-12,
                )

                u_ij = conn.links[(i, j)]
                np.testing.assert_allclose(
                    u_ij.conj().T @ gamma_l[0] @ u_ij, gamma_l[0], atol=1e-12
                )
                np.testing.assert_allclose(
                    spinor_vector_action(u_ij), conn.rotations[(i, j)], atol=1e-12
                )

            if kind == "1-to-5":
                self.assertEqual(
                    shared_types,
                    {TetrahedronCausalType.SPACELIKE, TetrahedronCausalType.TIMELIKE},
                )
                self.assertIn(FaceCausalType.TIMELIKE, geom.hinge_causal_types)
                self.assertIn(FaceCausalType.SPACELIKE, geom.hinge_causal_types)
            else:
                self.assertEqual(shared_types, {TetrahedronCausalType.TIMELIKE})

            # Elliptic (timelike hinge) and hyperbolic (spacelike hinge) holonomy traces
            for h_idx, h in enumerate(cpx.interior_triangles):
                m_loop, u_loop = conn.hinge_holonomies[h]
                eps = float(geom.hinge_deficits[h_idx])
                if geom.hinge_causal_types[h_idx] is FaceCausalType.TIMELIKE:
                    self.assertAlmostEqual(float(np.trace(m_loop)), 2.0 + 2.0 * math.cos(eps), places=12)
                    self.assertAlmostEqual(complex(np.trace(u_loop)).real, 4.0 * math.cos(0.5 * eps), places=12)
                else:
                    self.assertAlmostEqual(float(np.trace(m_loop)), 2.0 + 2.0 * math.cosh(eps), places=12)
                    self.assertAlmostEqual(complex(np.trace(u_loop)).real, 4.0 * math.cosh(0.5 * eps), places=12)

            # Observer and connection SO^+(1,3) equivariance under random frame boosts & rotations
            gauge_spin: list[np.ndarray] = []
            gauge_lor: list[np.ndarray] = []
            boosted_simplices: list[SpacetimeFourSimplex] = []
            for sim in geom.simplices:
                sl2c_2 = random_sl2c(rng)
                lam = lorentz_from_sl2c(sl2c_2)
                # Build 4x4 Spin^+(1,3) element from Lambda to match curvature.py's Dirac basis
                g_4 = global_spin_lift(lam, kappa=-1.0)
                gauge_spin.append(g_4)
                gauge_lor.append(lam)
                boosted_coords = sim.coordinates @ lam.T
                boosted_sim = SpacetimeFourSimplex.from_coordinates(
                    boosted_coords, kappa=-1.0, labels=sim.labels
                )
                boosted_simplices.append(boosted_sim)

                # Vertex-permutation invariance of canonical_simplex_observer
                perm = rng.permutation(5)
                perm_labels = (
                    sim.labels[int(perm[0])],
                    sim.labels[int(perm[1])],
                    sim.labels[int(perm[2])],
                    sim.labels[int(perm[3])],
                    sim.labels[int(perm[4])],
                )
                perm_sim = SpacetimeFourSimplex.from_coordinates(
                    sim.coordinates[perm], kappa=-1.0, labels=perm_labels
                )
                np.testing.assert_allclose(
                    canonical_simplex_observer(perm_sim),
                    canonical_simplex_observer(sim),
                    atol=1e-12,
                )

            boosted_geom = replace(geom, simplices=tuple(boosted_simplices))
            boosted_conn = build_complex_spin_connection(boosted_geom)
            self.assertLess(
                max(boosted_conn.shape_residual, boosted_conn.spin_residual, boosted_conn.hinge_residual),
                1e-11,
            )

            for s_idx in range(len(cpx.simplices)):
                lam = gauge_lor[s_idx]
                g_4 = gauge_spin[s_idx]
                g_4_inv = np.linalg.inv(g_4)
                np.testing.assert_allclose(
                    boosted_conn.observers[s_idx], lam @ conn.observers[s_idx], atol=1e-11
                )
                np.testing.assert_allclose(
                    boosted_conn.fiber_metrics[s_idx],
                    g_4_inv.conj().T @ conn.fiber_metrics[s_idx] @ g_4_inv,
                    atol=1e-11,
                )

            for i, j in cpx.dual_edges:
                expected_m = gauge_lor[i] @ conn.rotations[(i, j)] @ np.linalg.inv(gauge_lor[j])
                np.testing.assert_allclose(boosted_conn.rotations[(i, j)], expected_m, atol=1e-11)
                expected_u = gauge_spin[i] @ conn.links[(i, j)] @ np.linalg.inv(gauge_spin[j])
                # Local Z_2 gauge freedom on individual links; verify exact conjugation up to +-1
                diff_plus = float(np.linalg.norm(boosted_conn.links[(i, j)] - expected_u))
                diff_minus = float(np.linalg.norm(boosted_conn.links[(i, j)] + expected_u))
                self.assertLess(min(diff_plus, diff_minus), 1e-11)

            for h in cpx.interior_triangles:
                s0 = cpx.hinge_cycles[h][0]
                g_s0 = gauge_spin[s0]
                u_loop = conn.hinge_holonomies[h][1]
                u_loop_b = boosted_conn.hinge_holonomies[h][1]
                np.testing.assert_allclose(
                    u_loop_b, g_s0 @ u_loop @ np.linalg.inv(g_s0), atol=1e-11
                )

    def test_observer_fallbacks_for_all_timelike_facet_simplices(self) -> None:
        rng = np.random.default_rng(99)
        # 1. All 5 facets timelike, with timelike edges
        coords_5tl = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.8, 1.0, 0.0, 0.0],
                [-1.7, 0.0, 1.1, 0.0],
                [1.5, 0.0, 0.0, 1.2],
                [-1.4, -0.8, -0.8, -0.8],
            ],
            dtype=float,
        )
        # 2. All 5 facets timelike AND all 10 edges spacelike (covariant centroid fallback)
        coords_all_sp_edges = np.array(
            [
                [1.1, 1.0, 1.0, 1.0],
                [1.1, 1.0, -1.0, -1.0],
                [-1.1, -1.0, 1.0, -1.0],
                [-1.1, -1.0, -1.0, 1.0],
                [0.02, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        for idx, coords in enumerate((coords_5tl, coords_all_sp_edges)):
            sim = SpacetimeFourSimplex.from_coordinates(coords, kappa=-1.0)
            self.assertTrue(
                all(f.causal_type is TetrahedronCausalType.TIMELIKE for f in sim.facets)
            )
            if idx == 1:
                self.assertTrue(all(val < 0.0 for val in sim.edge_squares.values()))
            obs = canonical_simplex_observer(sim)
            self.assertGreater(float(obs[0]), 0.0)
            self.assertAlmostEqual(float(obs @ MINKOWSKI_METRIC @ obs), 1.0, places=12)

            lam = lorentz_from_sl2c(random_sl2c(rng))
            sim_b = SpacetimeFourSimplex.from_coordinates(coords @ lam.T, kappa=-1.0)
            np.testing.assert_allclose(canonical_simplex_observer(sim_b), lam @ obs, atol=1e-11)

            perm = rng.permutation(5)
            perm_labels = (
                sim.labels[int(perm[0])],
                sim.labels[int(perm[1])],
                sim.labels[int(perm[2])],
                sim.labels[int(perm[3])],
                sim.labels[int(perm[4])],
            )
            sim_p = SpacetimeFourSimplex.from_coordinates(
                coords[perm], kappa=-1.0, labels=perm_labels
            )
            np.testing.assert_allclose(canonical_simplex_observer(sim_p), obs, atol=1e-12)

    def test_global_spin_lift_arbitrary_angles_and_boosts(self) -> None:
        gamma_e = euclidean_gamma_matrices()
        gamma_l = lorentzian_gamma_matrices()

        # SO(4): -I_4, pi rotation in two planes, and generic large SO(4)
        for mat_e in (
            -np.eye(4),
            np.diag([-1.0, -1.0, 1.0, 1.0]),
            expm(np.array([[0, -2.7, 0.4, 0], [2.7, 0, 0, -1.9], [-0.4, 0, 0, 2.3], [0, 1.9, -2.3, 0]])),
        ):
            u_e = global_spin_lift(mat_e, kappa=1.0)
            np.testing.assert_allclose(u_e.conj().T @ u_e, np.eye(4), atol=1e-12)
            np.testing.assert_allclose(_euclidean_vector_action(u_e), mat_e, atol=1e-12)

        # SO^+(1,3): large boost + pi spatial rotation
        boost = expm(np.array([[0, 2.2, -1.1, 0.6], [2.2, 0, 0, 0], [-1.1, 0, 0, 0], [0.6, 0, 0, 0]]))
        rot_pi = np.diag([1.0, -1.0, -1.0, 1.0])
        mat_l = boost @ rot_pi
        u_l = global_spin_lift(mat_l, kappa=-1.0)
        np.testing.assert_allclose(u_l.conj().T @ gamma_l[0] @ u_l, gamma_l[0], atol=1e-11)
        np.testing.assert_allclose(spinor_vector_action(u_l), mat_l, atol=1e-11)
        # Check generator action directly in Dirac basis
        u_l_inv = np.linalg.inv(u_l)
        for k in range(4):
            target = sum((mat_l[r, k] * gamma_l[r] for r in range(4)), np.zeros((4, 4), complex))
            np.testing.assert_allclose(u_l @ gamma_l[k] @ u_l_inv, target, atol=1e-11)
        # Check Euclidean gamma sanity too
        self.assertEqual(len(gamma_e), 4)

        # ISO(3): spatial pi rotation + large Carroll shear and homomorphism composition
        r1 = expm(np.array([[0.0, -1.4, 0.5], [1.4, 0.0, -0.7], [-0.5, 0.7, 0.0]]))
        r2 = np.diag([-1.0, -1.0, 1.0])
        v1 = np.array([0.8, -1.2, 0.4])
        v2 = np.array([-0.5, 0.9, 1.3])
        m1 = np.eye(4)
        m1[1:, 1:] = r1
        m1[0, 1:] = v1
        m2 = np.eye(4)
        m2[1:, 1:] = r2
        m2[0, 1:] = v2
        c1 = global_spin_lift(m1, kappa=0.0)
        c2 = global_spin_lift(m2, kappa=0.0)
        c12 = global_spin_lift(m1 @ m2, kappa=0.0)
        diff_p = float(np.linalg.norm(c1 @ c2 - c12))
        diff_m = float(np.linalg.norm(c1 @ c2 + c12))
        self.assertLess(min(diff_p, diff_m), 1e-12)

    def test_curved_carroll_iso3_and_parabolic_shear_detection(self) -> None:
        rng = np.random.default_rng(17)
        for cpx, scale in (
            (one_to_five_complex(), 0.005),
            (pachner_two_to_four_complex(), 0.01),
            (nested_subdivision_complex((0,)), 1e-4),
        ):
            cc = carroll_connected_coordinates(cpx)
            q0 = cpx.flat_clock_squares(cc)
            dq = rng.uniform(-scale, scale, size=len(q0))
            geom = evaluate_carroll_bulk_regge(cpx, cc, q0 + dq)
            conn = build_complex_spin_connection(geom)
            self.assertLess(max(conn.shape_residual, conn.spin_residual, conn.hinge_residual), 1e-12)
            self.assertIsNotNone(conn.carroll_shear_links)
            self.assertGreater(conn.carroll_shear_defect, 0.0)
            assert conn.carroll_shear_links is not None

            # Verify ISO(3) and \widetilde{ISO}(3) faithful multiplication across chains
            for h_idx, h in enumerate(cpx.interior_triangles):
                cycle = cpx.hinge_cycles[h]
                m_loop, u_car_loop = conn.hinge_holonomies[h]
                eps_car = float(geom.hinge_carroll_deficits[h_idx])
                v_loop = m_loop[0, 1:]
                self.assertAlmostEqual(float(np.linalg.norm(v_loop)), abs(eps_car), places=12)
                self.assertAlmostEqual(complex(np.trace(u_car_loop)).real, 4.0, places=12)
                self.assertAlmostEqual(
                    abs(complex(np.linalg.det(np.eye(4, dtype=complex) - u_car_loop))),
                    0.0,
                    places=12,
                )
                self.assertGreater(holonomy_metric_defect(u_car_loop, np.eye(4, dtype=complex)), 0.0)
                # Explicit multiplication matches carroll_spin_matrix(I_2, v_loop)
                np.testing.assert_allclose(
                    u_car_loop,
                    carroll_spin_matrix(np.eye(2, dtype=complex), v_loop),
                    atol=1e-12,
                )

                # Step-by-step ISO(3) vs \widetilde{ISO}(3) homomorphism
                m_acc = np.eye(4)
                u_acc = np.eye(4, dtype=complex)
                for k in range(len(cycle)):
                    edge = (cycle[k], cycle[(k + 1) % len(cycle)])
                    m_acc = m_acc @ conn.rotations[edge]
                    u_acc = u_acc @ conn.carroll_shear_links[edge]
                    np.testing.assert_allclose(
                        u_acc,
                        carroll_spin_matrix(np.eye(2, dtype=complex), m_acc[0, 1:]),
                        atol=1e-12,
                    )

            # Verify non-trivial spatial SO(3) rotations on simplices still lift coherently
            rot_simplices: list[SpacetimeFourSimplex] = []
            r_list: list[np.ndarray] = []
            u3_list: list[np.ndarray] = []
            for sim in geom.simplices:
                axis = rng.normal(size=3)
                axis = axis / np.linalg.norm(axis)
                angle = float(rng.uniform(0.5, 2.2))
                sk = np.array(
                    [
                        [0.0, -axis[2], axis[1]],
                        [axis[2], 0.0, -axis[0]],
                        [-axis[1], axis[0], 0.0],
                    ]
                )
                r3 = expm(angle * sk)
                u3 = expm(-0.5j * angle * (axis[0] * PAULI[0] + axis[1] * PAULI[1] + axis[2] * PAULI[2]))
                r4 = block_diag(np.eye(1), r3)
                rot_simplices.append(
                    SpacetimeFourSimplex.from_coordinates(
                        sim.coordinates @ r4.T, kappa=0.0, labels=sim.labels
                    )
                )
                r_list.append(r3)
                u3_list.append(u3)
            rot_conn = build_complex_spin_connection(replace(geom, simplices=tuple(rot_simplices)))
            self.assertLess(
                max(rot_conn.shape_residual, rot_conn.spin_residual, rot_conn.hinge_residual), 1e-11
            )
            self.assertAlmostEqual(rot_conn.carroll_shear_defect, conn.carroll_shear_defect, places=11)
            for i, j in cpx.dual_edges:
                np.testing.assert_allclose(
                    rot_conn.rotations[(i, j)][1:, 1:], r_list[i] @ r_list[j].T, atol=1e-12
                )
                expected_u4 = block_diag(u3_list[i] @ u3_list[j].conj().T, u3_list[i] @ u3_list[j].conj().T)
                diff_p = float(np.linalg.norm(rot_conn.links[(i, j)] - expected_u4))
                diff_m = float(np.linalg.norm(rot_conn.links[(i, j)] + expected_u4))
                self.assertLess(min(diff_p, diff_m), 1e-11)

        # Contraction check on 1-to-5: lim_{kappa -> 0} holonomy_metric_defect(U_loop, I_4) / |kappa| == sum_h eps_car^2
        c15 = one_to_five_complex()
        cc15 = carroll_connected_coordinates(c15)
        q_off = c15.flat_clock_squares(cc15) + np.array([0.008, -0.006, 0.005, -0.004, 0.003])
        geom_car = evaluate_carroll_bulk_regge(c15, cc15, q_off)
        conn_car = build_complex_spin_connection(geom_car)
        expected_sum_sq = float(np.sum(geom_car.hinge_carroll_deficits**2))
        self.assertAlmostEqual(conn_car.carroll_shear_defect, 0.5 * expected_sum_sq, places=12)
        for sign in (1.0, -1.0):
            k_val = sign / (32.0 * 32.0)
            es_k = c15.edge_squares_from_interior(cc15, q_off, k_val, is_carroll_q=True)
            s_k = np.array([es_k[e] for e in c15.interior_edges], dtype=float)
            conn_k = build_complex_spin_connection(evaluate_complex_regge(c15, cc15, s_k, kappa=k_val))
            total_defect = sum(
                holonomy_metric_defect(u_loop, np.eye(4, dtype=complex))
                for _, u_loop in conn_k.hinge_holonomies.values()
            )
            self.assertAlmostEqual(total_defect / abs(k_val), expected_sum_sq, delta=5e-3)

    def test_single_simplex_and_domain_validation_guards(self) -> None:
        # Single simplex (no dual edges, no interior hinges)
        single = SimplicialFourComplex(((0, 1, 2, 3, 4),), name="single")
        coords_s = regular_bulk_boundary()
        g_single = evaluate_complex_regge(single, coords_s, kappa=1.0)
        c_single = build_complex_spin_connection(g_single)
        self.assertEqual(c_single.rotations, {})
        self.assertEqual(c_single.links, {})
        self.assertEqual(c_single.hinge_holonomies, {})
        self.assertEqual(c_single.max_holonomy_commutator, 0.0)

        # Rotating reference_simplices alone must NOT trip the near-flat patch guard
        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()
        geom = evaluate_complex_regge(c15, coords, kappa=1.0)
        rot_ref = list(geom.reference_simplices)
        flip_rot = np.diag([-1.0, -1.0, 1.0, 1.0])
        rot_ref[0] = SpacetimeFourSimplex.from_coordinates(
            rot_ref[0].coordinates @ flip_rot, kappa=1.0, labels=rot_ref[0].labels
        )
        ref_rot_conn = build_complex_spin_connection(
            replace(geom, reference_simplices=tuple(rot_ref))
        )
        self.assertLess(
            max(ref_rot_conn.shape_residual, ref_rot_conn.spin_residual, ref_rot_conn.hinge_residual),
            1e-12,
        )

        # Genuine large curvature holonomy (||M_aligned - I||_2 >= 1) raises BulkDomainError
        high_curv_geom = evaluate_complex_regge(c15, coords, np.full(5, -2.0), kappa=1.0)
        with self.assertRaisesRegex(BulkDomainError, "near-flat spin patch"):
            build_complex_spin_connection(high_curv_geom)

        # Broken shared-tetrahedron shape raises BulkDomainError
        bad_sims = list(geom.simplices)
        pts = bad_sims[0].coordinates.copy()
        pts[0, 0] += 0.1
        bad_sims[0] = SpacetimeFourSimplex.from_coordinates(pts, kappa=1.0, labels=bad_sims[0].labels)
        with self.assertRaises(BulkDomainError):
            build_complex_spin_connection(replace(geom, simplices=tuple(bad_sims)))

        # Wrong type raises TypeError
        with self.assertRaises(TypeError):
            build_complex_spin_connection("not-a-geometry")  # type: ignore[arg-type]

    def test_large_flat_interior_vertex_displacements(self) -> None:
        c15 = one_to_five_complex()
        gamma_l = lorentzian_gamma_matrices()

        # 1. Euclidean 1-to-5 with large flat displacements of interior vertex 5
        coords_e2 = regular_one_to_five_coordinates(edge_length=2.0)
        euc_cases: list[tuple[SimplicialFourComplex, np.ndarray, np.ndarray]] = [
            (
                c15,
                coords_e2,
                coords_e2.copy() + np.vstack([np.zeros((5, 4)), np.array([[0.25, -0.25, 0.25, -0.25]])]),
            ),
            (
                c15,
                coords_e2,
                coords_e2.copy() + np.vstack([np.zeros((5, 4)), np.array([[0.25, 0.25, -0.25, 0.25]])]),
            ),
            (
                c15,
                regular_one_to_five_coordinates(),
                regular_one_to_five_coordinates(barycentric=[0.04, 0.46, 0.46, 0.02, 0.02]),
            ),
        ]
        for cpx, ref_coords, disp_coords in euc_cases:
            s_flat = cpx.flat_interior_edge_squares(disp_coords, 1.0)
            geom = evaluate_complex_regge(cpx, ref_coords, s_flat, kappa=1.0)
            np.testing.assert_allclose(geom.hinge_deficits, 0.0, atol=1e-12)
            conn = build_complex_spin_connection(geom)
            self.assertLess(conn.spin_residual, 1e-12)
            self.assertLess(max(conn.shape_residual, conn.hinge_residual), 1e-12)
            for i, j in cpx.dual_edges:
                u_ij = conn.links[(i, j)]
                np.testing.assert_allclose(u_ij.conj().T @ u_ij, np.eye(4), atol=1e-12)
                np.testing.assert_allclose(u_ij @ conn.links[(j, i)], np.eye(4), atol=1e-12)
            for m_loop, u_loop in conn.hinge_holonomies.values():
                np.testing.assert_allclose(m_loop, np.eye(4), atol=1e-12)
                np.testing.assert_allclose(u_loop, np.eye(4), atol=1e-12)

        # 2. Mixed-causal Lorentzian 1-to-5 with large flat displacements of interior vertex 5
        mc = mixed_causal_lorentzian_coordinates("1-to-5")
        for disp in (
            np.array([-0.25, 0.25, -0.25, 0.25]),
            np.array([-0.25, -0.25, 0.25, -0.25]),
        ):
            disp_mc = mc.copy()
            disp_mc[5] += disp
            s_flat_l = c15.flat_interior_edge_squares(disp_mc, -1.0)
            geom_l = evaluate_complex_regge(c15, mc, s_flat_l, kappa=-1.0)
            np.testing.assert_allclose(geom_l.hinge_deficits, 0.0, atol=1e-12)
            conn_l = build_complex_spin_connection(geom_l)
            self.assertLess(conn_l.spin_residual, 1e-12)
            self.assertLess(max(conn_l.shape_residual, conn_l.hinge_residual), 1e-12)
            for i, j in c15.dual_edges:
                u_ij = conn_l.links[(i, j)]
                np.testing.assert_allclose(u_ij.conj().T @ gamma_l[0] @ u_ij, gamma_l[0], atol=1e-12)
                np.testing.assert_allclose(spinor_vector_action(u_ij), conn_l.rotations[(i, j)], atol=1e-12)
            for m_loop, u_loop in conn_l.hinge_holonomies.values():
                np.testing.assert_allclose(m_loop, np.eye(4), atol=1e-12)
                np.testing.assert_allclose(u_loop, np.eye(4), atol=1e-12)

        # 3. Curved perturbation around a large displaced flat configuration (Newton step case)
        disp_e = coords_e2.copy()
        disp_e[5] += np.array([0.25, -0.25, 0.25, -0.25])
        s_e_curv = c15.flat_interior_edge_squares(disp_e, 1.0) + np.array(
            [0.002, -0.0015, 0.001, -0.0005, 0.0008]
        )
        conn_e_curv = build_complex_spin_connection(
            evaluate_complex_regge(c15, coords_e2, s_e_curv, kappa=1.0)
        )
        self.assertLess(
            max(conn_e_curv.shape_residual, conn_e_curv.spin_residual, conn_e_curv.hinge_residual),
            1e-12,
        )

        disp_l = mc.copy()
        disp_l[5] += np.array([-0.25, 0.25, -0.25, 0.25])
        s_l_curv = c15.flat_interior_edge_squares(disp_l, -1.0) + np.array(
            [0.0015, -0.0012, 0.0009, -0.0006, 0.0011]
        )
        conn_l_curv = build_complex_spin_connection(
            evaluate_complex_regge(c15, mc, s_l_curv, kappa=-1.0)
        )
        self.assertLess(
            max(conn_l_curv.shape_residual, conn_l_curv.spin_residual, conn_l_curv.hinge_residual),
            1e-12,
        )

    def test_near_flat_spin_lift_matches_logm_including_parabolic_and_tiny_angles(self) -> None:
        rng = np.random.default_rng(123)
        for _ in range(15):
            raw = 0.15 * rng.normal(size=(4, 4))
            w4 = 0.5 * (raw - raw.T)
            m4 = expm(w4)
            u_fast = _near_flat_principal_spin_lift(
                m4, kappa=1.0, gamma_e=_EUCLIDEAN_GAMMA, gamma_up=_LORENTZIAN_GAMMA_UP
            )
            log4 = np.real(np.asarray(logm(m4), dtype=complex))
            u_ref = _spin4_from_skew(0.5 * (log4 - log4.T), _EUCLIDEAN_GAMMA)
            np.testing.assert_allclose(u_fast, u_ref, atol=1e-13)

            raw_l = 0.15 * rng.normal(size=(4, 4))
            c_l = 0.5 * (raw_l - raw_l.T)
            m13 = expm(MINKOWSKI_METRIC @ c_l)
            u_l_fast = _near_flat_principal_spin_lift(
                m13, kappa=-1.0, gamma_e=_EUCLIDEAN_GAMMA, gamma_up=_LORENTZIAN_GAMMA_UP
            )
            log13 = np.real(np.asarray(logm(m13), dtype=complex))
            u_l_ref = _spin13_from_lorentz_generator(log13, _LORENTZIAN_GAMMA_UP)
            np.testing.assert_allclose(u_l_fast, u_l_ref, atol=1e-13)

        # Parabolic (null) Lorentz transformation in the near-flat patch.
        theta = 0.2
        omega_para = np.array(
            [
                [0.0, theta, 0.0, 0.0],
                [theta, 0.0, -theta, 0.0],
                [0.0, theta, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        m_para = expm(omega_para)
        u_para = _near_flat_principal_spin_lift(
            m_para, kappa=-1.0, gamma_e=_EUCLIDEAN_GAMMA, gamma_up=_LORENTZIAN_GAMMA_UP
        )
        u_para_ref = _spin13_from_lorentz_generator(
            np.real(np.asarray(logm(m_para), dtype=complex)), _LORENTZIAN_GAMMA_UP
        )
        np.testing.assert_allclose(u_para, u_para_ref, atol=1e-13)

        # Genuine rotations/boosts below and above the former identity cutoff
        # must retain the correct principal lift. Check absolute error with
        # no relative tolerance that could obscure a small generator.
        for eps in (2e-14, 7e-14, 8e-14, 5e-13):
            for kappa in (1.0, -1.0):
                w_tiny = np.zeros((4, 4), dtype=float)
                w_tiny[0, 1] = eps
                w_tiny[1, 0] = -eps if kappa > 0.0 else eps
                m_tiny = expm(w_tiny)
                u_tiny = _near_flat_principal_spin_lift(
                    m_tiny, kappa=kappa, gamma_e=_EUCLIDEAN_GAMMA,
                    gamma_up=_LORENTZIAN_GAMMA_UP,
                )
                u_tiny_ref = (
                    _spin4_from_skew(w_tiny, _EUCLIDEAN_GAMMA) if kappa > 0.0
                    else _spin13_from_lorentz_generator(w_tiny, _LORENTZIAN_GAMMA_UP)
                )
                self.assertFalse(np.array_equal(u_tiny, np.eye(4)))
                np.testing.assert_allclose(u_tiny, u_tiny_ref, rtol=0.0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
