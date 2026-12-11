"""Tests for gauge-covariant bulk matter operators and effective actions across three geometries."""

from __future__ import annotations

import math
import unittest
from typing import Literal, cast

import numpy as np
from scipy.linalg import expm

from timelike_foam.bulk_connection import build_complex_spin_connection
from timelike_foam.bulk_geometry import (
    BulkComplexGeometry,
    BulkDomainError,
    evaluate_carroll_bulk_regge,
    evaluate_complex_regge,
)
from timelike_foam.bulk_matter import (
    ComplexMatterConfig,
    ComplexMatterEvaluation,
    build_complex_matter_operators,
    carroll_effective_gradient,
    complex_effective_gradient,
    evaluate_carroll_bulk_matter,
    evaluate_complex_matter,
)
from timelike_foam.bulk_regge import (
    BulkMatterConfig,
    bulk_effective_gradient,
    evaluate_bulk_matter,
    evaluate_bulk_regge,
    flat_radial_squares,
    regular_bulk_boundary,
)
from timelike_foam.conventions import EvidenceTier
from timelike_foam.curvature import (
    dirac_fiber_metric,
    euclidean_gamma_matrices,
    lorentzian_gamma_matrices,
)
from timelike_foam.lorentz import MINKOWSKI_METRIC
from timelike_foam.simplicial_complex import (
    FourSimplex,
    SimplicialFourComplex,
    asymmetric_one_to_five_coordinates,
    carroll_connected_coordinates,
    mixed_causal_lorentzian_coordinates,
    nested_subdivision_complex,
    one_to_five_complex,
    pachner_two_to_four_complex,
    regular_one_to_five_coordinates,
)

_DISCRETIZATIONS: tuple[Literal["symmetric_hopping", "simplicial_dirac"], ...] = (
    "symmetric_hopping",
    "simplicial_dirac",
)


def _spin4_gauge_pair(
    rng: np.random.Generator,
    gam_e: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a random local ``Spin(4)`` spinor matrix and its ``SO(4)`` rotation."""
    raw = rng.normal(0.0, 0.9, size=(4, 4))
    omega = 0.5 * (raw - raw.T)
    gen = np.zeros((4, 4), dtype=complex)
    for a in range(4):
        for b in range(4):
            gen += 0.25 * omega[a, b] * (gam_e[a] @ gam_e[b])
    return expm(gen), expm(omega)


def _spin_lorentz_gauge_pair(
    rng: np.random.Generator,
    gam_l: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a random local ``Spin^+(1,3)`` boost+rotation and its ``SO^+(1,3)`` matrix."""
    raw = rng.normal(0.0, 0.7, size=(4, 4))
    skew = 0.5 * (raw - raw.T)
    # eta * algebra + algebra^T * eta = 0 <=> algebra = eta @ skew
    algebra = MINKOWSKI_METRIC @ skew
    upper_gam = tuple(float(MINKOWSKI_METRIC[a, a]) * gam_l[a] for a in range(4))
    gen = np.zeros((4, 4), dtype=complex)
    for a in range(4):
        for b in range(4):
            gen += 0.25 * skew[a, b] * (upper_gam[a] @ upper_gam[b])
    return expm(gen), expm(algebra)


def _fit_log_slope(speeds: tuple[float, ...], errors: list[float]) -> float:
    return float(np.polyfit(np.log(speeds), np.log(errors), 1)[0])


class BulkMatterTests(unittest.TestCase):
    def test_pr18_equivalence_gradient_and_shift(self) -> None:
        boundary = regular_bulk_boundary()
        s0 = flat_radial_squares(boundary)
        delta = np.array([0.001, -0.002, 0.0015, -0.0005, 0.0002])
        s_off = s0 + delta

        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()

        pr18_cfg = BulkMatterConfig()
        our_cfg = ComplexMatterConfig()
        pr18_flat_regge = evaluate_bulk_regge(boundary, s0, newton_constant=pr18_cfg.newton_constant)
        pr18_flat = evaluate_bulk_matter(boundary, s0, pr18_cfg)
        our_flat = evaluate_complex_matter(c15, coords, s0, our_cfg, kappa=1.0)

        self.assertIsInstance(our_flat, ComplexMatterEvaluation)
        self.assertIs(our_flat.evidence, EvidenceTier.MODEL)

        for s_test in (s0, s_off):
            pr18_eval = evaluate_bulk_matter(boundary, s_test, pr18_cfg)
            our_eval = evaluate_complex_matter(c15, coords, s_test, our_cfg, kappa=1.0)

            self.assertAlmostEqual(our_eval.fermion_action, pr18_eval.fermion_action, places=12)
            self.assertAlmostEqual(our_eval.boson_action, pr18_eval.boson_action, places=12)
            np.testing.assert_allclose(
                our_eval.focusing_eigenvalues, pr18_eval.focusing_eigenvalues, atol=1e-12
            )
            # Geometry action is flat-subtracted while PR #18 uses unsubtracted_action
            self.assertAlmostEqual(
                our_eval.total_action,
                pr18_eval.total_action - pr18_flat_regge.action,
                places=12,
            )

            g_pr18 = bulk_effective_gradient(boundary, s_test, pr18_cfg)
            g_ours = complex_effective_gradient(c15, coords, s_test, our_cfg, kappa=1.0)
            np.testing.assert_allclose(g_ours, g_pr18, atol=1e-12)

        our_off = evaluate_complex_matter(c15, coords, s_off, our_cfg, kappa=1.0)
        pr18_off = evaluate_bulk_matter(boundary, s_off, pr18_cfg)
        self.assertAlmostEqual(
            our_off.total_action - our_flat.total_action,
            pr18_off.total_action - pr18_flat.total_action,
            places=12,
        )

    def test_spin4_and_lorentz_boost_gauge_covariance_both_discretizations(self) -> None:
        rng = np.random.default_rng(42)
        gam_e = euclidean_gamma_matrices()
        gam_l = lorentzian_gamma_matrices()

        # 1. Euclidean Spin(4) gauge covariance on curved asymmetric 1-to-5 and 2-to-4
        c15 = one_to_five_complex()
        asym = asymmetric_one_to_five_coordinates()
        s_asym = c15.flat_interior_edge_squares(asym, 1.0) + np.array(
            [0.002, -0.0015, 0.001, -0.0005, 0.0008]
        )
        c24 = pachner_two_to_four_complex()
        cc24 = carroll_connected_coordinates(c24)
        s_24_euc = c24.flat_interior_edge_squares(cc24, 1.0) + np.array([-0.004])

        for cpx, coords, s_int in ((c15, asym, s_asym), (c24, cc24, s_24_euc)):
            geom = evaluate_complex_regge(cpx, coords, s_int, kappa=1.0)
            conn = build_complex_spin_connection(geom)
            n_sim = len(cpx.simplices)

            pairs = [_spin4_gauge_pair(rng, gam_e) for _ in range(n_sim)]
            g_mats = [p[0] for p in pairs]
            r_mats = [p[1] for p in pairs]
            block_g = np.zeros((4 * n_sim, 4 * n_sim), dtype=complex)
            for idx, g_i in enumerate(g_mats):
                block_g[4 * idx : 4 * idx + 4, 4 * idx : 4 * idx + 4] = g_i
            block_g_inv = np.linalg.inv(block_g)

            gauged_links = {
                (i, j): g_mats[i] @ u @ np.linalg.inv(g_mats[j])
                for (i, j), u in conn.links.items()
            }
            gauged_normals = {
                (i, j): r_mats[i] @ n for (i, j), n in conn.shared_facet_normals.items()
            }
            gauged_metrics = tuple(
                np.linalg.inv(g_mats[i]).conj().T @ m @ np.linalg.inv(g_mats[i])
                for i, m in enumerate(conn.fiber_metrics)
            )

            for disc in _DISCRETIZATIONS:
                cfg = ComplexMatterConfig(
                    mass=2.2 if disc == "symmetric_hopping" else 0.7,
                    hopping=0.3,
                    focusing_coupling=0.4,
                    fermion_discretization=disc,
                )
                d_orig, f_orig = build_complex_matter_operators(
                    cpx,
                    geom.simplices,
                    conn.links,
                    conn.fiber_metrics,
                    conn.shared_facet_normals,
                    geom.hinge_areas,
                    geom.hinge_deficits,
                    kappa=1.0,
                    config=cfg,
                )
                d_moved, f_moved = build_complex_matter_operators(
                    cpx,
                    geom.simplices,
                    gauged_links,
                    gauged_metrics,
                    gauged_normals,
                    geom.hinge_areas,
                    geom.hinge_deficits,
                    kappa=1.0,
                    config=cfg,
                )

                if disc == "simplicial_dirac":
                    skew = d_orig - cfg.mass * np.eye(4 * n_sim, dtype=complex)
                    self.assertLess(float(np.linalg.norm(skew + skew.conj().T)), 1e-12)

                np.testing.assert_allclose(d_moved, block_g @ d_orig @ block_g_inv, atol=1e-11)
                np.testing.assert_allclose(
                    f_moved, block_g_inv.conj().T @ f_orig @ block_g_inv, atol=1e-11
                )

                ev_orig = evaluate_complex_matter(cpx, coords, s_int, cfg, kappa=1.0)
                self.assertAlmostEqual(
                    -float(np.linalg.slogdet(d_moved)[1]), ev_orig.fermion_action, places=11
                )
                self.assertAlmostEqual(
                    float(np.linalg.slogdet(f_moved)[1]), ev_orig.boson_action, places=11
                )
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(f_moved), ev_orig.focusing_eigenvalues, atol=1e-11
                )

        # 2. Lorentzian Spin^+(1,3) local boost + rotation gauge covariance on mixed-causal 1-to-5 & 2-to-4
        for kind, cpx, delta in (
            ("1-to-5", c15, np.array([0.002, -0.0015, 0.001, -0.0005, 0.0008])),
            ("2-to-4", c24, np.array([0.003])),
        ):
            mc = mixed_causal_lorentzian_coordinates(kind)
            s_mc = cpx.flat_interior_edge_squares(mc, -1.0) + delta
            geom = evaluate_complex_regge(cpx, mc, s_mc, kappa=-1.0)
            conn = build_complex_spin_connection(geom)
            n_sim = len(cpx.simplices)

            pairs = [_spin_lorentz_gauge_pair(rng, gam_l) for _ in range(n_sim)]
            g_mats = [p[0] for p in pairs]
            lam_mats = [p[1] for p in pairs]

            # Sanity-check spin-to-Lorentz intertwining and non-unitarity of boosts
            max_unitarity_defect = max(
                float(np.linalg.norm(g.conj().T @ g - np.eye(4))) for g in g_mats
            )
            self.assertGreater(max_unitarity_defect, 0.5)
            for g_i, lam_i in zip(g_mats, lam_mats, strict=True):
                g_inv = np.linalg.inv(g_i)
                for mu in range(4):
                    target = sum(
                        (lam_i[nu, mu] * gam_l[nu] for nu in range(4)),
                        start=np.zeros((4, 4), dtype=complex),
                    )
                    self.assertLess(float(np.linalg.norm(g_i @ gam_l[mu] @ g_inv - target)), 1e-12)

            block_g = np.zeros((4 * n_sim, 4 * n_sim), dtype=complex)
            for idx, g_i in enumerate(g_mats):
                block_g[4 * idx : 4 * idx + 4, 4 * idx : 4 * idx + 4] = g_i
            block_g_inv = np.linalg.inv(block_g)

            gauged_links = {
                (i, j): g_mats[i] @ u @ np.linalg.inv(g_mats[j])
                for (i, j), u in conn.links.items()
            }
            gauged_normals = {
                (i, j): lam_mats[i] @ n for (i, j), n in conn.shared_facet_normals.items()
            }
            gauged_metrics = tuple(
                dirac_fiber_metric(lam_mats[i] @ conn.observers[i]) for i in range(n_sim)
            )
            for idx, (m_old, m_new, g_i) in enumerate(
                zip(conn.fiber_metrics, gauged_metrics, g_mats, strict=True)
            ):
                g_inv = np.linalg.inv(g_i)
                self.assertLess(
                    float(np.linalg.norm(m_new - g_inv.conj().T @ m_old @ g_inv)),
                    1e-11,
                    msg=f"H(Lambda N) transformation failed at simplex {idx}",
                )

            gamma0_block = np.kron(np.eye(n_sim, dtype=complex), gam_l[0])

            for disc in _DISCRETIZATIONS:
                cfg = ComplexMatterConfig(
                    mass=2.2 if disc == "symmetric_hopping" else 0.7,
                    hopping=0.3,
                    focusing_coupling=0.4,
                    fermion_discretization=disc,
                )
                d_orig, f_orig = build_complex_matter_operators(
                    cpx,
                    geom.simplices,
                    conn.links,
                    conn.fiber_metrics,
                    conn.shared_facet_normals,
                    geom.hinge_areas,
                    geom.hinge_deficits,
                    kappa=-1.0,
                    config=cfg,
                )
                d_moved, f_moved = build_complex_matter_operators(
                    cpx,
                    geom.simplices,
                    gauged_links,
                    gauged_metrics,
                    gauged_normals,
                    geom.hinge_areas,
                    geom.hinge_deficits,
                    kappa=-1.0,
                    config=cfg,
                )

                if disc == "simplicial_dirac":
                    k_dirac = d_orig - cfg.mass * np.eye(4 * n_sim, dtype=complex)
                    pseudo_adj = gamma0_block @ k_dirac.conj().T @ gamma0_block
                    self.assertLess(float(np.linalg.norm(pseudo_adj + k_dirac)), 1e-11)

                np.testing.assert_allclose(d_moved, block_g @ d_orig @ block_g_inv, atol=1e-10)
                np.testing.assert_allclose(
                    f_moved, block_g_inv.conj().T @ f_orig @ block_g_inv, atol=1e-10
                )

                ev_orig = evaluate_complex_matter(cpx, mc, s_mc, cfg, kappa=-1.0)
                # Raw eigenvalues of F are frame-dependent under boosts, whereas det(F), det(D),
                # and normalized eigenvalues of Phi = L^{-1} F L^{-dagger} are strictly boost-invariant.
                raw_moved_eigs = np.linalg.eigvalsh(f_moved)
                self.assertGreater(
                    float(np.linalg.norm(raw_moved_eigs - ev_orig.focusing_eigenvalues)), 1e-2
                )
                self.assertAlmostEqual(
                    -float(np.linalg.slogdet(d_moved)[1]), ev_orig.fermion_action, places=10
                )
                self.assertAlmostEqual(
                    float(np.linalg.slogdet(f_moved)[1]), ev_orig.boson_action, places=10
                )

                # Verify whitened spectrum invariance using gauge-transformed Delta'
                cfg_zero = ComplexMatterConfig(
                    mass=cfg.mass,
                    hopping=cfg.hopping,
                    focusing_coupling=0.0,
                    fermion_discretization=disc,
                )
                _, delta_moved = build_complex_matter_operators(
                    cpx,
                    geom.simplices,
                    gauged_links,
                    gauged_metrics,
                    gauged_normals,
                    geom.hinge_areas,
                    geom.hinge_deficits,
                    kappa=-1.0,
                    config=cfg_zero,
                )
                chol = np.linalg.cholesky(delta_moved)
                chol_inv = np.linalg.inv(chol)
                phi_moved = chol_inv @ f_moved @ chol_inv.conj().T
                phi_moved = 0.5 * (phi_moved + phi_moved.conj().T)
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(phi_moved),
                    ev_orig.normalized_focusing_eigenvalues,
                    atol=1e-10,
                )

    def test_odd_permutation_invariance_both_discretizations(self) -> None:
        # Odd permutation on 1-to-5 outer vertices (transposition of 0<->2 and 3<->4 + shift)
        odd_perm_outer = [2, 0, 1, 4, 3]
        full_perm = [*odd_perm_outer, 5]
        inv_perm = {old: new for new, old in enumerate(full_perm)}

        c15 = one_to_five_complex()
        c15_reordered = SimplicialFourComplex(
            simplices=tuple(
                cast(FourSimplex, tuple(inv_perm[v] for v in sigma))
                for sigma in reversed(c15.simplices)
            ),
            name="1-to-5-odd-reordered",
        )

        # Map interior edges consistently under vertex permutation
        def permute_interior_vec(vec: np.ndarray) -> np.ndarray:
            orig_map = {e: float(val) for e, val in zip(c15.interior_edges, vec, strict=True)}
            out = []
            for u, v in c15_reordered.interior_edges:
                old_u, old_v = full_perm[u], full_perm[v]
                e_old = (old_u, old_v) if old_u < old_v else (old_v, old_u)
                out.append(orig_map[e_old])
            return np.array(out, dtype=float)

        # Test Euclidean, Lorentzian mixed-causal, and Carroll 1-to-5
        asym = asymmetric_one_to_five_coordinates()
        s_euc = c15.flat_interior_edge_squares(asym, 1.0) + np.array(
            [0.002, -0.0015, 0.001, -0.0005, 0.0008]
        )
        mc = mixed_causal_lorentzian_coordinates("1-to-5")
        s_lor = c15.flat_interior_edge_squares(mc, -1.0) + np.array(
            [0.0018, -0.0012, 0.0009, -0.0006, 0.0011]
        )
        cc = carroll_connected_coordinates(c15)
        q_car = c15.flat_clock_squares(cc) + np.array([0.004, -0.003, 0.002, -0.001, 0.0015])

        for disc in _DISCRETIZATIONS:
            cfg = ComplexMatterConfig(
                mass=2.2 if disc == "symmetric_hopping" else 0.8,
                hopping=0.3,
                focusing_coupling=0.45,
                fermion_discretization=disc,
            )
            for kappa, coords, s_vec in ((1.0, asym, s_euc), (-1.0, mc, s_lor)):
                ev_a = evaluate_complex_matter(c15, coords, s_vec, cfg, kappa=kappa)
                ev_b = evaluate_complex_matter(
                    c15_reordered,
                    coords[full_perm],
                    permute_interior_vec(s_vec),
                    cfg,
                    kappa=kappa,
                )
                self.assertAlmostEqual(ev_a.fermion_action, ev_b.fermion_action, places=10)
                self.assertAlmostEqual(ev_a.boson_action, ev_b.boson_action, places=10)
                self.assertAlmostEqual(ev_a.gravitational_action, ev_b.gravitational_action, places=10)
                self.assertAlmostEqual(ev_a.total_action, ev_b.total_action, places=10)
                np.testing.assert_allclose(
                    ev_a.normalized_focusing_eigenvalues,
                    ev_b.normalized_focusing_eigenvalues,
                    atol=1e-10,
                )

            cfg_c = ComplexMatterConfig(
                mass=cfg.mass,
                hopping=cfg.hopping,
                focusing_coupling=cfg.focusing_coupling,
                fermion_discretization=disc,
                scaling_mode="carroll",
            )
            ev0_a = evaluate_carroll_bulk_matter(c15, cc, q_car, cfg_c)
            ev0_b = evaluate_carroll_bulk_matter(
                c15_reordered, cc[full_perm], permute_interior_vec(q_car), cfg_c
            )
            self.assertAlmostEqual(ev0_a.fermion_action, ev0_b.fermion_action, places=10)
            self.assertAlmostEqual(ev0_a.boson_action, ev0_b.boson_action, places=10)
            self.assertAlmostEqual(ev0_a.gravitational_action, ev0_b.gravitational_action, places=10)
            self.assertAlmostEqual(ev0_a.total_action, ev0_b.total_action, places=10)
            np.testing.assert_allclose(
                ev0_a.focusing_eigenvalues, ev0_b.focusing_eigenvalues, atol=1e-10
            )

        # Also check simplex-order reversal (odd permutation of simplices) on 2-to-4
        c24 = pachner_two_to_four_complex()
        c24_swapped = SimplicialFourComplex(
            simplices=(c24.simplices[1], c24.simplices[0], c24.simplices[2], c24.simplices[3]),
            name="2-to-4-odd-simplex-order",
        )
        mc24 = mixed_causal_lorentzian_coordinates("2-to-4")
        s24 = c24.flat_interior_edge_squares(mc24, -1.0) + np.array([0.002])
        for disc in _DISCRETIZATIONS:
            cfg = ComplexMatterConfig(
                mass=2.2 if disc == "symmetric_hopping" else 0.8,
                hopping=0.3,
                focusing_coupling=0.4,
                fermion_discretization=disc,
            )
            ev_1 = evaluate_complex_matter(c24, mc24, s24, cfg, kappa=-1.0)
            ev_2 = evaluate_complex_matter(c24_swapped, mc24, s24, cfg, kappa=-1.0)
            self.assertAlmostEqual(ev_1.total_action, ev_2.total_action, places=11)
            np.testing.assert_allclose(
                ev_1.normalized_focusing_eigenvalues,
                ev_2.normalized_focusing_eigenvalues,
                atol=1e-11,
            )

    def test_effective_gradients_against_central_fd_across_regimes_and_complexes(self) -> None:
        c15 = one_to_five_complex()
        c24 = pachner_two_to_four_complex()
        c19 = nested_subdivision_complex((0,))

        asym15 = asymmetric_one_to_five_coordinates()
        mc15 = mixed_causal_lorentzian_coordinates("1-to-5")
        mc24 = mixed_causal_lorentzian_coordinates("2-to-4")
        cc24 = carroll_connected_coordinates(c24)
        cc19 = carroll_connected_coordinates(c19)
        cc15 = carroll_connected_coordinates(c15)

        rng = np.random.default_rng(77)

        for disc in _DISCRETIZATIONS:
            cfg = ComplexMatterConfig(
                matter_weight=0.2,
                mass=2.5 if disc == "symmetric_hopping" else 0.9,
                hopping=0.25,
                focusing_coupling=0.5,
                fermion_discretization=disc,
            )

            # Euclidean & Lorentzian mixed-causal on 1-to-5, 2-to-4, 1-to-9
            cases = (
                (c15, asym15, 1.0, np.array([0.002, -0.0015, 0.001, -0.0005, 0.0008])),
                (c24, cc24, 1.0, np.array([-0.003])),
                (c19, cc19, 1.0, np.concatenate([np.full(5, 5e-5), np.full(5, -2e-5)])),
                (c15, mc15, -1.0, np.array([0.0015, -0.0012, 0.0009, -0.0007, 0.0011])),
                (c24, mc24, -1.0, np.array([0.0025])),
                (c19, cc19, -1.0, np.concatenate([np.full(5, 5e-5), np.full(5, -2e-5)])),
            )
            step = 1e-6
            for cpx, coords, kappa, delta in cases:
                s_vec = cpx.flat_interior_edge_squares(coords, kappa) + delta
                grad = complex_effective_gradient(cpx, coords, s_vec, cfg, kappa=kappa, step=step)
                fd_step = 2e-6
                check_indices = (
                    (0, 3, 5, 9) if len(s_vec) == 10 else tuple(range(len(s_vec)))
                )
                eye = np.eye(len(s_vec))
                fd_vals = np.array(
                    [
                        (
                            evaluate_complex_matter(
                                cpx, coords, s_vec + fd_step * eye[idx], cfg, kappa=kappa
                            ).total_action
                            - evaluate_complex_matter(
                                cpx, coords, s_vec - fd_step * eye[idx], cfg, kappa=kappa
                            ).total_action
                        )
                        / (2.0 * fd_step)
                        for idx in check_indices
                    ]
                )
                np.testing.assert_allclose(
                    grad[list(check_indices)], fd_vals, atol=1e-6, rtol=1e-5
                )

            # Carroll scaling_mode="carroll" at nonzero kappa = +-1/16 (both ds and dq chain rule)
            cfg_car = ComplexMatterConfig(
                matter_weight=0.2,
                mass=cfg.mass,
                hopping=cfg.hopping,
                focusing_coupling=cfg.focusing_coupling,
                fermion_discretization=disc,
                scaling_mode="carroll",
            )
            q15 = c15.flat_clock_squares(cc15) + np.array([0.004, -0.003, 0.002, -0.001, 0.0015])
            for k_val in (1.0 / 16.0, -1.0 / 16.0):
                es_map = c15.edge_squares_from_interior(cc15, q15, k_val, is_carroll_q=True)
                s_k = np.array([es_map[e] for e in c15.interior_edges], dtype=float)
                grad_s = complex_effective_gradient(
                    c15, cc15, s_k, cfg_car, kappa=k_val, step=1e-7
                )
                fd_s_step = 2e-7
                fd_s = np.array(
                    [
                        (
                            evaluate_complex_matter(
                                c15, cc15, s_k + fd_s_step * v, cfg_car, kappa=k_val
                            ).total_action
                            - evaluate_complex_matter(
                                c15, cc15, s_k - fd_s_step * v, cfg_car, kappa=k_val
                            ).total_action
                        )
                        / (2.0 * fd_s_step)
                        for v in np.eye(len(s_k))
                    ]
                )
                np.testing.assert_allclose(grad_s, fd_s, atol=1e-6, rtol=1e-5)

                # Chain rule: d(total_action)/dq = (-kappa) * d(total_action)/ds
                grad_q = -k_val * grad_s
                fd_q_step = 2e-6
                fd_q = []
                for v in np.eye(len(q15)):
                    es_p = c15.edge_squares_from_interior(
                        cc15, q15 + fd_q_step * v, k_val, is_carroll_q=True
                    )
                    es_m = c15.edge_squares_from_interior(
                        cc15, q15 - fd_q_step * v, k_val, is_carroll_q=True
                    )
                    sp = np.array([es_p[e] for e in c15.interior_edges], dtype=float)
                    sm = np.array([es_m[e] for e in c15.interior_edges], dtype=float)
                    val_p = evaluate_complex_matter(c15, cc15, sp, cfg_car, kappa=k_val).total_action
                    val_m = evaluate_complex_matter(c15, cc15, sm, cfg_car, kappa=k_val).total_action
                    fd_q.append((val_p - val_m) / (2.0 * fd_q_step))
                np.testing.assert_allclose(grad_q, np.array(fd_q), atol=1e-6, rtol=1e-5)

                # The clock-variable path returns dS/dq directly
                grad_q_direct = complex_effective_gradient(
                    c15, cc15, q15, cfg_car, kappa=k_val, is_carroll_q=True
                )
                np.testing.assert_allclose(grad_q_direct, np.array(fd_q), atol=1e-6, rtol=1e-5)

            # Intrinsic kappa = 0 Carroll on 1-to-5, 2-to-4, and 1-to-9
            for cpx, coords, dq_scale in ((c15, cc15, 0.002), (c24, cc24, 0.005), (c19, cc19, 5e-5)):
                q0 = cpx.flat_clock_squares(coords)
                q_off = q0 + rng.uniform(-dq_scale, dq_scale, size=len(q0))
                grad0 = carroll_effective_gradient(cpx, coords, q_off, cfg_car, step=2e-6)
                fd0_step = 4e-6
                check_indices = (
                    (0, 3, 5, 9) if len(q_off) == 10 else tuple(range(len(q_off)))
                )
                eye = np.eye(len(q_off))
                fd0 = np.array(
                    [
                        (
                            evaluate_carroll_bulk_matter(
                                cpx, coords, q_off + fd0_step * eye[idx], cfg_car
                            ).total_action
                            - evaluate_carroll_bulk_matter(
                                cpx, coords, q_off - fd0_step * eye[idx], cfg_car
                            ).total_action
                        )
                        / (2.0 * fd0_step)
                        for idx in check_indices
                    ]
                )
                np.testing.assert_allclose(
                    grad0[list(check_indices)], fd0, atol=1e-6, rtol=1e-5
                )

    def test_clock_variable_effective_gradient_at_small_kappa(self) -> None:
        """At c = 32 the clock-variable gradient avoids the c^2 round-off of formed edge squares."""
        c15 = one_to_five_complex()
        cc15 = carroll_connected_coordinates(c15)
        q_flat = c15.flat_clock_squares(cc15)
        q15 = q_flat + np.array([0.004, -0.003, 0.002, -0.001, 0.0015])
        cfg = ComplexMatterConfig(matter_weight=0.2, scaling_mode="carroll")
        grav_cfg = ComplexMatterConfig(matter_weight=0.0, scaling_mode="carroll")
        h_ref = 0.04 * float(np.median(np.abs(q_flat)))
        for k_val in (1.0 / 1024.0, -1.0 / 1024.0):

            def matter(q_vec: np.ndarray, kappa: float = k_val) -> float:
                ev = evaluate_complex_matter(c15, cc15, q_vec, cfg, kappa=kappa, is_carroll_q=True)
                return cfg.matter_weight * (ev.fermion_action + ev.boson_action)

            # Exact Schlafli gravity plus a sixth-order clock stencil with a wide step
            reference = complex_effective_gradient(
                c15, cc15, q15, grav_cfg, kappa=k_val, is_carroll_q=True
            )
            for idx, unit in enumerate(np.eye(len(q15))):
                diffs = [
                    matter(q15 + j * h_ref * unit) - matter(q15 - j * h_ref * unit)
                    for j in (1.0, 2.0, 3.0)
                ]
                reference[idx] += (45.0 * diffs[0] - 9.0 * diffs[1] + diffs[2]) / (60.0 * h_ref)

            grad = complex_effective_gradient(c15, cc15, q15, cfg, kappa=k_val, is_carroll_q=True)
            self.assertLess(float(np.max(np.abs(grad - reference))), 2e-8)

    def test_two_sided_carroll_contraction_slopes_and_naive_contrast(self) -> None:
        speeds = (2.0, 4.0, 8.0, 16.0, 32.0)
        # The gradient slope is fitted on c >= 8 with a 1e-3 clock step: on mixed-sign
        # simplicial_dirac 2-to-4 the O(c^-4) coefficient is ~3.5x the O(c^-2) one (pairwise slope
        # -2.20 between c = 4 and 8), and a 1e-4 step leaves O(1e-7) round-off at c = 32.
        grad_speeds = (8.0, 16.0, 32.0)
        c15 = one_to_five_complex()
        cc15 = carroll_connected_coordinates(c15)
        q15 = c15.flat_clock_squares(cc15) + np.array([0.01, -0.008, 0.006, -0.004, 0.005])

        c24 = pachner_two_to_four_complex()
        cc24 = carroll_connected_coordinates(c24)
        q24 = c24.flat_clock_squares(cc24) + np.array([0.01])

        step_q = 1e-3
        for disc in _DISCRETIZATIONS:
            cfg_car = ComplexMatterConfig(
                matter_weight=0.05,
                mass=2.6 if disc == "symmetric_hopping" else 0.85,
                hopping=0.25,
                focusing_coupling=0.5,
                fermion_discretization=disc,
                scaling_mode="carroll",
            )
            for cpx, coords, q_vec in ((c15, cc15, q15), (c24, cc24, q24)):
                car0 = evaluate_carroll_bulk_matter(cpx, coords, q_vec, cfg_car)
                grad0 = carroll_effective_gradient(cpx, coords, q_vec, cfg_car, step=step_q)

                for sign in (1, -1):
                    f_errs: list[float] = []
                    b_errs: list[float] = []
                    tot_errs: list[float] = []
                    g_errs: list[float] = []
                    for c_val in speeds:
                        k_val = float(sign) / (c_val * c_val)
                        es_map = cpx.edge_squares_from_interior(
                            coords, q_vec, k_val, is_carroll_q=True
                        )
                        s_int = np.array([es_map[e] for e in cpx.interior_edges], dtype=float)
                        ev = evaluate_complex_matter(cpx, coords, s_int, cfg_car, kappa=k_val)
                        f_errs.append(abs(ev.fermion_action - car0.fermion_action))
                        b_errs.append(abs(ev.boson_action - car0.boson_action))
                        tot_errs.append(abs(ev.total_action - car0.total_action))
                        if c_val in grad_speeds:
                            grad_q = (-k_val) * complex_effective_gradient(
                                cpx,
                                coords,
                                s_int,
                                cfg_car,
                                kappa=k_val,
                                step=step_q * abs(k_val),
                            )
                            g_errs.append(float(np.linalg.norm(grad_q - grad0)))

                    self.assertAlmostEqual(_fit_log_slope(speeds, f_errs), -2.0, delta=0.08)
                    self.assertAlmostEqual(_fit_log_slope(speeds, b_errs), -2.0, delta=0.08)
                    self.assertAlmostEqual(_fit_log_slope(speeds, tot_errs), -2.0, delta=0.08)
                    self.assertAlmostEqual(_fit_log_slope(grad_speeds, g_errs), -2.0, delta=0.08)

        # Contrast with naive scaling: K -> 0 as O(c^-1) and gravitational_action -> 0 as O(c^-3)
        cfg_naive = ComplexMatterConfig(
            matter_weight=0.05,
            mass=2.6,
            hopping=0.25,
            focusing_coupling=0.5,
            fermion_discretization="simplicial_dirac",
            scaling_mode="naive",
        )
        cfg_free = ComplexMatterConfig(
            matter_weight=0.05,
            mass=2.6,
            hopping=0.25,
            focusing_coupling=0.0,
            fermion_discretization="simplicial_dirac",
            scaling_mode="carroll",
        )
        car_free = evaluate_carroll_bulk_matter(c15, cc15, q15, cfg_free)
        car_curved = evaluate_carroll_bulk_matter(
            c15,
            cc15,
            q15,
            ComplexMatterConfig(
                matter_weight=0.05,
                mass=2.6,
                hopping=0.25,
                focusing_coupling=0.5,
                fermion_discretization="simplicial_dirac",
                scaling_mode="carroll",
            ),
        )
        self.assertGreater(abs(car_curved.boson_action - car_free.boson_action), 1e-3)
        naive_grav_errs: list[float] = []
        naive_boson_diff: list[float] = []
        for c_val in speeds:
            k_val = 1.0 / (c_val * c_val)
            es_map = c15.edge_squares_from_interior(cc15, q15, k_val, is_carroll_q=True)
            s_int = np.array([es_map[e] for e in c15.interior_edges], dtype=float)
            ev_n = evaluate_complex_matter(c15, cc15, s_int, cfg_naive, kappa=k_val)
            naive_grav_errs.append(abs(ev_n.gravitational_action))
            naive_boson_diff.append(abs(ev_n.boson_action - car_free.boson_action))

        self.assertAlmostEqual(_fit_log_slope(speeds, naive_grav_errs), -3.0, delta=0.08)
        self.assertAlmostEqual(_fit_log_slope(speeds, naive_boson_diff), -1.0, delta=0.08)

    def test_domain_and_validation_guards(self) -> None:
        c15 = one_to_five_complex()
        coords = regular_one_to_five_coordinates()
        s_off = c15.flat_interior_edge_squares(coords, 1.0) + np.array(
            [0.01, -0.008, 0.006, -0.004, 0.005]
        )
        # Shortened radial edges yield positive deficits on all 10 hinges
        s_pos_def = c15.flat_interior_edge_squares(coords, 1.0) - 0.01
        cc15 = carroll_connected_coordinates(c15)
        q_off = c15.flat_clock_squares(cc15) + np.array([0.01, -0.008, 0.006, -0.004, 0.005])

        # Config validation
        with self.assertRaises(ValueError):
            ComplexMatterConfig(newton_constant=0.0)
        with self.assertRaises(ValueError):
            ComplexMatterConfig(matter_weight=-0.1)
        with self.assertRaises(ValueError):
            ComplexMatterConfig(mass=0.0)
        with self.assertRaises(ValueError):
            ComplexMatterConfig(hopping=-0.1)
        with self.assertRaises(ValueError):
            ComplexMatterConfig(focusing_coupling=-0.1)
        with self.assertRaises(ValueError):
            ComplexMatterConfig(mass=1.0, hopping=0.25, fermion_discretization="symmetric_hopping")
        with self.assertRaises(ValueError):
            ComplexMatterConfig(mass=float("nan"))
        with self.assertRaises(TypeError):
            ComplexMatterConfig(mass=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ComplexMatterConfig(fermion_discretization="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ComplexMatterConfig(scaling_mode="invalid")  # type: ignore[arg-type]

        # simplicial_dirac and include_fermion=False allow mass <= 4 * hopping
        cfg_small_mass = ComplexMatterConfig(
            mass=0.5, hopping=0.25, fermion_discretization="simplicial_dirac"
        )
        ev_small = evaluate_complex_matter(c15, coords, s_off, cfg_small_mass, kappa=1.0)
        self.assertTrue(math.isfinite(ev_small.fermion_action))

        cfg_no_ferm = ComplexMatterConfig(
            mass=0.5, hopping=0.25, include_fermion=False, include_boson=True
        )
        ev_no_ferm = evaluate_complex_matter(c15, coords, s_off, cfg_no_ferm, kappa=1.0)
        self.assertEqual(ev_no_ferm.fermion_action, 0.0)

        # Non-PD focusing matrix raises BulkDomainError when include_boson=True, allowed if False
        cfg_huge_focus = ComplexMatterConfig(
            mass=0.5, hopping=0.25, focusing_coupling=5000.0, fermion_discretization="simplicial_dirac"
        )
        with self.assertRaisesRegex(BulkDomainError, "positive definite"):
            evaluate_complex_matter(c15, coords, s_pos_def, cfg_huge_focus, kappa=1.0)

        cfg_huge_focus_no_boson = ComplexMatterConfig(
            mass=0.5,
            hopping=0.25,
            focusing_coupling=5000.0,
            fermion_discretization="simplicial_dirac",
            include_boson=False,
        )
        ev_no_boson = evaluate_complex_matter(
            c15, coords, s_pos_def, cfg_huge_focus_no_boson, kappa=1.0
        )
        self.assertEqual(ev_no_boson.boson_action, 0.0)
        self.assertLessEqual(ev_no_boson.focusing_min_eigenvalue, 0.0)

        # Zero matter weight decouples both determinants, even with an
        # indefinite focusing operator. Keep its spectrum as a diagnostic.
        vacuum = evaluate_complex_matter(
            c15, coords, s_pos_def,
            ComplexMatterConfig(matter_weight=0.0, mass=0.25, focusing_coupling=5000.0),
            kappa=1.0,
        )
        self.assertLess(vacuum.focusing_min_eigenvalue, 0.0)
        self.assertEqual(vacuum.fermion_action, 0.0)
        self.assertEqual(vacuum.boson_action, 0.0)
        self.assertEqual(vacuum.total_action, vacuum.gravitational_action)

        # Singular Dirac operator raises BulkDomainError (real zero mode of Lorentzian simplicial_dirac)
        mc15 = mixed_causal_lorentzian_coordinates("1-to-5")
        cfg_probe = ComplexMatterConfig(
            mass=5.0, hopping=0.25, fermion_discretization="simplicial_dirac"
        )
        ev_probe = evaluate_complex_matter(c15, mc15, kappa=-1.0, config=cfg_probe)
        k_dirac = ev_probe.dirac_matrix - cfg_probe.mass * np.eye(20)
        real_neg = [
            -float(val.real)
            for val in np.linalg.eigvals(k_dirac)
            if abs(val.imag) < 1e-10 and val.real < -1e-3
        ]
        self.assertTrue(len(real_neg) > 0)
        zero_mode_mass = real_neg[0]
        with self.assertRaisesRegex(BulkDomainError, "Dirac operator is singular"):
            evaluate_complex_matter(
                c15,
                mc15,
                kappa=-1.0,
                config=ComplexMatterConfig(
                    mass=zero_mode_mass,
                    hopping=0.25,
                    fermion_discretization="simplicial_dirac",
                ),
            )
        ev_skip_zero = evaluate_complex_matter(
            c15,
            mc15,
            kappa=-1.0,
            config=ComplexMatterConfig(
                mass=zero_mode_mass,
                hopping=0.25,
                fermion_discretization="simplicial_dirac",
                include_fermion=False,
            ),
        )
        self.assertEqual(ev_skip_zero.fermion_action, 0.0)
        vacuum_zero = evaluate_complex_matter(
            c15, mc15, kappa=-1.0,
            config=ComplexMatterConfig(
                matter_weight=0.0, mass=zero_mode_mass,
                hopping=0.25, fermion_discretization="simplicial_dirac",
            ),
        )
        self.assertEqual(vacuum_zero.fermion_action, 0.0)
        self.assertEqual(vacuum_zero.total_action, vacuum_zero.gravitational_action)

        # Missing / zero / non-inverse reverse link raises BulkDomainError
        geom_mc = ev_probe.geometry
        assert isinstance(geom_mc, BulkComplexGeometry)
        conn_mc = ev_probe.connection
        singular_links = dict(conn_mc.links)
        singular_links[(0, 1)] = np.zeros((4, 4), dtype=complex)
        with self.assertRaises(BulkDomainError):
            build_complex_matter_operators(
                c15,
                geom_mc.simplices,
                singular_links,
                conn_mc.fiber_metrics,
                conn_mc.shared_facet_normals,
                geom_mc.hinge_areas,
                geom_mc.hinge_deficits,
                kappa=-1.0,
                config=ComplexMatterConfig(),
            )

        rng = np.random.default_rng(9)
        gam_l = lorentzian_gamma_matrices()
        boost_g, _ = _spin_lorentz_gauge_pair(rng, gam_l)
        bad_links = dict(conn_mc.links)
        bad_links[(0, 1)] = boost_g
        bad_links[(1, 0)] = boost_g.conj().T
        with self.assertRaises(BulkDomainError):
            build_complex_matter_operators(
                c15,
                geom_mc.simplices,
                bad_links,
                conn_mc.fiber_metrics,
                conn_mc.shared_facet_normals,
                geom_mc.hinge_areas,
                geom_mc.hinge_deficits,
                kappa=-1.0,
                config=ComplexMatterConfig(),
            )

        # Kappa and step validation
        with self.assertRaises(ValueError):
            evaluate_complex_matter(c15, cc15, kappa=0.0)
        with self.assertRaises(ValueError):
            complex_effective_gradient(c15, coords, s_off, kappa=0.0)
        with self.assertRaises(ValueError):
            complex_effective_gradient(c15, coords, s_off, kappa=1.0, step=0.0)
        with self.assertRaises(ValueError):
            carroll_effective_gradient(c15, cc15, q_off, step=-1e-5)

        # Verify matter_weight=0.0 matches pure Regge gradient
        c19 = nested_subdivision_complex((0,))
        cc19 = carroll_connected_coordinates(c19)
        cfg_w0 = ComplexMatterConfig(matter_weight=0.0, scaling_mode="carroll")
        np.testing.assert_allclose(
            carroll_effective_gradient(c19, cc19, config=cfg_w0),
            evaluate_carroll_bulk_regge(c19, cc19, newton_constant=cfg_w0.newton_constant).gradient,
            atol=1e-13,
        )


if __name__ == "__main__":
    unittest.main()
