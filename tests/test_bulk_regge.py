"""Fixed-boundary bulk Regge and global K5 connection regressions."""

import unittest

import numpy as np
from scipy.linalg import expm

from timelike_foam.bulk_regge import (
    BOUNDARY_TRIANGLES,
    CHILDREN,
    DUAL_EDGES,
    HINGES,
    BulkDomainError,
    BulkMatterConfig,
    bulk_effective_gradient,
    bulk_matter_matrices,
    bulk_spin_connection,
    bulk_vacuum_hessian,
    evaluate_bulk_matter,
    evaluate_bulk_regge,
    flat_radial_squares,
    regular_bulk_boundary,
    solve_regular_bulk,
    vertex_displacement_jacobian,
)
from timelike_foam.curvature import euclidean_gamma_matrices


class BulkReggeTests(unittest.TestCase):
    def test_incidence_and_flat_vacuum_at_multiple_interior_vertices(self):
        self.assertEqual(len(CHILDREN), 5)
        self.assertEqual(len(HINGES), 10)
        for h in HINGES:
            self.assertEqual(sum(set(h) <= set(c) for c in CHILDREN), 3)
        for h in BOUNDARY_TRIANGLES:
            self.assertEqual(sum(set(h) <= set(c) for c in CHILDREN), 2)
        # The same outer boundary admits a four-dimensional flat gauge family.
        p = regular_bulk_boundary()
        p[0, 0] += .08
        action_values = []
        for weights in ([.2]*5, [.18,.21,.19,.23,.19]):
            s = flat_radial_squares(p, weights)
            ev = evaluate_bulk_regge(p, s)
            action_values.append(ev.action)
            np.testing.assert_allclose(ev.deficits, 0, atol=1e-12)
            np.testing.assert_allclose(ev.gradient, 0, atol=1e-11)
            for k, child in enumerate(CHILDREN):
                for j in child[:-1]:
                    diff = ev.embeddings[k][5]-ev.embeddings[k][j]
                    self.assertAlmostEqual(-float(diff@diff), s[j], places=12)
            connection = bulk_spin_connection(ev)
            for U in connection.links.values():
                np.testing.assert_allclose(U, np.eye(4), atol=1e-12)
        self.assertAlmostEqual(action_values[0], action_values[1], places=11)

    def test_signed_squares_schlaefli_and_gauge_null_space(self):
        p = regular_bulk_boundary()
        s0 = flat_radial_squares(p)
        np.testing.assert_allclose(s0, -.4, atol=1e-14)
        H = bulk_vacuum_hessian(p, s0)
        J = vertex_displacement_jacobian(p)
        self.assertEqual(np.linalg.matrix_rank(J), 4)
        self.assertLess(np.linalg.norm(H@J), 1e-6)
        eigen = np.linalg.eigvalsh(H)
        self.assertLess(eigen[0], -1)
        np.testing.assert_allclose(eigen[1:], 0, atol=1e-6)
        # Off-flat, differentiate the entire action (bulk AND boundary).
        s = s0 + np.array([.001,-.002,.0015,-.0005,.0002])
        e = evaluate_bulk_regge(p,s)
        fd = np.array([(evaluate_bulk_regge(p,s+1e-6*v).action
                      -evaluate_bulk_regge(p,s-1e-6*v).action)/2e-6 for v in np.eye(5)])
        np.testing.assert_allclose(e.gradient,fd,atol=1e-7)
        self.assertGreater(np.linalg.norm(e.deficits),1e-3)

    def test_global_shared_transport_and_matter_gauge_covariance(self):
        p = regular_bulk_boundary()
        s = flat_radial_squares(p) + np.array([.001,-.002,.0015,-.0005,.0002])
        cfg = BulkMatterConfig()
        e = evaluate_bulk_matter(p,s,cfg)
        conn = e.connection
        self.assertLess(max(conn.shape_residual,conn.spin_residual,conn.hinge_residual),1e-12)
        for i,j in DUAL_EDGES:
            np.testing.assert_allclose(conn.rotations[i,j]@conn.rotations[j,i], np.eye(4),atol=1e-12)
            np.testing.assert_allclose(conn.links[i,j]@conn.links[j,i], np.eye(4),atol=1e-12)
        D,F = bulk_matter_matrices(e.geometry,conn.links,cfg)
        gam = euclidean_gamma_matrices()
        g = [expm((.13*i)*gam[0]@gam[1]) for i in range(5)]
        block = np.zeros((20,20),complex)
        for i in range(5):
            block[4*i:4*i+4,4*i:4*i+4] = g[i]
        links = {(i,j):g[i]@u@g[j].conj().T for (i,j),u in conn.links.items()}
        Dt,Ft = bulk_matter_matrices(e.geometry,links,cfg)
        np.testing.assert_allclose(Dt,block@D@block.conj().T,atol=1e-12)
        np.testing.assert_allclose(Ft,block@F@block.conj().T,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(F)[0],0)
        self.assertGreater(np.linalg.svd(D,compute_uv=False)[-1],2)
        # Reordering the boundary (including an odd permutation) must not
        # introduce an orientation-dependent hopping convention.
        permutation = [2,0,1,4,3]
        q = evaluate_bulk_matter(p[permutation],s[permutation],cfg)
        self.assertAlmostEqual(e.total_action,q.total_action,places=10)

    def test_coupled_bulk_solution_satisfies_all_five_equations(self):
        p = regular_bulk_boundary()
        config = BulkMatterConfig()
        sol = solve_regular_bulk(config)
        e = sol.evaluation
        self.assertLess(np.linalg.norm(sol.gradient),1e-8)
        self.assertGreater(np.linalg.norm(e.geometry.deficits),1e-4)
        self.assertGreater(e.focusing_eigenvalues[0],0)
        self.assertGreater(np.linalg.norm(e.geometry.radial_squares-flat_radial_squares(p)),1e-5)
        s = e.geometry.radial_squares
        # Independent differences of the total action at a second step size.
        fd = np.array([(evaluate_bulk_matter(p, s+2e-6*v, config).total_action
                       -evaluate_bulk_matter(p, s-2e-6*v, config).total_action)/4e-6
                      for v in np.eye(5)])
        np.testing.assert_allclose(bulk_effective_gradient(p,s,config),fd,atol=1e-7)

    def test_domain_guards(self):
        p = regular_bulk_boundary()
        with self.assertRaises(BulkDomainError):
            evaluate_bulk_regge(p,[-.25]*5)
        with self.assertRaises(ValueError):
            flat_radial_squares(p,[.1]*5)
        with self.assertRaises(ValueError):
            BulkMatterConfig(mass=.25)
        with self.assertRaises(BulkDomainError):
            evaluate_bulk_regge(np.zeros((5,4)),[-.4]*5)


if __name__ == "__main__":
    unittest.main()
