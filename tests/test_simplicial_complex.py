"""Tests for general 4D simplicial-complex topology and flat reference coordinates."""

from __future__ import annotations

import unittest
from itertools import combinations

import numpy as np

from timelike_foam.bulk_regge import (
    CHILDREN,
    flat_radial_squares,
    regular_bulk_boundary,
)
from timelike_foam.bulk_regge import (
    vertex_displacement_jacobian as bulk_regge_jacobian,
)
from timelike_foam.conventions import FaceCausalType
from timelike_foam.hinge_backreaction import _carroll_facet_descriptors
from timelike_foam.simplicial_complex import (
    Edge,
    FourSimplex,
    SimplicialFourComplex,
    Tetrahedron,
    Triangle,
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


class SimplicialFourComplexTopologyTests(unittest.TestCase):
    def _assert_valid_links(self, cpx: SimplicialFourComplex) -> None:
        self.assertEqual(tuple(cpx.hinge_to_simplices.keys()), cpx.interior_triangles)
        self.assertEqual(tuple(cpx.hinge_cycles.keys()), cpx.interior_triangles)
        for h, cycle in cpx.hinge_cycles.items():
            self.assertEqual(cpx.hinge_to_simplices[h], cycle)
            self.assertGreaterEqual(len(cycle), 3)
            self.assertEqual(len(set(cycle)), len(cycle))
            expected_inc = {i for i, s in enumerate(cpx.simplices) if set(h) <= set(s)}
            self.assertEqual(set(cycle), expected_inc)
            for k in range(len(cycle)):
                pair = (cycle[k], cycle[(k + 1) % len(cycle)])
                self.assertIn(pair, cpx.dual_edge_tetrahedra)
                self.assertTrue(set(h) <= set(cpx.dual_edge_tetrahedra[pair]))

        self.assertEqual(tuple(cpx.boundary_triangle_simplices.keys()), cpx.boundary_triangles)
        for b_tri, path in cpx.boundary_triangle_simplices.items():
            self.assertGreaterEqual(len(path), 1)
            self.assertEqual(len(set(path)), len(path))
            expected_inc = {i for i, s in enumerate(cpx.simplices) if set(b_tri) <= set(s)}
            self.assertEqual(set(path), expected_inc)
            for k in range(len(path) - 1):
                pair = (path[k], path[k + 1])
                self.assertIn(pair, cpx.dual_edge_tetrahedra)
                self.assertTrue(set(b_tri) <= set(cpx.dual_edge_tetrahedra[pair]))

        for s_idx, hinges in enumerate(cpx.simplex_to_hinges):
            expected = tuple(h for h in cpx.interior_triangles if set(h) <= set(cpx.simplices[s_idx]))
            self.assertEqual(hinges, expected)

        self.assertEqual(tuple(cpx.edge_to_hinges.keys()), cpx.interior_edges)
        for e, hinges in cpx.edge_to_hinges.items():
            expected = tuple(h for h in cpx.interior_triangles if e[0] in h and e[1] in h)
            self.assertEqual(hinges, expected)

    def test_factory_counts_and_incidences(self) -> None:
        c1 = one_to_five_complex()
        self.assertEqual(c1.simplices, CHILDREN)
        self.assertEqual(c1.vertices, (0, 1, 2, 3, 4, 5))
        self.assertEqual(c1.boundary_vertices, (0, 1, 2, 3, 4))
        self.assertEqual(c1.interior_vertices, (5,))
        self.assertEqual(len(c1.edges), 15)
        self.assertEqual(len(c1.boundary_edges), 10)
        self.assertEqual(c1.interior_edges, ((0, 5), (1, 5), (2, 5), (3, 5), (4, 5)))
        self.assertEqual(len(c1.triangles), 20)
        self.assertEqual(len(c1.boundary_triangles), 10)
        self.assertEqual(len(c1.interior_triangles), 10)
        self.assertEqual(len(c1.tetrahedra), 15)
        self.assertEqual(len(c1.boundary_tetrahedra), 5)
        self.assertEqual(len(c1.interior_tetrahedra), 10)
        self.assertEqual(len(c1.dual_edges), 10)
        self.assertEqual(len(c1.dual_edge_tetrahedra), 20)
        self._assert_valid_links(c1)

        c24 = pachner_two_to_four_complex()
        self.assertEqual(
            c24.simplices,
            ((0, 1, 2, 4, 5), (0, 1, 3, 4, 5), (0, 2, 3, 4, 5), (1, 2, 3, 4, 5)),
        )
        self.assertEqual(c24.vertices, (0, 1, 2, 3, 4, 5))
        self.assertEqual(c24.boundary_vertices, (0, 1, 2, 3, 4, 5))
        self.assertEqual(c24.interior_vertices, ())
        self.assertEqual(c24.interior_edges, ((4, 5),))
        self.assertEqual(len(c24.boundary_edges), 14)
        self.assertEqual(c24.interior_triangles, ((0, 4, 5), (1, 4, 5), (2, 4, 5), (3, 4, 5)))
        self.assertEqual(len(c24.boundary_triangles), 16)
        self.assertEqual(len(c24.interior_tetrahedra), 6)
        self.assertEqual(len(c24.boundary_tetrahedra), 8)
        self.assertEqual(len(c24.dual_edges), 6)
        self._assert_valid_links(c24)

        c1_9 = nested_subdivision_complex((0,))
        self.assertEqual(len(c1_9.simplices), 9)
        self.assertEqual(c1_9.interior_vertices, (5, 6))
        self.assertEqual(len(c1_9.interior_edges), 10)
        self.assertEqual(len(c1_9.interior_triangles), 20)
        self.assertEqual(c1_9.boundary_tetrahedra, c1.boundary_tetrahedra)
        self._assert_valid_links(c1_9)

        c1_13 = nested_subdivision_complex((0, 1))
        self.assertEqual(len(c1_13.simplices), 13)
        self.assertEqual(c1_13.interior_vertices, (5, 6, 7))
        self.assertEqual(len(c1_13.interior_edges), 15)
        self.assertEqual(len(c1_13.interior_triangles), 30)
        self.assertEqual(c1_13.boundary_tetrahedra, c1.boundary_tetrahedra)
        self._assert_valid_links(c1_13)

        c1_25 = nested_subdivision_complex((0, 1, 2, 3, 4))
        self.assertEqual(len(c1_25.simplices), 25)
        self.assertEqual(c1_25.interior_vertices, (5, 6, 7, 8, 9, 10))
        self.assertEqual(len(c1_25.interior_edges), 30)
        self.assertEqual(len(c1_25.interior_triangles), 60)
        self.assertEqual(c1_25.boundary_tetrahedra, c1.boundary_tetrahedra)
        self._assert_valid_links(c1_25)

        l5, l9, l13 = refinement_ladder()
        self.assertEqual(l5.simplices, c1.simplices)
        self.assertEqual(l9.simplices, c1_9.simplices)
        self.assertEqual(l13.simplices, c1_13.simplices)
        self.assertEqual(l5.boundary_vertices, l9.boundary_vertices)
        self.assertEqual(l9.boundary_vertices, l13.boundary_vertices)

    def test_closed_four_sphere_and_single_simplex_edge_cases(self) -> None:
        # Single 4-simplex
        single = SimplicialFourComplex(((4, 2, 0, 3, 1),), name="single")
        self.assertEqual(single.simplices, ((0, 1, 2, 3, 4),))
        self.assertEqual(single.interior_vertices, ())
        self.assertEqual(single.interior_edges, ())
        self.assertEqual(single.interior_triangles, ())
        self.assertEqual(single.interior_tetrahedra, ())
        self.assertEqual(len(single.boundary_tetrahedra), 5)
        self._assert_valid_links(single)
        coords_s = regular_bulk_boundary(1.0)
        self.assertEqual(single.vertex_displacement_jacobian(coords_s, 1.0).shape, (0, 0))
        self.assertEqual(single.carroll_displacement_jacobian(coords_s).shape, (0, 0))

        # Boundary of a 5-simplex: closed 4-sphere with non-contiguous labels
        verts6 = (10, 20, 30, 40, 50, 60)
        sphere_simplices = tuple(combinations(verts6, 5))
        sphere = SimplicialFourComplex(sphere_simplices, name="S4")
        self.assertEqual(sphere.vertices, verts6)
        self.assertEqual(sphere.vertex_index, {v: i for i, v in enumerate(verts6)})
        self.assertEqual(sphere.boundary_tetrahedra, ())
        self.assertEqual(sphere.boundary_triangles, ())
        self.assertEqual(sphere.boundary_edges, ())
        self.assertEqual(sphere.boundary_vertices, ())
        self.assertEqual(sphere.interior_vertices, verts6)
        self.assertEqual(len(sphere.interior_edges), 15)
        self.assertEqual(len(sphere.interior_triangles), 20)
        self.assertEqual(len(sphere.interior_tetrahedra), 15)
        self.assertEqual(len(sphere.dual_edges), 15)
        self._assert_valid_links(sphere)

        # Two-to-four has 0 interior vertices -> shape (1, 0) Jacobians
        c24 = pachner_two_to_four_complex()
        pts24 = carroll_connected_coordinates(c24)
        self.assertEqual(c24.vertex_displacement_jacobian(pts24, 1.0).shape, (1, 0))
        self.assertEqual(c24.carroll_displacement_jacobian(pts24).shape, (1, 0))

        # Negative index and explicit new_vertex in pachner_move_one_to_five
        moved = single.pachner_move_one_to_five(-1, new_vertex=99)
        self.assertEqual(len(moved.simplices), 5)
        self.assertEqual(moved.interior_vertices, (99,))

    def test_topology_validation_guards(self) -> None:
        with self.assertRaises(ValueError):
            SimplicialFourComplex(())
        with self.assertRaises(ValueError):
            SimplicialFourComplex(((0, 1, 2, 3),))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SimplicialFourComplex(((0, 1, 2, 3, 3),))
        with self.assertRaises(ValueError):
            SimplicialFourComplex(((0, 1, 2, 3, 4), (4, 3, 2, 1, 0)))
        with self.assertRaises(TypeError):
            SimplicialFourComplex(((True, 1, 2, 3, 4),))  # type: ignore[arg-type]
        # Branching tetrahedron (0,1,2,3) shared by 3 simplices
        with self.assertRaises(ValueError):
            SimplicialFourComplex(((0, 1, 2, 3, 4), (0, 1, 2, 3, 5), (0, 1, 2, 3, 6)))
        # Disconnected dual graph (sharing only a triangle, not a tet)
        with self.assertRaises(ValueError):
            SimplicialFourComplex(((0, 1, 2, 3, 4), (0, 1, 2, 5, 6)))
        # Disconnected dual graph (disjoint components)
        with self.assertRaises(ValueError):
            SimplicialFourComplex(((0, 1, 2, 3, 4), (5, 6, 7, 8, 9)))

        # Non-manifold interior triangle: two disjoint 3-cycles around (0,1,2)
        # connected via a dual bridge not containing (0,1,2) so dual graph is connected.
        pinched_interior = (
            (0, 1, 2, 3, 4),
            (0, 1, 2, 4, 5),
            (0, 1, 2, 3, 5),
            (0, 1, 3, 4, 6),
            (0, 1, 3, 6, 7),
            (0, 1, 6, 7, 8),
            (0, 1, 2, 6, 7),
            (0, 1, 2, 7, 8),
            (0, 1, 2, 6, 8),
        )
        with self.assertRaises(ValueError):
            SimplicialFourComplex(pinched_interior)

        # Non-manifold boundary triangle: connected dual graph, two disconnected components on (1,2,3)
        pinched_boundary = (
            (0, 1, 2, 3, 4),
            (1, 2, 3, 4, 5),
            (1, 2, 4, 5, 6),
            (1, 2, 5, 6, 7),
            (1, 2, 3, 6, 7),
        )
        with self.assertRaises(ValueError):
            SimplicialFourComplex(pinched_boundary)

        # Factory and Pachner guards
        with self.assertRaises(ValueError):
            nested_subdivision_complex((0, 0))
        with self.assertRaises(ValueError):
            nested_subdivision_complex((5,))
        with self.assertRaises(ValueError):
            nested_subdivision_complex((-1,))
        c1 = one_to_five_complex()
        with self.assertRaises(ValueError):
            c1.pachner_move_one_to_five(10)
        with self.assertRaises(ValueError):
            c1.pachner_move_one_to_five(0, new_vertex=3)

    def test_type_aliases(self) -> None:
        e: Edge = (0, 1)
        t: Triangle = (0, 1, 2)
        tet: Tetrahedron = (0, 1, 2, 3)
        fs: FourSimplex = (0, 1, 2, 3, 4)
        self.assertEqual((len(e), len(t), len(tet), len(fs)), (2, 3, 4, 5))


class FlatMetricsAndJacobiansTests(unittest.TestCase):
    def test_flat_edge_squares_clock_squares_and_edge_squares_from_interior(self) -> None:
        cpx = nested_subdivision_complex((0,))
        coords = carroll_connected_coordinates(cpx, clock_scale=0.25, asymmetric=True)

        for kappa in (-1.0, -0.25, 0.0, 0.5, 1.0):
            sq_map = cpx.flat_edge_squares(coords, kappa)
            self.assertEqual(tuple(sq_map.keys()), cpx.edges)
            for u, v in cpx.edges:
                dx = coords[u] - coords[v]
                expected = float(-kappa * dx[0] ** 2 - np.dot(dx[1:], dx[1:]))
                self.assertAlmostEqual(sq_map[(u, v)], expected, places=13)

            int_sq = cpx.flat_interior_edge_squares(coords, kappa)
            np.testing.assert_allclose(
                int_sq,
                [sq_map[e] for e in cpx.interior_edges],
                atol=1e-14,
            )

            q_flat = cpx.flat_clock_squares(coords)
            np.testing.assert_allclose(
                q_flat,
                [(coords[u, 0] - coords[v, 0]) ** 2 for u, v in cpx.interior_edges],
                atol=1e-14,
            )
            rebuilt_q = cpx.edge_squares_from_interior(coords, q_flat, kappa, is_carroll_q=True)
            for e in cpx.edges:
                self.assertAlmostEqual(rebuilt_q[e], sq_map[e], places=13)

            perturbed = int_sq + np.linspace(-0.02, 0.02, len(cpx.interior_edges))
            rebuilt_s = cpx.edge_squares_from_interior(coords, perturbed, kappa, is_carroll_q=False)
            for e in cpx.boundary_edges:
                self.assertAlmostEqual(rebuilt_s[e], sq_map[e], places=14)
            for idx, e in enumerate(cpx.interior_edges):
                self.assertAlmostEqual(rebuilt_s[e], perturbed[idx], places=14)

        # Clock squares scale quadratically with clock_scale
        coords_double = carroll_connected_coordinates(cpx, clock_scale=0.5, asymmetric=True)
        np.testing.assert_allclose(
            cpx.flat_clock_squares(coords_double),
            4.0 * cpx.flat_clock_squares(coords),
            atol=1e-13,
        )

        # Input validation
        with self.assertRaises(ValueError):
            cpx.coords_array(coords[:-1])
        bad_coords = coords.copy()
        bad_coords[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            cpx.coords_array(bad_coords)
        with self.assertRaises(ValueError):
            cpx.flat_edge_squares(coords, float("inf"))
        with self.assertRaises(TypeError):
            cpx.flat_edge_squares(coords, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cpx.edge_squares_from_interior(coords, [0.0], 1.0)

    def test_displacement_jacobians_match_bulk_regge_and_finite_differences(self) -> None:
        c1 = one_to_five_complex()
        reg = regular_one_to_five_coordinates()
        np.testing.assert_allclose(
            c1.vertex_displacement_jacobian(reg, 1.0),
            bulk_regge_jacobian(reg[:5]),
            atol=1e-13,
        )
        weights = (0.15, 0.18, 0.22, 0.24, 0.21)
        reg_w = regular_one_to_five_coordinates(edge_length=1.7, barycentric=weights)
        np.testing.assert_allclose(
            c1.vertex_displacement_jacobian(reg_w, 1.0),
            bulk_regge_jacobian(reg_w[:5], weights),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            c1.flat_interior_edge_squares(reg_w, 1.0),
            flat_radial_squares(reg_w[:5], weights),
            atol=1e-13,
        )

        # Finite-difference checks across 1-to-5, 1-to-9, 1-to-13 and all three kappas
        step = 1e-6
        for cpx in refinement_ladder():
            coords = carroll_connected_coordinates(cpx, clock_scale=0.25, asymmetric=True)
            n_int_v = len(cpx.interior_vertices)
            for kappa in (-1.0, 0.0, 1.0):
                jac = cpx.vertex_displacement_jacobian(coords, kappa)
                self.assertEqual(jac.shape, (len(cpx.interior_edges), 4 * n_int_v))
                if kappa != 0.0:
                    self.assertEqual(np.linalg.matrix_rank(jac), 4 * n_int_v)
                else:
                    # At kappa = 0, time columns are zero while spatial 3*n_int_v columns are full rank
                    self.assertEqual(np.linalg.matrix_rank(jac), 3 * n_int_v)
                fd_cols = []
                for w in cpx.interior_vertices:
                    w_row = cpx.vertex_index[w]
                    for mu in range(4):
                        plus = coords.copy()
                        minus = coords.copy()
                        plus[w_row, mu] += step
                        minus[w_row, mu] -= step
                        deriv = (
                            cpx.flat_interior_edge_squares(plus, kappa)
                            - cpx.flat_interior_edge_squares(minus, kappa)
                        ) / (2.0 * step)
                        fd_cols.append(deriv)
                np.testing.assert_allclose(jac, np.column_stack(fd_cols), atol=1e-8)

            # Carroll q-sector Jacobian check via finite differences of q_e(delta_c0, delta_1_x_sp)
            c_jac = cpx.carroll_displacement_jacobian(coords)
            self.assertEqual(c_jac.shape, (len(cpx.interior_edges), 4 * n_int_v))
            self.assertEqual(np.linalg.matrix_rank(c_jac), 4 * n_int_v)
            np.testing.assert_allclose(
                c_jac,
                -cpx.vertex_displacement_jacobian(coords, 1.0),
                atol=1e-14,
            )

            def q_eval(delta_c0: np.ndarray, delta_x1_sp: np.ndarray, base: np.ndarray = coords, c: SimplicialFourComplex = cpx) -> np.ndarray:
                c0 = base[:, 0] + delta_c0
                x_sp = base[:, 1:]
                vals = []
                for u, v in c.interior_edges:
                    iu, iv = c.vertex_index[u], c.vertex_index[v]
                    dc0 = c0[iu] - c0[iv]
                    dx_sp = x_sp[iu] - x_sp[iv]
                    d_dx1 = delta_x1_sp[iu] - delta_x1_sp[iv]
                    vals.append(dc0 * dc0 + 2.0 * float(np.dot(dx_sp, d_dx1)))
                return np.array(vals, dtype=float)

            c_fd_cols = []
            for w in cpx.interior_vertices:
                w_row = cpx.vertex_index[w]
                dc0_p = np.zeros(len(cpx.vertices))
                dc0_m = np.zeros(len(cpx.vertices))
                dc0_p[w_row] = step
                dc0_m[w_row] = -step
                zero_sp = np.zeros((len(cpx.vertices), 3))
                c_fd_cols.append((q_eval(dc0_p, zero_sp) - q_eval(dc0_m, zero_sp)) / (2.0 * step))
                for axis in range(3):
                    dsp_p = np.zeros((len(cpx.vertices), 3))
                    dsp_m = np.zeros((len(cpx.vertices), 3))
                    dsp_p[w_row, axis] = step
                    dsp_m[w_row, axis] = -step
                    zero_c0 = np.zeros(len(cpx.vertices))
                    c_fd_cols.append((q_eval(zero_c0, dsp_p) - q_eval(zero_c0, dsp_m)) / (2.0 * step))
            np.testing.assert_allclose(c_jac, np.column_stack(c_fd_cols), atol=1e-8)


class ReferenceCoordinateConstructorsTests(unittest.TestCase):
    def test_regular_and_asymmetric_one_to_five_coordinates(self) -> None:
        reg = regular_one_to_five_coordinates()
        self.assertEqual(reg.shape, (6, 4))
        np.testing.assert_allclose(reg[:5], regular_bulk_boundary(1.0), atol=1e-14)
        np.testing.assert_allclose(reg[5], np.zeros(4), atol=1e-14)
        with self.assertRaises(ValueError):
            regular_one_to_five_coordinates(barycentric=(0.0, 0.25, 0.25, 0.25, 0.25))
        with self.assertRaises(ValueError):
            regular_one_to_five_coordinates(barycentric=(0.1, 0.2, 0.2, 0.2, 0.2))

        c1 = one_to_five_complex()
        asym = asymmetric_one_to_five_coordinates()
        self.assertEqual(asym.shape, (6, 4))
        sq = c1.flat_edge_squares(asym, 1.0)
        # All 15 edges are pairwise distinct, breaking S_5 symmetry cleanly
        self.assertEqual(len({round(val, 8) for val in sq.values()}), 15)
        for s in c1.simplices:
            sim = SpacetimeFourSimplex.from_coordinates(asym[list(s)], kappa=1.0, labels=s)
            self.assertEqual(sim.edge_gram_inertia, (0, 4, 0))
            rec = SpacetimeFourSimplex.from_edge_squares(s, sim.edge_squares, kappa=1.0)
            self.assertGreater(rec.metric_four_volume, 1e-4)

    def test_carroll_connected_coordinates_across_all_supported_topologies_and_kappas(self) -> None:
        c24 = pachner_two_to_four_complex()
        c25 = nested_subdivision_complex((0, 1, 2, 3, 4))
        glued_two = SimplicialFourComplex(((0, 1, 2, 3, 4), (1, 2, 3, 4, 5)), name="two-vertex")
        relabeled_24 = SimplicialFourComplex(
            tuple(
                tuple(10 * v for v in s)
                for s in c24.simplices
            ),  # type: ignore[arg-type]
            name="relabeled-2-to-4",
        )
        ladder = refinement_ladder()
        complexes = (*ladder, c24, c25, glued_two, relabeled_24)

        for cpx in complexes:
            for asym in (False, True):
                coords = carroll_connected_coordinates(cpx, clock_scale=0.25, asymmetric=asym)
                self.assertEqual(coords.shape, (len(cpx.vertices), 4))
                v_idx = cpx.vertex_index
                max_w = 0.0
                for kappa in (-1.0, 0.0, 1.0):
                    for s in cpx.simplices:
                        s_pts = np.vstack([coords[v_idx[v]] for v in s])
                        sim = SpacetimeFourSimplex.from_coordinates(s_pts, kappa=kappa, labels=s)
                        self.assertGreater(abs(sim.oriented_four_volume), 1e-6)
                        for facet in sim.facets:
                            self.assertIs(facet.causal_type, TetrahedronCausalType.SPACELIKE)
                            self.assertEqual(facet.gram_inertia, (0, 3, 0))
                        if kappa == 0.0:
                            slopes, _, _ = _carroll_facet_descriptors(sim)
                            for w_vec in slopes.values():
                                max_w = max(max_w, float(np.linalg.norm(w_vec)))
                self.assertLess(max_w, 0.85)

        # Refinement ladder shares nested coordinates cleanly
        c5, c9, c13 = ladder
        pts5 = carroll_connected_coordinates(c5)
        pts9 = carroll_connected_coordinates(c9)
        pts13 = carroll_connected_coordinates(c13)
        np.testing.assert_allclose(pts5, pts9[:6], atol=1e-14)
        np.testing.assert_allclose(pts9, pts13[:7], atol=1e-14)

        with self.assertRaises(ValueError):
            carroll_connected_coordinates(c5, clock_scale=0.0)
        with self.assertRaises(TypeError):
            carroll_connected_coordinates(c5, clock_scale=True)  # type: ignore[arg-type]

    def test_mixed_causal_lorentzian_coordinates(self) -> None:
        # 1-to-5 mixed causal
        c1 = one_to_five_complex()
        pts_15 = mixed_causal_lorentzian_coordinates("1-to-5")
        self.assertEqual(pts_15.shape, (6, 4))
        int_tri_causal: dict[Triangle, FaceCausalType] = {}
        int_tet_causal: dict[Tetrahedron, TetrahedronCausalType] = {}
        int_tet_set = set(c1.interior_tetrahedra)
        int_tri_set = set(c1.interior_triangles)
        for s in c1.simplices:
            sim = SpacetimeFourSimplex.from_coordinates(pts_15[list(s)], kappa=-1.0, labels=s)
            self.assertEqual(sim.edge_gram_inertia, (1, 3, 0))
            for tri in sim.triangles:
                self.assertIsNotNone(tri.causal_type)
                assert tri.causal_type is not None
                if tri.vertices in int_tri_set:
                    int_tri_causal[tri.vertices] = tri.causal_type
            for facet in sim.facets:
                self.assertIsNot(facet.causal_type, TetrahedronCausalType.NULL)
                if facet.vertices in int_tet_set:
                    int_tet_causal[facet.vertices] = facet.causal_type
            rec = SpacetimeFourSimplex.from_edge_squares(s, sim.edge_squares, kappa=-1.0)
            self.assertEqual(rec.edge_gram_inertia, (1, 3, 0))
        self.assertIn(FaceCausalType.TIMELIKE, int_tri_causal.values())
        self.assertIn(FaceCausalType.SPACELIKE, int_tri_causal.values())
        self.assertIn(TetrahedronCausalType.TIMELIKE, int_tet_causal.values())
        self.assertIn(TetrahedronCausalType.SPACELIKE, int_tet_causal.values())

        # 2-to-4 mixed causal
        c24 = pachner_two_to_four_complex()
        pts_24 = mixed_causal_lorentzian_coordinates("2-to-4")
        self.assertEqual(pts_24.shape, (6, 4))
        sq24 = c24.flat_edge_squares(pts_24, -1.0)
        self.assertGreater(sq24[(4, 5)], 0.0)
        int_tet_set_24 = set(c24.interior_tetrahedra)
        bdry_tet_set_24 = set(c24.boundary_tetrahedra)
        for s in c24.simplices:
            sim = SpacetimeFourSimplex.from_coordinates(pts_24[list(s)], kappa=-1.0, labels=s)
            self.assertEqual(sim.edge_gram_inertia, (1, 3, 0))
            for tri in sim.triangles:
                self.assertIsNotNone(tri.causal_type)
            for facet in sim.facets:
                self.assertIsNot(facet.causal_type, TetrahedronCausalType.NULL)
                if facet.vertices in int_tet_set_24:
                    self.assertIs(facet.causal_type, TetrahedronCausalType.TIMELIKE)
                if facet.vertices in bdry_tet_set_24:
                    self.assertIs(facet.causal_type, TetrahedronCausalType.SPACELIKE)
            rec = SpacetimeFourSimplex.from_edge_squares(s, sim.edge_squares, kappa=-1.0)
            self.assertEqual(rec.edge_gram_inertia, (1, 3, 0))

        with self.assertRaises(ValueError):
            mixed_causal_lorentzian_coordinates("unknown")


if __name__ == "__main__":
    unittest.main()
