import unittest

import numpy as np
from scipy.linalg import expm

from timelike_foam.complex import SimplicialTwoVertexComplex
from timelike_foam.conventions import EvidenceTier
from timelike_foam.focusing import (
    covariant_laplacian,
    critical_couplings,
    fiber_metric_from_normal,
    focusing_analysis,
    graded_weight,
    graph_focusing,
    realified,
    relative_graded_weight,
    transform_fiber_metric,
    vertex_curvature_from_triangles,
    vertex_potential,
)
from timelike_foam.lorentz import PAULI, lorentz_from_sl2c, random_sl2c
from timelike_foam.matter_graph import MatterGraph


def _random_normal(rng, spread=0.6):
    spatial = spread * rng.standard_normal(3)
    return np.array([np.sqrt(1.0 + spatial @ spatial), *spatial])


def _random_su2(rng):
    vector = rng.standard_normal(3)
    return expm(-0.5j * sum(component * sigma for component, sigma in zip(vector, PAULI)))


def _gauge_graph(graph, gauge):
    links = tuple(
        gauge[a] @ link @ np.linalg.inv(gauge[b])
        for (a, b), link in zip(graph.edges, graph.links)
    )
    return MatterGraph(graph.vertices, graph.edges, links, graph.mass, graph.weights, "gauged")


def _inertia(matrix, tolerance=1e-9):
    values = np.linalg.eigvalsh(matrix)
    return (
        int(np.sum(values > tolerance)),
        int(np.sum(values < -tolerance)),
        int(np.sum(np.abs(values) <= tolerance)),
    )


class FocusingFixture(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.complex = SimplicialTwoVertexComplex()
        links = {edge: random_sl2c(rng) for edge in self.complex.edges}
        self.graph = MatterGraph.from_two_complex(self.complex, mass=0.7, links=links)
        self.normals = [_random_normal(rng) for _ in self.graph.vertices]
        self.metrics = [fiber_metric_from_normal(normal) for normal in self.normals]
        charges = {triangle: rng.standard_normal() for triangle in self.complex.triangles}
        unit = vertex_curvature_from_triangles(self.complex, charges)
        self.unit_curvature = [unit[vertex] for vertex in self.graph.vertices]
        self.rng = rng

    def laplacian(self, graph=None, metrics=None, convention="symmetric"):
        graph = graph or self.graph
        return covariant_laplacian(
            graph.vertices,
            graph.edges,
            graph.links,
            graph.mass,
            fiber_metrics=metrics if metrics is not None else self.metrics,
            weights=graph.weights,
            convention=convention,
        )

    def unit_potential(self, metrics=None):
        return vertex_potential(metrics if metrics is not None else self.metrics, self.unit_curvature)


class LaplacianTests(FocusingFixture):
    def test_hermitian_and_positive_with_boost_links(self):
        for convention in ("symmetric", "target"):
            laplacian = self.laplacian(convention=convention)
            self.assertLess(np.linalg.norm(laplacian - laplacian.conj().T), 1e-12)
            self.assertGreater(np.linalg.eigvalsh(laplacian).min(), 0.0)

    def test_reduces_to_su2_covariant_laplacian(self):
        rng = np.random.default_rng(3)
        links = tuple(_random_su2(rng) for _ in self.complex.edges)
        graph = MatterGraph(self.graph.vertices, self.graph.edges, links, 0.7)
        identity = [np.eye(2, dtype=complex)] * len(graph.vertices)
        symmetric = self.laplacian(graph, identity, "symmetric")
        target = self.laplacian(graph, identity, "target")
        self.assertLess(np.linalg.norm(symmetric - target), 1e-12)
        field = rng.standard_normal((6, 2)) + 1j * rng.standard_normal((6, 2))
        index = {vertex: position for position, vertex in enumerate(graph.vertices)}
        energy = sum(
            np.linalg.norm(field[index[b]] - np.linalg.inv(link) @ field[index[a]]) ** 2
            for (a, b), link in zip(graph.edges, graph.links)
        ) + 0.49 * np.linalg.norm(field) ** 2
        flat = field.reshape(-1)
        self.assertAlmostEqual((flat.conj() @ symmetric @ flat).real, energy, places=10)

    def test_symmetric_form_ignores_edge_orientation(self):
        reversed_edges = tuple((b, a) for a, b in self.graph.edges)
        reversed_links = tuple(np.linalg.inv(link) for link in self.graph.links)
        reversed_graph = MatterGraph(self.graph.vertices, reversed_edges, reversed_links, 0.7)
        self.assertLess(
            np.linalg.norm(self.laplacian() - self.laplacian(reversed_graph)), 1e-11
        )

    def test_fiber_metric_follows_lorentz_action(self):
        for normal in self.normals:
            gauge = random_sl2c(self.rng)
            moved = fiber_metric_from_normal(lorentz_from_sl2c(gauge) @ normal)
            self.assertLess(
                np.linalg.norm(moved - transform_fiber_metric(fiber_metric_from_normal(normal), gauge)),
                1e-11,
            )

    def test_massless_kernel_is_covariantly_constant_sections(self):
        graph = MatterGraph.from_two_complex(self.complex, mass=0.7)
        laplacian = covariant_laplacian(graph.vertices, graph.edges, graph.links, 0.0)
        self.assertEqual(_inertia(laplacian)[2], 2)
        self.assertEqual(_inertia(self.laplacian(self._massless(self.graph)))[2], 0)

    @staticmethod
    def _massless(graph):
        return MatterGraph(graph.vertices, graph.edges, graph.links, 0.0)


class CovarianceTests(FocusingFixture):
    def test_joint_sl2c_covariance_including_boosts(self):
        gauge = {vertex: random_sl2c(self.rng) for vertex in self.graph.vertices}
        moved_graph = _gauge_graph(self.graph, gauge)
        moved_metrics = [
            transform_fiber_metric(metric, gauge[vertex])
            for vertex, metric in zip(self.graph.vertices, self.metrics)
        ]
        block = np.zeros((12, 12), dtype=complex)
        for position, vertex in enumerate(self.graph.vertices):
            block[2 * position : 2 * position + 2, 2 * position : 2 * position + 2] = gauge[vertex]
        inverse = np.linalg.inv(block)
        expected = inverse.conj().T @ self.laplacian() @ inverse
        moved = self.laplacian(moved_graph, moved_metrics)
        self.assertLess(np.linalg.norm(moved - expected) / np.linalg.norm(expected), 1e-11)
        for kappa in critical_couplings(self.laplacian(), self.unit_potential()).tolist() + [0.5]:
            for coupling in (0.5 * kappa, 1.5 * kappa):
                before = focusing_analysis(self.laplacian(), coupling * self.unit_potential())
                after = focusing_analysis(moved, coupling * self.unit_potential(moved_metrics))
                self.assertEqual(before.morse_index, after.morse_index)
                self.assertAlmostEqual(before.log_abs_det_phi, after.log_abs_det_phi, places=9)
                self.assertEqual(
                    _inertia(before.focusing_operator), _inertia(after.focusing_operator)
                )

    def test_potential_not_proportional_to_metric_breaks_covariance(self):
        gauge = {vertex: random_sl2c(self.rng) for vertex in self.graph.vertices}
        moved_graph = _gauge_graph(self.graph, gauge)
        moved_metrics = [
            transform_fiber_metric(metric, gauge[vertex])
            for vertex, metric in zip(self.graph.vertices, self.metrics)
        ]
        identity = [np.eye(2, dtype=complex)] * 6
        coupling = 0.5 * critical_couplings(self.laplacian(), self.unit_potential())[0]
        frozen = coupling * vertex_potential(identity, self.unit_curvature)
        before = focusing_analysis(self.laplacian(), frozen)
        after = focusing_analysis(self.laplacian(moved_graph, moved_metrics), frozen)
        self.assertGreater(abs(before.log_abs_det_phi - after.log_abs_det_phi), 1e-3)


class MorseTests(FocusingFixture):
    def test_admissibility_index_sign_and_crossings(self):
        laplacian, unit = self.laplacian(), self.unit_potential()
        critical = critical_couplings(laplacian, unit)
        self.assertGreater(len(critical), 0)
        mu = np.linalg.eigvals(np.linalg.solve(laplacian, unit)).real
        grid = np.concatenate([[0.0], 0.5 * (critical[:-1] + critical[1:]), critical + 1.0])
        for coupling in grid:
            result = focusing_analysis(laplacian, coupling * unit)
            lowest = np.linalg.eigvalsh(result.focusing_operator).min()
            self.assertEqual(result.admissible, lowest > 0)
            self.assertEqual(result.morse_index, _inertia(result.focusing_operator)[1])
            self.assertEqual(result.morse_index, int(np.sum(critical < coupling)))
            sign, log_f = np.linalg.slogdet(result.focusing_operator)
            log_delta = np.linalg.slogdet(laplacian)[1]
            self.assertEqual(round(sign.real), result.sign_det_phi)
            self.assertEqual(result.sign_det_phi, (-1) ** result.morse_index)
            self.assertAlmostEqual(result.log_abs_det_phi, log_f - log_delta, places=9)
            self.assertAlmostEqual(
                result.log_abs_det_phi, float(np.sum(np.log(np.abs(1.0 - coupling * mu)))), places=8
            )
            if result.admissible:
                self.assertAlmostEqual(result.reading, np.exp(log_delta - log_f), places=10)
            else:
                self.assertEqual(result.reading, float("inf"))

    def test_degenerate_coupling_reports_nullity(self):
        laplacian, unit = self.laplacian(), self.unit_potential()
        first = critical_couplings(laplacian, unit)[0]
        result = focusing_analysis(laplacian, first * unit, tolerance=1e-8)
        self.assertEqual(result.nullity, 1)
        self.assertFalse(result.admissible)

    def test_reading_is_the_complex_gaussian_moment(self):
        laplacian = self.laplacian()
        lower = np.linalg.cholesky(laplacian)
        rng = np.random.default_rng(2026)
        samples = 200_000
        noise = (rng.standard_normal((12, samples)) + 1j * rng.standard_normal((12, samples))) / np.sqrt(2)
        field = np.linalg.solve(lower.conj().T, noise)
        # A mixed-sign deficit source (reading < 1) and a purely focusing one (> 1).
        for unit, side in ((self.unit_potential(), -1), (vertex_potential(self.metrics, [1.0] * 6), +1)):
            coupling = 0.3 * critical_couplings(laplacian, unit)[0]
            result = focusing_analysis(laplacian, coupling * unit)
            exponent = np.einsum("is,ij,js->s", field.conj(), coupling * unit, field).real
            weights = np.exp(exponent)
            error = weights.std() / np.sqrt(samples)
            self.assertLess(abs(weights.mean() - result.reading), 4.0 * error)
            self.assertGreater(side * (result.reading - 1.0), 0.05)

    def test_real_convention_is_the_realification(self):
        laplacian, unit = self.laplacian(), self.unit_potential()
        critical = critical_couplings(laplacian, unit)
        for coupling in (0.4 * critical[0], critical[-1] + 1.0):
            complex_result = focusing_analysis(laplacian, coupling * unit)
            real_laplacian = realified(laplacian)
            real_potential = realified(coupling * unit)
            covariance = 0.5 * np.linalg.inv(real_laplacian)
            values, vectors = np.linalg.eigh(covariance)
            root = vectors @ np.diag(np.sqrt(values)) @ vectors.T
            real_phi = np.eye(24) - 2.0 * root @ real_potential @ root
            sign, log_real = np.linalg.slogdet(real_phi)
            self.assertAlmostEqual(log_real, 2.0 * complex_result.log_abs_det_phi, places=8)
            self.assertEqual(sign, 1.0)
            self.assertEqual(
                _inertia(realified(complex_result.focusing_operator))[1],
                2 * complex_result.morse_index,
            )
            if complex_result.admissible:
                self.assertAlmostEqual(np.exp(-0.5 * log_real), complex_result.reading, places=9)


class ComplexMapAndWeightTests(FocusingFixture):
    def test_triangle_map_distributes_each_charge_over_three_vertices(self):
        self.assertEqual(len(self.complex.triangles), 16)
        charges = {triangle: 1.0 + index for index, triangle in enumerate(self.complex.triangles)}
        curvature = vertex_curvature_from_triangles(self.complex, charges, coupling=0.25)
        self.assertAlmostEqual(sum(curvature.values()), 0.25 * sum(charges.values()), places=12)
        with self.assertRaises(ValueError):
            vertex_curvature_from_triangles(self.complex, {(0, 1, 5): 1.0})

    def test_graph_focusing_is_model_tier(self):
        result = graph_focusing(self.graph, fiber_metrics=self.metrics)
        self.assertIs(result.evidence, EvidenceTier.MODEL)
        self.assertTrue(result.admissible)
        self.assertAlmostEqual(result.reading, 1.0, places=12)

    def test_graded_weight_normalization_and_gauge_invariance(self):
        coupling = 0.4 * critical_couplings(self.laplacian(), self.unit_potential())[0]
        curvature = [coupling * value for value in self.unit_curvature]
        boson = graph_focusing(self.graph, fiber_metrics=self.metrics, vertex_curvature=curvature)
        free = graph_focusing(self.graph, fiber_metrics=self.metrics)
        weight = graded_weight(self.graph.dirac_matrix, boson)
        reference = graded_weight(self.graph.dirac_matrix, free)
        log_d = np.linalg.slogdet(self.graph.dirac_matrix)[1]
        log_f = np.linalg.slogdet(boson.focusing_operator)[1]
        self.assertAlmostEqual(weight.log_abs_weight, log_d - log_f, places=9)
        relative = relative_graded_weight(weight, reference)
        self.assertEqual(relative.normalization, "relative")
        self.assertAlmostEqual(relative.value.real, boson.reading, places=10)
        self.assertAlmostEqual(relative.value.imag, 0.0, places=12)
        with self.assertRaises(ValueError):
            relative_graded_weight(relative, reference)
        gauge = {vertex: random_sl2c(self.rng) for vertex in self.graph.vertices}
        moved_graph = _gauge_graph(self.graph, gauge)
        moved_metrics = [
            transform_fiber_metric(metric, gauge[vertex])
            for vertex, metric in zip(self.graph.vertices, self.metrics)
        ]
        moved = graded_weight(
            moved_graph.dirac_matrix,
            graph_focusing(moved_graph, fiber_metrics=moved_metrics, vertex_curvature=curvature),
        )
        self.assertAlmostEqual(moved.log_abs_weight, weight.log_abs_weight, places=8)
        self.assertAlmostEqual(abs(moved.phase - weight.phase), 0.0, places=8)


class NullChordTests(unittest.TestCase):
    def test_fermion_determinant_is_blind_and_boson_is_not(self):
        carrier = SimplicialTwoVertexComplex()
        chord = (4, 5)
        fermion, boson = [], []
        for strength in (0.0, 0.2, 1.0, 5.0):
            null_rotation = np.array([[1.0, strength], [0.0, 1.0]], dtype=complex)
            graph = MatterGraph.from_two_complex(carrier, mass=0.7, links={chord: null_rotation})
            fermion.append(graph.determinant)
            boson.append(graph_focusing(graph).log_det_laplacian)
            massless = covariant_laplacian(graph.vertices, graph.edges, graph.links, 0.0)
            self.assertEqual(_inertia(massless)[2], 2 if strength == 0.0 else 1)
        self.assertLess(max(abs(value - fermion[0]) for value in fermion) / abs(fermion[0]), 1e-10)
        self.assertGreater(min(np.diff(boson)), 1e-4)


if __name__ == "__main__":
    unittest.main()
