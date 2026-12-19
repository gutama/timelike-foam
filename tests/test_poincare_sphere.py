import unittest
from fractions import Fraction

import numpy as np

from timelike_foam.matter_graph import graph_dirac
from timelike_foam.poincare_sphere import (
    GOLDEN,
    BinaryPolyhedralGroup,
    binary_icosahedral_irreps,
    binary_polyhedral_benchmark,
    cover_factorization,
    defining_representation,
    fintushel_stern_chern_simons,
    galois_automorphism,
    galois_split,
    log_determinant,
    one_hundred_twenty_cell_quotient,
    poincare_flat_sectors,
    regular_representation,
    sector_determinants,
    sector_sum,
    six_hundred_cell_quotient,
    symmetric_power,
    twisted_boson_operator,
    twisted_dirac_operator,
)

GROUP = BinaryPolyhedralGroup.build("2I")
SECTORS = poincare_flat_sectors(GROUP)
IRREPS = binary_icosahedral_irreps(GROUP)
QUOTIENTS = (six_hundred_cell_quotient(GROUP), one_hundred_twenty_cell_quotient(GROUP))


def _random_su2(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a + 1j * b, c + 1j * d], [-c + 1j * d, a - 1j * b]])


class BinaryPolyhedralBenchmarkTests(unittest.TestCase):
    def test_orders_classes_and_irrep_dimensions(self):
        expected = {
            "2T": (24, 7, (1, 1, 1, 2, 2, 2, 3)),
            "2O": (48, 8, (1, 1, 2, 2, 2, 3, 3, 4)),
            "2I": (120, 9, (1, 2, 2, 3, 3, 4, 4, 5, 6)),
        }
        for name, (order, classes, dims) in expected.items():
            bench = binary_polyhedral_benchmark(name)
            self.assertEqual(bench.order, order)
            self.assertEqual(bench.class_count, classes)
            self.assertEqual(tuple(sorted(bench.dimensions)), dims)
            self.assertEqual(sum(d * d for d in dims), order)
            self.assertLess(bench.character_residual, 1e-10)
            self.assertLess(bench.presentation_residual, 1e-12)

    def test_flat_su2_sector_counts(self):
        # S^3/2T: trivial, omega + omega-bar, one irreducible.
        # S^3/2O: trivial, sign + sign, two irreducible.
        # Sigma(2,3,5): trivial and two irreducible (2I is perfect).
        counts = {"2T": (3, 1), "2O": (4, 2), "2I": (3, 2)}
        for name, (total, irreducible) in counts.items():
            labels = binary_polyhedral_benchmark(name).sector_labels
            self.assertEqual(len(labels), total)
            self.assertEqual(sum(label.startswith("irreducible") for label in labels), irreducible)

    def test_group_elements_are_su2(self):
        for g in GROUP.elements:
            self.assertLess(np.max(np.abs(g @ g.conj().T - np.eye(2))), 1e-12)
            self.assertAlmostEqual(abs(np.linalg.det(g)), 1.0, places=12)


class IrreducibleRepresentationTests(unittest.TestCase):
    def test_symmetric_power_is_a_homomorphism(self):
        rng = np.random.default_rng(3)
        a, b = _random_su2(rng), _random_su2(rng)
        for degree in range(5):
            residual = symmetric_power(a @ b, degree) - symmetric_power(a, degree) @ symmetric_power(b, degree)
            self.assertLess(np.max(np.abs(residual)), 1e-12)

    def test_nine_irreps_are_homomorphisms_with_distinct_characters(self):
        table = GROUP.character_table.characters
        reps = [c[0] for c in GROUP.conjugacy_classes]
        rows = []
        for irrep in IRREPS:
            self.assertLess(irrep.homomorphism_residual(GROUP), 1e-12)
            distance = np.max(np.abs(table - irrep.character()[reps]), axis=1)
            self.assertLess(float(np.min(distance)), 1e-10)
            rows.append(int(np.argmin(distance)))
        self.assertEqual(sorted(rows), list(range(9)))

    def test_galois_automorphism_is_an_outer_automorphism(self):
        sigma = galois_automorphism(GROUP)
        self.assertEqual(sorted(sigma.tolist()), list(range(GROUP.order)))
        mult = GROUP.multiplication
        self.assertTrue(np.all(mult[sigma[:, None], sigma[None, :]] == sigma[mult]))
        traces = GROUP.traces()
        # It exchanges the trace phi and trace -1/phi classes, so it is not inner.
        golden = np.flatnonzero(np.abs(traces - GOLDEN) < 1e-9)
        self.assertTrue(np.allclose(traces[sigma[golden]], -1.0 / GOLDEN))


class PoincareFlatSectorTests(unittest.TestCase):
    def test_sector_holonomies_satisfy_the_presentation(self):
        for sector in SECTORS:
            s, t, u = sector.generator_holonomies
            z = s @ s
            for word in (np.linalg.matrix_power(t, 3), np.linalg.matrix_power(u, 5), s @ t @ u):
                self.assertLess(np.max(np.abs(word - z)), 1e-12)
            self.assertLess(sector.representation.homomorphism_residual(GROUP), 1e-12)

    def test_irreducibility_and_rotation_numbers(self):
        by_label = {sector.label: sector for sector in SECTORS}
        self.assertFalse(by_label["trivial"].irreducible)
        self.assertEqual(by_label["trivial"].commutant_dimension, 4)
        self.assertEqual(by_label["rho"].rotation_numbers, (1, 1, 1))
        self.assertEqual(by_label["rho_galois"].rotation_numbers, (1, 1, 3))
        for label in ("rho", "rho_galois"):
            self.assertTrue(by_label[label].irreducible)

    def test_sectors_are_not_conjugate(self):
        rho, galois = SECTORS[1].representation, SECTORS[2].representation
        self.assertGreater(np.max(np.abs(rho.character() - galois.character())), 1.0)

    def test_chern_simons_matches_literature(self):
        values = {sector.label: sector.chern_simons for sector in SECTORS}
        self.assertEqual(values["trivial"], Fraction(0))
        self.assertEqual(values["rho"], Fraction(-1, 120) % 1)
        self.assertEqual(values["rho_galois"], Fraction(-49, 120) % 1)
        # e = 15 + 10 + 6 = 31 and 15 + 10 + 18 = 43; e^2 mod 120 is 1 and 49.
        self.assertEqual(fintushel_stern_chern_simons((1, 1, 1)), Fraction(119, 120))
        self.assertEqual(fintushel_stern_chern_simons((1, 1, 3)), Fraction(71, 120))


class QuotientGraphTests(unittest.TestCase):
    def test_counts(self):
        six_hundred, one_twenty = QUOTIENTS
        self.assertEqual((six_hundred.vertex_count, len(six_hundred.edges)), (1, 6))
        self.assertEqual((one_twenty.vertex_count, len(one_twenty.edges)), (5, 10))
        self.assertTrue(np.all(six_hundred.degrees() == 12))
        self.assertTrue(np.all(one_twenty.degrees() == 4))

    def test_cycle_holonomies_generate_2i(self):
        for graph in QUOTIENTS:
            self.assertEqual(graph.holonomy_group_order(), 120)

    def test_cover_is_a_simple_graph_of_the_right_size(self):
        for graph, (vertices, edges) in zip(QUOTIENTS, ((120, 720), (600, 1200)), strict=True):
            cover_vertices, cover_edges = graph.cover()
            self.assertEqual(len(cover_vertices), vertices)
            self.assertEqual(len({frozenset(e) for e in cover_edges}), edges)
            self.assertTrue(all(a != b for a, b in cover_edges))


class TwistedMatterTests(unittest.TestCase):
    def test_cover_determinant_factorizes_over_irreps(self):
        for graph in QUOTIENTS:
            for operator in ("boson", "dirac"):
                for mass in (0.3, 1.1):
                    result = cover_factorization(graph, IRREPS, mass, operator)
                    self.assertLess(result.residual, 1e-9 * max(1.0, abs(result.cover_log_det)))

    def test_cover_dirac_matches_graph_dirac(self):
        mass = 0.6
        for graph in QUOTIENTS:
            vertices, edges = graph.cover()
            links = [np.eye(1)] * len(edges)
            independent = log_determinant(graph_dirac(vertices, edges, links, mass))
            ours = log_determinant(twisted_dirac_operator(graph, regular_representation(GROUP), mass))
            self.assertAlmostEqual(independent.real, ours.real, places=8)
            self.assertAlmostEqual(np.cos(independent.imag - ours.imag), 1.0, places=10)

    def test_gauge_and_conjugation_invariance(self):
        rng = np.random.default_rng(11)
        conjugator = _random_su2(rng)
        for graph in QUOTIENTS:
            gauged = graph.gauge_transformed(rng.integers(0, GROUP.order, size=graph.vertex_count))
            for sector in SECTORS:
                rep = sector.representation
                for builder in (twisted_boson_operator, twisted_dirac_operator):
                    reference = log_determinant(builder(graph, rep, 0.8))
                    for other in (
                        log_determinant(builder(gauged, rep, 0.8)),
                        log_determinant(builder(graph, rep.conjugated(conjugator), 0.8)),
                    ):
                        self.assertAlmostEqual(other.real, reference.real, places=9)
                        self.assertAlmostEqual(np.cos(other.imag - reference.imag), 1.0, places=9)

    def test_six_hundred_cell_closed_form_gaps(self):
        # The class sum of the 12 neighbours acts as 6 chi(s): Delta_rho = 12 - 6 chi(s).
        dets = {d.label: d for d in sector_determinants(QUOTIENTS[0], SECTORS, 0.0)}
        self.assertAlmostEqual(dets["trivial"].boson_lowest_eigenvalue, 0.0, places=12)
        self.assertAlmostEqual(dets["rho"].boson_lowest_eigenvalue, 12 - 6 * GOLDEN, places=10)
        self.assertAlmostEqual(dets["rho_galois"].boson_lowest_eigenvalue, 12 + 6 / GOLDEN, places=10)

    def test_irreducible_sectors_have_no_zero_modes(self):
        for graph in QUOTIENTS:
            dets = {d.label: d for d in sector_determinants(graph, SECTORS, 0.0)}
            self.assertLess(abs(dets["trivial"].boson_lowest_eigenvalue), 1e-10)
            self.assertGreater(dets["rho"].boson_lowest_eigenvalue, 0.1)
            self.assertGreater(dets["rho_galois"].boson_lowest_eigenvalue, 0.1)

    def test_irreducible_determinants_are_galois_conjugate(self):
        rho, galois = SECTORS[1].representation, SECTORS[2].representation
        for graph in QUOTIENTS:
            for mass in (0.0, 1.0, 2.0):
                for builder, denominator in ((twisted_boson_operator, 4), (twisted_dirac_operator, 16)):
                    a = np.linalg.det(builder(graph, rho, mass))
                    b = np.linalg.det(builder(graph, galois, mass))
                    scale = float(denominator ** graph.vertex_count)
                    for part in (np.real, np.imag):
                        p, q = galois_split(float(part(a)), float(part(b)))
                        for value in (p * scale, q * scale):
                            self.assertAlmostEqual(value, round(value), delta=1e-6 * max(1.0, abs(value)))

    def test_known_600_cell_boson_determinant(self):
        dets = {d.label: d for d in sector_determinants(QUOTIENTS[0], SECTORS, 0.0)}
        # (12 - 6 phi)^2 = 126 - 54 sqrt(5) and (12 + 6/phi)^2 = 126 + 54 sqrt(5).
        self.assertAlmostEqual(np.exp(dets["rho"].boson_log_det.real), 126 - 54 * np.sqrt(5), places=9)
        self.assertAlmostEqual(np.exp(dets["rho_galois"].boson_log_det.real), 126 + 54 * np.sqrt(5), places=7)


class SectorSumTests(unittest.TestCase):
    def test_level_zero_and_periodicity(self):
        graph = QUOTIENTS[1]
        base = sector_sum(graph, SECTORS, level=0, mass=1.0)
        shifted = sector_sum(graph, SECTORS, level=120, mass=1.0)
        self.assertAlmostEqual(abs(base.total - shifted.total), 0.0, places=12)
        self.assertEqual(base.evidence.value, "model-dependent")

    def test_defining_representation_is_the_rho_sector(self):
        rep = defining_representation(GROUP)
        self.assertLess(
            np.max(np.abs(np.array(rep.matrices) - np.array(SECTORS[1].representation.matrices))), 1e-15
        )


if __name__ == "__main__":
    unittest.main()
