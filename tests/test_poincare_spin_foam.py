import json
import unittest
from fractions import Fraction

import numpy as np

from timelike_foam.poincare_sphere import (
    GOLDEN,
    SingularOperatorError,
    one_hundred_twenty_cell_quotient,
    poincare_flat_sectors,
    six_hundred_cell_quotient,
)
from timelike_foam.poincare_spin_foam import (
    _admissible,
    boundary_four_simplex,
    coupled_sector_sum,
    e8_plumbing,
    fit_sector_phases,
    match_sector_phases,
    poincare_triangulation,
    quantum_integer,
    quantum_six_j,
    reshetikhin_turaev,
    seifert_star_plumbing,
    sine_product_amplitude,
    turaev_viro,
    turaev_viro_weight,
)

SECTORS = poincare_flat_sectors()
TRIANGULATION = poincare_triangulation()
FIT = fit_sector_phases(e8_plumbing(), list(range(150, 451)))


class QuantumSixJTests(unittest.TestCase):
    def test_orthogonality(self):
        r = 7
        six = quantum_six_j(r)
        labels = np.arange(r - 1)
        dims = quantum_integer(labels + 1, r)
        product = np.einsum("x,f,abxcdf,abxcdg->abcdfg", dims, dims, six, six)
        a, b, c, d, f, g = np.meshgrid(*([labels] * 6), indexing="ij")
        mask = (
            _admissible(a, d, f, r)
            & _admissible(c, b, f, r)
            & _admissible(a, d, g, r)
            & _admissible(c, b, g, r)
        )
        self.assertLess(np.max(np.abs(product - ((f == g) & mask))[mask]), 1e-12)

    def test_tetrahedral_symmetry(self):
        six = quantum_six_j(6)
        # Column permutations and swapping upper/lower in two columns.
        self.assertLess(np.max(np.abs(six - six.transpose(1, 0, 2, 4, 3, 5))), 1e-13)
        self.assertLess(np.max(np.abs(six - six.transpose(3, 4, 2, 0, 1, 5))), 1e-13)

    def test_two_three_pachner_move(self):
        # With edge weights (-1)^{2j}[2j+1] and face signs (-1)^{j1+j2+j3}.
        pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        letters = {p: "abcdefghij"[k] for k, p in enumerate(pairs)}

        def e(i, j):
            return letters[(min(i, j), max(i, j))]

        def tet(v):
            return "".join(
                e(v[x], v[y]) for x, y in ((0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (1, 3))
            )

        def face(x, y, z):
            return e(x, y) + e(y, z) + e(x, z)

        out = "".join(letters[p] for p in pairs if p != (0, 1))
        for r in (5, 6, 7):
            six = quantum_six_j(r)
            labels = np.arange(r - 1)
            dims = quantum_integer(labels + 1, r) * (-1.0) ** labels
            sign = (-1.0) ** ((labels[:, None, None] + labels[None, :, None] + labels[None, None, :]) // 2)
            two = np.einsum(f"{tet((0, 2, 3, 4))},{tet((1, 2, 3, 4))},{face(2, 3, 4)}->{out}", six, six, sign)
            three = np.einsum(
                f"{e(0, 1)},{tet((0, 1, 2, 3))},{tet((0, 1, 3, 4))},{tet((0, 1, 2, 4))},"
                f"{face(0, 1, 2)},{face(0, 1, 3)},{face(0, 1, 4)}->{out}",
                dims, six, six, six, sign, sign, sign,
            )
            self.assertLess(np.max(np.abs(two - three)), 1e-12)


class TriangulationTests(unittest.TestCase):
    def test_poincare_triangulation_counts(self):
        self.assertEqual(TRIANGULATION.vertex_count, 1)
        self.assertEqual(TRIANGULATION.edge_count, 6)
        self.assertEqual(len(TRIANGULATION.triangles), 10)
        self.assertEqual(len(TRIANGULATION.tetrahedra), 5)
        self.assertEqual(TRIANGULATION.euler_characteristic, 0)
        for tet in TRIANGULATION.tetrahedra:
            self.assertEqual(len(set(tet)), 6)
        # Each edge lies in five tetrahedra (degree of every 600-cell edge).
        counts = np.bincount(np.ravel(TRIANGULATION.tetrahedra), minlength=6)
        self.assertTrue(np.all(counts == 5))

    def test_sphere_normalization(self):
        sphere = boundary_four_simplex()
        for r in range(3, 8):
            self.assertAlmostEqual(turaev_viro(sphere, r) * turaev_viro_weight(r), 1.0, places=10)

    def test_weight_closed_form(self):
        for r in (3, 7, 20):
            self.assertAlmostEqual(turaev_viro_weight(r), r / (2 * np.sin(np.pi / r) ** 2), places=9)


class TuraevWalkerTests(unittest.TestCase):
    def test_state_sum_equals_surgery(self):
        for r in range(3, 12):
            tv = turaev_viro(TRIANGULATION, r) * turaev_viro_weight(r)
            tau = reshetikhin_turaev(e8_plumbing(), r)
            self.assertAlmostEqual(tv, abs(tau) ** 2, delta=1e-10 * max(1.0, tv))

    def test_two_surgery_presentations_are_orientation_reversed(self):
        for r in range(3, 60):
            e8 = reshetikhin_turaev(e8_plumbing(), r)
            star = reshetikhin_turaev(seifert_star_plumbing(), r)
            self.assertLess(abs(e8 - np.conj(star)), 1e-9 * max(1.0, abs(e8)))

    def test_known_small_values(self):
        # r = 5: |tau|^2 = phi^4, and |tau| = 1 at r = 3, 4, 6.
        self.assertAlmostEqual(abs(reshetikhin_turaev(e8_plumbing(), 5)) ** 2, GOLDEN**4, places=10)
        for r in (3, 4, 6):
            self.assertAlmostEqual(abs(reshetikhin_turaev(e8_plumbing(), r)), 1.0, places=10)


class SectorFitTests(unittest.TestCase):
    def test_dominant_phases_are_the_chern_simons_values(self):
        self.assertEqual(FIT.dominant_phases(), (Fraction(71, 120), Fraction(119, 120)))
        self.assertLess(FIT.refined_residual, 1e-3)
        matched = match_sector_phases(FIT, SECTORS)
        self.assertEqual(matched["rho"][0], SECTORS[1].chern_simons)
        self.assertEqual(matched["rho_galois"][0], SECTORS[2].chern_simons)

    def test_amplitudes(self):
        matched = match_sector_phases(FIT, SECTORS)
        rho, galois = abs(matched["rho"][1]), abs(matched["rho_galois"][1])
        self.assertAlmostEqual(galois / rho, GOLDEN, delta=2e-3)
        for sector in SECTORS[1:]:
            amplitude = matched[sector.label][1]
            self.assertAlmostEqual(
                abs(amplitude), sine_product_amplitude(sector.rotation_numbers), delta=2e-3 * abs(amplitude)
            )
            self.assertAlmostEqual(np.angle(amplitude) / np.pi, -0.75, delta=2e-3)

    def test_star_gives_opposite_phases(self):
        fit = fit_sector_phases(seifert_star_plumbing(), list(range(150, 451)))
        self.assertEqual(fit.dominant_phases(), (Fraction(1, 120), Fraction(49, 120)))
        matched = match_sector_phases(fit, SECTORS)
        self.assertEqual(matched["rho"][0], (-SECTORS[1].chern_simons) % 1)


class CoupledSectorTests(unittest.TestCase):
    def test_coupled_sum_structure(self):
        graph = one_hundred_twenty_cell_quotient()
        result = coupled_sector_sum(FIT, SECTORS, graph, r=300, mass=1.0)
        self.assertEqual(result.evidence.value, "model-dependent")
        self.assertAlmostEqual(abs(result.total - sum(result.terms.values())), 0.0, places=15)
        # Without matter the coupled sum is the fitted spin-foam amplitude.
        bare = coupled_sector_sum(FIT, SECTORS, graph, r=300, mass=1.0, fermion_flavours=0, boson_flavours=0)
        self.assertAlmostEqual(abs(bare.total - bare.pure_spin_foam), 0.0, places=9)
        tau = reshetikhin_turaev(e8_plumbing(), 300)
        self.assertLess(abs(bare.total - tau) / abs(tau), 1e-3)

    def test_massless_zero_modes(self):
        graph = six_hundred_cell_quotient()
        fermions = coupled_sector_sum(FIT, SECTORS, graph, r=300, mass=0.0, boson_flavours=0)
        self.assertEqual(fermions.terms["trivial"], 0.0)
        with self.assertRaises(SingularOperatorError):
            coupled_sector_sum(FIT, SECTORS, graph, r=300, mass=0.0)


class ExampleOutputTests(unittest.TestCase):
    def test_committed_output_is_strict_json(self):
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "examples" / "poincare_spin_foam.json"

        def reject(token):
            raise ValueError(token)

        data = json.loads(path.read_text(), parse_constant=reject)
        for row in data["state_sums"]:
            self.assertAlmostEqual(row["tv_poincare_times_w2"], row["abs_tau_e8_squared"], places=8)


if __name__ == "__main__":
    unittest.main()
