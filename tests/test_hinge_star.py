import unittest

import numpy as np

from timelike_foam.conventions import EvidenceTier
from timelike_foam.curvature import (
    boson_hinge_ring,
    elliptic_boson_ring_determinant,
    elliptic_obstruction_formula,
    hinge_link_dirac,
    spin_holonomy_obstruction,
)
from timelike_foam.focusing import vertex_curvature_from_triangles
from timelike_foam.hinge_star import (
    HingeStarComplex,
    conical_hinge_star_edges,
    critical_hinge_deficit,
    hinge_admissibility_windows,
    hinge_focusing_margin,
    hinge_star_focusing,
    interior_hinge_angle,
    reconstruct_hinge_star,
    spinor_vector_action,
    twisted_ring_spectrum,
)
from timelike_foam.lorentz import MINKOWSKI_METRIC
from timelike_foam.reconstruction import reconstruct_glued_lorentzian_simplices

DEFICITS = (-0.5, 0.0, 0.2, 0.9, 1.6)


def _star(count, deficit):
    carrier = HingeStarComplex(count)
    return reconstruct_hinge_star(carrier, conical_hinge_star_edges(carrier, deficit))


class HingeStarComplexTests(unittest.TestCase):
    def test_counts_topology_and_single_interior_hinge(self):
        for count in (3, 4, 5, 6):
            carrier = HingeStarComplex(count)
            self.assertEqual(len(carrier.vertices), count + 3)
            self.assertEqual(len(carrier.edges), 4 * count + 3)
            self.assertEqual(len(carrier.triangles), 6 * count + 1)
            self.assertEqual(len(carrier.tetrahedra), 4 * count)
            self.assertEqual(len(carrier.boundary_tetrahedra), 3 * count)
            self.assertEqual(carrier.euler_characteristic, 1)
            self.assertEqual(carrier.interior_triangles, ((0, 1, 2),))
            self.assertEqual(carrier.first_betti_number, 3 * count + 1)
        with self.assertRaises(ValueError):
            HingeStarComplex(2)

    def test_each_adjacent_pair_is_the_two_vertex_carrier(self):
        carrier = HingeStarComplex(4)
        data = conical_hinge_star_edges(carrier, 0.7)
        for index in range(4):
            following = (index + 1) % 4
            pair = reconstruct_glued_lorentzian_simplices(
                carrier.simplices[index],
                carrier.simplices[following],
                carrier.shared_tetrahedra[index],
                data[index],
                data[following],
                right_orientation=1,
            )
            self.assertTrue(pair.alignment.opposite_sides)
            self.assertLess(pair.shape_matching.max_residual, 1e-12)


class HingeStarGeometryTests(unittest.TestCase):
    def test_deficit_is_derived_from_edge_data(self):
        for count in (3, 4, 6):
            for deficit in DEFICITS:
                star = _star(count, deficit)
                self.assertAlmostEqual(star.deficit, deficit, places=11)
                self.assertAlmostEqual(star.regge_hinge.deficit, deficit, places=11)
                self.assertLess(star.shape_matching_residual, 1e-12)
                self.assertIs(star.evidence, EvidenceTier.EXACT)

    def test_holonomy_fixes_hinge_and_rotates_by_minus_deficit(self):
        for count in (3, 5):
            for deficit in DEFICITS:
                star = _star(count, deficit)
                self.assertLess(star.hinge_fixed_residual, 1e-12)
                self.assertAlmostEqual(star.holonomy_angle, -deficit, places=11)
                self.assertLess(
                    np.linalg.norm(star.holonomy.T @ MINKOWSKI_METRIC @ star.holonomy - MINKOWSKI_METRIC),
                    1e-12,
                )
                self.assertAlmostEqual(np.linalg.det(star.holonomy), 1.0, places=12)
                self.assertTrue(all(a.orthochronous and a.determinant > 0 for a in star.alignments))
                self.assertLess(
                    np.linalg.norm(star.holonomy @ star.observer - star.observer), 1e-12
                )

    def test_spin_lift_is_continuous_from_flat(self):
        for deficit in DEFICITS:
            star = _star(3, deficit)
            self.assertLess(star.spin_lift_residual, 1e-12)
            self.assertLess(np.linalg.norm(spinor_vector_action(star.spin_holonomy) - star.holonomy), 1e-12)
            phases = np.sort(np.angle(np.linalg.eigvals(star.spin_holonomy)))
            expected = np.sort([-deficit / 2, -deficit / 2, deficit / 2, deficit / 2])
            self.assertLess(np.abs(phases - expected).max(), 1e-10)
            self.assertAlmostEqual(
                abs(spin_holonomy_obstruction(star.spin_holonomy)),
                elliptic_obstruction_formula(deficit),
                places=12,
            )

    def test_interior_angle_is_supplement_of_normal_angle(self):
        star = _star(4, 0.6)
        for result, labels in zip(star.simplices, star.complex.simplices, strict=True):
            simplex = result.simplex
            normal_angle = simplex.dihedral_angle((*labels[:3], labels[3]), (*labels[:3], labels[4]))
            self.assertEqual(normal_angle.kind, "elliptic")
            self.assertAlmostEqual(
                interior_hinge_angle(simplex, labels[3], labels[4]),
                np.pi - normal_angle.value,
                places=12,
            )

    def test_invalid_edge_data_is_rejected(self):
        carrier = HingeStarComplex(3)
        data = conical_hinge_star_edges(carrier, 0.3)
        swapped = [{edge: -value for edge, value in simplex.items()} for simplex in data]
        with self.assertRaises(ValueError):
            reconstruct_hinge_star(carrier, swapped)
        with self.assertRaises(ValueError):
            conical_hinge_star_edges(carrier, 2.0 * np.pi)


class HingeStarFocusingTests(unittest.TestCase):
    def test_dual_ring_reproduces_supplied_deficit_models(self):
        for count in (3, 4):
            for deficit in DEFICITS:
                star = _star(count, deficit)
                focusing = hinge_star_focusing(star, coupling=0.0, mass=0.3)
                reference = hinge_link_dirac(deficit, sites=count, mass=0.3)
                self.assertAlmostEqual(
                    abs(focusing.fermion_determinant - reference.determinant) / abs(reference.determinant),
                    0.0,
                    places=10,
                )
                self.assertAlmostEqual(
                    focusing.focusing.log_det_laplacian
                    - np.linalg.slogdet(focusing.fiber_metric)[1] * count,
                    np.log(elliptic_boson_ring_determinant(deficit, sites=count, mass=0.3)),
                    places=9,
                )
                self.assertAlmostEqual(
                    boson_hinge_ring(deficit, sites=count, mass=0.3).log_determinant,
                    np.log(elliptic_boson_ring_determinant(deficit, sites=count, mass=0.3)),
                    places=9,
                )

    def test_morse_index_matches_twisted_ring_closed_form(self):
        for count, coupling, mass in ((3, 2.0, 0.3), (4, 3.0, 0.2), (6, 6.0, 0.25)):
            for deficit in (0.1, 0.6, 1.4, 2.5):
                star = _star(count, deficit)
                result = hinge_star_focusing(star, coupling=coupling, mass=mass)
                self.assertEqual(result.focusing.morse_index, result.predicted_morse_index)
                self.assertEqual(result.focusing.morse_index % 4, 0)
                spectrum = twisted_ring_spectrum(count, mass, 0.5 * deficit)
                expected = np.concatenate([[1.0 - result.site_curvature / value] * 4 for value in spectrum])
                self.assertLess(
                    np.abs(np.sort(result.focusing.eigenvalues) - np.sort(expected)).max(), 1e-10
                )
                self.assertEqual(
                    result.focusing.admissible,
                    hinge_focusing_margin(
                        deficit, sites=count, mass=mass, coupling=coupling, area=star.hinge_area
                    )
                    > 0,
                )

    def test_admissibility_is_lost_at_the_derived_critical_deficit(self):
        area = _star(3, 0.0).hinge_area
        critical = critical_hinge_deficit(sites=3, mass=0.3, coupling=2.0, area=area)
        self.assertGreater(critical, 0.3)
        below = hinge_star_focusing(_star(3, 0.97 * critical), coupling=2.0, mass=0.3)
        at = hinge_star_focusing(_star(3, critical), coupling=2.0, mass=0.3, tolerance=1e-8)
        above = hinge_star_focusing(_star(3, 1.03 * critical), coupling=2.0, mass=0.3)
        self.assertTrue(below.focusing.admissible)
        self.assertEqual((at.focusing.morse_index, at.focusing.nullity), (0, 4))
        self.assertEqual(above.focusing.morse_index, 4)
        self.assertEqual(above.focusing.sign_det_phi, 1)

    def test_holonomy_restores_admissibility_after_a_window(self):
        area = _star(3, 0.0).hinge_area
        windows = hinge_admissibility_windows(sites=3, mass=0.25, coupling=1.0, area=area)
        self.assertEqual(len(windows), 1)
        lower, upper = windows[0]
        self.assertLess(upper, 2.0 * np.pi)
        for deficit, admissible in ((0.5 * lower, True), (0.5 * (lower + upper), False), (upper + 0.3, True)):
            result = hinge_star_focusing(_star(3, deficit), coupling=1.0, mass=0.25)
            self.assertEqual(result.focusing.admissible, admissible)
        massless = hinge_admissibility_windows(sites=3, mass=0.0, coupling=1.0, area=area)
        self.assertEqual(massless[0][0], 0.0)
        self.assertEqual(critical_hinge_deficit(sites=3, mass=0.3, coupling=1.0, area=area), float("inf"))

    def test_negative_deficit_defocuses(self):
        result = hinge_star_focusing(_star(3, -0.5), coupling=5.0, mass=0.1)
        self.assertLess(result.site_curvature, 0.0)
        self.assertTrue(result.focusing.admissible)
        self.assertLess(result.focusing.reading, 1.0)
        self.assertIs(result.evidence, EvidenceTier.MODEL)

    def test_primal_vertex_map_puts_curvature_on_the_hinge(self):
        star = _star(4, 0.8)
        charges = {star.complex.hinge: star.hinge_area * star.deficit}
        curvature = vertex_curvature_from_triangles(star.complex, charges)
        self.assertEqual({v for v, k in curvature.items() if k}, set(star.complex.hinge))
        self.assertAlmostEqual(sum(curvature.values()), star.hinge_area * star.deficit, places=12)


if __name__ == "__main__":
    unittest.main()
