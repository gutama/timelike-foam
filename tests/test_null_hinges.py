import unittest

import numpy as np
from scipy.linalg import expm

from timelike_foam.curvature import (
    CONJUGATE_NULL_DIRECTION,
    NULL_DIRECTION,
    NullHinge,
    ReggeHinge,
    boson_hinge_ring,
    clifford_slash,
    dirac_fiber_metric,
    directed_two_site_determinant,
    elliptic_boson_ring_determinant,
    holonomy_metric_defect,
    hyperbolic_obstruction_formula,
    lorentzian_gamma_matrices,
    null_two_site_formula,
    spin_holonomy,
    spin_holonomy_obstruction,
    spin_plane_generator,
)
from timelike_foam.lorentz import MINKOWSKI_METRIC

STRENGTHS = (0.0, 0.1, 0.7, 2.5, -1.3)


def _random_spinor_lorentz(rng):
    """Random ``Spin(1,3)`` element in the Dirac representation, boosts included."""

    basis = np.eye(4)
    generator = sum(
        rng.standard_normal() * spin_plane_generator(basis[i], basis[j])
        for i in range(4)
        for j in range(i + 1, 4)
    )
    return expm(generator)


def _vector_action(spinor, vector):
    gamma = lorentzian_gamma_matrices()
    moved = spinor @ clifford_slash(vector) @ np.linalg.inv(spinor)
    return np.array(
        [np.trace(gamma[mu] @ moved).real / (4.0 * MINKOWSKI_METRIC[mu, mu]) for mu in range(4)]
    )


class NullHolonomyTests(unittest.TestCase):
    def test_holonomy_is_unipotent_and_spectrally_invisible(self):
        for strength in STRENGTHS:
            hinge = NullHinge("null", strength)
            self.assertLess(np.abs(hinge.generator @ hinge.generator).max(), 1e-15)
            self.assertLess(abs(hinge.spectral_obstruction), 1e-14)
            self.assertLess(np.abs(np.linalg.eigvals(hinge.holonomy) - 1.0).max(), 1e-7)
            self.assertLess(
                np.abs(hinge.holonomy - (np.eye(4) + strength * hinge.generator)).max(), 1e-14
            )

    def test_metric_defect_detects_strength_and_carries_the_observer(self):
        for strength in STRENGTHS:
            hinge = NullHinge("null", strength)
            self.assertAlmostEqual(hinge.metric_defect(), strength**2, places=12)
            for rapidity in (0.4, -0.9):
                observer = (np.cosh(rapidity), 0.0, 0.0, np.sinh(rapidity))
                self.assertAlmostEqual(
                    hinge.metric_defect(observer), strength**2 * np.exp(-2.0 * rapidity), places=11
                )

    def test_metric_defect_is_jointly_invariant(self):
        rng = np.random.default_rng(5)
        observer = np.array([np.cosh(0.6), 0.3, -0.2, 0.1])
        observer[0] = np.sqrt(1.0 + observer[1:] @ observer[1:])
        holonomies = [NullHinge("null", 0.8).holonomy, spin_holonomy(0.9, (1, 0, 0, 0), (0, 1, 0, 0))]
        for holonomy in holonomies:
            spinor = _random_spinor_lorentz(rng)
            moved_observer = _vector_action(spinor, observer)
            inverse = np.linalg.inv(spinor)
            self.assertLess(
                np.linalg.norm(
                    dirac_fiber_metric(moved_observer)
                    - inverse.conj().T @ dirac_fiber_metric(observer) @ inverse
                ),
                1e-10,
            )
            self.assertAlmostEqual(
                holonomy_metric_defect(spinor @ holonomy @ inverse, dirac_fiber_metric(moved_observer)),
                holonomy_metric_defect(holonomy, dirac_fiber_metric(observer)),
                places=9,
            )

    def test_directed_two_site_determinant_in_plus_minus_signature(self):
        for strength in STRENGTHS:
            self.assertAlmostEqual(
                NullHinge("null", strength).two_site_determinant().real,
                null_two_site_formula(strength),
                places=8,
            )
        self.assertAlmostEqual(null_two_site_formula(0.0), 625.0)

    def test_shear_clocks_convention_recovers_nine_minus_eight_tau(self):
        gamma = lorentzian_gamma_matrices()
        mapped = [1j * matrix for matrix in gamma]  # signature (3,1): spatial squares +1
        plus = (mapped[3] + mapped[0]) / np.sqrt(2.0)
        minus = (mapped[3] - mapped[0]) / np.sqrt(2.0)
        for tau in (0.0, 0.25, 1.0):
            holonomy = np.eye(4) + tau * plus @ mapped[1]
            value = directed_two_site_determinant(holonomy, mapped[1] + minus, mapped[1])
            self.assertAlmostEqual(value.real, (9.0 - 8.0 * tau) ** 2, places=10)

    def test_two_site_determinant_is_jointly_invariant(self):
        rng = np.random.default_rng(9)
        hinge = NullHinge("null", 0.6)
        first = clifford_slash(hinge.transverse) + clifford_slash(CONJUGATE_NULL_DIRECTION)
        second = clifford_slash(hinge.transverse)
        spinor = _random_spinor_lorentz(rng)
        inverse = np.linalg.inv(spinor)
        moved = directed_two_site_determinant(
            spinor @ hinge.holonomy @ inverse, spinor @ first @ inverse, spinor @ second @ inverse
        )
        self.assertAlmostEqual(moved.real, hinge.two_site_determinant().real, places=8)

    def test_frame_validation_and_regge_hinge_unchanged(self):
        with self.assertRaises(ValueError):
            NullHinge("bad", 1.0, null_direction=(1.0, 0.0, 0.0, 0.5))
        with self.assertRaises(ValueError):
            NullHinge("bad", 1.0, transverse=(0.0, 0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            ReggeHinge((0, 1, 2), 1.0, (0.1,), kind="parabolic")
        self.assertEqual(NullHinge("ok", 1.0).null_direction, NULL_DIRECTION)


class BosonHingeRingTests(unittest.TestCase):
    def test_elliptic_ring_closed_form_and_massless_square(self):
        for deficit in (0.0, 0.4, 1.3, 3.0):
            ring = boson_hinge_ring(deficit, sites=5, mass=0.3)
            self.assertAlmostEqual(
                ring.log_determinant,
                np.log(elliptic_boson_ring_determinant(deficit, sites=5, mass=0.3)),
                places=10,
            )
            if deficit:
                massless = boson_hinge_ring(deficit, sites=5, mass=0.0)
                obstruction = spin_holonomy_obstruction(massless.holonomy)
                self.assertAlmostEqual(
                    massless.log_determinant, 2.0 * np.log(abs(obstruction)), places=8
                )

    def test_elliptic_curvature_raises_boson_gap(self):
        flat = boson_hinge_ring(0.0, sites=4, mass=0.3)
        curved = boson_hinge_ring(1.0, sites=4, mass=0.3)
        self.assertGreater(curved.spectral_gap, flat.spectral_gap)

    def test_hyperbolic_fermion_obstruction_formula(self):
        for deficit in (0.4, 1.3, -2.0):
            ring = boson_hinge_ring(deficit, kind="hyperbolic", sites=4)
            self.assertAlmostEqual(
                ring.fermion.obstruction.real, hyperbolic_obstruction_formula(deficit), places=10
            )
            self.assertGreater(ring.holonomy_metric_defect, 0.0)
            self.assertGreater(ring.spectral_gap, 0.0)

    def test_parabolic_ring_fermion_blind_boson_frame_sensitive(self):
        flat = boson_hinge_ring(0.0, kind="parabolic", sites=5)
        determinants = []
        for strength in (0.3, 1.0, 3.0):
            ring = boson_hinge_ring(strength, kind="parabolic", sites=5)
            self.assertLess(abs(ring.fermion.obstruction), 1e-14)
            self.assertAlmostEqual(
                abs(ring.fermion.determinant - flat.fermion.determinant) / abs(flat.fermion.determinant),
                0.0,
                places=10,
            )
            massless = boson_hinge_ring(strength, kind="parabolic", sites=5, mass=0.0)
            self.assertLess(abs(massless.spectral_gap), 1e-12)
            determinants.append(ring.log_determinant)
        self.assertGreater(min(np.diff([flat.log_determinant, *determinants])), 1e-3)
        # A boost along the null direction maps (strength, boosted observer) to (rescaled, rest).
        rapidity = 0.5
        boosted = boson_hinge_ring(
            1.0, kind="parabolic", sites=5, observer=(np.cosh(rapidity), 0.0, 0.0, np.sinh(rapidity))
        )
        rescaled = boson_hinge_ring(np.exp(-rapidity), kind="parabolic", sites=5)
        self.assertAlmostEqual(boosted.log_determinant, rescaled.log_determinant, places=9)


if __name__ == "__main__":
    unittest.main()
