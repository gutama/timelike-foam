import unittest

import numpy as np

from timelike_foam.lorentz import (
    BOOST_BLADES,
    PSEUDOSCALAR,
    bivector_exp,
    bivector_log,
    bivector_split,
    geometric_product,
    random_sl2c,
    validate_sl2c_lorentz,
)


class LorentzBackendTests(unittest.TestCase):
    def test_matrix_and_clifford_lorentz_maps_agree(self):
        matrix = random_sl2c(np.random.default_rng(12))
        report = validate_sl2c_lorentz(matrix)
        self.assertLess(report.determinant_residual, 1e-12)
        self.assertLess(report.versor_norm_residual, 1e-12)
        self.assertLess(report.matrix_versor_residual, 1e-12)
        self.assertLess(report.metric_residual, 1e-12)
        self.assertGreaterEqual(report.time_orientation_margin, -1e-12)

    def test_loxodromic_log_reconstructs_versor(self):
        bivector = 0.23 * BOOST_BLADES[1] + 0.17 * geometric_product(
            PSEUDOSCALAR, BOOST_BLADES[1]
        )
        versor = bivector_exp(bivector)
        recovered = bivector_log(versor)
        self.assertLess(np.linalg.norm(recovered - bivector), 1e-11)

    def test_split_is_commuting_and_complete(self):
        bivector = 0.19 * BOOST_BLADES[2] + 0.11 * geometric_product(
            PSEUDOSCALAR, BOOST_BLADES[2]
        )
        elliptic, hyperbolic = bivector_split(bivector)
        commutator = geometric_product(elliptic, hyperbolic) - geometric_product(
            hyperbolic, elliptic
        )
        self.assertLess(np.linalg.norm(elliptic + hyperbolic - bivector), 1e-12)
        self.assertLess(np.linalg.norm(commutator), 1e-12)


if __name__ == "__main__":
    unittest.main()
