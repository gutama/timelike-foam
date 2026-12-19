"""Checks on the effective spin foam model. See docs/EFFECTIVE_SPIN_FOAMS.md."""

import json
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from examples import effective_spin_foam_benchmark as bench
from timelike_foam.bulk_geometry import BulkDomainError, evaluate_complex_regge
from timelike_foam.effective_spin_foam import (
    AreaLengthError,
    EffectiveSpinFoam,
    mode_analysis,
    one_hinge_gaussian,
    one_hinge_sum,
    signed_area_square,
    tetrahedron_shape,
)
from timelike_foam.simplicial_complex import (
    mixed_causal_lorentzian_coordinates,
    one_to_five_complex,
    regular_one_to_five_coordinates,
)

CASES = (
    ("euclidean", 1.0, regular_one_to_five_coordinates),
    ("lorentzian", -1.0, mixed_causal_lorentzian_coordinates),
)


class AreaGeometry(unittest.TestCase):
    def test_metric_areas_reproduce_length_regge(self):
        cplx = one_to_five_complex()
        for name, kappa, coords in CASES:
            with self.subTest(name):
                flat = evaluate_complex_regge(cplx, coords(), kappa=kappa)
                rng = np.random.default_rng(11)
                s_int = flat.interior_edge_squares * (1 + 0.03 * rng.standard_normal(5))
                bent = evaluate_complex_regge(cplx, coords(), s_int, kappa=kappa)
                model = EffectiveSpinFoam(cplx, flat.edge_squares, kappa=kappa)
                cfg = model.evaluate(bent.hinge_areas)
                self.assertGreater(np.max(np.abs(bent.hinge_deficits)), 1e-2)
                np.testing.assert_allclose(cfg.hinge_deficits, bent.hinge_deficits, atol=1e-11)
                for local in cfg.simplex_edge_squares:
                    for e, v in local.items():
                        self.assertAlmostEqual(v, bent.edge_squares[e], delta=1e-10)
                self.assertLess(cfg.gluing_exponent, 1e-20)
                self.assertAlmostEqual(cfg.action, bent.unsubtracted_action * (-8 * np.pi * 0.005), delta=1e-10)

    def test_shape_matrix_closes_on_signed_areas(self):
        _, kappa, coords = CASES[1]
        flat = evaluate_complex_regge(one_to_five_complex(), coords(), kappa=kappa)
        es = flat.edge_squares
        for tet in one_to_five_complex().tetrahedra:
            off, _ = tetrahedron_shape(es, tet)
            v = sorted(tet)
            pairs = list(combinations(range(4), 2))
            for a in range(4):
                face = [v[i] for i in range(4) if i != a]
                q = signed_area_square(
                    es[(face[0], face[1])], es[(face[1], face[2])], es[(face[0], face[2])]
                )
                row = sum(off[k] for k, p in enumerate(pairs) if a in p)
                self.assertAlmostEqual(-row, q, delta=1e-12 * max(1.0, abs(q)))

    def test_schlafli_in_area_variables(self):
        for builder, kappa, f in ((bench.euclidean_delta3, 1.0, 1.05), (bench.lorentzian_delta3, -1.0, 1.1)):
            model = EffectiveSpinFoam(bench.DELTA3, builder(f), kappa=kappa)
            self.assertLess(bench.schlafli_check(model), 1e-7)

    def test_symmetric_delta3_sits_at_a_fold(self):
        es = {e: -1.0 for e in bench.DELTA3.edges}
        for cell in bench.CELLS:
            es[tuple(sorted(cell[-2:]))] = -1.8
        model = EffectiveSpinFoam(bench.DELTA3, es, kappa=1.0)
        a = model.reference_bulk_areas()[0]
        model.evaluate([0.98 * a])
        with self.assertRaises(AreaLengthError):
            model.evaluate([1.02 * a])

    def test_causal_regularity_is_enforced(self):
        model = EffectiveSpinFoam(bench.DELTA3, bench.lorentzian_delta3(1.1), kappa=-1.0)
        a = model.reference_bulk_areas()[0]
        with self.assertRaises(BulkDomainError):
            model.evaluate([4.0 * a])


class Dynamics(unittest.TestCase):
    def test_flat_one_to_five_modes(self):
        flat = evaluate_complex_regge(one_to_five_complex(), regular_one_to_five_coordinates(), kappa=1.0)
        supp = []
        for gamma in (0.1, 1.0):
            ma = mode_analysis(EffectiveSpinFoam(one_to_five_complex(), flat.edge_squares, kappa=1.0, gamma=gamma))
            self.assertEqual(ma.metric_dimension, 5)
            r = np.sort(np.abs(ma.metric_regge_eigenvalues))
            self.assertLess(r[3], 1e-6 * r[4])
            supp.append(np.median(ma.nonmetric_suppression))
        self.assertAlmostEqual(supp[0] / supp[1], 10.0, delta=1e-4)

    def test_regge_limit_on_delta3(self):
        base = EffectiveSpinFoam(bench.DELTA3, bench.euclidean_delta3(1.05), kappa=1.0, gamma=0.1)
        model = base.scaled(0.1 * 300 / base.reference_bulk_areas()[0])
        res = one_hinge_sum(model)
        self.assertEqual(res.excluded, 0)
        self.assertLess(abs(res.mean_deficit - res.classical_deficit), 1e-3 * abs(res.classical_deficit))
        self.assertGreater(abs(res.partition_function) / np.sum(np.abs(res.weights)), 0.99)


    def test_spacelike_hinge_matches_closed_form(self):
        base = EffectiveSpinFoam(bench.DELTA3, bench.lorentzian_spacelike_delta3(0.95), kappa=-1.0, gamma=1.0)
        self.assertEqual(base.bulk_causal_types()[0].name, "SPACELIKE")
        model = base.scaled(1.0 * 1000 / base.reference_bulk_areas()[0])
        res = one_hinge_sum(model)
        gauss = one_hinge_gaussian(model)
        self.assertEqual(res.excluded, 0)
        coherence = abs(res.partition_function) / np.sum(np.abs(res.weights))
        self.assertLess(abs(coherence - gauss.coherence), 2e-3)
        self.assertLess(abs(res.mean_deficit - gauss.mean_deficit), 5e-3 * abs(gauss.classical_deficit))
        self.assertLess(abs(abs(res.deficit_spread) - gauss.deficit_spread), 2e-2 * gauss.deficit_spread)

    def test_gaussian_constants_are_scale_free(self):
        base = EffectiveSpinFoam(bench.DELTA3, bench.lorentzian_delta3(1.1), kappa=-1.0, gamma=0.1)
        a0 = base.reference_bulk_areas()[0]
        g1 = one_hinge_gaussian(base.scaled(1000 / a0))
        g2 = one_hinge_gaussian(base.scaled(30000 / a0).with_parameters(gamma=0.4, alpha=6.0))
        self.assertAlmostEqual(g1.width_constant, g2.width_constant, delta=1e-4 * g1.width_constant)
        self.assertAlmostEqual(g1.slope_constant, g2.slope_constant, delta=1e-4 * abs(g1.slope_constant))
        self.assertAlmostEqual(g2.u / g1.u, 24.0, delta=1e-3)

    def test_measure_power(self):
        base = EffectiveSpinFoam(bench.DELTA3, bench.lorentzian_delta3(1.1), kappa=-1.0, gamma=0.1)
        model = base.scaled(1000 / base.reference_bulk_areas()[0])
        ref = one_hinge_sum(model)
        self.assertEqual(one_hinge_sum(model, measure_power=0.0).mean_deficit, ref.mean_deficit)
        shifted = one_hinge_sum(model, measure_power=2.0)
        self.assertLess(abs(shifted.mean_deficit - ref.mean_deficit), 1e-3 * abs(ref.classical_deficit))

    def test_pencil_bounds_eigen_suppression(self):
        flat = evaluate_complex_regge(one_to_five_complex(), regular_one_to_five_coordinates(), kappa=1.0)
        ma = mode_analysis(EffectiveSpinFoam(one_to_five_complex(), flat.edge_squares, kappa=1.0, gamma=0.1))
        self.assertLessEqual(np.min(ma.pencil_suppression), np.min(ma.nonmetric_suppression) * (1 + 1e-9))


class Ledger(unittest.TestCase):
    def test_ledger_headlines(self):
        data = json.loads(Path(bench.LEDGER).read_text())
        for case in data["regge_crosscheck"].values():
            self.assertLess(case["deficit_error"], 1e-12)
        for fit in data["crossover"]["delta3_euclidean"]:
            self.assertTrue(10 < fit["x_half"] < 30)
        obs = data["observable"]
        coeffs = [r["spread_coefficient"] for r in obs["rows"]]
        self.assertLess(np.ptp(coeffs), 1e-2 * np.mean(coeffs))
        self.assertAlmostEqual(obs["spread_slope"], -0.5, delta=1e-2)
        for name, entry in data["refinement_modes"].items():
            for row in entry["rows"]:
                self.assertEqual(row["metric_dimension"], row["interior_edges"], name)
        for fit in data["crossover"]["delta3_lorentzian_spacelike"]:
            self.assertEqual(fit["rows_with_exclusions"], 0)
            self.assertAlmostEqual(fit["x_half"], fit["x_half_closed_form"], delta=0.02 * fit["x_half_closed_form"])
        for key in ("delta3_euclidean", "delta3_lorentzian_timelike", "delta3_lorentzian_spacelike"):
            for fit in data["crossover"][key]:
                self.assertLess(fit["max_coherence_deviation_clean"], 1e-2, key)


if __name__ == "__main__":
    unittest.main()
