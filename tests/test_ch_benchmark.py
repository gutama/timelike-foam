import unittest
from itertools import combinations

import numpy as np

import timelike_foam.ch_benchmark as ch_benchmark_module
from timelike_foam.ch_benchmark import (
    CHCoherentEndpoint,
    CHIntegrationRegulator,
    CHInterfaceType,
    CHTetrahedronType,
    benchmark_ch_coefficient,
    benchmark_mixed_causal_coefficients,
    benchmark_payload,
    boundary_invariant_residuals,
    coherent_state_norm_quadrature,
    estimate_ch_coefficient_joint_sobol,
    load_bundled_ch_reference,
    mixed_causal_reference_boundary,
)


class CHMixedCausalBenchmarkTests(unittest.TestCase):
    def test_minimal_kak_chart_samples_the_regulated_sl2c_domain(self):
        regulator = CHIntegrationRegulator(rapidity_cutoff=0.7)
        rows = np.random.default_rng(71).random((8, 24))
        for row in rows:
            groups = ch_benchmark_module._groups_from_row(row, regulator)
            self.assertTrue(np.array_equal(groups[0], np.eye(2)))
            for group in groups[1:]:
                self.assertLess(abs(np.linalg.det(group) - 1.0), 1e-12)
                singular_values = np.linalg.svd(group, compute_uv=False)
                rapidity = np.log(singular_values[0] / singular_values[1])
                self.assertLessEqual(rapidity, regulator.rapidity_cutoff + 1e-12)

    def test_reference_is_quantized_nondegenerate_mixed_causal_geometry(self):
        boundary = mixed_causal_reference_boundary(0)
        simplex = boundary.simplex
        facet_types = [
            simplex.facet_causal_character(
                tuple(label for label in range(5) if label != node)
            )
            for node in range(5)
        ]
        triangle_types = {
            simplex.triangle(
                tuple(label for label in range(5) if label not in edge)
            ).causal_type.value
            for edge in combinations(range(5), 2)
        }
        self.assertEqual(
            facet_types,
            ["timelike", "spacelike", "spacelike", "spacelike", "spacelike"],
        )
        self.assertEqual(triangle_types, {"spacelike"})
        self.assertGreater(boundary.four_volume, 0.0)
        self.assertEqual(set(boundary.spins.values()), {1.0, 2.0, 3.0})
        self.assertEqual(
            boundary.interface_counts[CHInterfaceType.HETEROCHRONAL], 4
        )
        self.assertEqual(boundary.interface_counts[CHInterfaceType.ACHRONAL], 6)
        self.assertEqual(boundary.interface_counts[CHInterfaceType.PARACHRONAL], 0)
        self.assertLess(max(boundary_invariant_residuals(boundary).values()), 1e-12)

    def test_six_channels_realize_all_two_future_sheet_assignments(self):
        assignments = []
        spin_multisets = []
        volumes = []
        for channel in range(6):
            boundary = mixed_causal_reference_boundary(channel)
            timelike_endpoints = [
                face.left if face.left.node == 0 else face.right
                for face in boundary.faces
                if 0 in face.edge
            ]
            assignments.append(
                tuple(
                    index
                    for index, endpoint in enumerate(timelike_endpoints)
                    if endpoint.sheet == 1
                )
            )
            spin_multisets.append(sorted(boundary.spins.values()))
            volumes.append(boundary.four_volume)
        self.assertEqual(assignments, list(combinations(range(4), 2)))
        self.assertTrue(all(spins == spin_multisets[0] for spins in spin_multisets))
        self.assertLess(np.ptp(volumes), 1e-12)

    def test_source_normalizations_match_normalized_cp1_convention(self):
        su2 = CHCoherentEndpoint(
            node=0,
            tetrahedron_type=CHTetrahedronType.SPACELIKE,
            spin=2.0,
            spinor=np.array([1.0, 0.0], dtype=complex),
        )
        su11_plus = CHCoherentEndpoint(
            node=0,
            tetrahedron_type=CHTetrahedronType.TIMELIKE,
            spin=1.0,
            spinor=np.array([1.0, 0.0], dtype=complex),
            sheet=1,
        )
        su11_minus = CHCoherentEndpoint(
            node=0,
            tetrahedron_type=CHTetrahedronType.TIMELIKE,
            spin=1.0,
            spinor=np.array([0.0, 1.0], dtype=complex),
            sheet=-1,
        )
        self.assertAlmostEqual(
            coherent_state_norm_quadrature(
                su2, polar_points=16, azimuth_points=32
            ),
            1.0,
            places=12,
        )
        for endpoint in (su11_plus, su11_minus):
            self.assertLess(
                abs(
                    coherent_state_norm_quadrature(
                        endpoint, polar_points=64, azimuth_points=8
                    )
                    - 1.0
                ),
                5e-4,
            )

    def test_independent_estimators_are_reproducible_and_uncertainty_compatible(self):
        boundary = mixed_causal_reference_boundary(0)
        regulator = CHIntegrationRegulator(rapidity_cutoff=0.25)
        options = {
            "group_points": 8,
            "cp1_points": 8,
            "polar_points": 4,
            "azimuth_points": 8,
            "replicas": 2,
        }
        first = benchmark_ch_coefficient(boundary, regulator, **options)
        second = benchmark_ch_coefficient(boundary, regulator, **options)
        self.assertEqual(first.qmc.value, second.qmc.value)
        self.assertEqual(first.product.value, second.product.value)
        self.assertTrue(np.isfinite(first.qmc.standard_error))
        self.assertTrue(np.isfinite(first.product.standard_error))
        self.assertTrue(first.consistent)
        self.assertLessEqual(first.z_score, 4.0)

    def test_joint_estimator_is_retained_as_variance_stress_control(self):
        estimate = estimate_ch_coefficient_joint_sobol(
            mixed_causal_reference_boundary(0),
            CHIntegrationRegulator(rapidity_cutoff=0.25),
            points=8,
            replicas=2,
        )
        self.assertTrue(np.isfinite(estimate.value.real))
        self.assertTrue(np.isfinite(estimate.value.imag))
        self.assertEqual(estimate.nonzero_fraction, 1.0)
        self.assertIn("joint-44d", estimate.method)

    def test_publication_payload_carries_scope_and_provenance(self):
        result = benchmark_mixed_causal_coefficients(
            channels=(0,),
            regulator=CHIntegrationRegulator(rapidity_cutoff=0.25),
            group_points=4,
            cp1_points=4,
            polar_points=4,
            azimuth_points=6,
            replicas=2,
        )
        payload = benchmark_payload(result)
        self.assertEqual(payload["schema"], "timelike-foam-ch-mixed-causal-v1")
        self.assertIn("no parachronal faces", payload["scope"])
        self.assertIn("not nonperturbative", payload["external_validation_scope"])
        self.assertEqual(payload["reports"][0]["channel"], 0)

    def test_bundled_six_channel_reference_is_digest_protected(self):
        payload = load_bundled_ch_reference()
        self.assertEqual(len(payload["channels"]), 6)
        self.assertTrue(
            np.allclose(
                payload["boundary"]["channel_0_coordinates"],
                mixed_causal_reference_boundary(0).geometry_coordinates,
            )
        )
        self.assertTrue(
            payload["summary"]["all_channel_differences_within_four_sigma"]
        )
        self.assertEqual(payload["summary"]["resolved_nonzero_channels"], 0)


if __name__ == "__main__":
    unittest.main()
