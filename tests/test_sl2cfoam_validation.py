import os
import unittest

import numpy as np

from timelike_foam.eprl import booster_b4, compute_eprl_vertex_tensor
from timelike_foam.recoupling import K5_EDGES
from timelike_foam.sl2cfoam import (
    SL2CFOAM_NEXT_COMMIT,
    SL2CfoamBuildManifest,
    SL2CfoamNextBackend,
    SL2CfoamReferenceArchive,
    compare_amplitudes,
    intertwiner_basis_map,
    to_sl2cfoam_vertex_tensor,
)


class SL2CfoamValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = SL2CfoamReferenceArchive.bundled()
        cls.half_spins = {edge: 0.5 for edge in K5_EDGES}

    def test_manifest_rejects_upstream_default_y_map(self):
        manifest = SL2CfoamBuildManifest(
            commit=SL2CFOAM_NEXT_COMMIT,
            rho_map="gamma*(j+1)",
            build_flags=(),
        )
        with self.assertRaisesRegex(ValueError, "-DRHO_GJ"):
            manifest.assert_exact_match()

    def test_all_five_recoupling_maps_are_unitary(self):
        for node in range(5):
            basis_map = intertwiner_basis_map(self.half_spins, node)
            self.assertLess(basis_map.unitarity_residual, 1e-12)
        np.testing.assert_allclose(
            intertwiner_basis_map(self.half_spins, 1).matrix,
            [[0.5, -np.sqrt(3.0) / 2.0], [-np.sqrt(3.0) / 2.0, -0.5]],
            atol=1e-14,
        )

    def test_archive_reproduces_upstream_rho_gj_regression(self):
        tensor, _ = self.archive.vertex([1.0] * 10, 1)
        targets = {
            (0, 0, 0, 2, 0): 1.38023346474e-08,
            (0, 0, 1, 0, 1): 1.60108222389e-08,
            (2, 0, 1, 2, 1): -1.08917504575e-08,
        }
        for indices, expected in targets.items():
            self.assertAlmostEqual(tensor[indices] / expected, 1.0, places=10)

    def test_native_boosters_match_production_archive(self):
        for case in self.archive.booster_cases:
            boundary = case["boundary_spins"]
            bulk = case["bulk_spins"]
            reference, boundary_channels, bulk_channels = self.archive.booster(
                boundary, bulk
            )
            candidate = np.array(
                [
                    [
                        booster_b4(
                            self.archive.gamma,
                            boundary,
                            bulk,
                            boundary_channel,
                            bulk_channel,
                            j_max=50,
                            radial_cutoff=5.0,
                            points=160,
                        )
                        for bulk_channel in bulk_channels
                    ]
                    for boundary_channel in boundary_channels
                ]
            )
            report = compare_amplitudes(
                candidate,
                reference,
                absolute_tolerance=3e-3,
                shape_tolerance=1e-3,
            )
            self.assertTrue(report.passed, report)

    def test_complete_half_spin_vertices_match_production_archive(self):
        for shell_cutoff in (0, 1):
            native = compute_eprl_vertex_tensor(
                self.half_spins,
                gamma=self.archive.gamma,
                l_cut=shell_cutoff,
                j_max=50,
                radial_cutoff=5.0,
                quadrature_points=160,
            )
            candidate, channels = to_sl2cfoam_vertex_tensor(
                native.amplitudes, self.half_spins
            )
            reference, reference_channels = self.archive.vertex(
                [0.5] * 10, shell_cutoff
            )
            self.assertEqual(channels, reference_channels)
            report = compare_amplitudes(
                candidate,
                reference,
                absolute_tolerance=3e-3,
                shape_tolerance=1e-4,
            )
            self.assertTrue(report.passed, report)


@unittest.skipUnless(
    os.environ.get("SL2CFOAM_LIBRARY") and os.environ.get("SL2CFOAM_DATA_ROOT"),
    "set SL2CFOAM_LIBRARY and SL2CFOAM_DATA_ROOT for production integration",
)
class SL2CfoamExternalBackendTests(unittest.TestCase):
    def test_live_production_backend_matches_committed_archive(self):
        archive = SL2CfoamReferenceArchive.bundled()
        manifest = SL2CfoamBuildManifest(
            commit=SL2CFOAM_NEXT_COMMIT,
            rho_map="gamma*j",
            build_flags=("-DRHO_GJ", "OMP=0", "IO=0", "BLAS=system"),
        )
        with SL2CfoamNextBackend(
            os.environ["SL2CFOAM_LIBRARY"],
            os.environ["SL2CFOAM_DATA_ROOT"],
            archive.gamma,
            manifest,
        ) as backend:
            for case in archive.booster_cases:
                live, _, _ = backend.booster(case["boundary_spins"], case["bulk_spins"])
                stored, _, _ = archive.booster(
                    case["boundary_spins"], case["bulk_spins"]
                )
                np.testing.assert_allclose(live, stored, rtol=2e-10, atol=1e-18)
            for case in archive.vertex_cases:
                spins = dict(zip(K5_EDGES, case["boundary_spins"], strict=True))
                live, live_channels = backend.vertex_tensor(
                    spins, int(case["shell_cutoff"])
                )
                stored, stored_channels = archive.vertex(
                    case["boundary_spins"], int(case["shell_cutoff"])
                )
                self.assertEqual(live_channels, stored_channels)
                np.testing.assert_allclose(live, stored, rtol=2e-10, atol=1e-18)


if __name__ == "__main__":
    unittest.main()
