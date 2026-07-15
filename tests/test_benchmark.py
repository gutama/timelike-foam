from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from timelike_foam.benchmark import (
    ReferenceCoefficientTable,
    benchmark_reduced_source,
)
from timelike_foam.experiment import reference_orientations, reference_sources
from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.intertwiners import TimelikeIntertwinerBasis


class BenchmarkTests(unittest.TestCase):
    def test_external_reference_schema_and_comparison(self) -> None:
        tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5, gamma=1.2)
        basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, cutoff=4)
        orientation, _ = reference_orientations()
        source, _ = reference_sources()
        dense = source.evaluate(tetrahedron, basis, orientation).coefficients
        payload = {
            "schema": "timelike-foam-reference-v1",
            "backend": "independent-test-fixture",
            "records": [
                {
                    "cutoff": 4,
                    "real": dense.real.tolist(),
                    "imag": dense.imag.tolist(),
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            reference = ReferenceCoefficientTable.from_json(path)
        result = benchmark_reduced_source(
            tetrahedron, basis, source, orientation, reference
        )
        self.assertEqual(result.external_backend, "independent-test-fixture")
        self.assertAlmostEqual(result.external_max_residual or 0.0, 0.0, places=14)


if __name__ == "__main__":
    unittest.main()

