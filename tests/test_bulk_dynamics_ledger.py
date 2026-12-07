"""Regression tests for the scientific ledger's fail-closed verification gates."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

import numpy as np

from examples import bulk_dynamics_benchmark as benchmark


class BulkLedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reference = json.loads(benchmark.LEDGER_PATH.read_text(encoding="utf-8"))

    def partial(self):
        return deepcopy({k: self.reference[k] for k in ("scope", "3_carroll_and_contraction")})

    def errors(self, actual):
        return benchmark._verify_ledgers(self.reference, actual, {"3"})

    def test_section_selection_requires_requested_keys_on_both_sides(self) -> None:
        valid = self.partial()
        self.assertEqual(self.errors(valid), [])
        missing = {"scope": valid["scope"]}
        self.assertTrue(self.errors(missing))
        self.assertTrue(benchmark._verify_ledgers(missing, valid, {"3"}))

    def test_zeroed_tail_sample_cannot_be_hidden_by_refitting(self) -> None:
        actual = self.partial()
        report = actual["3_carroll_and_contraction"]["contraction_two_to_four"]
        tail = report["euclidean_controlled_points"][-3:]
        for field in ("var_residual", "deficit_residual", "action_residual"):
            tail[-1][field] = 0.0
            # Old verifier silently accepted a fit over only two samples.
            name = f"euclidean_{field.removesuffix('_residual')}_slope"
            report["slopes"][name] = float(np.polyfit(
                np.log([p["speed"] for p in tail[:2]]), np.log([p[field] for p in tail[:2]]), 1
            )[0])
        self.assertTrue(self.errors(actual))

    def test_constrained_full_gradient_cannot_be_zeroed(self) -> None:
        actual = self.partial()
        point = actual["3_carroll_and_contraction"]["contraction_one_to_five_constrained"]["euclidean_controlled_points"][-1]
        point["full_gradient_norm"] = 0.0
        self.assertTrue(self.errors(actual))

    def test_negative_residual_and_falsified_slope_rejected(self) -> None:
        actual = self.partial()
        report = actual["3_carroll_and_contraction"]["contraction_two_to_four"]
        report["euclidean_controlled_points"][-1]["var_residual"] *= -1.0
        self.assertTrue(self.errors(actual))
        actual = self.partial()
        report = actual["3_carroll_and_contraction"]["contraction_two_to_four"]
        report["slopes"]["euclidean_var_slope"] += 0.01
        self.assertTrue(self.errors(actual))

    def test_low_speed_gradient_does_not_get_high_speed_allowance(self) -> None:
        actual = self.partial()
        point = actual["3_carroll_and_contraction"]["contraction_one_to_five_constrained"]["euclidean_controlled_points"][0]
        point["full_gradient_norm"] *= 1.25
        self.assertTrue(self.errors(actual))

    def test_high_speed_action_allowance_is_scoped_and_rejects_erasure(self) -> None:
        path = "ledger.3_carroll_and_contraction.contraction_two_to_four.euclidean_controlled_points[4]"
        reference = 9.312906001923693e-10
        other_backend = 9.04941566126638e-10
        self.assertTrue(benchmark._float_match(f"{path}.action_residual", reference, other_backend, speed=32.0))
        self.assertFalse(benchmark._float_match(f"{path}.action_residual", reference, 0.0, speed=32.0))
        self.assertFalse(benchmark._float_match(f"{path}.action_residual", reference, 0.9 * reference, speed=32.0))
        self.assertFalse(benchmark._float_match(f"{path}.var_residual", reference, other_backend, speed=32.0))
        self.assertFalse(benchmark._float_match(f"{path}.action_residual", reference, other_backend, speed=16.0))

    def test_discrete_mode_count_must_not_be_a_boolean(self) -> None:
        actual = self.partial()
        actual["3_carroll_and_contraction"]["intrinsic_one_to_five"]["lifted_modes"]["bulk_count"] = True
        self.assertTrue(self.errors(actual))

    def test_gauge_cluster_only_accepted_with_symmetry_certificate(self) -> None:
        actual = self.partial()
        intrinsic = actual["3_carroll_and_contraction"]["intrinsic_one_to_five"]
        bound = intrinsic["gauge_null_check"]["spectral_zero_bound"]
        for name in ("full_eigenvalues", "displacement_eigenvalues"):
            vals = intrinsic["lifted_modes"][name]
            intrinsic["lifted_modes"][name] = [0.5 * bound if abs(v) <= bound else v for v in vals]
        self.assertEqual(self.errors(actual), [])
        intrinsic["gauge_null_check"]["raw_hessian_residual"] = 1.01 * bound
        self.assertTrue(self.errors(actual))
        actual = self.partial()
        intrinsic = actual["3_carroll_and_contraction"]["intrinsic_one_to_five"]
        intrinsic["lifted_modes"]["full_eigenvalues"][2] = 10.0 * bound
        self.assertTrue(self.errors(actual))


if __name__ == "__main__":
    unittest.main()
