from __future__ import annotations

import unittest

from timelike_foam.experiment import cutoff_scan, extrapolate_renormalized_amplitude


class ExperimentTests(unittest.TestCase):
    def test_reference_scan_is_finite_and_tail_converges(self) -> None:
        records = cutoff_scan((3, 4, 6), mismatch=0.025)
        self.assertEqual([record.cutoff for record in records], [3, 4, 6])
        self.assertGreater(records[-1].absolute, 0.0)
        self.assertGreater(records[-1].renormalized_absolute, 0.0)
        self.assertGreaterEqual(records[-1].normalized_overlap, 0.0)
        self.assertLessEqual(records[-1].normalized_overlap, 1.0)
        self.assertGreater(
            records[0].max_left_tail_probability,
            records[-1].max_left_tail_probability,
        )

    def test_volume_renormalization_reduces_cutoff_drift(self) -> None:
        records = cutoff_scan((6, 8, 10), mismatch=0.025)
        raw_drift = abs(records[-1].absolute - records[-2].absolute) / records[-1].absolute
        renormalized_drift = abs(
            records[-1].renormalized_absolute
            - records[-2].renormalized_absolute
        ) / records[-1].renormalized_absolute
        self.assertLess(renormalized_drift, raw_drift)

    def test_inverse_cutoff_extrapolation_is_stable(self) -> None:
        records = cutoff_scan((8, 10, 12, 16, 20, 24), mismatch=0.025)
        extrapolation = extrapolate_renormalized_amplitude(records)
        self.assertGreater(extrapolation.absolute, 0.8)
        self.assertLess(extrapolation.absolute, 0.95)
        self.assertLess(extrapolation.systematic_difference, 0.01)


if __name__ == "__main__":
    unittest.main()
