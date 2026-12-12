"""Regression checks for the review ledger comparison."""

import unittest

from paper.theory_review.compare_results import differences


class ReviewComparisonTests(unittest.TestCase):
    def test_version_changes_roundoff_and_small_relative_drift(self):
        expected = {
            "python": "3.12",
            "numpy": "2.3",
            "scipy": "1.17",
            "values": [1.7e-21, 9.0],
        }
        rerun = {
            "python": "3.13",
            "numpy": "2.5",
            "scipy": "1.18",
            "values": [0.0, 9.000005],
        }
        self.assertEqual(list(differences(expected, rerun)), [])

    def test_reports_changed_discrete_results_structure_and_numeric_regressions(self):
        for expected, actual in [
            (True, 1),
            (True, False),
            (1000001, 1000000),
            ("full", "constrained"),
            ([1], [1, 2]),
            ({"x": 1}, {}),
            ({}, {"x": 1}),
            ({"python": "a"}, {"python": "b"}),
            (0.0, 1e-8),
            (9.0, 9.001),
            (0.0, float("nan")),
            (1.0, float("inf")),
        ]:
            with self.subTest(expected=expected, actual=actual):
                errors = list(differences({"points": [expected]}, {"points": [actual]}))
                self.assertEqual(len(errors), 1)
                self.assertIn("$.points[0]", errors[0])
