"""Revision 05 H1 (rules.h1_supported): exhaustive, disjoint branches on synthetic aggregates."""
import unittest
from tsf import rules

DEC = ["ERM|I|Se", "ERM|III|Se"]


def agg(D, S, N, R=10):
    return {"n_repetitions": R, "rq3": {"decisional_comparisons": DEC},
            "rq3_supported": {"disagree_supported": dict(zip(DEC, D)), "supported_repetitions": dict(zip(DEC, S))},
            "rq3_null_multi": {"disagree_supported_mean": dict(zip(DEC, N))}}


class TestH1Supported(unittest.TestCase):
    def test_not_evaluable_without_testable_comparison(self):
        r = rules.h1_supported(agg([0, 0], [7, 0], [0, 0]))
        self.assertEqual(r["verdict"], "NOT EVALUABLE"); self.assertIn("supported", r["why_not_evaluable"])

    def test_not_evaluable_when_null_exceeds_ceiling(self):
        r = rules.h1_supported(agg([9, 0], [10, 10], [2.05, 0]))
        self.assertEqual(r["verdict"], "NOT EVALUABLE"); self.assertIn("null", r["why_not_evaluable"])

    def test_branches(self):
        self.assertEqual(rules.h1_supported(agg([2, 1], [10, 10], [2.0, 0]))["verdict"], "REFUTED")
        self.assertEqual(rules.h1_supported(agg([8, 3], [10, 10], [0.5, 0]))["verdict"], "CONFIRMED")
        self.assertEqual(rules.h1_supported(agg([5, 0], [10, 10], [0, 0]))["verdict"], "INCONCLUSIVE")

    def test_disagreement_needs_support(self):
        # D^sup cannot exceed S: a comparison never supported cannot confirm
        r = rules.h1_supported(agg([0, 0], [10, 0], [0, 0]))
        self.assertEqual(r["verdict"], "REFUTED")


if __name__ == "__main__":
    unittest.main()
