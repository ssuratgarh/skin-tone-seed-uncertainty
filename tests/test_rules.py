import itertools
import unittest

from tsf import constants as K
from tsf import rules


def agg(D=None, R=10, sup=("ERM|II|Se",), ci=(0.1, 0.2), W=None, dec=None):
    W = W or {"ERM|IV|Se": 0.5, "GRL|IV|Se": 0.5, "ERM|V|Se": 0.9, "ERM|VI|Se": 1.0, "ERM|II|Se": 0.1}
    D = D or {"a": 0, "b": 0}
    return {"n_repetitions": R, "rq3": {"disagree": D, "decisional_comparisons": list(dec or D),
                                        "descriptive_comparisons": [c for c in D if c not in (dec or D)]},
            "rq1": {"supported_endpoints": list(sup), "sim_width": W},
            "rq2": {"endpoints": {e: {"ci_lo": ci[0], "ci_hi": ci[1], "seed_patient_ratio": sum(ci) / 2} for e in sup}}}


class TestRules(unittest.TestCase):
    def test_h1_counts_at_R10(self):
        self.assertEqual(rules.h1(agg({"a": 8, "b": 0}))["verdict"], "CONFIRMED")
        self.assertEqual(rules.h1(agg({"a": 7, "b": 3}))["verdict"], "INCONCLUSIVE")
        self.assertEqual(rules.h1(agg({"a": 2, "b": 2}))["verdict"], "REFUTED")
        self.assertEqual(rules.h1(agg({"a": 3, "b": 0}))["verdict"], "INCONCLUSIVE")
        r = rules.h1(agg({"a": 0}))
        self.assertEqual((r["m_D"], r["agree_ceiling"]), (8, 2))

    def test_h1_scaling_at_pilot_R3(self):
        r = rules.h1(agg({"a": 3}, R=3)); self.assertEqual((r["m_D"], r["agree_ceiling"], r["verdict"]), (3, 0, "CONFIRMED"))
        self.assertEqual(rules.h1(agg({"a": 0, "b": 0}, R=3))["verdict"], "REFUTED")
        self.assertEqual(rules.h1(agg({"a": 2}, R=3))["verdict"], "INCONCLUSIVE")

    def test_h1_one_branch_everywhere(self):
        for a, b in itertools.product(range(11), range(11)):
            v = rules.h1(agg({"a": a, "b": b}))["verdict"]
            want = "REFUTED" if max(a, b) <= 2 else ("CONFIRMED" if max(a, b) >= 8 else "INCONCLUSIVE")
            self.assertEqual(v, want)

    def test_h2_branches(self):
        vals = [0.0, 0.1, 0.249, 0.25, 0.3, 0.6]
        for lo, hi in itertools.product(vals, vals):
            if lo > hi:
                continue
            v = rules.h2(agg(ci=(lo, hi)))["verdict"]
            want = "REFUTED" if lo >= 0.25 else ("CONFIRMED" if hi < 0.25 else "INCONCLUSIVE")
            self.assertEqual(v, want, (lo, hi))
        self.assertEqual(rules.h2(agg(sup=()))["verdict"], "NOT EVALUABLE")

    def test_h3_withdrawn_rq1_descriptive(self):
        self.assertNotIn("H3", rules.RULES)                       # D-007: C3 demoted
        a = agg(); a["rq1"]["n_patients"] = {e: 19 for e in a["rq1"]["sim_width"]}; a["rq1"]["n_required"] = {"n": 110}
        t = rules.rq1_table(a)
        self.assertNotIn("verdict", t)
        self.assertTrue(t["rows"]["ERM|II|Se"]["supported"]); self.assertFalse(t["rows"]["ERM|IV|Se"]["supported"])

    def test_h1_decides_on_decisional_set_only(self):
        # revision 03 (D-009): a descriptive comparison at D = 10 cannot make H1 CONFIRMED or block REFUTED
        a = agg({"ERM|III|Se": 1, "ERM|I|Sp": 2, "ERM|VI|Sp": 10, "GRL|IV|Sp": 9}, dec=["ERM|III|Se", "ERM|I|Sp"])
        r = rules.h1(a)
        self.assertEqual(r["verdict"], "REFUTED")
        self.assertEqual(set(r["quantities"]["disagree"]), {"ERM|I|Sp", "ERM|III|Se"})
        a = agg({"ERM|III|Se": 8, "ERM|VI|Sp": 0}, dec=["ERM|III|Se"])
        self.assertEqual(rules.h1(a)["verdict"], "CONFIRMED")
        a = agg({"ERM|III|Se": 5, "ERM|VI|Sp": 10}, dec=["ERM|III|Se"])
        self.assertEqual(rules.h1(a)["verdict"], "INCONCLUSIVE")

    def test_h1_refuses_without_decisional_set(self):
        a = agg({"a": 9}); a["rq3"].pop("decisional_comparisons")
        with self.assertRaises(ValueError):
            rules.h1(a)

    def test_h1_null_and_descriptive_table(self):
        D = {"ERM|III|Se": 10, "ERM|VI|Sp": 10}
        a = agg(D, dec=["ERM|III|Se"])
        a["rq3_null"] = {"disagree": {"ERM|III|Se": 0, "ERM|VI|Sp": 10},
                         "per_rep": {"ERM|VI|Sp": [{"conclusion_naive": -1}] * 10, "ERM|III|Se": [{"conclusion_naive": 0}] * 10}}
        row = {"conclusion_naive": -1, "restricted_estimable": False, "n_images": [213, 1], "n_patients": [145, 1]}
        a["rq3"]["per_rep"] = {"ERM|VI|Sp": [row] * 10, "ERM|III|Se": [dict(row, n_patients=[390, 163])] * 10}
        a["rq3"]["best_case_width_by_stratum"] = {"*|VI|Sp": 0.999, "*|III|Se": 0.05}
        self.assertEqual(rules.h1_null(a)["branch_on_null"], "REFUTED")
        t = rules.rq3_descriptive_table(a)
        self.assertEqual(list(t["rows"]), ["ERM|VI|Sp"])           # decisional comparisons are not in the table
        x = t["rows"]["ERM|VI|Sp"]
        self.assertNotIn("verdict", t)
        self.assertEqual((x["disagree"], x["disagree_null"], x["single_patient_stratum"]), (10, 10, True))
        self.assertEqual(x["best_case_width_compared"], 0.999)

    def test_seed_ranges_disjoint(self):
        ours = set(K.PARTITION_SEEDS) | set(K.TRAIN_SEEDS) | set(range(960001, 962001)) | set(K.PILOT_PARTITION_SEEDS) | set(K.PILOT_TRAIN_SEEDS)
        sibling = {9101, 9102, 9103, 9104, 9105, 9111, 9112, 9113} | set(range(910001, 910201)) | set(range(919001, 919021)) | {919101, 919102, 919103}
        p10 = set(range(3000, 5000)) | set(range(90001, 92001)) | set(range(95001, 97001))
        self.assertFalse(ours & sibling); self.assertFalse(ours & p10)


if __name__ == "__main__":
    unittest.main()
