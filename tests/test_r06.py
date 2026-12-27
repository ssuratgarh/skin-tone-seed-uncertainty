"""Revision 06 (D-024/D-025): the arms CC and BC, the H1s branch helper and the per-source decisional sets."""
import unittest

import numpy as np

from tsf import analysis as A, constants as K, rules


def cells_for(n0, n1, p0, p1, seed=0, heads=K.HEADS, t="III", m="Se"):
    rng = np.random.default_rng(seed)
    out = {}
    for h in heads:
        out[(h, "II", m)] = (rng.random(n0) < p0).astype(float)
        out[(h, t, m)] = (rng.random(n1) < p1).astype(float)
    return out


class TestBC(unittest.TestCase):
    def test_symmetric_draws_give_percentile_interval(self):
        g = np.linspace(-1, 1, 2001)
        lo, hi = A.bc_interval(g, 0.0)
        self.assertAlmostEqual(lo, np.quantile(g, 0.025), places=6)
        self.assertAlmostEqual(hi, np.quantile(g, 0.975), places=6)

    def test_shifted_draws_move_the_interval(self):
        g = np.linspace(0, 1, 2001)
        lo, hi = A.bc_interval(g, 0.2)          # estimate below the draws' median: z0 < 0, interval moves down
        self.assertLess(hi, np.quantile(g, 0.975))
        self.assertLessEqual(lo, np.quantile(g, 0.025) + 1e-12)

    def test_degenerate_draws(self):
        lo, hi = A.bc_interval(np.zeros(200), 0.0)
        self.assertEqual((lo, hi), (0.0, 0.0))


class TestCC(unittest.TestCase):
    def test_large_gap_is_concluded(self):
        cells = cells_for(400, 300, 0.9, 0.5)
        out = A.cc_conclusions(cells, [(h, "III", "Se") for h in K.HEADS], "II", 9701, 500)
        self.assertEqual(out["ERM|III|Se"], 1)

    def test_no_gap_is_not_concluded(self):
        c = (np.arange(300) % 2).astype(float)
        cells = {(h, s, "Se"): c.copy() for h in K.HEADS for s in ("II", "III")}
        out = A.cc_conclusions(cells, [(h, "III", "Se") for h in K.HEADS], "II", 9701, 500)
        self.assertEqual(out["ERM|III|Se"], 0)

    def test_one_patient_stratum_is_not_estimable(self):
        cells = cells_for(200, 1, 0.8, 1.0)
        out = A.cc_conclusions(cells, [(h, "III", "Se") for h in K.HEADS], "II", 9701, 200)
        self.assertIsNone(out["GRL|III|Se"])

    def test_simultaneous_at_least_as_wide_as_one_comparison(self):
        # adding comparisons to the family can only widen the max-type quantile: a gap concluded with a
        # 6-comparison family is concluded with the 1-comparison family
        rng = np.random.default_rng(3)
        cells = {}
        for h in K.HEADS:
            cells[(h, "II", "Se")] = (rng.random(300) < 0.8).astype(float)
            for t in ("I", "III", "IV"):
                cells[(h, t, "Se")] = (rng.random(60) < 0.62).astype(float)
        big = A.cc_conclusions(cells, [(h, t, "Se") for h in K.HEADS for t in ("I", "III", "IV")], "II", 9701, 800)
        one = {}
        for h in K.HEADS:
            for t in ("I", "III", "IV"):
                sub = {k: v for k, v in cells.items() if k[0] == h and k[1] in ("II", t)}
                one.update(A.cc_conclusions(sub, [(h, t, "Se")], "II", 9701, 800))
        for c, k in big.items():
            if k:
                self.assertEqual(one[c], k)


class TestH1sBranch(unittest.TestCase):
    def test_branches(self):
        R = 10
        S = {"a": 10, "b": 10}
        self.assertEqual(rules._h1s_branch({"a": 0, "b": 2}, S, {"a": 0, "b": 0}, R)[0], "REFUTED")
        self.assertEqual(rules._h1s_branch({"a": 8, "b": 0}, S, {"a": 0, "b": 0}, R)[0], "CONFIRMED")
        self.assertEqual(rules._h1s_branch({"a": 5, "b": 0}, S, {"a": 0, "b": 0}, R)[0], "INCONCLUSIVE")
        self.assertEqual(rules._h1s_branch({"a": 9, "b": 0}, {"a": 7, "b": 0}, {"a": 0, "b": 0}, R)[0], "NOT EVALUABLE")
        self.assertEqual(rules._h1s_branch({"a": 9, "b": 0}, S, {"a": 2.05, "b": 0}, R)[0], "NOT EVALUABLE")


class TestSources(unittest.TestCase):
    def test_declared_sets(self):
        self.assertEqual(K.DECISIONAL_BY_SOURCE["midas"], (("I", "III", "IV"), ("Sp",)))
        self.assertEqual(K.DECISIONAL_BY_SOURCE["pad"], (K.DECISIONAL_TONES, K.MEASURES))
        self.assertEqual(len(K.CELLS_R06), 6)
        self.assertFalse(set(K.PARTITION_SEEDS_R06) & set(K.PARTITION_SEEDS))


class TestSeedsAndJoint(unittest.TestCase):
    """Instrument gate r06, T-7: revision 06's seed ranges and the six-cell joint rule."""

    def test_r06_seed_ranges_disjoint(self):
        r06 = set(K.PARTITION_SEEDS_R06) | set(K.TRAIN_SEEDS_R06) | set(K.PILOT_PARTITION_SEEDS_R06) | set(K.PILOT_TRAIN_SEEDS_R06)
        earlier = set(K.PARTITION_SEEDS) | set(K.TRAIN_SEEDS) | set(K.PILOT_PARTITION_SEEDS) | set(K.PILOT_TRAIN_SEEDS) \
            | set(range(9650, 9660)) | set(range(9651, 9671)) | set(range(960001, 962001))
        sibling = {9101, 9102, 9103, 9104, 9105, 9111, 9112, 9113} | set(range(910001, 910201)) | set(range(919001, 919021))
        p10 = set(range(3000, 5000)) | set(range(90001, 92001)) | set(range(95001, 97001))
        self.assertFalse(r06 & earlier); self.assertFalse(r06 & sibling); self.assertFalse(r06 & p10)
        self.assertFalse(set(K.PARTITION_SEEDS_R06) & set(K.TRAIN_SEEDS_R06))

    def test_joint_r06(self):
        import importlib.util, pathlib
        p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "joint_r06.py"
        spec = importlib.util.spec_from_file_location("joint_r06", p); J = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(J)
        NE, C, R, I = "NOT EVALUABLE", "CONFIRMED", "REFUTED", "INCONCLUSIVE"
        self.assertEqual(J.joint({"a": NE, "b": NE}), NE)
        self.assertEqual(J.joint({"a": C, "b": NE, "c": C}), C)
        self.assertEqual(J.joint({"a": R, "b": NE}), R)
        self.assertEqual(J.joint({"a": C, "b": R}), "MIXED")
        self.assertEqual(J.joint({"a": I, "b": NE}), "MIXED")


if __name__ == "__main__":
    unittest.main()
