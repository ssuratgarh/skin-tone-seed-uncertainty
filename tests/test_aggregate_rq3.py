"""OB-30: the RQ3 wiring of scripts/aggregate.py (rq3_block) on a synthetic table with a known answer.

naive  = image units, every type with >= 1 image of the class, pointwise 95 % within-stratum image bootstrap
restricted = patient x class cells, only when BOTH endpoints are supported, level 1 - 0.05/|C|; else 0
D_c    = sum over repetitions of 1[naive != restricted]
"""
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tsf import analysis as A
from tsf import constants as K
from fake import fake_table

spec = importlib.util.spec_from_file_location("aggregate", Path(__file__).resolve().parents[1] / "scripts" / "aggregate.py")
AGG = importlib.util.module_from_spec(spec); spec.loader.exec_module(AGG)

T0, T1 = "II", "III"


def setup(seed=11):
    T = fake_table(80, seed=seed)
    C = A.Cells(T, T.y)
    t0i, t1i = K.TONES.index(T0), K.TONES.index(T1)
    assert len(C.members(t0i, "Se")) >= 2 and len(C.members(t1i, "Se")) >= 2, "fixture lacks the strata"
    p = np.full(len(T.y), 0.3)
    p[(T.tone == t0i) & (T.y == 1)] = 0.9          # every type-II positive image detected
    p[(T.tone == t1i) & (T.y == 1)] = 0.1          # every type-III positive image missed -> gap exactly 1
    P_img = np.vstack([p, p])                      # both heads
    reps = [{"seed": s, "_C": C, "_Pbar_img": P_img, "_Pbar_c": C.probs(P_img)} for s in (9650, 9651)]
    comps = [("ERM", T1, "Se")]
    return T, C, reps, comps, t0i, t1i


class TestRQ3Wiring(unittest.TestCase):
    def test_supported_comparison_agrees(self):
        T, C, reps, comps, t0i, t1i = setup()
        sup = {f"ERM|{T0}|Se", f"ERM|{T1}|Se"}
        D, det = AGG.rq3_block(reps, comps, T0, t0i, sup, 1 - 0.05 / 20, 200, 200)
        self.assertEqual(D["ERM|III|Se"], 0)
        for x in det["ERM|III|Se"]:
            self.assertEqual((x["conclusion_naive"], x["conclusion_restricted"]), (1, 1))
            self.assertTrue(x["restricted_estimable"]); self.assertAlmostEqual(x["tone_gap_restricted"], 1.0)

    def test_unsupported_comparison_is_not_estimable_and_disagrees(self):
        T, C, reps, comps, t0i, t1i = setup()
        sup = {f"ERM|{T0}|Se"}                      # the compared endpoint is not supported
        D, det = AGG.rq3_block(reps, comps, T0, t0i, sup, 1 - 0.05 / 20, 200, 200)
        self.assertEqual(D["ERM|III|Se"], 2)        # summed over the two repetitions
        for x in det["ERM|III|Se"]:
            self.assertEqual(x["conclusion_restricted"], 0); self.assertEqual(x["restricted_ci"], [None, None])
            self.assertEqual(x["conclusion_naive"], 1); self.assertEqual(x["kind"], "unsupported comparison")

    def test_units_images_vs_cells(self):
        T, C, reps, comps, t0i, t1i = setup()
        D, det = AGG.rq3_block(reps, comps, T0, t0i, set(), 1 - 0.05 / 20, 50, 50)
        x = det["ERM|III|Se"][0]
        self.assertEqual(x["n_images"], [len(C.image_members(t0i, "Se")), len(C.image_members(t1i, "Se"))])
        self.assertEqual(x["n_patients"], [len(C.members(t0i, "Se")), len(C.members(t1i, "Se"))])

    def test_levels_and_purposes(self):
        T, C, reps, comps, t0i, t1i = setup()
        seen = []
        real = A.gap_interval_cells
        def spy(c0, c1, rep, level, n, purpose, key):
            seen.append((purpose, round(level, 6))); return real(c0, c1, rep, level, n, purpose, key)
        with mock.patch.object(AGG.A, "gap_interval_cells", side_effect=spy):
            AGG.rq3_block(reps[:1], comps, T0, t0i, {f"ERM|{T0}|Se", f"ERM|{T1}|Se"}, 1 - 0.05 / 20, 20, 20)
        self.assertIn(("restricted", round(1 - 0.05 / 20, 6)), seen)
        self.assertIn(("image", 0.95), seen)        # naive: pointwise

    def test_empty_stratum_is_not_estimable_on_both_sides(self):
        T, C, reps, comps, t0i, t1i = setup()
        empty = [t for ti, t in enumerate(K.RELEASED_TONES) if len(C.image_members(ti, "Se")) == 0 and t != T0]
        if not empty:
            self.skipTest("fixture has no empty stratum")
        D, det = AGG.rq3_block(reps, [("ERM", empty[0], "Se")], T0, t0i, set(), 1 - 0.05 / 20, 20, 20)
        self.assertEqual(D[f"ERM|{empty[0]}|Se"], 0)


class _Counts:
    """stand-in for analysis.Cells: members() returns as many cells as the source's label counts"""
    SE = {"I": 67, "II": 390, "III": 163, "IV": 19, "V": 4, "VI": 0}
    SP = {"I": 20, "II": 145, "III": 72, "IV": 19, "V": 4, "VI": 1}

    def __init__(self, over=None):
        self.n = {("Se", t): v for t, v in self.SE.items()} | {("Sp", t): v for t, v in self.SP.items()}
        self.n.update(over or {})

    def members(self, ti, m):
        return np.arange(self.n[(m, K.TONES[ti])])


class TestRevision03(unittest.TestCase):
    """D-009 (the user's decision on OB-32, option A): the decisional set and the no-tone-effect null."""
    comps = [(h, t, m) for h in K.HEADS for t in K.RELEASED_TONES if t != "II" for m in K.MEASURES]
    lvl = 1 - K.ALPHA / 28

    def test_decisional_set_from_labels_is_types_I_and_III(self):
        dec, desc, bw = AGG.decisional_split(_Counts(), self.comps, "II", self.lvl)
        self.assertEqual(len(dec), 8); self.assertEqual(len(desc), 12)
        self.assertEqual({c.split("|")[1] for c in dec}, {"I", "III"})
        self.assertEqual({c.split("|")[1] for c in desc}, {"IV", "V", "VI"})
        self.assertLess(bw["*|I|Sp"], K.DECISION_WIDTH)            # 20 patients: passes only if all correct or all wrong
        self.assertGreaterEqual(bw["*|IV|Se"], K.DECISION_WIDTH)   # 19 patients: can never pass (0.309)
        self.assertEqual(bw["*|VI|Se"], 1.0)

    def test_decisional_set_refuses_if_labels_disagree(self):
        with self.assertRaises(SystemExit):                       # 25 type-IV Sp patients could pass w
            AGG.decisional_split(_Counts({("Sp", "IV"): 25}), self.comps, "II", self.lvl)
        with self.assertRaises(SystemExit):                       # another reference stratum
            AGG.decisional_split(_Counts(), [(h, t, m) for h in K.HEADS for t in K.RELEASED_TONES if t != "III"
                                             for m in K.MEASURES], "III", self.lvl)

    def test_null_permutes_within_class_only(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 50); P = rng.random((3, 2, 50))
        Pn = AGG.null_permute(P, y, 9650)
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            for s in range(3):
                for h in range(2):
                    self.assertTrue(np.array_equal(np.sort(Pn[s, h, idx]), np.sort(P[s, h, idx])))
        # one permutation shared by every seed and head: image i of the null takes the same source image everywhere
        src = [int(np.flatnonzero(P[0, 0] == v)[0]) for v in Pn[0, 0]]
        self.assertTrue(np.array_equal(Pn[2, 1], P[2, 1, src]))
        self.assertTrue(np.array_equal(AGG.null_permute(P, y, 9650), Pn))   # deterministic in the repetition seed
        self.assertFalse(np.array_equal(AGG.null_permute(P, y, 9651), Pn))


if __name__ == "__main__":
    unittest.main()
