import math
import unittest

import numpy as np
from scipy.stats import binomtest

from tsf import analysis as A
from tsf import constants as K
from fake import fake_table


class TestAnalysis(unittest.TestCase):
    def test_cp_matches_scipy_exact(self):
        for k, n, lvl in ((0, 19, 1 - 0.05 / 28), (19, 19, 1 - 0.05 / 28), (7, 40, 0.95), (200, 390, 1 - 0.05 / 28)):
            ci = binomtest(k, n).proportion_ci(confidence_level=lvl, method="exact")
            lo, hi = A.cp_interval(k, n, lvl)
            self.assertAlmostEqual(lo, ci.low, places=10); self.assertAlmostEqual(hi, ci.high, places=10)
        self.assertEqual(A.cp_width(0, 0, 0.95), 1.0)            # declared: no patient -> width 1

    def test_all_correct_lower_bound_by_hand(self):
        # k = n: lower = (a/2)^(1/n)
        lvl = 1 - 0.05 / 28
        self.assertAlmostEqual(A.cp_interval(19, 19, lvl)[0], ((1 - lvl) / 2) ** (1 / 19), places=10)

    def test_n_required_is_minimal(self):
        lvl = 1 - 0.05 / 28
        n = A.n_required(0.30, lvl)
        worst = lambda m: max(A.cp_width(k, m, lvl) for k in range(m + 1))
        self.assertLess(worst(n), 0.30)
        self.assertGreaterEqual(worst(n - 1), 0.30)

    def test_cells_by_hand(self):
        T = fake_table(30, seed=1)
        C = A.Cells(T, T.y)
        p = np.random.default_rng(0).random(len(T.y))
        pc = C.probs(p)
        # recompute one cell by hand: patient 0, its class
        for c in range(3):
            pat, cls = C.cell_patient[c], C.cell_class[c]
            les = np.unique(T.lesion[(T.patient == pat) & (T.y == cls)])
            want = np.mean([p[T.lesion == l].mean() for l in les])
            self.assertAlmostEqual(pc[c], want, places=12)
        self.assertEqual(C.conflicts, 0)
        self.assertEqual(len(C.cell_patient), len(set(zip(T.patient.tolist(), T.y.tolist()))))

    def test_identical_seeds_give_zero_seed_half_width(self):
        I = np.tile((np.arange(50) % 3 == 0).astype(float)[:, None], (1, 20))
        o = A.rq2_endpoint(I, 9650, n_patient_boot=200, n_two_stage=50)
        self.assertAlmostEqual(o["h_seed"], 0.0, places=12)
        self.assertGreater(o["h_pat"], 0.0)
        self.assertTrue(np.all(np.abs(o["h_seed_draws"]) < 1e-12))

    def test_gap_interval_and_conclusion(self):
        c0 = np.ones(100); c1 = np.zeros(100)
        lo, hi = A.gap_interval_cells(c0, c1, 9650, 0.95, 200, "restricted", 0)
        self.assertEqual((lo, hi), (1.0, 1.0))
        self.assertEqual(A.conclusion(lo, hi), 1)
        self.assertEqual(A.conclusion(-0.1, 0.2), 0)
        self.assertEqual(A.conclusion(-0.3, -0.1), -1)

    def test_bootstrap_seed_mapping(self):
        a = A.rng_for(1, 9650, "patient").integers(0, 10**9)
        b = A.rng_for(1, 9650, "patient").integers(0, 10**9)
        c = A.rng_for(2, 9650, "patient").integers(0, 10**9)
        self.assertEqual(a, b); self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
