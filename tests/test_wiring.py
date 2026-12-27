"""Wiring tests the instrument gate names.

TestWiring.test_grl_trunk_gradient   trunk grad == dL_diag - lambda * dL_tone; adversary grad == + dL_tone.
TestWiring.test_seed_moves_outputs   a training seed changes the fitted probabilities (RQ2's construct exists).
TestWiring.test_fit_deterministic    same seed -> bit-identical fit.
TestWiring.test_folds_over_patients  folds partition patients, stratified on the patient's label.
"""
import unittest

import numpy as np
import torch
from torch import nn

from tsf import heads, partition
from fake import fake_table


class TestWiring(unittest.TestCase):
    def test_grl_trunk_gradient(self):
        torch.manual_seed(0)
        x = torch.randn(32, 512); y = torch.randint(0, 2, (32,)); t = torch.randint(0, 6, (32,))
        oh = nn.functional.one_hot(y, 2).float()
        for lam in (0.0, 0.2, 1.0):
            torch.manual_seed(1); m = heads.Head("GRL")
            lg, z = m(x)
            (nn.functional.cross_entropy(lg, y) + nn.functional.cross_entropy(m.adv(torch.cat([heads.grad_reverse(z, lam), oh], 1)), t)).backward()
            torch.manual_seed(1); r = heads.Head("GRL")
            lg2, z2 = r(x)
            gd = torch.autograd.grad(nn.functional.cross_entropy(lg2, y), r.trunk[0].weight, retain_graph=True)[0]
            gt, ga = torch.autograd.grad(nn.functional.cross_entropy(r.adv(torch.cat([z2, oh], 1)), t), [r.trunk[0].weight, r.adv.weight])
            torch.testing.assert_close(m.trunk[0].weight.grad, gd - lam * gt, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(m.adv.weight.grad, ga, rtol=1e-5, atol=1e-7)

    def _fit(self, kind, seed):
        T = fake_table(80, seed=2, signal=0.3); n = len(T.y)
        tr = np.arange(0, int(.6 * n)); va = np.arange(int(.6 * n), int(.8 * n)); te = np.arange(int(.8 * n), n)
        return heads.fit_head(kind, T.X[tr], T.y[tr], T.tone[tr], T.X[va], T.y[va], T.lesion[va], T.X[te], seed)

    def test_seed_moves_outputs(self):
        for kind in ("ERM", "GRL"):
            self.assertGreater(np.abs(self._fit(kind, 1)["p_test"] - self._fit(kind, 2)["p_test"]).max(), 1e-4)

    def test_fit_deterministic(self):
        for kind in ("ERM", "GRL"):
            np.testing.assert_array_equal(self._fit(kind, 5)["p_test"], self._fit(kind, 5)["p_test"])

    def test_folds_over_patients(self):
        T = fake_table(100, seed=3)
        f = partition.patient_folds(np.arange(100), T.patient_y, 9650)
        self.assertEqual(sorted(np.bincount(f).tolist()), [20] * 5)
        pos = [int(T.patient_y[f == k].sum()) for k in range(5)]
        self.assertLessEqual(max(pos) - min(pos), 1)


if __name__ == "__main__":
    unittest.main()
