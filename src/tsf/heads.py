"""The two heads of methodology.md §2 — material, never ranked, never tuned.

ERM  512 -> 64 (ReLU) -> 2, training-class-balanced cross-entropy, Adam lr 1e-3, weight decay 1e-4,
     batch 128 images, 30 epochs.
GRL  ERM + a tone adversary Linear(64 + 2 -> 6) fed the 64-d representation through a gradient-reversal
     layer (lambda_adv = 0.2) AND the diagnosis one-hot; tone cross-entropy over released types I-VI on
     the images that carry one. The trunk receives dL_diag - lambda * dL_tone (DANN's update).
The checkpoint epoch is the one with the best inner-validation lesion macro-F1 (earliest on ties).
A training seed sets initialisation and minibatch order only.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import constants as K

N_TONE_CLASSES = 6


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam: float):
    return _Reverse.apply(x, lam)


class Head(nn.Module):
    def __init__(self, kind: str, in_dim: int = 512):
        super().__init__()
        self.kind = kind
        # revision 04: the input width is the descriptor table's (512 ResNet-18, 768 MONET); 512 reproduces r03
        self.trunk = nn.Sequential(nn.Linear(in_dim, K.HIDDEN_WIDTH), nn.ReLU())
        self.out = nn.Linear(K.HIDDEN_WIDTH, 2)
        self.adv = nn.Linear(K.HIDDEN_WIDTH + 2, N_TONE_CLASSES) if kind == "GRL" else None

    def forward(self, x):
        z = self.trunk(x)
        return self.out(z), z


def lesion_mean(p: np.ndarray, unit: np.ndarray):
    u, inv = np.unique(unit, return_inverse=True)
    return u, np.bincount(inv, weights=p, minlength=len(u)) / np.bincount(inv, minlength=len(u))


def macro_f1(y: np.ndarray, p: np.ndarray, tau: float = K.THRESHOLD) -> float:
    pred = (p >= tau).astype(np.int64)
    f = []
    for c in (1, 0):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f))


def fit_head(kind: str, X_tr, y_tr, tone_tr, X_va, y_va, unit_va, X_te, seed: int, lam: float = K.LAMBDA_ADV) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Head(kind, in_dim=int(X_tr.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=K.LEARNING_RATE, weight_decay=K.WEIGHT_DECAY)
    Xt = torch.from_numpy(np.ascontiguousarray(X_tr)); yt = torch.from_numpy(y_tr); tt = torch.from_numpy(tone_tr)
    Xv = torch.from_numpy(np.ascontiguousarray(X_va)); Xe = torch.from_numpy(np.ascontiguousarray(X_te))
    c = np.bincount(y_tr, minlength=2).astype(np.float64)
    if np.any(c == 0):
        raise ValueError("a training fold lacks a class")
    ce = nn.CrossEntropyLoss(weight=torch.tensor(len(y_tr) / (2 * c), dtype=torch.float32))
    _, first = np.unique(unit_va, return_index=True)
    yl = y_va[first]
    n = len(y_tr)
    best = (-1.0, -1, None)
    for ep in range(K.N_EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, K.BATCH_SIZE):
            b = perm[s:s + K.BATCH_SIZE]
            logits, z = model(Xt[b])
            loss = ce(logits, yt[b])
            if kind == "GRL":
                m = tt[b] < N_TONE_CLASSES
                if bool(m.any()):
                    oh = nn.functional.one_hot(yt[b][m], 2).float()
                    loss = loss + nn.functional.cross_entropy(model.adv(torch.cat([grad_reverse(z[m], lam), oh], 1)), tt[b][m])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(Xv)[0], 1)[:, 1].numpy().astype(np.float64)
            f = macro_f1(yl, lesion_mean(pv, unit_va)[1])
            if f > best[0]:
                pe = torch.softmax(model(Xe)[0], 1)[:, 1].numpy().astype(np.float64)
                best = (f, ep, pe)
    if not np.all(np.isfinite(best[2])):
        raise ValueError(f"non-finite test probabilities ({kind}, seed {seed})")
    return {"val_f1": best[0], "best_epoch": best[1], "p_test": best[2]}
