"""One cross-fit repetition (methodology.md §2): out-of-fold image probabilities for every training
seed and both heads.

Folds are drawn over PATIENTS (one row per patient, stratified on the patient's label: 1 if the patient
holds any positive lesion), never over image rows. Inside each outer training fold an inner
patient-held fifth, fixed by (repetition seed, fold), is the validation set, so a training seed
changes only initialisation and minibatch order.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import constants as K
from .heads import fit_head, lesion_mean, macro_f1


def patient_folds(group_ids, group_y, seed: int, k: int = K.N_FOLDS) -> np.ndarray:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(seed) % (2 ** 32))
    fold = np.full(len(group_ids), -1)
    for f, (_, te) in enumerate(skf.split(np.zeros(len(group_ids)), group_y)):
        fold[te] = f
    return fold


def fit_seed(train_seed: int, rep_seed: int, fold: int, head: str) -> int:
    ss = np.random.SeedSequence([int(train_seed), int(rep_seed), int(fold), K.HEADS.index(head)])
    return int(ss.generate_state(1)[0])


def labels(T, label_perm_seed=None) -> np.ndarray:
    if label_perm_seed is None:
        return T.y
    rng = np.random.default_rng(int(label_perm_seed))
    return T.patient_y[rng.permutation(len(T.PATIENTS))][T.patient]


def run_repetition(T, seed: int, train_seeds, heads, label_perm_seed=None):
    y = labels(T, label_perm_seed)
    n_p = len(T.PATIENTS)
    plab = np.zeros(n_p, dtype=np.int64); np.maximum.at(plab, T.patient, y)
    pf = patient_folds(np.arange(n_p), plab, seed)
    fold = pf[T.patient]
    P = np.full((len(train_seeds), len(heads), len(y)), np.nan)
    summ = {str(s): {h: {"best_epoch": [], "val_f1": []} for h in heads} for s in train_seeds}
    for f in range(K.N_FOLDS):
        te = np.flatnonzero(fold == f)
        trp = np.flatnonzero(pf != f)
        inner = patient_folds(trp, plab[trp], (int(seed) * 100 + f) % (2 ** 32))
        isva = np.isin(T.patient, trp[inner == 0])
        tr = np.flatnonzero((fold != f) & ~isva)
        va = np.flatnonzero((fold != f) & isva)
        for si, s in enumerate(train_seeds):
            for hi, h in enumerate(heads):
                r = fit_head(h, T.X[tr], y[tr], T.tone[tr], T.X[va], y[va], T.lesion[va], T.X[te], fit_seed(s, seed, f, h))
                P[si, hi, te] = r["p_test"]
                summ[str(s)][h]["best_epoch"].append(r["best_epoch"]); summ[str(s)][h]["val_f1"].append(r["val_f1"])
    if not np.all(np.isfinite(P)):
        raise ValueError("an image has no out-of-fold prediction")
    _, first = np.unique(T.lesion, return_index=True)
    for si, s in enumerate(train_seeds):
        for hi, h in enumerate(heads):
            _, pl = lesion_mean(P[si, hi], T.lesion)
            summ[str(s)][h]["lesion_macro_f1"] = macro_f1(y[first], pl)
    comp = [{"fold": f, "patients": int(np.sum(pf == f)), "pos_patients": int(plab[pf == f].sum())} for f in range(K.N_FOLDS)]
    return P, {"per_seed": summ, "fold_composition": comp, "labels_permuted": label_perm_seed is not None}, y
