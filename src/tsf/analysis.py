"""The analyses of methodology.md §3-§6 on one repetition's out-of-fold outputs — hand-checked in
tests/test_analysis.py. Code names follow notation.md.

cells        patient x class cells: a patient's lesions of class c (lesion probability = mean of its
             images'), cell probability p_cell = mean of those lesion probabilities; the cell's tone is
             the patient's released type; a cell whose images carry different released types is
             excluded and counted (conflict rule).
endpoint     e = (h, t, m): Se over the positive cells of tone t (correct: p_cell >= tau), Sp over the
             negative cells (correct: p_cell < tau); n_patients[e] = number of such cells (one per patient).
sim_width    Clopper-Pearson interval width at level 1 - ALPHA/|ENDPOINTS| (n = 0: width 1, declared).
Bootstrap draw b of purpose k in repetition r uses np.random.SeedSequence([960000 + b, r, k]).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.stats import beta

from . import constants as K


class Cells:
    def __init__(self, T, y_image):
        self.n_img = len(y_image)
        ul, linv = np.unique(T.lesion, return_inverse=True)
        n_l = len(ul)
        self.A_li = sparse.csr_matrix((np.ones(self.n_img), (linv, np.arange(self.n_img))), shape=(n_l, self.n_img))
        self.A_li = sparse.diags(1.0 / np.asarray(self.A_li.sum(1)).ravel()) @ self.A_li
        l_pat = np.zeros(n_l, int); l_pat[linv] = T.patient
        l_y = np.zeros(n_l, int); l_y[linv] = y_image
        keys = l_pat * 2 + l_y
        uc, cinv = np.unique(keys, return_inverse=True)
        A = sparse.csr_matrix((np.ones(n_l), (cinv, np.arange(n_l))), shape=(len(uc), n_l))
        self.A_cl = sparse.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
        self.cell_patient, self.cell_class = uc // 2, uc % 2
        # tone per cell, conflict rule over the cell's images
        img_cell = cinv[linv]
        self.cell_tone = np.full(len(uc), -1)
        self.conflicts = 0
        for c in range(len(uc)):
            ts = np.unique(T.tone[img_cell == c])
            if len(ts) == 1:
                self.cell_tone[c] = ts[0]
            else:
                self.conflicts += 1
        self.img_cell = img_cell
        self.y_image = y_image
        self.tone_image = T.tone

    def probs(self, P_image: np.ndarray) -> np.ndarray:
        """(..., n_images) -> (..., n_cells)"""
        P2 = np.atleast_2d(P_image)
        out = (self.A_cl @ (self.A_li @ P2.T)).T
        return out.reshape(P_image.shape[:-1] + (out.shape[-1],))

    def members(self, t: int, m: str) -> np.ndarray:
        return np.flatnonzero((self.cell_tone == t) & (self.cell_class == (1 if m == "Se" else 0)))

    def image_members(self, t: int, m: str) -> np.ndarray:
        return np.flatnonzero((self.tone_image == t) & (self.y_image == (1 if m == "Se" else 0)))


def correct(p: np.ndarray, m: str) -> np.ndarray:
    return (p >= K.THRESHOLD) if m == "Se" else (p < K.THRESHOLD)


def cp_interval(k: int, n: int, level: float):
    if n == 0:
        return 0.0, 1.0
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def cp_width(k: int, n: int, level: float) -> float:
    lo, hi = cp_interval(k, n, level)
    return hi - lo


def n_required(w: float, level: float, n_max: int = 5000) -> int:
    """planning quantity: smallest n whose WORST-CASE (over k) Clopper-Pearson width is below w."""
    for n in range(1, n_max):
        if max(cp_width(k, n, level) for k in range(n // 2 - 1 if n > 2 else 0, n // 2 + 2) if 0 <= k <= n) < w:
            return n
    return -1


def rng_for(b: int, rep: int, purpose: str):
    return np.random.default_rng(np.random.SeedSequence([K.BOOT_SEED_BASE + b, int(rep), K.PURPOSE[purpose]]))


def resample_counts(rng, m: int) -> np.ndarray:
    return np.bincount(rng.integers(0, m, m), minlength=m).astype(np.float64)


def percentile_halfwidth(draws: np.ndarray, axis=0) -> np.ndarray:
    return (np.quantile(draws, 0.975, axis=axis) - np.quantile(draws, 0.025, axis=axis)) / 2


def rq2_endpoint(I: np.ndarray, rep: int, n_patient_boot=K.N_PATIENT_BOOT, n_two_stage=K.N_TWO_STAGE_BOOT, offset: int = 0):
    """I: (m cells, S seeds) 0/1 correctness of one endpoint. Returns theta per seed, h_seed, h_pat and
    the two-stage draws of h_seed* (h_pat held at its estimate, A-S3)."""
    m, S = I.shape
    theta = I.mean(0)
    h_seed = K.Z975 * theta.std(ddof=1)
    W = np.vstack([resample_counts(rng_for(offset + b + 1, rep, "patient"), m) for b in range(n_patient_boot)])
    th = W @ I / m                                          # (B, S)
    h_pat = float(np.mean(percentile_halfwidth(th, axis=0)))
    hs = np.empty(n_two_stage)
    for b in range(n_two_stage):
        rng = rng_for(offset + b + 1, rep, "two_stage")
        w = resample_counts(rng, m)
        sidx = rng.integers(0, S, S)
        hs[b] = K.Z975 * ((w @ I[:, sidx]) / m).std(ddof=1)
    return {"theta_per_seed": theta, "h_seed": float(h_seed), "h_pat": h_pat, "h_seed_draws": hs}


def rq2_nested(I: np.ndarray, rep: int, n_outer: int, n_inner: int):
    """A-S3 check: h_pat recomputed inside every outer draw (inner patient bootstrap of the outer sample)."""
    m, S = I.shape
    ratios = np.empty(n_outer)
    for b in range(n_outer):
        rng = rng_for(b + 1, rep, "nested_outer")
        idx = rng.integers(0, m, m)
        sidx = rng.integers(0, S, S)
        Ib = I[idx][:, sidx]
        hs = K.Z975 * Ib.mean(0).std(ddof=1)
        rin = rng_for(b + 1, rep, "nested_inner")
        Wi = np.vstack([resample_counts(rin, m) for _ in range(n_inner)])
        hp = float(np.mean(percentile_halfwidth(Wi @ Ib / m, axis=0)))
        ratios[b] = hs / hp if hp > 0 else np.nan
    return ratios


def conclusion(lo: float, hi: float) -> int:
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def gap_interval_cells(c0: np.ndarray, c1: np.ndarray, rep: int, level: float, n_boot: int, purpose: str, key: int):
    """percentile interval of mean(c0) - mean(c1), each set resampled within itself (stratified cluster)."""
    g = np.empty(n_boot)
    for b in range(n_boot):
        rng = rng_for(b + 1, rep * 1000 + key, purpose)
        w0 = resample_counts(rng, len(c0)); w1 = resample_counts(rng, len(c1))
        g[b] = w0 @ c0 / len(c0) - w1 @ c1 / len(c1)
    a = 1 - level
    return float(np.quantile(g, a / 2)), float(np.quantile(g, 1 - a / 2))


# ---- revision 06 (D-024/D-025): the two declared comparator arms -------------------------------------------------
def gap_draws_cells(c0: np.ndarray, c1: np.ndarray, rep: int, n_boot: int, purpose: str, key: int) -> np.ndarray:
    """The draws gap_interval_cells takes its quantiles from (same streams, same order)."""
    g = np.empty(n_boot)
    for b in range(n_boot):
        rng = rng_for(b + 1, rep * 1000 + key, purpose)
        w0 = resample_counts(rng, len(c0)); w1 = resample_counts(rng, len(c1))
        g[b] = w0 @ c0 / len(c0) - w1 @ c1 / len(c1)
    return g


def bc_interval(g: np.ndarray, ghat: float, level: float = 0.95):
    """Arm BC: Efron's bias-corrected percentile interval (no acceleration). z0 = Phi^-1(p) with
    p = (#{g < ghat} + #{g == ghat}/2) / B (ties counted half: the gaps are discrete), p clipped to
    [1/(2B), 1 - 1/(2B)]; bounds = quantiles of g at Phi(2 z0 -/+ z_{1-a/2})."""
    from scipy.stats import norm
    B = len(g)
    p = (np.sum(g < ghat) + 0.5 * np.sum(g == ghat)) / B
    p = min(max(p, 1 / (2 * B)), 1 - 1 / (2 * B))
    z0, z = float(norm.ppf(p)), float(norm.ppf(1 - (1 - level) / 2))
    return float(np.quantile(g, norm.cdf(2 * z0 - z))), float(np.quantile(g, norm.cdf(2 * z0 + z)))


def cc_conclusions(cells: dict, comps: list, ref: str, rep: int, n_boot: int, level: float = 0.95,
                   min_patients: int = 2) -> dict:
    """Arm CC (after Cherian & Candes 2024): a studentised max-type patient-cluster bootstrap over the comparisons with
    >= min_patients cells on each side and a non-zero draw SD; the support rule is not applied. NOT a 5 % familywise
    bound on this paper's family (instrument gate r06 §4.3: strata of <= 4 patients whose draws turn constant inflate
    false conclusions); a non-decisional reading only. cells[(h, t, m)] = 0/1 correctness of the patient cells of
    stratum (t, m) under head h. Draw b resamples every stratum's patients ONCE (stream rng_for(b+1, rep*1000 +
    stratum index, "cc"), shared by both heads), so the family's gaps are drawn jointly. Family = comparisons
    (h, t, m) against ref with >= min_patients cells on each side; se_c = SD of the draws of G*_c; se_c = 0 ->
    not estimable. q = 0.95 quantile of max_c |G*_c - G_c| / se_c; interval G_c +/- q se_c.
    Returns {comparison: conclusion (-1/0/1) or None (not estimable)}."""
    strata = sorted({(t, m) for (_, t, m) in cells})
    sidx = {s: k for k, s in enumerate(strata)}
    size = {s: len(next(v for k, v in cells.items() if k[1:] == s)) for s in strata}   # same patients for both heads
    fam = [(h, t, m) for (h, t, m) in comps
           if len(cells.get((h, t, m), [])) >= min_patients and len(cells.get((h, ref, m), [])) >= min_patients]
    out = {f"{h}|{t}|{m}": None for (h, t, m) in comps}
    if not fam:
        return out
    G = np.empty((n_boot, len(fam)))
    for b in range(n_boot):
        w = {}
        for s in strata:
            w[s] = resample_counts(rng_for(b + 1, rep * 1000 + sidx[s], "cc"), size[s]) if size[s] else None
        for j, (h, t, m) in enumerate(fam):
            c0, c1 = cells[(h, ref, m)], cells[(h, t, m)]
            G[b, j] = w[(ref, m)] @ c0 / len(c0) - w[(t, m)] @ c1 / len(c1)
    ghat = np.array([cells[(h, ref, m)].mean() - cells[(h, t, m)].mean() for (h, t, m) in fam])
    se = G.std(axis=0, ddof=1)
    ok = se > 0
    if not ok.any():
        return out
    T = np.max(np.abs(G[:, ok] - ghat[ok]) / se[ok], axis=1)
    q = float(np.quantile(T, level))
    for j, (h, t, m) in enumerate(fam):
        if ok[j]:
            out[f"{h}|{t}|{m}"] = conclusion(ghat[j] - q * se[j], ghat[j] + q * se[j])
    return out
