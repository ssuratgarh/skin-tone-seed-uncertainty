#!/usr/bin/env python3
"""threshold_split.py — non-decisional split-sample version of the operating-point re-reading (improvement round 03,
level 1; review-05 N4(b)). ADDED AFTER THE REVISION-06 VERDICTS HAD BEEN READ; it enters no rule and moves no verdict.

The rule, fixed in this file and committed before the script was first run:
  In every repetition r the patients are split into two halves by a permutation drawn from
  SeedSequence([BOOT_SEED_BASE, r, 301]) (first floor(n/2) patients = half A). For each training seed s, head h and
  measure m, the threshold is set on half A only: k = round(rate_A * n_A) of half A's cells of the class are called
  correct, where rate_A is the consensus outputs' rate at tau on half A (Se: t = the k-th largest probability, correct
  if p >= t; Sp: t = the (k+1)-th smallest, correct if p < t). That threshold is applied to half B. On half B, for every
  supported endpoint e (the stamped set), the stamped formulas give
      rho_split_reset = h_seed / h_pat with the re-set thresholds, and
      rho_split_fixed = h_seed / h_pat at the fixed tau, on the same half-B patients,
  with h_pat from B patient-cluster draws on half B (SeedSequence words 311). The roles of A and B are then swapped
  and the two readings averaged; each ratio is averaged over repetitions. Reported: both ratios and their quotient
  (retention). Point ratios, no interval. Unlike threshold_reset.py, the threshold never sees the patients it scores.

    python scripts/threshold_split.py --results ../results/r06 --runs-root <runs_root>/runs/campaign \
        --out ../results/r06/threshold-split.json
"""
from __future__ import annotations

import argparse, glob, json
from pathlib import Path

import numpy as np

from tsf import analysis as A, constants as K, data


def thr_from(p: np.ndarray, m: str, rate: float):
    n = len(p); k = int(round(rate * n))
    if m == "Se":
        if k <= 0:
            return np.inf
        return np.sort(p)[::-1][k - 1]
    if k >= n:
        return np.inf
    return np.sort(p)[k]


def correct_at(p: np.ndarray, m: str, t: float) -> np.ndarray:
    return (p >= t) if m == "Se" else (p < t)


def hs_hp(I: np.ndarray, rep: int, n_pb: int, code: int):
    m, S = I.shape
    hs = K.Z975 * I.mean(0).std(ddof=1)
    W = np.vstack([A.resample_counts(np.random.default_rng(np.random.SeedSequence([K.BOOT_SEED_BASE + b + 1, int(rep), code])), m)
                   for b in range(n_pb)])
    hp = float(np.mean(A.percentile_halfwidth(W @ I / m, axis=0)))
    return float(hs), hp


def cell_block(agg: dict, run_glob: str, n_pb: int) -> dict:
    run_dirs = sorted(glob.glob(run_glob))
    runs = [json.loads((Path(d) / "run.json").read_text()) for d in run_dirs]
    if sorted(r["run_id"] for r in runs) != sorted(agg["runs"]):
        raise SystemExit("run directories do not match aggregate.json's runs")
    T = data.load(runs[0]["config"]["table_dir"], runs[0]["table_sha256"])
    reps = []
    for d in run_dirs:
        z = np.load(Path(d) / "outputs.npz")
        for k in z.files:
            if k.endswith("|P"):
                s = int(k.split("|")[0]); reps.append((s, z[k], z[f"{s}|y"]))
    reps.sort(key=lambda x: x[0])
    sup = agg["rq1"]["supported_endpoints"]
    acc = {e: {"reset": [], "fixed": []} for e in sup}
    for (s, P, y) in reps:
        C = A.Cells(T, y)
        S, H, n = P.shape
        Pc = C.probs(P.reshape(S * H, n)).reshape(S, H, -1)
        Pbar_c = C.probs(P.mean(0))
        pats = np.unique(C.cell_patient)
        perm = np.random.default_rng(np.random.SeedSequence([K.BOOT_SEED_BASE, int(s), 301])).permutation(len(pats))
        halfA = set(pats[perm[: len(pats) // 2]].tolist())
        inA = np.array([p in halfA for p in C.cell_patient])
        per = {e: {"reset": [], "fixed": []} for e in sup}
        for (fit, score) in ((inA, ~inA), (~inA, inA)):
            for e in sup:
                h, t, m = e.split("|"); hi, ti = K.HEADS.index(h), K.TONES.index(t)
                cls = np.flatnonzero(C.cell_class == (1 if m == "Se" else 0))
                fit_c = cls[fit[cls]]
                rate = float(A.correct(Pbar_c[hi, fit_c], m).mean()) if len(fit_c) else 0.0
                mem = C.members(ti, m); mem = mem[score[mem]]
                if len(mem) < 2:
                    continue
                I_fix = A.correct(Pc[:, hi, mem], m).T.astype(np.float64)
                I_res = np.vstack([correct_at(Pc[si, hi, mem], m, thr_from(Pc[si, hi, fit_c], m, rate)) for si in range(S)]).T.astype(np.float64)
                code = 311
                hsf, hpf = hs_hp(I_fix, s, n_pb, code); hsr, hpr = hs_hp(I_res, s, n_pb, code)
                if hpf > 0 and hpr > 0:
                    per[e]["fixed"].append(hsf / hpf); per[e]["reset"].append(hsr / hpr)
        for e in sup:
            if per[e]["fixed"]:
                acc[e]["fixed"].append(float(np.mean(per[e]["fixed"]))); acc[e]["reset"].append(float(np.mean(per[e]["reset"])))
    out = {}
    for e, v in acc.items():
        if not v["fixed"]:
            continue
        f, r = float(np.mean(v["fixed"])), float(np.mean(v["reset"]))
        out[e] = {"ratio_split_fixed": f, "ratio_split_reset": r, "retention": r / f if f > 0 else None,
                  "n_repetitions": len(v["fixed"])}
    rr = [v["ratio_split_reset"] for v in out.values()]; rt = [v["retention"] for v in out.values() if v["retention"] is not None]
    return {"endpoints": out, "n_endpoints": len(out), "ratio_split_reset_min": float(min(rr)),
            "ratio_split_reset_max": float(max(rr)), "retention_min": float(min(rt)), "retention_max": float(max(rt))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=K.N_PATIENT_BOOT)
    a = ap.parse_args(argv)
    res = {"note": "non-decisional; improvement round 03 (level 1), review-05 N4(b); threshold set on one half of the "
                   "patients, scored on the other, halves swapped; added after the revision-06 verdicts had been read",
           "cells": {}}
    for cell in K.CELLS_R06:
        agg = json.loads((Path(a.results) / cell / "aggregate.json").read_text())
        b = cell_block(agg, f"{a.runs_root}/r06-{cell}-rep-*", a.n_boot); res["cells"][cell] = b
        print(cell, round(b["ratio_split_reset_min"], 3), round(b["ratio_split_reset_max"], 3), "retention",
              round(b["retention_min"], 3), round(b["retention_max"], 3), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
