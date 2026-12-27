#!/usr/bin/env python3
"""threshold_reset.py — non-decisional re-reading of the revision-06 seed share with each trained model's operating
point re-set (improvement round 03, level 1; review-04 N2(b)). ADDED AFTER THE REVISION-06 VERDICTS HAD BEEN READ;
it enters no rule and moves no verdict.

The rule, fixed in this file before the script was first run (commit precedes the output):
  For every repetition r, training seed s, head h and measure m (Se on positive cells, Sp on negative cells), the
  seed's cell probabilities are re-thresholded at the value t_{r,s,h,m} that makes the seed's overall rate over ALL
  cells of that class (every tone, the stratum without a released type included) equal the consensus outputs' overall
  rate at the stamped threshold tau: k = round(rate_consensus * n_class) cells are called correct, i.e. for Se the k
  largest probabilities are >= t, for Sp the k smallest are < t. This removes each trained model's global calibration
  shift for that measure — what a pipeline re-setting its operating point per model would remove — and leaves the
  stratum-specific variation. Then, for every supported endpoint e of the cell (the stamped supported set), with
  unchanged formulas:
      h_seed  = z_0.975 * SD over seeds of the re-thresholded endpoint,
      h_pat   = mean over seeds of the 95 % patient-cluster bootstrap half-width (the stamped patient streams),
      rho_reset = mean over repetitions of h_seed / h_pat,
  reported beside the stamped rho_e. Point ratios, no interval. Validation first: with t = tau the script recomputes
  every endpoint's h_seed and h_pat and requires them to equal aggregate.json (|diff| <= 1e-12).

    python scripts/threshold_reset.py --results ../results/r06 --runs-root <runs_root>/runs/campaign \
        --out ../results/r06/threshold-reset.json
"""
from __future__ import annotations

import argparse, glob, json
from pathlib import Path

import numpy as np

from tsf import analysis as A, constants as K, data


def reset_correct(p: np.ndarray, m: str, rate: float) -> np.ndarray:
    """p: (n,) probabilities of the class's cells for one seed; returns 0/1 correctness with exactly k correct."""
    n = len(p); k = int(round(rate * n))
    order = np.argsort(-p if m == "Se" else p, kind="stable")
    c = np.zeros(n, bool); c[order[:k]] = True
    return c


def hs_hp(I: np.ndarray, rep: int, n_pb: int):
    m, S = I.shape
    th = I.mean(0)
    hs = K.Z975 * th.std(ddof=1)
    W = np.vstack([A.resample_counts(A.rng_for(b + 1, rep, "patient"), m) for b in range(n_pb)])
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
    res = {e: {"h_seed": [], "h_pat": [], "ratio": []} for e in sup}
    maxdiff = 0.0
    for ri, (s, P, y) in enumerate(reps):
        C = A.Cells(T, y)
        S, H, n = P.shape
        Pc = C.probs(P.reshape(S * H, n)).reshape(S, H, -1)
        Pbar_c = C.probs(P.mean(0))
        cls = {"Se": np.where(C.cell_class == 1)[0], "Sp": np.where(C.cell_class == 0)[0]}
        reset = {}
        for hi, h in enumerate(K.HEADS):
            for m, idx in cls.items():
                rate = float(A.correct(Pbar_c[hi, idx], m).mean())
                Cm = np.zeros((S, Pc.shape[2]), bool)
                for si in range(S):
                    Cm[si, idx] = reset_correct(Pc[si, hi, idx], m, rate)
                reset[(h, m)] = Cm
        for e in sup:
            h, t, m = e.split("|"); hi, ti = K.HEADS.index(h), K.TONES.index(t)
            mem = C.members(ti, m)
            I0 = A.correct(Pc[:, hi, mem], m).T.astype(np.float64)
            hs0, hp0 = hs_hp(I0, s, n_pb)
            q = agg["rq2"]["endpoints"][e]
            d = max(abs(hs0 - q["seed_half_width"][ri]), abs(hp0 - q["patient_half_width"][ri]))
            maxdiff = max(maxdiff, d)
            if d > 1e-12:
                raise SystemExit(f"validation failed: {e} rep {s}: diff {d}")
            I1 = reset[(h, m)][:, mem].T.astype(np.float64)
            hs1, hp1 = hs_hp(I1, s, n_pb)
            res[e]["h_seed"].append(hs1); res[e]["h_pat"].append(hp1)
            res[e]["ratio"].append(hs1 / hp1 if hp1 > 0 else float("nan"))
    out = {}
    for e, v in res.items():
        stamped = agg["rq2"]["endpoints"][e]["seed_patient_ratio"]
        rr = float(np.mean(v["ratio"]))
        out[e] = {"seed_patient_ratio_reset": rr, "seed_patient_ratio_stamped": stamped,
                  "reset_over_stamped": rr / stamped if stamped else None,
                  "ratio_per_rep": v["ratio"], "h_seed": v["h_seed"], "h_pat": v["h_pat"]}
    rr = [v["seed_patient_ratio_reset"] for v in out.values()]
    ro = [v["reset_over_stamped"] for v in out.values() if v["reset_over_stamped"] is not None]
    return {"endpoints": out, "n_endpoints": len(out), "ratio_reset_min": float(min(rr)), "ratio_reset_max": float(max(rr)),
            "reset_over_stamped_min": float(min(ro)), "reset_over_stamped_max": float(max(ro)),
            "max_abs_validation_diff": maxdiff}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=K.N_PATIENT_BOOT)
    a = ap.parse_args(argv)
    res = {"note": "non-decisional; improvement round 03 (level 1), review-04 N2(b); operating point re-set per trained "
                   "model to the consensus overall rate; added after the revision-06 verdicts had been read",
           "cells": {}}
    for cell in K.CELLS_R06:
        agg = json.loads((Path(a.results) / cell / "aggregate.json").read_text())
        res["cells"][cell] = cell_block(agg, f"{a.runs_root}/r06-{cell}-rep-*", a.n_boot)
        b = res["cells"][cell]
        print(cell, round(b["ratio_reset_min"], 3), round(b["ratio_reset_max"], 3),
              "reset/stamped", round(b["reset_over_stamped_min"], 3), round(b["reset_over_stamped_max"], 3), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
