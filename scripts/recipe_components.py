#!/usr/bin/env python3
"""recipe_components.py — non-decisional re-analysis of the revision-06 outputs (improvement round 03, level 1;
review-03 M1b and M4b). ADDED AFTER THE REVISION-06 VERDICTS HAD BEEN READ; it enters no rule and moves no verdict.

(a) partition component (M4b), every r06 cell, every supported endpoint, read from aggregate.json only:
    between-partition SD of the seed-averaged endpoint (rq2.endpoints.<e>.partition_sd_of_endpoint_value), the mean
    seed SD (seed_half_width / z_0.975, averaged over repetitions) and their ratio.
(b) gap-level seed share (M1b), the PAD-UFES-20 cells' decisional family only, from the stored per-seed outputs:
    for each comparison (head, type t, measure) against the reference type t0, per repetition,
      h_seed_gap = z_0.975 * SD over seeds of (theta_t^(s) - theta_t0^(s)),
      h_pat_gap  = mean over seeds of the 95 % percentile half-width of the gap over B patient-cluster draws, the two
                   strata resampled independently (disjoint patients),
    and the ratio averaged over repetitions, set beside the two endpoints' own ratios (rq2) and the mean correlation
    over seeds of the two endpoints. Draws use their own SeedSequence words (purpose codes 201, 202), never the
    stamped streams. Before anything is reported the script recomputes every endpoint h_seed of the family and
    requires it to equal aggregate.json's (validation of the loaded outputs).

    python scripts/recipe_components.py --results ../results/r06 --runs-root <runs_root>/runs/campaign \
        --out ../results/r06/recipe-components.json
"""
from __future__ import annotations

import argparse, glob, json
from pathlib import Path

import numpy as np

from tsf import analysis as A, constants as K, data

PAD_CELLS = ("pad-resnet", "pad-monet")


def rng_gap(b: int, rep: int, code: int):
    return np.random.default_rng(np.random.SeedSequence([K.BOOT_SEED_BASE + b, int(rep), code]))


def partition_block(agg: dict) -> dict:
    out = {}
    for e, q in agg["rq2"]["endpoints"].items():
        sd_seed = float(np.mean(q["seed_half_width"])) / K.Z975
        sd_part = q["partition_sd_of_endpoint_value"]
        out[e] = {"partition_sd": sd_part, "seed_sd_mean": sd_seed,
                  "partition_over_seed": sd_part / sd_seed if sd_seed > 0 else None,
                  "patient_half_width_mean": float(np.mean(q["patient_half_width"])),
                  "seed_patient_ratio": q["seed_patient_ratio"]}
    ratios = [v["partition_over_seed"] for v in out.values() if v["partition_over_seed"] is not None]
    return {"endpoints": out, "n_endpoints": len(out),
            "partition_over_seed_min": float(min(ratios)), "partition_over_seed_max": float(max(ratios)),
            "partition_sd_min": float(min(v["partition_sd"] for v in out.values())),
            "partition_sd_max": float(max(v["partition_sd"] for v in out.values()))}


def gap_block(agg: dict, run_glob: str, n_boot: int) -> dict:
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
    t0 = agg["reference_tone"]; t0i = K.TONES.index(t0)
    fam = agg["r06"]["family"]
    out = {}
    for comp in fam:
        h, t, m = comp.split("|"); hi, ti = K.HEADS.index(h), K.TONES.index(t)
        e_t, e_0 = f"{h}|{t}|{m}", f"{h}|{t0}|{m}"
        r_seed, r_pat, ratio, corr, val = [], [], [], [], []
        for ri, (s, P, y) in enumerate(reps):
            C = A.Cells(T, y)
            S, H, n = P.shape
            Pc = C.probs(P.reshape(S * H, n)).reshape(S, H, -1)
            Ia = A.correct(Pc[:, hi, C.members(ti, m)], m).T.astype(np.float64)
            Ib = A.correct(Pc[:, hi, C.members(t0i, m)], m).T.astype(np.float64)
            ta, tb = Ia.mean(0), Ib.mean(0)
            # validation against the stamped aggregate (same outputs, same formula)
            for e, th in ((e_t, ta), (e_0, tb)):
                want = agg["rq2"]["endpoints"][e]["seed_half_width"][ri]
                got = K.Z975 * th.std(ddof=1)
                val.append(abs(got - want))
                if abs(got - want) > 1e-12:
                    raise SystemExit(f"validation failed: {e} rep {s}: {got} != {want}")
            g = ta - tb
            hs = K.Z975 * g.std(ddof=1)
            ma, mb = Ia.shape[0], Ib.shape[0]
            Wa = np.vstack([A.resample_counts(rng_gap(b + 1, s, 201), ma) for b in range(n_boot)])
            Wb = np.vstack([A.resample_counts(rng_gap(b + 1, s, 202), mb) for b in range(n_boot)])
            th = Wa @ Ia / ma - Wb @ Ib / mb
            hp = float(np.mean(A.percentile_halfwidth(th, axis=0)))
            r_seed.append(float(hs)); r_pat.append(hp); ratio.append(float(hs / hp) if hp > 0 else float("nan"))
            corr.append(float(np.corrcoef(ta, tb)[0, 1]) if ta.std() > 0 and tb.std() > 0 else float("nan"))
        q = agg["rq2"]["endpoints"]
        out[comp] = {"gap": f"{e_t} - {e_0}", "seed_patient_ratio_gap": float(np.mean(ratio)),
                     "ratio_per_rep": ratio, "h_seed_gap": r_seed, "h_pat_gap": r_pat,
                     "seed_patient_ratio_endpoint": {e_t: q[e_t]["seed_patient_ratio"], e_0: q[e_0]["seed_patient_ratio"]},
                     "seed_corr_endpoints_mean": float(np.nanmean(corr)),
                     "max_abs_validation_diff": float(max(val))}
    rg = [v["seed_patient_ratio_gap"] for v in out.values()]
    return {"comparisons": out, "family": fam, "reference_tone": t0, "n_patient_boot": n_boot,
            "ratio_gap_min": float(min(rg)), "ratio_gap_max": float(max(rg))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=K.N_PATIENT_BOOT)
    a = ap.parse_args(argv)
    res = {"note": "non-decisional; improvement round 03 (level 1), review-03 M1b/M4b; added after the revision-06 "
                   "verdicts had been read; enters no rule", "partition": {}, "gap": {}}
    for cell in K.CELLS_R06:
        agg = json.loads((Path(a.results) / cell / "aggregate.json").read_text())
        res["partition"][cell] = partition_block(agg)
        if cell in PAD_CELLS:
            res["gap"][cell] = gap_block(agg, f"{a.runs_root}/r06-{cell}-rep-*", a.n_boot)
            print(cell, {k: round(v["seed_patient_ratio_gap"], 3) for k, v in res["gap"][cell]["comparisons"].items()})
    allp = [v for c in res["partition"].values() for v in [c["partition_over_seed_min"], c["partition_over_seed_max"]]]
    res["partition_over_seed_min"], res["partition_over_seed_max"] = float(min(allp)), float(max(allp))
    allg = [c["ratio_gap_min"] for c in res["gap"].values()] + [c["ratio_gap_max"] for c in res["gap"].values()]
    res["ratio_gap_min"], res["ratio_gap_max"] = float(min(allg)), float(max(allg))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("partition/seed", res["partition_over_seed_min"], res["partition_over_seed_max"],
          "gap ratio", res["ratio_gap_min"], res["ratio_gap_max"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
