#!/usr/bin/env python3
"""mc_stability.py — Monte-Carlo stability of the revision-06 C1 counts (non-decisional; OB-55, repro audit / quality
score 2026-12-17: "check whether the 8-of-10 C1 count survives different bootstrap seeds").

For one revision-06 cell, recompute every decisional comparison's per-repetition conclusions with the SAME outputs,
the SAME family-size level and the SAME numbers of draws, but with alternative bootstrap draw sets: draw b of draw set
j uses np.random.SeedSequence([BOOT_SEED_BASE + b, stream, PURPOSE[purpose], 1000 + j]) — an extra entropy word the
stamped draws (j = stamped) never use. Both analyses are redrawn (naive image interval and restricted patient
interval). Reports, per comparison, the distribution over draw sets of D^sup (supported disagreements) and the branch
the revision-06 rule would give with the cell's null means held at their stamped values. Decides nothing.

    python scripts/mc_stability.py --runs '<runs_root>/runs/campaign/r06-pad-resnet-rep-*' \
        --agg ../results/r06/pad-resnet/aggregate.json --sets 20 --out ../results/r06/mc-stability/pad-resnet.json
"""
from __future__ import annotations

import argparse, glob, json
from pathlib import Path

import numpy as np

from tsf import analysis as A, constants as K, data

EP = lambda h, t, m: f"{h}|{t}|{m}"


def interval(c0, c1, rep, level, n_boot, purpose, key, j):
    g = np.empty(n_boot)
    for b in range(n_boot):
        words = [K.BOOT_SEED_BASE + b + 1, int(rep * 1000 + key), K.PURPOSE[purpose]]
        rng = np.random.default_rng(np.random.SeedSequence(words if j < 0 else words + [1000 + j]))
        w0 = A.resample_counts(rng, len(c0)); w1 = A.resample_counts(rng, len(c1))
        g[b] = w0 @ c0 / len(c0) - w1 @ c1 / len(c1)
    a = 1 - level
    return float(np.quantile(g, a / 2)), float(np.quantile(g, 1 - a / 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--agg", required=True)
    ap.add_argument("--sets", type=int, default=20); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    agg = json.loads(Path(a.agg).read_text())
    b6 = agg["r06"]; lvl = b6["restricted_level"]; dec = b6["decisional_comparisons"]
    fam = set(b6["family"]); t0 = agg["reference_tone"]; t0i = K.TONES.index(t0)
    nullN = b6["rq3_null_multi"]["disagree_supported_mean"]
    dirs = sorted(Path(d) for d in glob.glob(a.runs) if (Path(d) / "run.json").is_file())
    run0 = json.loads((dirs[0] / "run.json").read_text())
    T = data.load(run0["config"]["table_dir"], run0["table_sha256"])
    reps = []
    for d in dirs:
        z = np.load(d / "outputs.npz")
        for k in z.files:
            if k.endswith("|P"):
                s = int(k.split("|")[0]); reps.append((s, z[k], z[f"{s}|y"]))
    reps.sort(key=lambda x: x[0])
    comps_all = [tuple(c.split("|")) for c in agg["rq3"]["per_rep"].keys()]
    key_of = {EP(*c): i for i, c in enumerate(comps_all)}        # the stamped stream index of each comparison
    out = {"cell": Path(a.agg).parent.name, "restricted_level": lvl, "sets": a.sets, "family": sorted(fam),
           "stamped": {c: b6["rq3_supported"]["disagree_supported"][c] for c in dec}, "by_comparison": {}}
    per = {c: [] for c in dec}
    for j in [-1] + list(range(a.sets)):          # j = -1: the stamped draws, which must reproduce the stamped D^sup
        Dsup = {c: 0 for c in dec}
        for (s, P, y) in reps:
            C = A.Cells(T, y); Pbar_img = P.mean(0); Pbar_c = C.probs(Pbar_img)
            for c in dec:
                h, t, m = c.split("|"); hi, ti = K.HEADS.index(h), K.TONES.index(t)
                if c not in fam:
                    continue                                        # restricted side not estimable: no D^sup
                c0 = A.correct(Pbar_c[hi, C.members(t0i, m)], m).astype(float)
                c1 = A.correct(Pbar_c[hi, C.members(ti, m)], m).astype(float)
                d0 = A.correct(Pbar_img[hi, C.image_members(t0i, m)], m).astype(float)
                d1 = A.correct(Pbar_img[hi, C.image_members(ti, m)], m).astype(float)
                kR = A.conclusion(*interval(c0, c1, s, lvl, K.N_PATIENT_BOOT, "restricted", key_of[c], j))
                kN = A.conclusion(*interval(d0, d1, s, 0.95, K.N_IMAGE_BOOT, "image", key_of[c], j))
                Dsup[c] += int(kN != kR)
        if j < 0:
            bad = {c: (Dsup[c], out["stamped"][c]) for c in dec if c in fam and Dsup[c] != out["stamped"][c]}
            if bad:
                raise SystemExit(f"re-implementation does not reproduce the stamped D^sup: {bad}")
            print("stamped draws reproduced:", {c: Dsup[c] for c in dec if c in fam}, flush=True)
            continue
        for c in dec:
            per[c].append(Dsup[c])
        mx = max(Dsup.values()) if Dsup else 0
        print(f"set {j}: max D^sup {mx}  {Dsup}", flush=True)
    branches = []
    for j in range(a.sets):
        D = {c: per[c][j] for c in dec}
        evaluable = any(c in fam for c in dec) and all(nullN[c] <= 2 for c in dec)
        if not evaluable:
            branches.append("NOT EVALUABLE")
        elif max(D.values()) >= 8:
            branches.append("CONFIRMED")
        elif all(v <= 2 for v in D.values()):
            branches.append("REFUTED")
        else:
            branches.append("INCONCLUSIVE")
    for c in dec:
        v = per[c]
        out["by_comparison"][c] = {"per_set": v, "min": min(v) if v else None, "max": max(v) if v else None,
                                   "mean": float(np.mean(v)) if v else None,
                                   "share_ge_mD": float(np.mean([x >= 8 for x in v])) if v else None}
    out["branch_per_set"] = branches
    out["branch_counts"] = {b: branches.count(b) for b in sorted(set(branches))}
    out["share_confirmed"] = branches.count("CONFIRMED") / len(branches)
    out["share_refuted"] = branches.count("REFUTED") / len(branches)
    out["share_inconclusive"] = branches.count("INCONCLUSIVE") / len(branches)
    out["note"] = ("non-decisional: alternative bootstrap draw sets (extra SeedSequence word 1000+j) on the stamped "
                   "outputs, family and level; null means held at their stamped values; m_D = 8, ceiling 2 (R = 10)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("branch_counts", "share_confirmed")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
