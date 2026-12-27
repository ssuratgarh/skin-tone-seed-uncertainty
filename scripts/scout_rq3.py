"""NON-decisional scout for the H1 re-plan (OB-26): does each candidate decisional set for C1 let both H1
branches occur? Evidence on the existing pilot outputs only (no new fits).

    python scripts/scout_rq3.py --runs '<runs_root>/<slug>/runs/pilot/rep-*' --agg ../gate/pilot-aggregate.json \
        --out ../gate/scout_rq3.json

1. pilot   — D_c as the aggregation computed it (gate/pilot-aggregate.json), per candidate decisional set.
2. null    — a "no tone effect" null: in every repetition the out-of-fold image probabilities are permuted among
             images of the same class (one permutation for all seeds and heads, seed = the repetition seed), which
             keeps each class's accuracy and removes any tone gap; rq3_block re-run with the pilot's
             supported_endpoints. A decisional set whose D_c stays high under this null cannot be REFUTED.
3. pooled  — option 3: the naive interval from a POOLED image bootstrap of the two strata (stratum sizes random;
             draws with an empty stratum dropped; no conclusion if more than 5 % of draws are dropped).
Candidate sets: all 20 comparisons (revision 02); min2 = compared stratum holds >= 2 patients of the class;
varying = compared stratum's best-case width can pass w (restricted side not fixed by the counts).
"""
from __future__ import annotations

import argparse, glob, importlib.util, json, sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from tsf import analysis as A, constants as K, data   # noqa: E402

spec = importlib.util.spec_from_file_location("aggregate", CODE / "scripts" / "aggregate.py")
AGG = importlib.util.module_from_spec(spec); spec.loader.exec_module(AGG)
EP = AGG.EP


def h1(D: dict, R: int) -> str:
    mD, agree = int(np.ceil(0.8 * R - 1e-9)), int(np.floor(0.2 * R + 1e-9))
    return "REFUTED" if all(v <= agree for v in D.values()) else ("CONFIRMED" if any(v >= mD for v in D.values()) else "INCONCLUSIVE")


def pooled_conclusion(d0, d1, rep, key, n=2000, level=0.95):
    x = np.concatenate([d0, d1]); lab = np.r_[np.zeros(len(d0)), np.ones(len(d1))]
    g = []
    for b in range(n):
        rng = A.rng_for(b + 1, rep * 1000 + key, "image")
        i = rng.integers(0, len(x), len(x))
        a, c = x[i][lab[i] == 0], x[i][lab[i] == 1]
        g.append(a.mean() - c.mean() if len(a) and len(c) else np.nan)
    g = np.array(g)
    drop = float(np.mean(np.isnan(g)))
    if drop > 0.05:
        return 0, drop
    lo, hi = np.nanquantile(g, [(1 - level) / 2, 1 - (1 - level) / 2])
    return A.conclusion(lo, hi), drop


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--agg", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    agg = json.loads(Path(a.agg).read_text())
    dirs = sorted(glob.glob(a.runs))
    run0 = json.loads((Path(dirs[0]) / "run.json").read_text())
    T = data.load(run0["config"]["table_dir"], run0["table_sha256"])
    t0 = agg["reference_tone"]; t0i = K.TONES.index(t0)
    sup = set(agg["rq1"]["supported_endpoints"])
    comps = [(h, t, m) for h in K.HEADS for t in K.RELEASED_TONES if t != t0 for m in K.MEASURES]
    lvl = agg["rq1"]["level"]
    C = A.Cells(T, T.y)
    sets = {"all20": [EP(*c) for c in comps],
            "min2": [EP(h, t, m) for h, t, m in comps if len(C.members(K.TONES.index(t), m)) >= 2],
            "varying": [EP(h, t, m) for h, t, m in comps
                        if (n := len(C.members(K.TONES.index(t), m))) and min(A.cp_width(0, n, lvl), A.cp_width(n, n, lvl)) < K.DECISION_WIDTH]}
    out = {"reference_tone": t0, "sets": sets, "R": len(dirs), "pilot": {}, "null": {}, "pooled_VI_Sp": {}}
    Dp = agg["rq3"]["disagree"]
    for k, cs in sets.items():
        sub = {c: Dp[c] for c in cs}
        out["pilot"][k] = {"D": sub, "branch_at_R": h1(sub, len(dirs))}
    reps = []
    for d in dirs:
        z = np.load(Path(d) / "outputs.npz"); s = json.loads((Path(d) / "run.json").read_text())["seeds"][0]
        P = z[f"{s}|P"]
        rng = np.random.default_rng(int(s))
        Pn = P.copy()
        for cls in (0, 1):
            idx = np.flatnonzero(T.y == cls)
            Pn[:, :, idx] = P[:, :, rng.permutation(idx)]
        Pbar = Pn.mean(0)
        reps.append({"seed": s, "_C": C, "_Pbar_img": Pbar, "_Pbar_c": C.probs(Pbar), "_Pbar_img_true": P.mean(0)})
    Dn, detn = AGG.rq3_block(reps, comps, t0, t0i, sup, 1 - K.ALPHA / len(comps), K.N_PATIENT_BOOT, K.N_IMAGE_BOOT)
    for k, cs in sets.items():
        sub = {c: Dn[c] for c in cs}
        out["null"][k] = {"D": sub, "branch_at_R": h1(sub, len(dirs))}
    out["null"]["naive_conclusions"] = {c: [x["conclusion_naive"] for x in v] for c, v in detn.items()}
    vi = K.TONES.index("VI")
    for h in K.HEADS:
        hi = K.HEADS.index(h); key = comps.index((h, "VI", "Sp"))
        rows = []
        for r in reps:
            for lab, Pb in (("pilot", r["_Pbar_img_true"]), ("null", r["_Pbar_img"])):
                d0 = A.correct(Pb[hi, C.image_members(t0i, "Sp")], "Sp").astype(float)
                d1 = A.correct(Pb[hi, C.image_members(vi, "Sp")], "Sp").astype(float)
                k, drop = pooled_conclusion(d0, d1, r["seed"], key)
                rows.append({"rep": r["seed"], "outputs": lab, "conclusion_naive_pooled": k, "share_draws_dropped": drop})
        out["pooled_VI_Sp"][f"{h}|VI|Sp"] = rows
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print({k: (out["pilot"][k]["branch_at_R"], out["null"][k]["branch_at_R"]) for k in sets})
    return 0


if __name__ == "__main__":
    sys.exit(main())
