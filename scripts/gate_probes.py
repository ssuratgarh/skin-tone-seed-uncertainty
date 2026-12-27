"""Instrument-gate probe outputs (numbers only; the fresh-eyes gatekeeper grades them).

    python scripts/gate_probes.py --runs <runs_root>/<slug>/runs --agg ../gate/pilot-aggregate.json --out ../gate/probes.json
"""
from __future__ import annotations

import argparse, glob, json, sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from tsf import analysis as A, constants as K, data   # noqa: E402
from tsf.heads import lesion_mean, macro_f1           # noqa: E402


def jl(p):
    return json.loads(Path(p).read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--agg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="", help="revision 04: run-name prefix of a cell, e.g. r04-hiba-monet-")
    a = ap.parse_args(argv)
    R = Path(a.runs); agg = jl(a.agg); px = a.prefix
    s0 = (K.PILOT_PARTITION_SEEDS_R06 if px.startswith("r06-") else K.PILOT_PARTITION_SEEDS)[0]
    pilot = sorted(glob.glob(str(R / f"pilot/{px}rep-*")))
    run0 = jl(Path(pilot[0]) / "run.json")
    T = data.load(run0["config"]["table_dir"], run0["table_sha256"])
    out = {"table_sha256": T.sha256}
    Apath, Bpath = R / f"pilot/{px}rep-{s0}", R / f"gate/{px}rerun-{s0}"
    if Bpath.exists():
        pa, pb = np.load(Apath / "outputs.npz"), np.load(Bpath / "outputs.npz")
        out["p0_rerun"] = {"max_abs_diff_outputs": float(np.max(np.abs(pa[f"{s0}|P"] - pb[f"{s0}|P"]))),
                           "n_values": int(pa[f"{s0}|P"].size),
                           "pbs_jobs": [jl(Apath / "run.json").get("pbs_job"), jl(Bpath / "run.json").get("pbs_job")]}
    Pm = R / f"gate/{px}permuted-labels"
    if Pm.exists():
        m = jl(Pm / "metrics.json")["per_repetition"][0]["per_seed"]
        out["trivial_permuted_labels"] = {h: [m[s][h]["lesion_macro_f1"] for s in m] for h in K.HEADS}
    _, first = np.unique(T.lesion, return_index=True)
    yl = T.y[first]
    ceil, thr, spread = {}, [], {}
    from tsf.analysis import Cells
    C = Cells(T, T.y)
    for d in pilot:
        z = np.load(Path(d) / "outputs.npz"); s = jl(Path(d) / "run.json")["seeds"][0]
        P = z[f"{s}|P"]
        for hi, h in enumerate(K.HEADS):
            f1 = [macro_f1(yl, lesion_mean(P[si, hi], T.lesion)[1]) for si in range(P.shape[0])]
            from sklearn.metrics import roc_auc_score
            au = [float(roc_auc_score(yl, lesion_mean(P[si, hi], T.lesion)[1])) for si in range(P.shape[0])]
            ceil.setdefault(h, {})[str(s)] = {"lesion_macro_f1_per_seed": f1, "lesion_auroc_per_seed": au}
            pc = C.probs(P[:, hi, :])                                   # (S, cells)
            dec = pc >= K.THRESHOLD
            spread.setdefault(h, {})[str(s)] = {
                "mean_abs_prob_diff_between_seeds": float(np.mean(np.abs(P[1:, hi] - P[:-1, hi]))),
                "share_cells_whose_decision_varies_across_seeds": float(np.mean(dec.any(0) & ~dec.all(0)))}
            pl = lesion_mean(P.mean(0)[hi], T.lesion)[1]
            best = max(macro_f1(yl, pl, g) for g in np.linspace(0.05, 0.95, 91))
            thr.append({"rep": s, "head": h, "f1_at_0.5": macro_f1(yl, pl), "oracle_gain": best - macro_f1(yl, pl),
                        "pred_pos_rate_lesion": float(np.mean(pl >= 0.5)), "lesion_prevalence": float(np.mean(yl))})
    out["ceiling"] = ceil
    out["mechanism_seed_moves_outputs"] = spread
    out["threshold_transfer"] = {"cells": thr, "oracle_gain_max": float(max(x["oracle_gain"] for x in thr))}
    X = T.X
    out["numerical_range"] = {"finite": bool(np.all(np.isfinite(X))), "min": float(X.min()), "max": float(X.max()),
                              "share_exact_zero": float(np.mean(X == 0)), "columns_constant": int(np.sum(X.std(0) == 0))}
    out["regime"] = {"reference_tone": agg["reference_tone"], "n_pos_patients_by_tone": agg["n_pos_patients_by_tone"],
                     "n_patients_per_endpoint": agg["rq1"]["n_patients"], "supported_endpoints": agg["rq1"]["supported_endpoints"],
                     "conflict_cells_per_rep": agg["rq1"]["conflict_cells_per_rep"],
                     "fold_composition": [x["fold_composition"] for d in pilot for x in jl(Path(d) / "metrics.json")["per_repetition"]]}
    out["construct_variation"] = {"seed_spread": agg["seed_spread"],
                                  "rq2_ratio_per_rep": {e: v["ratio_per_rep"] for e, v in agg["rq2"]["endpoints"].items()},
                                  "rq3_disagree": agg["rq3"]["disagree"],
                                  "rq3_conclusions": {c: [(x["conclusion_naive"], x["conclusion_restricted"], x["kind"]) for x in v]
                                                      for c, v in agg["rq3"]["per_rep"].items()},
                                  "rq3_single_ingredient": {c: [x["single_ingredient_conclusions"] for x in v] for c, v in agg["rq3"]["per_rep"].items()}}
    # estimator arithmetic: one endpoint by hand from the raw outputs (loops, no Cells matrix)
    d = pilot[0]; z = np.load(Path(d) / "outputs.npz"); s = jl(Path(d) / "run.json")["seeds"][0]
    Pbar = z[f"{s}|P"].mean(0)[0]                                     # ERM consensus
    t = K.TONES.index(agg["reference_tone"])
    ok, n = 0, 0
    for p in np.unique(T.patient[(T.tone == t) & (T.y == 1)]):
        les = np.unique(T.lesion[(T.patient == p) & (T.y == 1)])
        cell = np.mean([Pbar[T.lesion == l].mean() for l in les])
        ok += int(cell >= 0.5); n += 1
    e = f"ERM|{agg['reference_tone']}|Se"
    lvl = agg["rq1"]["level"]
    out["estimator_arithmetic"] = {"endpoint": e, "by_hand": [ok, n], "aggregate_theta_rep1": agg["rq1"]["endpoint_value_per_rep"][e][0],
                                   "by_hand_theta": ok / n, "cp_width_by_hand_vs_aggregate": [A.cp_width(ok, n, lvl), agg["rq1"]["width_per_rep"][e][0]]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("probes ->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
