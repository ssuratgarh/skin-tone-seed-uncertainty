"""Power check from the pilot: what each rule can resolve at the available N (patients per stratum),
against w, r* and m_D. Pilot numbers, never results.

    python scripts/power_check.py --agg ../gate/pilot-aggregate.json --runs <runs_root>/<slug>/runs --out ../gate/power_check.json
"""
from __future__ import annotations

import argparse, glob, json, math, sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from tsf import analysis as A, constants as K, rules   # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="", help="revision 04: run-name prefix of a cell, e.g. r04-hiba-monet-")
    a = ap.parse_args(argv)
    agg = json.loads(Path(a.agg).read_text())
    lvl = agg["rq1"]["level"]
    out = {"rq1_c3": {}, "rq2_c2": {}, "rq3_c1": {}}
    # C3: the smallest possible width at each type IV-VI Se n (best case k = 0 or k = n) — decided by counts?
    for e, n in agg["rq1"]["n_patients"].items():
        if e.split("|")[1] in ("IV", "V", "VI") and e.endswith("|Se"):
            best = min(A.cp_width(0, n, lvl), A.cp_width(n, n, lvl)) if n else 1.0
            out["rq1_c3"][e] = {"n": n, "min_possible_width": best, "pilot_width": agg["rq1"]["sim_width"][e],
                                "refuted_reachable": bool(best < K.DECISION_WIDTH)}
    out["rq1_c3"]["n_required_worst_case"] = agg["rq1"]["n_required"]["n"]
    out["rq1_c3"]["n_at_which_an_all_correct_stratum_passes"] = next(n for n in range(1, 2000) if A.cp_width(n, n, lvl) < K.DECISION_WIDTH)
    # supported endpoints and their widths
    out["supported_endpoints"] = {e: {"n": agg["rq1"]["n_patients"][e], "W": agg["rq1"]["sim_width"][e]} for e in agg["rq1"]["supported_endpoints"]}
    out["near_misses"] = {e: {"n": agg["rq1"]["n_patients"][e], "W": w} for e, w in agg["rq1"]["sim_width"].items()
                          if K.DECISION_WIDTH <= w < K.DECISION_WIDTH + 0.1}
    # C2: interval of rho_e vs r* — width at R_pilot; at R_F = 10 the across-repetition mean narrows the
    # partition part only; the patient part is common to every repetition (same patients), so no 1/sqrt(R) gain is claimed
    for e, v in agg["rq2"]["endpoints"].items():
        out["rq2_c2"][e] = {"rho": v["seed_patient_ratio"], "ci": [v["ci_lo"], v["ci_hi"]],
                            "ci_width": (v["ci_hi"] - v["ci_lo"]) if v["ci_lo"] is not None else None,
                            "decidable_now": (v["ci_lo"] is not None) and (v["ci_hi"] < K.SEED_SHARE_MAX or v["ci_lo"] >= K.SEED_SHARE_MAX),
                            "ratio_per_rep": v["ratio_per_rep"]}
    if "nested_check" in agg["rq2"]:
        out["rq2_c2"]["nested_check_A_S3"] = agg["rq2"]["nested_check"]
    # C1: per-comparison disagreement share at the pilot, and what fraction of the stamped 10 that implies
    R = agg["n_repetitions"]
    dec = set(agg["rq3"]["decisional_comparisons"])
    Dn = agg["rq3_null"]["disagree"]
    for c, d in agg["rq3"]["disagree"].items():
        kinds = [x["kind"] for x in agg["rq3"]["per_rep"][c] if x["disagree"]]
        out["rq3_c1"][c] = {"D_pilot": d, "D_null": Dn[c], "R_pilot": R, "share": d / R, "kinds": kinds,
                            "decisional": c in dec,
                            "restricted_estimable": [x["restricted_estimable"] for x in agg["rq3"]["per_rep"][c]]}
    # revision 03 (D-009): both H1 branches must occur on data the pilot has -- the pilot and the no-tone-effect null
    h, hn = rules.h1(agg), rules.h1_null(agg)
    out["rq3_c1_reachability"] = {"decisional_comparisons": sorted(dec), "pilot_branch": h["verdict"],
                                  "null_branch": hn["branch_on_null"], "max_D_pilot": h["max_D"], "max_D_null": hn["max_D_null"],
                                  "best_case_width_by_stratum": agg["rq3"]["best_case_width_by_stratum"]}
    # measured cost
    fits, core_s = 0, 0.0
    for d in [d for d in glob.glob(str(Path(a.runs) / "pilot/*")) + glob.glob(str(Path(a.runs) / "gate/*"))
              if (Path(d).name.startswith(a.prefix) if a.prefix else not Path(d).name.startswith("r04-"))]:
        r = json.loads((Path(d) / "run.json").read_text())
        fits += len(r["seeds"]) * K.N_FOLDS * len(r["config"]["train_seeds"]) * len(r["config"]["heads"])
        core_s += r["wall_time_s"] * r["cores"]
    out["unit_cost"] = {"fits": fits, "core_hours": core_s / 3600, "core_seconds_per_fit": core_s / max(fits, 1),
                        "aggregate_wall_s_pilot": agg["cost"]["aggregate_wall_s"]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("power check ->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
