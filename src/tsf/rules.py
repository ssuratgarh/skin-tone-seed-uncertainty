"""The decision rules of experiment-design.md r03, executed on an aggregate (scripts/aggregate.py).

Branch order: NOT EVALUABLE (where declared) -> REFUTED -> CONFIRMED -> INCONCLUSIVE; the first branch
whose condition holds is the verdict. The branches as written are disjoint (tests/test_rules.py).
H1 (C1): decided on rq3.decisional_comparisons only -- revision 03 (D-009, the user's decision on OB-32,
         option A): the 8 comparisons whose restricted conclusion the data can move (types I and III vs II).
         With R = number of repetitions aggregated, m_D = ceil(0.8 R) and the agreement ceiling
         floor(0.2 R) (= 8 and 2 at R_F = 10, the stamped counts).
rq3_descriptive_table: the other 12 (types IV-VI), no verdict, each beside its no-tone-effect null count.
h1_null: H1's rule applied to the null's D (rq3_null) -- a reachability check, never a verdict.
RQ1: descriptive since revision 02 (D-007: H3 withdrawn).
"""
from __future__ import annotations

import math

from . import constants as K


def _counts(R: int):
    return math.ceil(K.MIN_ROBUST_DISAGREE_SHARE * R - 1e-9), math.floor(K.MAX_AGREE_SHARE * R + 1e-9)


def _branch(D: dict, R: int) -> str:
    mD, agree = _counts(R)
    if all(v <= agree for v in D.values()):
        return "REFUTED"
    if any(v >= mD for v in D.values()):
        return "CONFIRMED"
    return "INCONCLUSIVE"


def _decisional(agg: dict) -> list:
    dec = agg["rq3"].get("decisional_comparisons")
    if not dec:
        raise ValueError("aggregate carries no rq3.decisional_comparisons (revision 03 aggregation required)")
    return dec


def h1(agg: dict) -> dict:
    R = agg["n_repetitions"]
    mD, agree = _counts(R)
    dec = _decisional(agg)
    D = {c: agg["rq3"]["disagree"][c] for c in dec}
    v = _branch(D, R)
    return {"verdict": v, "R": R, "m_D": mD, "agree_ceiling": agree, "decisional_comparisons": dec,
            "quantities": {"disagree": D}, "max_D": max(D.values()),
            "comparisons_at_or_above_m_D": [c for c, x in D.items() if x >= mD]}


def h1_null(agg: dict) -> dict:
    """H1's rule on the no-tone-effect null (non-decisional): REFUTED here shows the falsifier can occur."""
    R = agg["n_repetitions"]
    dec = _decisional(agg)
    D = {c: agg["rq3_null"]["disagree"][c] for c in dec}
    return {"branch_on_null": _branch(D, R), "R": R, "quantities": {"disagree_null": D}, "max_D_null": max(D.values())}


def h1_supported(agg: dict) -> dict:
    """Revision 05 (D-015) H1, per cell. Branch order NOT EVALUABLE -> REFUTED -> CONFIRMED -> INCONCLUSIVE.
    D^sup_c = repetitions that disagree with the restricted side estimable; S_c = repetitions with it estimable;
    N_c = the 20-permutation null's mean D^sup_c.
      NOT EVALUABLE  no decisional c has S_c >= m_D, or some decisional c has N_c > agreement ceiling
      REFUTED        every decisional D^sup_c <= agreement ceiling
      CONFIRMED      some decisional D^sup_c >= m_D
      INCONCLUSIVE   otherwise"""
    if "rq3_supported" not in agg or "rq3_null_multi" not in agg:
        raise ValueError("aggregate carries no rq3_supported / rq3_null_multi (revision 05 aggregation required)")
    R = agg["n_repetitions"]
    mD, agree = _counts(R)
    dec = _decisional(agg)
    D = {c: agg["rq3_supported"]["disagree_supported"][c] for c in dec}
    S = {c: agg["rq3_supported"]["supported_repetitions"][c] for c in dec}
    N = {c: agg["rq3_null_multi"]["disagree_supported_mean"][c] for c in dec}
    testable = [c for c in dec if S[c] >= mD]
    null_ok = all(N[c] <= agree for c in dec)
    if not testable or not null_ok:
        v = "NOT EVALUABLE"
    else:
        v = _branch(D, R)
    return {"verdict": v, "R": R, "m_D": mD, "agree_ceiling": agree, "decisional_comparisons": dec,
            "quantities": {"disagree_supported": D, "supported_repetitions": S, "null_mean_disagree_supported": N},
            "testable_comparisons": testable, "null_condition_holds": null_ok,
            "max_D_supported": max(D.values()), "max_null_mean": max(N.values()),
            "why_not_evaluable": (None if v != "NOT EVALUABLE" else
                                  ("no decisional comparison supported in >= m_D repetitions" if not testable else
                                   "the 20-permutation null's mean supported disagreement exceeds the ceiling"))}


def rq3_descriptive_table(agg: dict) -> dict:
    """The 12 comparisons outside H1 (types IV-VI): no verdict. Per comparison, D_c on the outputs and on the
    null, the naive conclusions per repetition, stratum sizes, the compared stratum's best-case width and the
    single-patient flag (OB-24)."""
    R = agg["n_repetitions"]
    per, bw = agg["rq3"]["per_rep"], agg["rq3"].get("best_case_width_by_stratum", {})
    nul = agg.get("rq3_null", {})
    rows = {}
    for c in agg["rq3"]["descriptive_comparisons"]:
        h, t, m = c.split("|")
        x = per[c]
        rows[c] = {"disagree": agg["rq3"]["disagree"][c],
                   "disagree_null": nul.get("disagree", {}).get(c),
                   "conclusion_naive_per_rep": [r["conclusion_naive"] for r in x],
                   "conclusion_naive_null_per_rep": [r["conclusion_naive"] for r in nul.get("per_rep", {}).get(c, [])],
                   "restricted_estimable_any": any(r["restricted_estimable"] for r in x),
                   "n_images": x[0]["n_images"] if x else None, "n_patients": x[0]["n_patients"] if x else None,
                   "best_case_width_compared": bw.get(f"*|{t}|{m}"),
                   "single_patient_stratum": bool(x) and min(r["n_patients"][1] for r in x) <= 1}
    return {"R": R, "rows": rows, "note": "descriptive, no rule: naive conclusions in strata the support rule "
                                         "calls not estimable, beside the no-tone-effect null"}


def h2(agg: dict) -> dict:
    sup = agg["rq1"]["supported_endpoints"]
    rq2 = agg["rq2"]["endpoints"]
    if not sup:
        return {"verdict": "NOT EVALUABLE", "quantities": {}, "supported_endpoints": []}
    undefined = [e for e in sup if rq2[e]["ci_lo"] is None]
    q = {e: (rq2[e]["ci_lo"], rq2[e]["ci_hi"]) for e in sup if e not in undefined}
    if any(lo >= K.SEED_SHARE_MAX for lo, hi in q.values()):
        v = "REFUTED"
    elif not undefined and all(hi < K.SEED_SHARE_MAX for lo, hi in q.values()):
        v = "CONFIRMED"
    else:
        v = "INCONCLUSIVE"
    return {"verdict": v, "quantities": {e: {"ci_lo": lo, "ci_hi": hi, "seed_patient_ratio": rq2[e]["seed_patient_ratio"]}
                                         for e, (lo, hi) in q.items()},
            "undefined_ratio_endpoints": undefined, "r_star": K.SEED_SHARE_MAX}


def rq1_table(agg: dict) -> dict:
    """RQ1, descriptive since revision 02 (D-007): no verdict. Every endpoint's n, W_e and support flag;
    n_required beside it as a planning quantity (never a finding)."""
    W, n = agg["rq1"]["sim_width"], agg["rq1"]["n_patients"]
    vals = agg["rq1"].get("endpoint_value_per_rep", {})
    return {"rows": {e: {"n_patients": n[e], "sim_width": W[e], "supported": W[e] < K.DECISION_WIDTH,
                         "endpoint_value_per_rep": vals.get(e)} for e in W},
            "w": K.DECISION_WIDTH, "n_required": agg["rq1"]["n_required"]["n"]}


RULES = {"H1": h1, "H2": h2}


# ---- revision 06 (D-024/D-025) -----------------------------------------------------------------------------------
def _h1s_branch(D: dict, S: dict, N: dict, R: int) -> tuple[str, list, bool]:
    """H1s's branch order (revision 05): NOT EVALUABLE (no S >= m_D, or some N > ceiling) -> REFUTED -> CONFIRMED ->
    INCONCLUSIVE. Shared by the decisional H1 of revision 06 and its non-decisional readings."""
    mD, agree = _counts(R)
    testable = [c for c in D if S[c] >= mD]
    null_ok = all(N[c] <= agree for c in D)
    if not testable or not null_ok:
        return "NOT EVALUABLE", testable, null_ok
    return _branch(D, R), testable, null_ok


def h1_r06(agg: dict) -> dict:
    """Revision 06 H1 per cell: revision 05's H1s on the family-size-rule block agg['r06'] (restricted level
    1 - ALPHA/k, k = comparisons with both endpoints supported), on the source's declared decisional set."""
    if "r06" not in agg:
        raise ValueError("aggregate carries no r06 block (revision 06 aggregation required)")
    b = agg["r06"]; R = agg["n_repetitions"]; dec = b["decisional_comparisons"]
    D = {c: b["rq3_supported"]["disagree_supported"][c] for c in dec}
    S = {c: b["rq3_supported"]["supported_repetitions"][c] for c in dec}
    N = {c: b["rq3_null_multi"]["disagree_supported_mean"][c] for c in dec}
    v, testable, null_ok = _h1s_branch(D, S, N, R)
    mD, agree = _counts(R)
    return {"verdict": v, "R": R, "m_D": mD, "agree_ceiling": agree, "source": b.get("source"),
            "family_size": b["family_size"], "restricted_level": b["restricted_level"], "decisional_comparisons": dec,
            "quantities": {"disagree_supported": D, "supported_repetitions": S, "null_mean_disagree_supported": N},
            "testable_comparisons": testable, "null_condition_holds": null_ok,
            "max_D_supported": max(D.values()), "max_null_mean": max(N.values()),
            "why_not_evaluable": (None if v != "NOT EVALUABLE" else
                                  ("no decisional comparison supported in >= m_D repetitions" if not testable else
                                   "the 20-permutation null's mean supported disagreement exceeds the ceiling"))}


def r06_readings(agg: dict) -> dict:
    """Revision 06 declared readings (non-decisional): the H1s rule read on arm CC and arm BC (each with its own
    20-permutation null), on the declared family (revision 05's block at 1 - ALPHA/|C|), and per training seed
    (each seed's own supported set and family; the cell's null N). Reported beside H1, never a verdict."""
    b = agg["r06"]; R = agg["n_repetitions"]; dec = b["decisional_comparisons"]
    out = {}
    for a, x in b["arms"].items():
        D = {c: x["disagree_supported"][c] for c in dec}
        S = {c: x["estimable_repetitions"][c] for c in dec}
        N = {c: x["null_disagree_supported_mean"][c] for c in dec}
        out[f"arm_{a}"] = {"branch": _h1s_branch(D, S, N, R)[0], "disagree_supported": D, "estimable_repetitions": S,
                           "null_mean": N}
    out["declared_family"] = {"branch": h1_supported(agg)["verdict"],
                              "restricted_level": agg["rq3"]["restricted_level"]}
    N6 = {c: b["rq3_null_multi"]["disagree_supported_mean"][c] for c in dec}
    seed_br = [_h1s_branch({c: s["disagree_supported"][c] for c in dec},
                           {c: s["supported_repetitions"][c] for c in dec}, N6, R)[0] for s in b["per_seed"]]
    main = h1_r06(agg)["verdict"]
    out["per_seed"] = {"branches": seed_br, "share_equal_to_consensus": sum(x == main for x in seed_br) / len(seed_br),
                       "consensus_branch": main}
    return out
