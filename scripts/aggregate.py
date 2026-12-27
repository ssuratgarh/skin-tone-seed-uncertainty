"""THE aggregation entry point the decision rules run through (pilot and campaign alike).

    python scripts/aggregate.py --runs <run dirs> --out agg.json [--nested-rep 9650 --nested 200 200]
        [--patient-boot 2000 --two-stage 1000 --image-boot 2000]

Per repetition r (its out-of-fold outputs): cells, endpoints and Clopper-Pearson widths from the
consensus (seed-averaged) outputs; RQ2 seed / patient half-widths from the single-seed outputs; RQ3
naive and restricted conclusions from the consensus outputs. Across repetitions: sim_width = median_r,
supported_endpoints = {e : sim_width < w}, seed_patient_ratio = mean_r, disagree = sum_r. Every key is
the notation's code name. Non-decisional outputs are labelled as such.
Revision 03 (D-009): rq3.decisional_comparisons (the 8 H1 decides on, checked against the label rule) and
rq3.descriptive_comparisons (the 12 of the descriptive table); rq3_null = the same RQ3 block on a
no-tone-effect null (within-class permutation of the outputs), non-decisional.
"""
from __future__ import annotations

import argparse, glob, json, math, sys, time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from tsf import analysis as A, constants as K, data   # noqa: E402

EP = lambda h, t, m: f"{h}|{t}|{m}"


def endpoint_list():
    return [(h, ti, t, m) for h in K.HEADS for ti, t in enumerate(K.TONES) for m in K.MEASURES]


def rq3_block(per_rep, comps, t0, t0i, sup, lvlR, n_pb, n_ib):
    """RQ3 per repetition: naive (image units, every type with >= 1 image of the class, pointwise 95 %
    within-stratum image bootstrap) vs restricted (patient x class cells, both endpoints in `sup`, level
    lvlR = 1 - ALPHA/|C|, within-stratum patient bootstrap; otherwise not estimable = 0) conclusions on the
    consensus outputs; D_c = sum over repetitions of 1[naive != restricted]. per_rep items carry seed, _C
    (analysis.Cells), _Pbar_c (heads x cells) and _Pbar_img (heads x images). Tested by
    tests/test_aggregate_rq3.py (OB-30)."""
    Dsum = {EP(*c): 0 for c in comps}
    detail = {EP(*c): [] for c in comps}
    for r in per_rep:
        C = r["_C"]
        for ci, (h, t, m) in enumerate(comps):
            hi, ti = K.HEADS.index(h), K.TONES.index(t)
            # restricted: patient cells, supported comparisons only, simultaneous patient-cluster interval
            a0, a1 = C.members(t0i, m), C.members(ti, m)
            c0 = A.correct(r["_Pbar_c"][hi, a0], m).astype(float); c1 = A.correct(r["_Pbar_c"][hi, a1], m).astype(float)
            supported = EP(h, t0, m) in sup and EP(h, t, m) in sup
            if supported:
                lo, up = A.gap_interval_cells(c0, c1, r["seed"], lvlR, n_pb, "restricted", ci)
                kR, gR = A.conclusion(lo, up), float(c0.mean() - c1.mean())
            else:
                lo = up = None; kR = 0; gR = float(c0.mean() - c1.mean()) if len(c0) and len(c1) else None
            # naive: images, every released type with >= 1 image of the class, pointwise image bootstrap
            i0, i1 = C.image_members(t0i, m), C.image_members(ti, m)
            d0 = A.correct(r["_Pbar_img"][hi, i0], m).astype(float); d1 = A.correct(r["_Pbar_img"][hi, i1], m).astype(float)
            variants = {}
            if len(d1) and len(d0):
                nlo, nup = A.gap_interval_cells(d0, d1, r["seed"], 0.95, n_ib, "image", ci)
                kN, gN = A.conclusion(nlo, nup), float(d0.mean() - d1.mean())
                # one ingredient at a time (non-decisional): interval only / strata only / unit only
                slo, sup_ = A.gap_interval_cells(d0, d1, r["seed"], lvlR, n_ib, "image", ci)
                variants["interval_only"] = A.conclusion(slo, sup_)
                variants["strata_only"] = kN if supported else 0
            else:
                nlo = nup = None; kN = 0; gN = None
                variants["interval_only"] = 0; variants["strata_only"] = 0
            if len(c0) and len(c1):
                ulo, uup = A.gap_interval_cells(c0, c1, r["seed"], 0.95, n_pb, "patient", ci)
                variants["unit_only"] = A.conclusion(ulo, uup)
            else:
                variants["unit_only"] = 0
            d = int(kN != kR)
            Dsum[EP(h, t, m)] += d
            detail[EP(h, t, m)].append({"rep": r["seed"], "tone_gap_naive": gN, "naive_ci": [nlo, nup], "conclusion_naive": kN,
                                        "tone_gap_restricted": gR, "restricted_ci": [lo, up], "conclusion_restricted": kR,
                                        "restricted_estimable": supported, "disagree": d,
                                        "n_images": [len(d0), len(d1)], "n_patients": [len(c0), len(c1)],
                                        "single_ingredient_conclusions": variants,
                                        "kind": None if not d else ("unsupported comparison" if not supported else "supported comparison")})
    return Dsum, detail


def best_case_width(n: int, level: float) -> float:
    """narrowest exact width any output can give a stratum of n patient cells (k = 0 or k = n); n = 0 -> 1."""
    return min(A.cp_width(0, n, level), A.cp_width(n, n, level)) if n else 1.0


def decisional_split(C, comps, t0, level, source=None):
    """Revision 03 (D-009): H1's decisional comparisons are those whose restricted conclusion the data can
    move -- both strata (reference and compared) can reach a simultaneous width below w for SOME output.
    Declared by name in constants (DECISIONAL_TONES against DECISIONAL_REFERENCE); this label rule must
    reproduce the declared set, else the aggregation refuses (labels, not outputs, define the set).
    Revision 06: `source` selects the declared set per source (constants.DECISIONAL_BY_SOURCE)."""
    bw = {EP("*", t, m): best_case_width(len(C.members(K.TONES.index(t), m)), level)
          for t in K.RELEASED_TONES for m in K.MEASURES}
    from_labels = [EP(h, t, m) for h, t, m in comps
                   if bw[EP("*", t, m)] < K.DECISION_WIDTH and bw[EP("*", t0, m)] < K.DECISION_WIDTH]
    tones, meas = K.DECISIONAL_BY_SOURCE[source] if source else (K.DECISIONAL_TONES, K.MEASURES)
    declared = [EP(h, t, m) for h, t, m in comps if t0 == K.DECISIONAL_REFERENCE and t in tones and m in meas]
    if sorted(from_labels) != sorted(declared):
        raise SystemExit(f"decisional set from labels {sorted(from_labels)} != declared {sorted(declared)} (t0 = {t0})")
    return declared, [EP(*c) for c in comps if EP(*c) not in declared], bw


def null_permute_multi(P: np.ndarray, y: np.ndarray, seed: int, p: int) -> np.ndarray:
    """Revision 05 (D-015): permutation p (1..N_NULL_PERMS) of the no-tone-effect null, rng =
    default_rng([repetition seed, NULL_PERM_STREAM, p]); otherwise exactly null_permute's construction."""
    rng = np.random.default_rng([int(seed), K.NULL_PERM_STREAM, int(p)])
    Pn = P.copy()
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        Pn[:, :, idx] = P[:, :, rng.permutation(idx)]
    return Pn


def supported_disagree(detail: dict, comps) -> tuple[dict, dict]:
    """Revision 05: per comparison, D^sup = repetitions that disagree AND whose restricted side is estimable (a
    supported comparison), and S = repetitions whose restricted side is estimable."""
    Dsup = {c: int(sum(1 for r in detail[c] if r["disagree"] and r["restricted_estimable"])) for c in comps}
    S = {c: int(sum(1 for r in detail[c] if r["restricted_estimable"])) for c in comps}
    return Dsup, S


def null_permute(P: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """No-tone-effect null (revision 03, D-009; the scout of D-008): the out-of-fold image probabilities
    (seeds x heads x images) permuted among images of the same class, one permutation per repetition shared
    by every seed and head, rng = default_rng(repetition seed). Keeps each class's outputs as a multiset
    (so class accuracy), removes any association with tone. Non-decisional calibration only."""
    rng = np.random.default_rng(int(seed))
    Pn = P.copy()
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        Pn[:, :, idx] = P[:, :, rng.permutation(idx)]
    return Pn


def _patient_cells(r) -> dict:
    """{(head, tone, measure): 0/1 correctness of the stratum's patient cells} for one repetition item."""
    C, out = r["_C"], {}
    for hi, h in enumerate(K.HEADS):
        for ti, t in enumerate(K.TONES):
            if t == "NA":
                continue
            for m in K.MEASURES:
                out[(h, t, m)] = A.correct(r["_Pbar_c"][hi, C.members(ti, m)], m).astype(float)
    return out


def arms_block(items, naive_detail, comps, t0, n_pb) -> dict:
    """Revision 06 declared readings CC and BC (experiment-design.md §Revision 06): per arm, per comparison and
    repetition, the arm's conclusion on the patient cells of the consensus outputs (None = not estimable), whether
    it disagrees with the naive conclusion of the same repetition, and the counts D^A (disagree, arm estimable) and
    S^A (arm estimable). Non-decisional."""
    out = {a: {"per_rep": {EP(*c): [] for c in comps}} for a in ("cc", "bc")}
    for k, r in enumerate(items):
        cells = _patient_cells(r)
        kcc = A.cc_conclusions(cells, comps, t0, r["seed"], n_pb, 0.95, K.CC_MIN_PATIENTS)
        for ci, (h, t, m) in enumerate(comps):
            c, kN = EP(h, t, m), naive_detail[EP(h, t, m)][k]["conclusion_naive"]
            c0, c1 = cells[(h, t0, m)], cells[(h, t, m)]
            if len(c0) and len(c1):
                g = A.gap_draws_cells(c0, c1, r["seed"], n_pb, "restricted", ci)
                kbc = A.conclusion(*A.bc_interval(g, float(c0.mean() - c1.mean())))
            else:
                kbc = None
            for a, kA in (("cc", kcc[c]), ("bc", kbc)):
                out[a]["per_rep"][c].append({"rep": r["seed"], "conclusion": kA, "estimable": kA is not None,
                                             "disagree": int(kN != (kA or 0))})
    for a in out:
        pr = out[a]["per_rep"]
        out[a]["disagree_supported"] = {c: int(sum(1 for x in v if x["disagree"] and x["estimable"])) for c, v in pr.items()}
        out[a]["estimable_repetitions"] = {c: int(sum(1 for x in v if x["estimable"])) for c, v in pr.items()}
    return out


def r06_blocks(reps, per_rep, comps, t0, t0i, sup, dec, E, level1, n_pb, n_ib) -> dict:
    """Revision 06 (D-024/D-025): restricted level by the family-size rule (k = comparisons with both endpoints in
    supported_endpoints; level 1 - ALPHA/k), the H1s quantities at that level with their 20-permutation null, the
    declared CC/BC arms with their own nulls, and the per-seed reading. The declared-family reading is the revision-05
    block (rq3, rq3_supported, rq3_null_multi at 1 - ALPHA/|C|) computed beside it."""
    fam = [EP(*c) for c in comps if EP(c[0], t0, c[2]) in sup and EP(*c) in sup]
    k = len(fam)
    lvl = 1 - K.ALPHA / max(k, 1)
    D6, det6 = rq3_block(per_rep, comps, t0, t0i, sup, lvl, n_pb, n_ib)
    Dsup6, S6 = supported_disagree(det6, [EP(*c) for c in comps])
    arms = arms_block(per_rep, det6, comps, t0, n_pb)
    nullD = {c: [] for c in dec}
    nullA = {a: {c: [] for c in dec} for a in arms}
    for pp in range(1, K.N_NULL_PERMS + 1):
        nr = []
        for (s, P, y), r in zip(reps, per_rep):
            Pbar_n = null_permute_multi(P, y, s, pp).mean(0)
            nr.append({"seed": s, "_C": r["_C"], "_Pbar_img": Pbar_n, "_Pbar_c": r["_C"].probs(Pbar_n)})
        _, det_p = rq3_block(nr, comps, t0, t0i, sup, lvl, n_pb, n_ib)
        Dsup_p, _ = supported_disagree(det_p, dec)
        arms_p = arms_block(nr, det_p, comps, t0, n_pb)
        for c in dec:
            nullD[c].append(Dsup_p[c])
            for a in arms:
                nullA[a][c].append(arms_p[a]["disagree_supported"][c])
    for a in arms:
        arms[a]["null_disagree_supported_per_perm"] = nullA[a]
        arms[a]["null_disagree_supported_mean"] = {c: float(np.mean(v)) for c, v in nullA[a].items()}
        arms[a]["per_rep"] = {c: v for c, v in arms[a]["per_rep"].items()}
    # per seed: each training seed's outputs alone, its own supported set and family size; no null per seed
    S_n = reps[0][1].shape[0]
    per_seed = []
    for si in range(S_n):
        items, wmed = [], {}
        for (s, P, y), r in zip(reps, per_rep):
            Pi = P[si]
            items.append({"seed": s, "_C": r["_C"], "_Pbar_img": Pi, "_Pbar_c": r["_C"].probs(Pi)})
        for (h, ti, t, m) in E:
            ws = []
            for it in items:
                hi = K.HEADS.index(h); idx = it["_C"].members(ti, m)
                kk = int(A.correct(it["_Pbar_c"][hi, idx], m).sum())
                ws.append(A.cp_width(kk, len(idx), level1))
            wmed[EP(h, t, m)] = float(np.median(ws))
        sup_s = [e for e, wv in wmed.items() if wv < K.DECISION_WIDTH]
        k_s = len([1 for c in comps if EP(c[0], t0, c[2]) in sup_s and EP(*c) in sup_s])
        _, det_s = rq3_block(items, comps, t0, t0i, sup_s, 1 - K.ALPHA / max(k_s, 1), n_pb, n_ib)
        Dsup_s, S_s = supported_disagree(det_s, dec)
        per_seed.append({"train_seed_index": si, "family_size": k_s, "n_supported_endpoints": len(sup_s),
                         "disagree_supported": Dsup_s, "supported_repetitions": S_s})
    return {"family_size": k, "family": fam, "restricted_level": lvl, "decisional_comparisons": dec,
            "rq3": {"disagree": D6, "per_rep": det6},
            "rq3_supported": {"disagree_supported": Dsup6, "supported_repetitions": S6},
            "rq3_null_multi": {"n_perms": K.N_NULL_PERMS, "stream": K.NULL_PERM_STREAM,
                               "disagree_supported_per_perm": nullD,
                               "disagree_supported_mean": {c: float(np.mean(v)) for c, v in nullD.items()}},
            "arms": arms, "per_seed": per_seed,
            "note": "revision 06: H1 reads rq3_supported / rq3_null_multi of this block (family-size rule); the "
                    "top-level rq3* blocks are the declared-family reading; arms and per_seed are non-decisional"}


def aggregate(run_dirs, nested_rep=None, nested=(200, 200), n_pb=K.N_PATIENT_BOOT, n_ts=K.N_TWO_STAGE_BOOT,
              n_ib=K.N_IMAGE_BOOT, force_r06=False) -> dict:
    t_start = time.time()
    runs = [json.loads((Path(d) / "run.json").read_text()) for d in run_dirs]
    sha = runs[0]["table_sha256"]
    if any(r["table_sha256"] != sha for r in runs):
        raise SystemExit("runs disagree on the descriptor table")
    T = data.load(runs[0]["config"]["table_dir"], sha)
    rev6 = force_r06 or max(int(r["revision"]) for r in runs) >= 6
    source = runs[0]["config"].get("cell", "pad-resnet").split("-")[0] if rev6 else None
    reps = []
    for d in run_dirs:
        z = np.load(Path(d) / "outputs.npz")
        for k in z.files:
            if k.endswith("|P"):
                s = int(k.split("|")[0]); reps.append((s, z[k], z[f"{s}|y"]))
    reps.sort(key=lambda x: x[0])
    R = len(reps)
    E = endpoint_list()
    level1 = 1 - K.ALPHA / len(E)
    cells0 = A.Cells(T, reps[0][2])
    # reference stratum t0: the type I-VI stratum with the most positive patients, from labels
    npos = {t: len(cells0.members(ti, "Se")) for ti, t in enumerate(K.TONES) if t != "NA"}
    t0 = max(npos, key=lambda t: (npos[t], -K.TONES.index(t)))
    t0i = K.TONES.index(t0)
    per_rep = []
    for (s, P, y) in reps:
        C = A.Cells(T, y)
        S, H, n = P.shape
        Pc = C.probs(P.reshape(S * H, n)).reshape(S, H, -1)
        Pbar_img = P.mean(0)
        Pbar_c = C.probs(Pbar_img)
        rr = {"seed": s, "conflict_cells": C.conflicts, "endpoints": {}}
        for (h, ti, t, m) in E:
            hi = K.HEADS.index(h)
            idx = C.members(ti, m)
            k = int(A.correct(Pbar_c[hi, idx], m).sum()); nn = len(idx)
            rr["endpoints"][EP(h, t, m)] = {"n": nn, "k": k, "theta": k / nn if nn else None,
                                             "width": A.cp_width(k, nn, level1),
                                             "theta_per_seed": (A.correct(Pc[:, hi, idx], m).mean(1).tolist() if nn else None)}
        rr["_P"], rr["_Pc"], rr["_Pbar_img"], rr["_Pbar_c"], rr["_C"] = P, Pc, Pbar_img, Pbar_c, C
        per_rep.append(rr)
    # RQ1
    W = {EP(h, t, m): float(np.median([r["endpoints"][EP(h, t, m)]["width"] for r in per_rep])) for (h, ti, t, m) in E}
    n_e = {e: per_rep[0]["endpoints"][e]["n"] for e in W}
    sup = [e for e in W if W[e] < K.DECISION_WIDTH]
    agg = {"revision": sorted({r["revision"] for r in runs}), "table_sha256": sha, "runs": [r["run_id"] for r in runs],
           "n_repetitions": R, "repetition_seeds": [r[0] for r in reps], "train_seeds": runs[0]["train_seeds"],
           "reference_tone": t0, "n_pos_patients_by_tone": npos,
           "rq1": {"sim_width": W, "n_patients": n_e, "supported_endpoints": sup, "level": level1,
                   "width_per_rep": {e: [r["endpoints"][e]["width"] for r in per_rep] for e in W},
                   "endpoint_value_per_rep": {e: [r["endpoints"][e]["theta"] for r in per_rep] for e in W},
                   "n_required": {"w": K.DECISION_WIDTH, "n": A.n_required(K.DECISION_WIDTH, level1),
                                  "note": "planning quantity, never a finding (OB-07)"},
                   "conflict_cells_per_rep": [r["conflict_cells"] for r in per_rep]}}
    # RQ2
    rq2 = {}
    for e in sup:
        h, t, m = e.split("|"); hi, ti = K.HEADS.index(h), K.TONES.index(t)
        ratios, draws, hs, hp = [], [], [], []
        for r in per_rep:
            idx = r["_C"].members(ti, m)
            I = A.correct(r["_Pc"][:, hi, idx], m).T.astype(np.float64)
            o = A.rq2_endpoint(I, r["seed"], n_pb, n_ts)
            hs.append(o["h_seed"]); hp.append(o["h_pat"])
            ratios.append(o["h_seed"] / o["h_pat"] if o["h_pat"] > 0 else np.nan)
            draws.append(o["h_seed_draws"] / o["h_pat"] if o["h_pat"] > 0 else np.full(n_ts, np.nan))
        rho = float(np.mean(ratios)); D = np.mean(np.vstack(draws), axis=0)
        a = K.ALPHA / len(sup)
        if np.all(np.isfinite(D)):
            lo, hi_ = float(np.quantile(D, a / 2)), float(np.quantile(D, 1 - a / 2))
            alt = {"basic": [2 * rho - hi_, 2 * rho - lo], "one_sided_each_at_alpha_over_E": [float(np.quantile(D, a)), float(np.quantile(D, 1 - a))]}
        else:
            lo = hi_ = None; alt = None
        theta_reps = [r["endpoints"][e]["theta"] for r in per_rep]
        rq2[e] = {"seed_patient_ratio": rho, "ci_lo": lo, "ci_hi": hi_, "level": 1 - a, "alt_readings": alt,
                  "seed_half_width": hs, "patient_half_width": hp, "ratio_per_rep": ratios,
                  "partition_sd_of_endpoint_value": float(np.std(theta_reps, ddof=1)) if R > 1 else None}
    agg["rq2"] = {"endpoints": rq2, "n_patient_boot": n_pb, "n_two_stage_boot": n_ts}
    if nested_rep is not None and sup:
        nr = [r for r in per_rep if r["seed"] == nested_rep][0]
        chk = {}
        for e in sup:
            h, t, m = e.split("|"); hi, ti = K.HEADS.index(h), K.TONES.index(t)
            I = A.correct(nr["_Pc"][:, hi, nr["_C"].members(ti, m)], m).T.astype(np.float64)
            nest = A.rq2_nested(I, nested_rep, nested[0], nested[1])
            held = rq2[e]
            r_idx = [r["seed"] for r in per_rep].index(nested_rep)
            o = A.rq2_endpoint(I, nested_rep, n_pb, nested[0])
            held_draws = o["h_seed_draws"] / o["h_pat"]
            q = lambda x: [float(np.nanquantile(x, 0.025)), float(np.nanquantile(x, 0.975))]
            chk[e] = {"held_95": q(held_draws), "nested_95": q(nest), "ratio_point": held["ratio_per_rep"][r_idx],
                      "width_held": float(np.subtract(*q(held_draws)[::-1])), "width_nested": float(np.subtract(*q(nest)[::-1]))}
        agg["rq2"]["nested_check"] = {"repetition": nested_rep, "outer": nested[0], "inner": nested[1], "endpoints": chk,
                                      "note": "A-S3: interval of rho_e from one repetition, h_pat held vs recomputed per draw (non-decisional)"}
    # RQ3
    comps = [(h, t, m) for h in K.HEADS for t in K.RELEASED_TONES if t != t0 for m in K.MEASURES]
    lvlR = 1 - K.ALPHA / len(comps)
    Dsum, detail = rq3_block(per_rep, comps, t0, t0i, sup, lvlR, n_pb, n_ib)
    decisional, descriptive, bw = decisional_split(cells0, comps, t0, level1, source)
    agg["rq3"] = {"comparisons": [EP(*c) for c in comps], "disagree": Dsum, "per_rep": detail,
                  "restricted_level": lvlR, "naive_level": 0.95,
                  # revision 03 (D-009): H1 decides on these 8; the other 12 are the descriptive table
                  "decisional_comparisons": decisional, "descriptive_comparisons": descriptive,
                  "best_case_width_by_stratum": bw,
                  "decisional_rule": "both strata's best-case simultaneous width (level 1 - 0.05/28) < w; must equal "
                                     "types I and III against II (constants.DECISIONAL_TONES)"}
    # no-tone-effect null (revision 03, D-009): same rq3_block on within-class-permuted outputs, the observed
    # supported_endpoints held; calibrates the descriptive table and checks that H1's REFUTED branch is reachable
    null_reps = []
    for (s, P, y), r in zip(reps, per_rep):
        Pbar_n = null_permute(P, y, s).mean(0)
        null_reps.append({"seed": s, "_C": r["_C"], "_Pbar_img": Pbar_n, "_Pbar_c": r["_C"].probs(Pbar_n)})
    Dn, detn = rq3_block(null_reps, comps, t0, t0i, sup, lvlR, n_pb, n_ib)
    agg["rq3_null"] = {"disagree": Dn,
                       "per_rep": {c: [{k: x[k] for k in ("rep", "conclusion_naive", "conclusion_restricted", "disagree",
                                                          "tone_gap_naive", "naive_ci", "restricted_estimable")} for x in v]
                                   for c, v in detn.items()},
                       "note": "non-decisional: out-of-fold probabilities permuted within class (one permutation per "
                               "repetition, rng seed = repetition seed, shared by seeds and heads); supported_endpoints "
                               "held at the observed set"}
    # revision 05 (D-015): supported-only disagreement and its 20-permutation null (H1 per cell, evaluability)
    dec_c = agg["rq3"]["decisional_comparisons"]
    Dsup, Ssup = supported_disagree(detail, [EP(*c) for c in comps])
    multi = {c: [] for c in dec_c}
    multi_all = {c: [] for c in dec_c}
    for pp in range(1, K.N_NULL_PERMS + 1):
        nr = []
        for (s, P, y), r in zip(reps, per_rep):
            Pbar_n = null_permute_multi(P, y, s, pp).mean(0)
            nr.append({"seed": s, "_C": r["_C"], "_Pbar_img": Pbar_n, "_Pbar_c": r["_C"].probs(Pbar_n)})
        Dn_p, det_p = rq3_block(nr, comps, t0, t0i, sup, lvlR, n_pb, n_ib)
        Dsup_p, _ = supported_disagree(det_p, dec_c)
        for c in dec_c:
            multi[c].append(Dsup_p[c]); multi_all[c].append(int(Dn_p[c]))
    agg["rq3_supported"] = {"disagree_supported": Dsup, "supported_repetitions": Ssup,
                            "note": "revision 05: D^sup counts repetitions that disagree with the restricted side estimable"}
    agg["rq3_null_multi"] = {"n_perms": K.N_NULL_PERMS, "stream": K.NULL_PERM_STREAM,
                             "disagree_supported_per_perm": multi,
                             "disagree_supported_mean": {c: float(np.mean(v)) for c, v in multi.items()},
                             "disagree_all_per_perm": multi_all,
                             "disagree_all_mean": {c: float(np.mean(v)) for c, v in multi_all.items()},
                             "note": "non-decisional calibration feeding the revision-05 evaluability condition; "
                                     "rng = default_rng([repetition seed, 2, p]), p = 1..20; supported_endpoints held"}
    if rev6:
        agg["r06"] = r06_blocks(reps, per_rep, comps, t0, t0i, sup, dec_c, E, level1, n_pb, n_ib)
        agg["r06"]["source"] = source
    # missing-tone worst-case ranges (non-decisional), consensus outputs, per repetition
    mt = {}
    for (h, ti, t, m) in E:
        if t == "NA":
            continue
        rows = []
        for r in per_rep:
            C = r["_C"]; hi = K.HEADS.index(h)
            k = int(A.correct(r["_Pbar_c"][hi, C.members(ti, m)], m).sum()); nn = len(C.members(ti, m))
            na = A.correct(r["_Pbar_c"][hi, C.members(6, m)], m)
            c_na, e_na = int(na.sum()), int(len(na) - na.sum())
            rows.append([k / (nn + e_na) if nn + e_na else None, (k + c_na) / (nn + c_na) if nn + c_na else None])
        mt[EP(h, t, m)] = rows
    agg["missing_tone_ranges"] = {"per_rep": mt, "note": "non-decisional sensitivity scenarios"}
    agg["seed_spread"] = {e: {"sd_per_rep": [float(np.std(r["endpoints"][e]["theta_per_seed"], ddof=1)) if r["endpoints"][e]["theta_per_seed"] else None
                                               for r in per_rep],
                              "share_seed_values_at_bound": float(np.mean([v in (0.0, 1.0) for r in per_rep for v in (r["endpoints"][e]["theta_per_seed"] or [])]))
                              if per_rep[0]["endpoints"][e]["n"] else None}
                          for e in W}
    agg["cost"] = {"core_h": sum(r["wall_time_s"] * r["cores"] for r in runs) / 3600,
                   "commits": sorted({f"{r['commit'][:10]}{'-dirty' if r['dirty'] else ''}" for r in runs}),
                   "executors": sorted({r["executor"] for r in runs}), "aggregate_wall_s": time.time() - t_start}
    return agg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nested-rep", type=int)
    ap.add_argument("--nested", type=int, nargs=2, default=[200, 200])
    ap.add_argument("--patient-boot", type=int, default=K.N_PATIENT_BOOT)
    ap.add_argument("--two-stage", type=int, default=K.N_TWO_STAGE_BOOT)
    ap.add_argument("--image-boot", type=int, default=K.N_IMAGE_BOOT)
    ap.add_argument("--r06", action="store_true",
                    help="NON-decisional dry runs only: add revision 06's blocks to an aggregate of earlier-revision runs")
    a = ap.parse_args(argv)
    dirs = sorted({p for x in a.runs for p in glob.glob(x)})
    agg = aggregate(dirs, a.nested_rep, tuple(a.nested), a.patient_boot, a.two_stage, a.image_boot, a.r06)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(agg, indent=1, default=float) + "\n")
    print(f"aggregate -> {a.out}: {agg['n_repetitions']} repetitions; supported {len(agg['rq1']['supported_endpoints'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
