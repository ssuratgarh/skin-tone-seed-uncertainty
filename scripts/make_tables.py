"""LaTeX tables for the manuscript, every number read from ../results/results-index.json (never typed).

    python scripts/make_tables.py --index ../results/results-index.json --out ../../P4-draft/tables

tab-h1-cells.tex       H1: decisional D_c (and the null's D0_c) per cell, the per-cell branch and evaluability
tab-h2-cells.tex       H2: supported endpoints per cell, range of the seed/patient ratio, largest lower bound, branch
tab-estimability.tex   RQ1: patients and best-case simultaneous width per source x tone x measure
tab-ingredients.tex    which single ingredient removes the naive conclusion, decisional disagreements per cell
Cells: PAD-R18 (revision 03) and, when indexed, the revision-04 cells.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

CELLS = [("", "PAD $\\times$ R18"), ("r04/pad-monet:", "PAD $\\times$ MONET"),
         ("r04/hiba-resnet:", "HIBA $\\times$ R18"), ("r04/hiba-monet:", "HIBA $\\times$ MONET")]
DEC = ["ERM|I|Se", "ERM|I|Sp", "ERM|III|Se", "ERM|III|Sp", "GRL|I|Se", "GRL|I|Sp", "GRL|III|Se", "GRL|III|Sp"]
TONES = ["I", "II", "III", "IV", "V", "VI"]


def lab(c):
    h, t, m = c.split("|")
    return f"{h} {t}/{m}"


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--index", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = json.loads(Path(a.index).read_text())
    V = {r["artifact"]: r["value"] for r in idx["rows"]}
    jp = Path(a.index).parent / "r04" / "joint.json"          # branch labels (strings) of the revision-04 cells
    J = json.loads(jp.read_text()) if jp.is_file() else {}
    jv = {c: {"H1": J["H1_by_cell"][c], "H2": J["H2_by_cell"][c]} for c in J.get("cells", [])}
    cells = [(p, n) for p, n in CELLS if p == "" or f"{p}verdicts:H1.R" in V]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def g(p, key):
        return V.get(f"{p}{key}")

    # --- H1: revision-05 quantities per cell (D^sup, S, null mean N), revision 03's stamped D beside its cell
    L = ["\\begin{tabular}{l" + "rrr" * len(cells) + "}", "\\toprule",
         "comparison & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in cells) + " \\\\",
         " & " + " & ".join(("$D_c$ & $S_c$ & $D^0_c$" if p == "" else "$D^{sup}_c$ & $S_c$ & $N_c$") for p, _ in cells) + " \\\\", "\\midrule"]
    for c in DEC:
        vals = []
        for p, _ in cells:
            if p == "":      # revision 03's cell: its stamped quantities (every disagreement D_c, one-permutation null D0_c)
                d = g(p, f"verdicts:H1.quantities.disagree.{c}"); sr = g(p, f"aggregate:rq3_supported.supported_repetitions.{c}")
                d0 = g(p, f"verdicts:H1_null.quantities.disagree_null.{c}")
                vals += [str(int(d)), str(int(sr)), str(int(d0))]
                continue
            d = g(p, f"aggregate:rq3_supported.disagree_supported.{c}")
            sr = g(p, f"aggregate:rq3_supported.supported_repetitions.{c}")
            nm = g(p, f"aggregate:rq3_null_multi.disagree_supported_mean.{c}")
            vals += [str(int(d)) if d is not None else "--", str(int(sr)) if sr is not None else "--", f"{nm:.2f}" if nm is not None else "--"]
        L.append(f"{lab(c)} & " + " & ".join(vals) + " \\\\")
    L.append("\\midrule")
    br = []
    for p, _ in cells:
        if p == "":
            br.append(f"\\multicolumn{{3}}{{c}}{{{idx['verdicts']['H1']} (first design)}}")
        else:
            cell = p.split("/")[1].rstrip(":")
            br.append(f"\\multicolumn{{3}}{{c}}{{{jv.get(cell, {}).get('H1', '--')}}}")
    L += ["H1 branch & " + " & ".join(br) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    # tab-h1-cells is not printed (the paper prints tab-h1-r03 and tab-h1-r05 instead): not written (improve-tables 2026-12-19)

    # --- H1 split by rule (readability): the first design's cell, with the non-decisional family-size reading (OB-34)
    flp = Path(a.index).parent / "family-levels" / "pad-resnet.json"   # branch labels (strings) of the family-size reading
    FL = json.loads(flp.read_text()) if flp.is_file() else {}
    lv = sorted({k.split(".levels.")[1].split(".")[0] for k in V if k.startswith("family-levels:pad-resnet.levels.")})
    lv = [x for x in ("declared_20", "decisional_8") if x in lv] + [x for x in lv if x.startswith("computable_")]
    head = {"declared_20": "$1-\\alpha/20$", "decisional_8": "$1-\\alpha/8$"}
    L = ["\\begin{tabular}{lrrr" + "r" * (len(lv) - 1) + "}", "\\toprule",
         "comparison & $D_c$ & $D^0_c$ & $S_c$ & " + " & ".join(
             head.get(x, f"$1-\\alpha/{x.split('_')[1]}$") for x in lv[1:]) + " \\\\",
         "\\midrule"]
    for c in DEC:
        d = g("", f"verdicts:H1.quantities.disagree.{c}"); d0 = g("", f"verdicts:H1_null.quantities.disagree_null.{c}")
        sr = g("", f"aggregate:rq3_supported.supported_repetitions.{c}")
        alt = [g("", f"family-levels:pad-resnet.levels.{x}.D.{c}") for x in lv[1:]]
        L.append(f"{lab(c)} & {int(d)} & {int(d0)} & {int(sr)} & " + " & ".join(str(int(v)) if v is not None else "--" for v in alt) + " \\\\")
    L += ["\\midrule", f"verdict & \\multicolumn{{3}}{{c}}{{{idx['verdicts']['H1']}}} & " + " & ".join(
        f"{rb}".lower() for rb in (FL.get("levels", {}).get(x, {}).get("branch_rev03_rule", "--") for x in lv[1:])) + " \\\\",
          "\\bottomrule", "\\end{tabular}"]
    (out / "tab-h1-r03.tex").write_text("\n".join(L) + "\n")
    # --- the second design's cells
    c5 = [(p, n) for p, n in cells if p != ""]
    if c5:
        L = ["\\begin{tabular}{l" + "rrr" * len(c5) + "}", "\\toprule",
             "comparison & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in c5) + " \\\\",
             " & " + " & ".join("$D^{sup}_c$ & $S_c$ & $N_c$" for _ in c5) + " \\\\", "\\midrule"]
        for c in DEC:
            vals = []
            for p, _ in c5:
                d = g(p, f"aggregate:rq3_supported.disagree_supported.{c}")
                sr = g(p, f"aggregate:rq3_supported.supported_repetitions.{c}")
                nm = g(p, f"aggregate:rq3_null_multi.disagree_supported_mean.{c}")
                vals += [str(int(d)) if d is not None else "--", str(int(sr)) if sr is not None else "--",
                         f"{nm:.2f}" if nm is not None else "--"]
            L.append(f"{lab(c)} & " + " & ".join(vals) + " \\\\")
        br = [f"\\multicolumn{{3}}{{c}}{{{jv.get(p.split('/')[1].rstrip(':'), {}).get('H1', '--')}}}" for p, _ in c5]
        L += ["\\midrule", "verdict & " + " & ".join(br) + " \\\\", "\\bottomrule", "\\end{tabular}"]
        (out / "tab-h1-r05.tex").write_text("\n".join(L) + "\n")

    # --- H2
    L = ["\\begin{tabular}{lrrrl}", "\\toprule",
         "cell & supported endpoints & ratio range & smallest lower bound & C2 \\\\", "\\midrule"]
    for p, n in cells:
        sup = [k[len(f"{p}verdicts:H2.quantities."):-len(".seed_patient_ratio")] for k in V
               if k.startswith(f"{p}verdicts:H2.quantities.") and k.endswith(".seed_patient_ratio")]
        if not sup:
            continue
        r = [V[f"{p}verdicts:H2.quantities.{e}.seed_patient_ratio"] for e in sup]
        lo = [V[f"{p}verdicts:H2.quantities.{e}.ci_lo"] for e in sup]
        v = idx["verdicts"]["H2"] if p == "" else jv.get(p.split("/")[1].rstrip(":"), {}).get("H2", "--")
        L.append(f"{n} & {len(sup)} & {min(r):.2f} to {max(r):.2f} & {min(lo):.2f} & {v} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab-h2-cells.tex").write_text("\n".join(L) + "\n")

    # --- estimability (labels only: one column pair per source)
    srcs = [(p, n) for p, n in [("", "PAD-UFES-20"), ("r04/hiba-resnet:", "HIBA"), ("r06/midas-resnet:", "MRA-MIDAS")]
            if p == "" or f"{p}verdicts:H1.R" in V]
    L = ["\\begin{tabular}{ll" + "rr" * len(srcs) + "}", "\\toprule",
         "tone & measure & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in srcs) + " \\\\",
         " & & " + " & ".join("$n_e$ & $W^{best}$" for _ in srcs) + " \\\\", "\\midrule"]
    for t in TONES:
        for m in ("Se", "Sp"):
            vals = []
            for p, _ in srcs:
                nn = g(p, f"verdicts:RQ1_table.rows.ERM|{t}|{m}.n_patients")
                w = g(p, f"aggregate:rq3.best_case_width_by_stratum.*|{t}|{m}")
                vals += [str(int(nn)) if nn is not None else "--", f"{w:.3f}" if w is not None else "--"]
            L.append(f"{t} & {m} & " + " & ".join(vals) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab-estimability.tex").write_text("\n".join(L) + "\n")

    # --- ingredients
    L = ["\\begin{tabular}{lrrrr}", "\\toprule",
         "cell & decisional disagreements & unit alone & strata alone & interval alone \\\\", "\\midrule",
         "\\multicolumn{5}{l}{\\emph{first and second campaigns}} \\\\"]
    for p, n in cells:
        D = g(p, "ingredients:decisional_totals.D_total")
        if D is None:
            continue
        u, s, i = (g(p, f"ingredients:decisional_totals.{k}_removes") for k in ("unit_only", "strata_only", "interval_only"))
        L.append(f"{n} & {int(D)} & {int(u)} & {int(s)} & {int(i)} \\\\")
    r6 = [(c, n) for c, n in (("pad-resnet", "PAD $\\times$ R18"), ("pad-monet", "PAD $\\times$ MONET"))
          if f"r06/{c}:ingredients:decisional_totals.D_total" in V]
    if r6:
        L += ["\\midrule", "\\multicolumn{5}{l}{\\emph{third campaign}} \\\\"]
        for c, n in r6:
            p = f"r06/{c}:"
            D = g(p, "ingredients:decisional_totals.D_total")
            u, s_, i = (g(p, f"ingredients:decisional_totals.{k}_removes") for k in ("unit_only", "strata_only", "interval_only"))
            L.append(f"{n} & {int(D)} & {int(u)} & {int(s_)} & {int(i)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab-ingredients.tex").write_text("\n".join(L) + "\n")

    # --- revision 06 (stamp-v06): one row per cell, fresh repetitions 9701-9710
    C6 = [("pad-resnet", "PAD $\\times$ R18"), ("pad-monet", "PAD $\\times$ MONET"), ("hiba-resnet", "HIBA $\\times$ R18"),
          ("hiba-monet", "HIBA $\\times$ MONET"), ("midas-resnet", "MIDAS $\\times$ R18"), ("midas-monet", "MIDAS $\\times$ MONET")]
    v6 = idx.get("verdicts_r06", {})
    C6 = [(c, n) for c, n in C6 if c in v6]
    if C6:
        jp6 = Path(a.index).parent / "r06" / "joint.json"
        J6 = json.loads(jp6.read_text()) if jp6.is_file() else {}
        rd = J6.get("readings_by_cell", {})
        AB = {"CONFIRMED": "conf.", "REFUTED": "ref.", "INCONCLUSIVE": "inc.", "NOT EVALUABLE": "n.e."}
        # C2 first: it is the claim every cell can test
        L = ["\\begin{tabular}{lrrrrl}", "\\toprule",
             "cell & supported endpoints & ratio range & min.\\ lower bound & min.\\ basic bound & C2 \\\\", "\\midrule"]
        for c, n in C6:
            p = f"r06/{c}:"
            sup = [k[len(f"{p}verdicts:H2.quantities."):-len(".seed_patient_ratio")] for k in V
                   if k.startswith(f"{p}verdicts:H2.quantities.") and k.endswith(".seed_patient_ratio")]
            r = [V[f"{p}verdicts:H2.quantities.{e}.seed_patient_ratio"] for e in sup]
            lo = [V[f"{p}verdicts:H2.quantities.{e}.ci_lo"] for e in sup]
            bl = [V[f"{p}aggregate:rq2.endpoints.{e}.alt_readings.basic.0"] for e in sup]
            L.append(f"{n} & {len(sup)} & {min(r):.2f} to {max(r):.2f} & {min(lo):.2f} & {min(bl):.2f} & {v6[c]['H2']} \\\\"
                     if sup else f"{n} & 0 & -- & -- & -- & {v6[c]['H2']} \\\\")
        L += ["\\midrule", f"joint & \\multicolumn{{5}}{{l}}{{{J6.get('C2_joint') or '--'} over {len(C6)} cells}} \\\\", "\\bottomrule", "\\end{tabular}"]
        (out / "tab-r06-c2.tex").write_text("\n".join(L) + "\n")
        # C1: family size k, the decisional quantities' extremes, the verdict and the non-decisional readings
        L = ["\\begin{tabular}{lrrrrlllll}", "\\toprule",
             "cell & $k_{\\mathrm{fam}}$ & $\\max D^{sup}_c$ & $\\max S_c$ & $\\max N_c$ & C1 & fam.\\ 20 & CC & BC & per seed \\\\",
             "\\midrule"]
        for c, n in C6:
            p = f"r06/{c}:verdicts:H1r06."
            S = [V[k] for k in V if k.startswith(p + "quantities.supported_repetitions.")]
            rc = rd.get(c, {})
            ps = rc.get("per_seed")
            L.append(f"{n} & {int(V[p + 'family_size'])} & {int(V[p + 'max_D_supported'])} & {int(max(S)) if S else 0} & "
                     f"{V[p + 'max_null_mean']:.2f} & {v6[c]['H1r06']} & {AB.get(rc.get('declared_family'), '--')} & "
                     f"{AB.get(rc.get('arm_cc'), '--')} & {AB.get(rc.get('arm_bc'), '--')} & "
                     f"{('%.2f' % ps) if isinstance(ps, (int, float)) else '--'} \\\\")
        L += ["\\midrule", f"joint & \\multicolumn{{9}}{{l}}{{{J6.get('C1_joint') or '--'} over "
              f"{J6.get('n_cells_H1_evaluable', '--')} evaluable cells}} \\\\", "\\bottomrule", "\\end{tabular}"]
        # tab-r06-c1 is not printed (split into tab-r06-c1-verdict and tab-r06-c1-readings): not written
        # quality score 2026-12-17 #6: the decisional verdict and the non-deciding readings in separate tables
        FULL = {"CONFIRMED": "confirmed", "REFUTED": "refuted", "INCONCLUSIVE": "inconclusive", "NOT EVALUABLE": "not evaluable"}
        L = ["\\begin{tabular}{lrrrrl}", "\\toprule",
             "cell & $k_{\\mathrm{fam}}$ & $\\max D^{sup}_c$ & $\\max S_c$ & $\\max N_c$ & C1 \\\\", "\\midrule"]
        for c, n in C6:
            p = f"r06/{c}:verdicts:H1r06."
            S = [V[k] for k in V if k.startswith(p + "quantities.supported_repetitions.")]
            k = int(V[p + 'family_size'])
            L.append(f"{n} & {k} & {int(V[p + 'max_D_supported'])} & {int(max(S)) if S else 0} & "
                     f"{V[p + 'max_null_mean']:.2f} & {v6[c]['H1r06']} \\\\" if k else
                     f"{n} & 0 & -- & -- & -- & {v6[c]['H1r06']} \\\\")   # no comparison: the maxima are undefined
        L += ["\\midrule", f"joint & \\multicolumn{{5}}{{l}}{{{J6.get('C1_joint') or '--'} over "
              f"{J6.get('n_cells_H1_evaluable', '--')} evaluable cells}} \\\\", "\\bottomrule", "\\end{tabular}"]
        (out / "tab-r06-c1-verdict.tex").write_text("\n".join(L) + "\n")
        L = ["\\begin{tabular}{lllll}", "\\toprule", "cell & family of twenty & CC & BC & share of seeds \\\\", "\\midrule"]
        for c, n in C6:
            rc = rd.get(c, {}); ps = rc.get("per_seed")
            L.append(f"{n} & {FULL.get(rc.get('declared_family'), '--')} & {FULL.get(rc.get('arm_cc'), '--')} & "
                     f"{FULL.get(rc.get('arm_bc'), '--')} & {('%.2f' % ps) if isinstance(ps, (int, float)) else '--'} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab-r06-c1-readings.tex").write_text("\n".join(L) + "\n")
        # OB-55 / OB-69: every decisional comparison of the two PAD-UFES-20 cells, at both family rules, with comparators
        pc = [(c, n) for c, n in C6 if c.startswith("pad-")]
        if pc:
            L = ["\\begin{tabular}{l" + "rrrrrr" * len(pc) + "}", "\\toprule",
                 "comparison & " + " & ".join(f"\\multicolumn{{6}}{{c}}{{{n}}}" for _, n in pc) + " \\\\",
                 " & " + " & ".join("$D^{sup}_c$ & fam.\\ 20 & $S_c$ & $N_c$ & CC & BC" for _ in pc) + " \\\\", "\\midrule"]
            for comp in DEC:
                vals = []
                for c, _ in pc:
                    p = f"r06/{c}:verdicts:"
                    q = [V.get(f"{p}H1r06.quantities.disagree_supported.{comp}"), V.get(f"{p}H1s.quantities.disagree_supported.{comp}"),
                         V.get(f"{p}H1r06.quantities.supported_repetitions.{comp}")]
                    nm = V.get(f"{p}H1r06.quantities.null_mean_disagree_supported.{comp}")
                    cc = V.get(f"{p}R06_readings.arm_cc.disagree_supported.{comp}"); bc = V.get(f"{p}R06_readings.arm_bc.disagree_supported.{comp}")
                    vals += [str(int(x)) if x is not None else "--" for x in q] + [f"{nm:.2f}" if nm is not None else "--"] + \
                            [str(int(x)) if x is not None else "--" for x in (cc, bc)]
                L.append(f"{lab(comp)} & " + " & ".join(vals) + " \\\\")
            L += ["\\bottomrule", "\\end{tabular}"]
            (out / "tab-r06-pad-comparisons.tex").write_text("\n".join(L) + "\n")
    # --- round 03 (level 1, non-decisional, added after the r06 verdicts were read): recipe components
    rcp = "r06/recipe-components:"
    if any(k.startswith(rcp) for k in V):
        C6b = [("pad-resnet", "PAD $\\times$ R18"), ("pad-monet", "PAD $\\times$ MONET"), ("hiba-resnet", "HIBA $\\times$ R18"),
               ("hiba-monet", "HIBA $\\times$ MONET"), ("midas-resnet", "MIDAS $\\times$ R18"), ("midas-monet", "MIDAS $\\times$ MONET")]
        L = ["\\begin{tabular}{lrrrr}", "\\toprule",
             "cell & endpoints & partition SD & mean seed SD & partition / seed \\\\", "\\midrule"]
        for c, n in C6b:
            q = f"{rcp}{c}.partition.endpoints."
            es = sorted({k[len(q):].rsplit(".", 1)[0] for k in V if k.startswith(q)})
            if not es:
                continue
            ps = [V[f"{q}{e}.partition_sd"] for e in es]; ss = [V[f"{q}{e}.seed_sd_mean"] for e in es]
            rr = [V[f"{q}{e}.partition_over_seed"] for e in es]
            L.append(f"{n} & {len(es)} & {min(ps):.3f} to {max(ps):.3f} & {min(ss):.3f} to {max(ss):.3f} & "
                     f"{min(rr):.2f} to {max(rr):.2f} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab-r06-partition.tex").write_text("\n".join(L) + "\n")
        L = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "cell & gap (against type II) & gap ratio & ratio, type I/III & ratio, type II & seed correlation \\\\", "\\midrule"]
        for c, n in C6b[:2]:
            q = f"{rcp}{c}.gap.comparisons."
            comps = sorted({k[len(q):].split(".")[0] for k in V if k.startswith(q)})
            for comp in comps:
                h, t, m = comp.split("|")
                L.append(f"{n} & {h} {t}/{m} & {V[f'{q}{comp}.seed_patient_ratio_gap']:.2f} & "
                         f"{V[f'{q}{comp}.seed_patient_ratio_endpoint.{h}|{t}|{m}']:.2f} & "
                         f"{V[f'{q}{comp}.seed_patient_ratio_endpoint.{h}|II|{m}']:.2f} & "
                         f"{V[f'{q}{comp}.seed_corr_endpoints_mean']:.2f} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab-r06-gap-ratio.tex").write_text("\n".join(L) + "\n")
    rsp = "r06/threshold-reset:"
    if any(k.startswith(rsp) for k in V):
        C6c = [("pad-resnet", "PAD $\\times$ R18"), ("pad-monet", "PAD $\\times$ MONET"), ("hiba-resnet", "HIBA $\\times$ R18"),
               ("hiba-monet", "HIBA $\\times$ MONET"), ("midas-resnet", "MIDAS $\\times$ R18"), ("midas-monet", "MIDAS $\\times$ MONET")]
        L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
             " & & \\multicolumn{3}{c}{all patients} & \\multicolumn{3}{c}{split halves} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
             "cell & $n_e$ & fixed & re-set & re-set/fixed & fixed & re-set & re-set/fixed \\\\", "\\midrule"]
        for c, n in C6c:
            q = f"{rsp}{c}.endpoints."
            es = sorted({k[len(q):].rsplit(".", 1)[0] for k in V if k.startswith(q) and k.endswith(".seed_patient_ratio_reset")})
            if not es:
                continue
            a0 = [V[f"{q}{e}.seed_patient_ratio_stamped"] for e in es]; a1 = [V[f"{q}{e}.seed_patient_ratio_reset"] for e in es]
            ro = [V[f"{q}{e}.reset_over_stamped"] for e in es]
            qs = f"r06/threshold-split:{c}.endpoints."
            sf = [V[f"{qs}{e}.ratio_split_fixed"] for e in es if f"{qs}{e}.ratio_split_fixed" in V]
            sr = [V[f"{qs}{e}.ratio_split_reset"] for e in es if f"{qs}{e}.ratio_split_reset" in V]
            st = [V[f"{qs}{e}.retention"] for e in es if f"{qs}{e}.retention" in V]
            sp = (f" & {min(sf):.2f} to {max(sf):.2f} & {min(sr):.2f} to {max(sr):.2f} & {min(st):.2f} to {max(st):.2f}"
                  if sf else " & -- & -- & --")
            L.append(f"{n} & {len(es)} & {min(a0):.2f} to {max(a0):.2f} & {min(a1):.2f} to {max(a1):.2f} & {min(ro):.2f} to {max(ro):.2f}" + sp + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab-r06-reset.tex").write_text("\n".join(L) + "\n")
    # --- Stage 3 (2026-12-21, THC): the cohorts by Fitzpatrick category, from the design rows (labels only)
    srcs3 = [(s, n) for s, n in (("pad", "PAD-UFES-20"), ("hiba", "HIBA"), ("midas", "MRA-MIDAS")) if f"design:{s}_I_patients" in V]
    if srcs3:
        L = ["\\begin{tabular}{l" + "rrrr" * len(srcs3) + "}", "\\toprule",
             "category & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{n}}}" for _, n in srcs3) + " \\\\",
             " & " + " & ".join("pat. & pos. & neg. & img." for _ in srcs3) + " \\\\", "\\midrule"]
        for tt in TONES + ["NA"]:
            vals = []
            for s, _ in srcs3:
                vals += [str(int(V[f"design:{s}_{tt}_{k}"])) for k in ("patients", "positive_patients", "negative_patients", "images")]
            L.append(f"{'no type' if tt == 'NA' else tt} & " + " & ".join(vals) + " \\\\")
        tot = {"pad": ("design:pad_patients", "design:pad_images"), "hiba": ("design:hiba_persons", "design:hiba_images"),
               "midas": ("design:midas_patients", "design:midas_images")}
        L += ["\\midrule", "all & " + " & ".join(f"{int(V[tot[s][0]])} & & & {int(V[tot[s][1]])}" for s, _ in srcs3) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
        (out / "tab-cohorts.tex").write_text("\n".join(L) + "\n")

    # --- Stage 3 (2026-12-21, THC): the supported endpoints' values (median over repetitions of the consensus value),
    # their patients, exact-interval width and seed/patient ratio; descriptive, from existing outputs
    C6e = [("pad-resnet", "PAD $\\times$ R18"), ("pad-monet", "PAD $\\times$ MONET"), ("hiba-resnet", "HIBA $\\times$ R18"),
           ("hiba-monet", "HIBA $\\times$ MONET"), ("midas-resnet", "MIDAS $\\times$ R18"), ("midas-monet", "MIDAS $\\times$ MONET")]
    if any(f"r06/{c}:verdicts:H1r06.family_size" in V for c, _ in C6e):
        order = {t: i for i, t in enumerate(TONES + ["NA"])}
        L = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "cell & endpoint & $n_e$ & value & $W_e$ & $\\rho_e$ [interval] \\\\", "\\midrule"]
        first_cell = True
        for c, n in C6e:
            p = f"r06/{c}:"
            sup = [k[len(f"{p}verdicts:H2.quantities."):-len(".seed_patient_ratio")] for k in V
                   if k.startswith(f"{p}verdicts:H2.quantities.") and k.endswith(".seed_patient_ratio")]
            sup.sort(key=lambda e: (e.split("|")[0], order.get(e.split("|")[1], 9), e.split("|")[2]))
            if not sup:
                continue
            if not first_cell:
                L.append("\\midrule")
            first_cell = False
            for i, e in enumerate(sup):
                ne = V[f"{p}verdicts:RQ1_table.rows.{e}.n_patients"]; val = V[f"{p}derived:{e}.endpoint_median"]
                w = V[f"{p}aggregate:rq1.sim_width.{e}"]; q = f"{p}verdicts:H2.quantities.{e}."
                h, tt, m = e.split("|")
                L.append(f"{n if i == 0 else ''} & {h} {'no type' if tt == 'NA' else tt} {m} & {int(ne)} & {val:.3f} & {w:.3f} & "
                         f"{V[q + 'seed_patient_ratio']:.2f} [{V[q + 'ci_lo']:.2f}, {V[q + 'ci_hi']:.2f}] \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab-r06-endpoints.tex").write_text("\n".join(L) + "\n")
    print("tables ->", out, [f.name for f in sorted(out.glob('tab-*.tex'))])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
