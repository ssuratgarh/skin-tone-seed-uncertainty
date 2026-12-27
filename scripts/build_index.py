#!/usr/bin/env python3
"""Write ../results/results-index.json from the stamped campaign's aggregate.json and verdicts.json.

Every number is read from those two files by script, never typed. One row per numeric leaf of
verdicts.json (the quantities the stamped rules read) and of the aggregate's rq1, rq2, rq3,
rq3_null, seed_spread and cost blocks. Each row names the campaign runs it comes from, the code
commit and executor recorded in their run.json, and the design revision. The run manifests are
copied into ../results/campaign/<run>/run.json so the paper tree carries their provenance.
"""
from __future__ import annotations

import argparse, glob, json, math, os, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "results"
CLAIM_OF = {"H1": "C1", "H1_null": "C1", "H1s": "C1", "H2": "C2"}
# Revision 06 (rule audit r06, G-3): in a revision-06 verdict file only H1r06 and H2 are C1/C2 verdicts; H1 (revision 03's
# rule), H1s (declared family) and R06_readings are non-decisional readings. This builder has no revision-06 path yet;
# the one written after the campaign must use this map, never CLAIM_OF.
CLAIM_OF_R06 = {"H1r06": "C1", "H2": "C2"}
RUNS_ROOT = Path(os.path.expandvars(os.environ.get("TSF_RUNS", "${TSF_RUNS}")))
TABLE_META = {"pad-resnet": "prepared", "pad-monet": "prepared-r04-pad-monet",
              "hiba-resnet": "prepared-r04-hiba-resnet", "hiba-monet": "prepared-r04-hiba-monet",
              "midas-resnet": "prepared-r06-midas-resnet", "midas-monet": "prepared-r06-midas-monet"}
# design constants: (artifact, file relative to the paper dir, dotted key) — every value parsed from its file
DESIGN = [
    ("design:pad_images", "P3-experiments/results/tables-meta/pad-resnet.json", "n_images"),
    ("design:pad_patients", "P3-experiments/results/tables-meta/pad-resnet.json", "n_patients"),
    ("design:pad_lesions", "P3-experiments/results/tables-meta/pad-resnet.json", "n_lesions"),
    ("design:pad_lesion_ids_reused", "P3-experiments/results/tables-meta/pad-resnet.json", "lesion_ids_reused_across_patients"),
    ("design:pad_cells", "P3-experiments/gate/commission.json", "n_cells"),
    ("design:dim_resnet", "P3-experiments/results/tables-meta/hiba-resnet.json", "shape.1"),
    ("design:dim_monet", "P3-experiments/results/tables-meta/pad-monet.json", "shape.1"),
    ("design:hiba_images", "P3-experiments/results/tables-meta/hiba-resnet.json", "counts.images"),
    ("design:hiba_persons", "P3-experiments/results/tables-meta/hiba-resnet.json", "persons"),
    ("design:hiba_released_ids", "P3-experiments/results/tables-meta/hiba-resnet.json", "released_patient_ids"),
    ("design:hiba_lesions", "P3-experiments/results/tables-meta/hiba-resnet.json", "counts.lesions"),
    ("design:hidden_width", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.hidden_width"),
    ("design:epochs", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.epochs"),
    ("design:batch", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.batch"),
    ("design:lr", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.lr"),
    ("design:weight_decay", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.weight_decay"),
    ("design:lambda_adv", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.lambda_adv"),
    ("design:threshold", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.threshold"),
    ("design:n_folds", "P3-experiments/code/configs/campaign/rep-9601.yaml", "fixed.n_folds"),
    ("design:alpha", "P3-experiments/code/configs/campaign/rep-9601.yaml", "analysis.alpha"),
    ("design:decision_width", "P3-experiments/code/configs/campaign/rep-9601.yaml", "analysis.decision_width"),
    ("design:seed_share_max", "P3-experiments/code/configs/campaign/rep-9601.yaml", "analysis.seed_share_max"),
    ("design:n_patient_boot", "P3-experiments/code/configs/campaign/rep-9601.yaml", "analysis.n_patient_boot"),
    ("design:n_image_boot", "P3-experiments/code/configs/campaign/rep-9601.yaml", "analysis.n_image_boot"),
    ("design:n_two_stage_boot", "P3-experiments/code/configs/campaign/rep-9601.yaml", "analysis.n_two_stage_boot"),
    ("design:boot_seed_base", "P3-experiments/code/configs/campaign/rep-9601.yaml", "analysis.boot_seed_base"),
    ("design:train_seed_first", "P3-experiments/code/configs/campaign/rep-9601.yaml", "train_seeds.0"),
    ("design:train_seed_last", "P3-experiments/code/configs/campaign/rep-9601.yaml", "train_seeds.19"),
    ("design:partition_seed_first", "P3-experiments/code/configs/campaign/rep-9601.yaml", "seeds.0"),
    ("design:partition_seed_last", "P3-experiments/code/configs/campaign/rep-9610.yaml", "seeds.0"),
]
DESIGN += [("design:r06_partition_seed_first", "P3-experiments/code/configs/campaign/r06-pad-resnet-rep-9701.yaml", "seeds.0"),
           ("design:r06_partition_seed_last", "P3-experiments/code/configs/campaign/r06-pad-resnet-rep-9710.yaml", "seeds.0"),
           ("design:r06_train_seed_first", "P3-experiments/code/configs/campaign/r06-pad-resnet-rep-9701.yaml", "train_seeds.0"),
           ("design:r06_train_seed_last", "P3-experiments/code/configs/campaign/r06-pad-resnet-rep-9701.yaml", "train_seeds.19")]
DESIGN += [("design:midas_images", "P3-experiments/results/tables-meta/midas-resnet.json", "counts.images"),
           ("design:midas_patients", "P3-experiments/results/tables-meta/midas-resnet.json", "counts.patients"),
           ("design:midas_lesions", "P3-experiments/results/tables-meta/midas-resnet.json", "counts.lesions"),
           ("design:midas_record_ids", "P3-experiments/results/tables-meta/midas-resnet.json", "record_ids")]
for _x in ("control", "acquisition dscope", "acquisition n/a - virtual", "path malignant- other", "file unresolved"):
    DESIGN.append((f"design:midas_excluded_{_x.replace(' ', '_').replace('/', '').replace('-', '')}",
                   "P3-experiments/results/tables-meta/midas-resnet.json", f"excluded_images.{_x}"))
for _src in ("pad-monet", "hiba-resnet", "midas-resnet"):
    for _t in ("I", "II", "III", "IV", "V", "VI", "NA"):
        for _k in ("images", "patients", "positive_patients", "negative_patients"):
            DESIGN.append((f"design:{_src.split('-')[0]}_{_t}_{_k}", f"P3-experiments/results/tables-meta/{_src}.json",
                           f"counts.by_tone.{_t}.{_k}"))


def dotted(obj, key):
    cur = obj
    for part in key.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def design_rows():
    import yaml
    paper = HERE.parent.parent.parent
    tm = paper / "P3-experiments/results/tables-meta"; tm.mkdir(parents=True, exist_ok=True)
    for cell, d in TABLE_META.items():                 # copy each table's meta.json into the paper tree
        src = RUNS_ROOT / d / "meta.json"
        if src.is_file():
            shutil.copy2(src, tm / f"{cell}.json")
    out = []
    for art, f, key in DESIGN:
        fp = paper / f
        if not fp.is_file():
            continue
        obj = yaml.safe_load(fp.read_text()) if fp.suffix in (".yaml", ".yml") else json.loads(fp.read_text())
        out.append({"artifact": art, "source": "design", "file": f, "key": key, "value": dotted(obj, key),
                    "revision": 6 if art.startswith(("design:midas", "design:r06")) else 5})
    return out
AGG_BLOCKS = ("rq1", "rq2", "rq3", "rq3_null", "rq3_supported", "rq3_null_multi", "seed_spread", "cost", "n_pos_patients_by_tone")


def leaves(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{p}.{k}" if p else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{p}.{i}")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield p, o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob of campaign run directories")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--runs-r04", default=None, help="revision 04: glob root of the run dirs, e.g. <runs_root>/runs/campaign")
    ap.add_argument("--runs-r06", default=None, help="revision 06: glob root of the run dirs, e.g. <runs_root>/runs/campaign")
    a = ap.parse_args()
    res = Path(a.results)
    agg = json.loads((res / "aggregate.json").read_text())
    ver = json.loads((res / "verdicts.json").read_text())
    runs = sorted(Path(d) for d in glob.glob(a.runs) if (Path(d) / "run.json").is_file())
    if not runs:
        raise SystemExit("no finished campaign runs")
    manif = [json.loads((d / "run.json").read_text()) for d in runs]
    commits = sorted({m["commit"] for m in manif}); execs = sorted({m["executor"] for m in manif})
    revs = sorted({m["revision"] for m in manif})
    if len(commits) != 1 or len(revs) != 1 or any(m.get("dirty") for m in manif) or not all(m.get("decisional") for m in manif):
        raise SystemExit(f"campaign runs disagree or are not clean decisional runs: {commits} {revs}")
    run_ids = [m["run_id"] for m in manif]
    for d, m in zip(runs, manif):
        dst = res / m["run_id"]; dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(d / "run.json", dst / "run.json")
    base = {"source": "measured", "run_ids": run_ids, "revision": revs[0], "commit": commits[0],
            "executor": execs[0] if len(execs) == 1 else execs}
    rows = []
    for path, v in leaves(ver):
        top = path.split(".")[0]
        row = {"artifact": f"verdicts:{path}", "value": v, "script": "scripts/rule_dry_run.py", **base}
        if top in CLAIM_OF:
            row["claim"] = CLAIM_OF[top]
        rows.append(row)
    for blk in AGG_BLOCKS:
        for path, v in leaves(agg.get(blk, {}), blk):
            rows.append({"artifact": f"aggregate:{path}", "value": v, "script": "scripts/aggregate.py", **base,
                         **({"runtime": True} if blk == "cost" else {})})
    if (res / "ingredients.json").is_file():          # non-decisional ingredient decomposition (scripts/ingredients.py)
        for path, v in leaves(json.loads((res / "ingredients.json").read_text())):
            rows.append({"artifact": f"ingredients:{path}", "value": v, "script": "scripts/ingredients.py", **base})
    rows.append({"artifact": "campaign:wall_time_s_total", "value": sum(m["wall_time_s"] for m in manif),
                 "script": "scripts/build_index.py", **base, "runtime": True})
    rows.append({"artifact": "campaign:n_runs", "value": len(manif), "script": "scripts/build_index.py", **base})
    allrevs = list(revs)
    verdicts_r04 = {}
    cbs = {}
    if a.runs_r04:                                   # revision 04: one block per cell, labelled by cell
        for cdir in sorted((res / "r04").glob("*")) if (res / "r04").is_dir() else []:
            cell = cdir.name
            if not (cdir / "verdicts.json").is_file():
                continue
            cr = sorted(Path(d) for d in glob.glob(f"{a.runs_r04}/r04-{cell}-rep-*") if (Path(d) / "run.json").is_file())
            cm = [json.loads((d / "run.json").read_text()) for d in cr]
            cc = sorted({m["commit"] for m in cm}); crv = sorted({m["revision"] for m in cm})
            if len(cc) != 1 or len(crv) != 1 or crv[0] < 4 or any(m.get("dirty") for m in cm) or not all(m.get("decisional") for m in cm):
                raise SystemExit(f"r04 {cell}: runs disagree or are not clean decisional runs of one revision >= 4: {cc} {crv}")
            for d, m in zip(cr, cm):
                dst = res / m["run_id"]; dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(d / "run.json", dst / "run.json")
            cb = {"source": "measured", "run_ids": [m["run_id"] for m in cm], "revision": crv[0], "commit": cc[0],
                  "executor": sorted({m["executor"] for m in cm})[0], "cell": cell}
            cbs[cell] = cb
            cv = json.loads((cdir / "verdicts.json").read_text()); ca = json.loads((cdir / "aggregate.json").read_text())
            for path, v in leaves(cv):
                # revision-05 cell rows carry no claim tag: their verdicts are paper.json C1_r05 / C2_r05, judged
                # under stamp-v05, while the traceability tool knows one revision per claim (C1, C2 = revision 03)
                rows.append({"artifact": f"r04/{cell}:verdicts:{path}", "value": v, "script": "scripts/rule_dry_run.py",
                             "verdict_key_rev05": f"{CLAIM_OF[path.split('.')[0]]}_r05" if path.split(".")[0] in CLAIM_OF else None, **cb})
            for blk in AGG_BLOCKS:
                for path, v in leaves(ca.get(blk, {}), blk):
                    rows.append({"artifact": f"r04/{cell}:aggregate:{path}", "value": v, "script": "scripts/aggregate.py", **cb,
                                 **({"runtime": True} if blk == "cost" else {})})
            if (cdir / "ingredients.json").is_file():
                for path, v in leaves(json.loads((cdir / "ingredients.json").read_text())):
                    rows.append({"artifact": f"r04/{cell}:ingredients:{path}", "value": v, "script": "scripts/ingredients.py", **cb})
            rows.append({"artifact": f"r04/{cell}:campaign:wall_time_s_total", "value": sum(m["wall_time_s"] for m in cm),
                         "script": "scripts/build_index.py", **cb, "runtime": True})
            verdicts_r04[cell] = {k: v.get("verdict", v.get("branch_on_null", "descriptive")) if isinstance(v, dict) else v
                                  for k, v in cv.items()}
            allrevs.append(crv[0])
        if verdicts_r04:
            r04_runs = sorted({r for rr in rows if "cell" in rr for r in rr["run_ids"]})
            r04_commit = sorted({rr["commit"] for rr in rows if "cell" in rr})[0]
            jr = json.loads((res / "r04" / "joint.json").read_text()) if (res / "r04" / "joint.json").is_file() else {}
            for path, v in leaves(jr):
                rows.append({"artifact": f"r04/joint:{path}", "value": v, "script": "scripts/joint_r04.py", "source": "measured",
                             "revision": max(allrevs), "run_ids": r04_runs, "commit": r04_commit, "executor": "cpu-only"})
    verdicts_r06, cbs6 = {}, {}
    if a.runs_r06 and (res / "r06").is_dir():          # revision 06 (stamp-v06): six cells, labelled r06/<cell>
        for cdir in sorted(p for p in (res / "r06").glob("*") if p.is_dir()):
            cell = cdir.name
            if not (cdir / "verdicts.json").is_file():
                continue
            cr = sorted(Path(d) for d in glob.glob(f"{a.runs_r06}/r06-{cell}-rep-*") if (Path(d) / "run.json").is_file())
            cm = [json.loads((d / "run.json").read_text()) for d in cr]
            cc = sorted({m["commit"] for m in cm}); crv = sorted({m["revision"] for m in cm})
            if len(cm) != 10 or len(cc) != 1 or crv != [6] or any(m.get("dirty") for m in cm) or not all(m.get("decisional") for m in cm):
                raise SystemExit(f"r06 {cell}: not 10 clean decisional revision-6 runs of one commit: {len(cm)} {cc} {crv}")
            for d, m in zip(cr, cm):
                dst = res / m["run_id"]; dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(d / "run.json", dst / "run.json")
            cb = {"source": "measured", "run_ids": [m["run_id"] for m in cm], "revision": 6, "commit": cc[0],
                  "executor": sorted({m["executor"] for m in cm})[0], "cell": cell}
            cbs6[cell] = cb
            cv = json.loads((cdir / "verdicts.json").read_text()); ca = json.loads((cdir / "aggregate.json").read_text())
            for path, v in leaves(cv):
                top = path.split(".")[0]
                rows.append({"artifact": f"r06/{cell}:verdicts:{path}", "value": v, "script": "scripts/rule_dry_run.py",
                             "verdict_key_rev06": f"{CLAIM_OF_R06[top]}_r06" if top in CLAIM_OF_R06 else None, **cb})
            for blk in AGG_BLOCKS:
                for path, v in leaves(ca.get(blk, {}), blk):
                    rows.append({"artifact": f"r06/{cell}:aggregate:{path}", "value": v, "script": "scripts/aggregate.py", **cb,
                                 **({"runtime": True} if blk == "cost" else {})})
            b6 = ca.get("r06", {})                     # the revision-06 block without its per-repetition / per-permutation detail
            slim = {"family_size": b6.get("family_size"), "restricted_level": b6.get("restricted_level"),
                    "rq3": {"disagree": b6.get("rq3", {}).get("disagree", {})}, "rq3_supported": b6.get("rq3_supported", {}),
                    "rq3_null_multi": {"disagree_supported_mean": b6.get("rq3_null_multi", {}).get("disagree_supported_mean", {})},
                    "arms": {k: {kk: x.get(kk, {}) for kk in ("disagree_supported", "estimable_repetitions", "null_disagree_supported_mean")}
                             for k, x in b6.get("arms", {}).items()},
                    "per_seed": b6.get("per_seed", [])}
            for path, v in leaves(slim, "r06"):
                rows.append({"artifact": f"r06/{cell}:aggregate:{path}", "value": v, "script": "scripts/aggregate.py", **cb})
            if (cdir / "ingredients.json").is_file():
                for path, v in leaves(json.loads((cdir / "ingredients.json").read_text())):
                    rows.append({"artifact": f"r06/{cell}:ingredients:{path}", "value": v, "script": "scripts/ingredients.py", **cb})
            rows.append({"artifact": f"r06/{cell}:campaign:wall_time_s_total", "value": sum(m["wall_time_s"] for m in cm),
                         "script": "scripts/build_index.py", **cb, "runtime": True})
            # OB-51 (gate r06 R06-G4): how well the heads separate the classes, from the runs' own metrics (median
            # over repetitions x training seeds of the out-of-fold lesion macro-F1); non-decisional
            f1 = {"ERM": [], "GRL": []}
            for d in cr:
                for rep in json.loads((d / "metrics.json").read_text())["per_repetition"]:
                    for sd in rep["per_seed"].values():
                        for h in f1:
                            f1[h].append(sd[h]["lesion_macro_f1"])
            for h, xs in f1.items():
                if xs:
                    rows.append({"artifact": f"r06/{cell}:separability:lesion_macro_f1_median.{h}",
                                 "value": float(sorted(xs)[len(xs) // 2] if len(xs) % 2 else
                                                (sorted(xs)[len(xs) // 2 - 1] + sorted(xs)[len(xs) // 2]) / 2),
                                 "script": "scripts/build_index.py", "non_decisional": True, **cb})
            # Stage 3 (2026-12-21, THC: the endpoint-values table), descriptive and derived, no new run: the median over
            # the ten repetitions of each endpoint's consensus value (the seed-averaged outputs every analysis reads).
            for e, xs in (ca.get("rq1", {}).get("endpoint_value_per_rep") or {}).items():
                xs = sorted(x for x in xs if x is not None)
                if xs:
                    med = xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2
                    rows.append({"artifact": f"r06/{cell}:derived:{e}.endpoint_median", "value": float(med),
                                 "script": "scripts/build_index.py", **cb, "non_decisional": True,
                                 "derived_from": "aggregate:rq1.endpoint_value_per_rep.<endpoint> (median over repetitions)"})
            # Stage 2 self-review F1 (2026-12-19), non-decisional and derived, no new run: what each endpoint's measured
            # seed/patient ratio rho means for a patient-only interval if the two components add in variance (normal
            # approximation): the half-width is short by sqrt(1 + rho^2), and a nominal 95 % patient-only interval
            # contains the endpoint the recipe yields on average in 2*Phi(1.959964/sqrt(1 + rho^2)) - 1 of runs.
            dnote = {"non_decisional": True, "post_hoc": "added after the revision-06 verdicts were read (self-review F1)",
                     "assumption": "seed and patient components independent, adding in variance; normal approximation",
                     "derived_from": "verdicts:H2.quantities.<endpoint>.seed_patient_ratio"}
            for e, q in (cv.get("H2", {}).get("quantities") or {}).items():
                rho = q.get("seed_patient_ratio") if isinstance(q, dict) else None
                if rho is None:
                    continue
                w = math.sqrt(1.0 + rho * rho)
                rows.append({"artifact": f"r06/{cell}:derived:{e}.widen", "value": w, "script": "scripts/build_index.py", **cb, **dnote})
                rows.append({"artifact": f"r06/{cell}:derived:{e}.coverage95", "value": math.erf(1.959964 / w / math.sqrt(2.0)),
                             "script": "scripts/build_index.py", **cb, **dnote})
            if cell == "pad-resnet" and cv.get("H2", {}).get("r_star") is not None:
                rs = float(cv["H2"]["r_star"])
                rows.append({"artifact": "r06/derived:rstar_widen", "value": math.sqrt(1.0 + rs * rs), "script": "scripts/build_index.py",
                             **cb, **dnote, "derived_from": "verdicts:H2.r_star (the stamped bound)",
                             "rationale": "P2-consolidate/solution-design.md (pre-registered: a quarter adds about 6 % to the variance)"})
                rows.append({"artifact": "r06/derived:rstar_variance_share", "value": rs * rs / (1.0 + rs * rs),
                             "script": "scripts/build_index.py", **cb, **dnote, "derived_from": "verdicts:H2.r_star (the stamped bound)",
                             "rationale": "P2-consolidate/solution-design.md (pre-registered: a quarter adds about 6 % to the variance)"})
            verdicts_r06[cell] = {"H1r06": cv["H1r06"]["verdict"], "H2": cv["H2"]["verdict"]}
            allrevs.append(6)
        jp = res / "r06" / "joint.json"
        if jp.is_file() and verdicts_r06:
            r6runs = sorted({r for rr in rows if rr.get("revision") == 6 and "cell" in rr for r in rr["run_ids"]})
            r6commit = sorted({rr["commit"] for rr in rows if rr.get("revision") == 6 and "cell" in rr})[0]
            for path, v in leaves(json.loads(jp.read_text())):
                rows.append({"artifact": f"r06/joint:{path}", "value": v, "script": "scripts/joint_r06.py", "source": "measured",
                             "revision": 6, "run_ids": r6runs, "commit": r6commit, "executor": "cpu-only"})
    # non-decisional post-processings, one provenance per cell (run ids, revision, run commit) plus the commit of the
    # script that produced them (audit r2 N3)
    import subprocess
    try:
        script_commit = subprocess.run(["git", "-C", str(HERE.parent), "rev-parse", "HEAD"], capture_output=True,
                                       text=True, check=True).stdout.strip()
    except Exception:
        script_commit = None
    cbs["pad-resnet"] = {k: v for k, v in base.items()}
    def cell_base(cell):
        b = dict(cbs.get(cell, base)); b.pop("cell", None); b["cell"] = cell; b["script_commit"] = script_commit
        return b
    if (res / "error-analysis.json").is_file():       # non-decisional error analysis (scripts/error_analysis.py), per cell
        for cell, blk in json.loads((res / "error-analysis.json").read_text()).items():
            for path, v in leaves(blk):
                rows.append({"artifact": f"error-analysis:{cell}.{path}", "value": v, "script": "scripts/error_analysis.py",
                             **cell_base(cell)})
    ea6 = res / "r06" / "error-analysis.json"          # revision 06 error analysis (non-decisional), per cell
    if ea6.is_file() and cbs6:
        for cell, blk in json.loads(ea6.read_text()).items():
            if cell not in cbs6:
                continue
            for path, v in leaves(blk):
                rows.append({"artifact": f"r06/error-analysis:{cell}.{path}", "value": v, "script": "scripts/error_analysis.py",
                             **cbs6[cell], "script_commit": script_commit, "non_decisional": True})
    mcd = res / "r06" / "mc-stability"                 # Monte-Carlo stability of the r06 C1 counts (non-decisional)
    if mcd.is_dir() and cbs6:
        for f in sorted(mcd.glob("*.json")):
            if f.stem not in cbs6:
                continue
            for path, v in leaves(json.loads(f.read_text())):
                rows.append({"artifact": f"r06/mc-stability:{f.stem}.{path}", "value": v, "script": "scripts/mc_stability.py",
                             **cbs6[f.stem], "script_commit": script_commit, "non_decisional": True})
    rcf = res / "r06" / "recipe-components.json"      # round 03 (level 1): partition and gap-level seed components
    if rcf.is_file() and cbs6:                         # (non-decisional; added after the r06 verdicts were read)
        rc = json.loads(rcf.read_text())
        for part in ("partition", "gap"):
            for cell, blk in rc.get(part, {}).items():
                if cell not in cbs6:
                    continue
                for path, v in leaves(blk):
                    rows.append({"artifact": f"r06/recipe-components:{cell}.{part}.{path}", "value": v,
                                 "script": "scripts/recipe_components.py", **cbs6[cell], "script_commit": script_commit,
                                 "non_decisional": True, "post_hoc": "added after the revision-06 verdicts were read"})
    trf = res / "r06" / "threshold-reset.json"        # round 03 (level 1): seed share with the operating point re-set
    if trf.is_file() and cbs6:                         # per trained model (non-decisional; added after the verdicts)
        for cell, blk in json.loads(trf.read_text()).get("cells", {}).items():
            if cell not in cbs6:
                continue
            for path, v in leaves(blk):
                rows.append({"artifact": f"r06/threshold-reset:{cell}.{path}", "value": v,
                             "script": "scripts/threshold_reset.py", **cbs6[cell], "script_commit": script_commit,
                             "non_decisional": True, "post_hoc": "added after the revision-06 verdicts were read"})
    tsf_ = res / "r06" / "threshold-split.json"       # round 03: split-sample operating-point re-reading (non-decisional)
    if tsf_.is_file() and cbs6:
        for cell, blk in json.loads(tsf_.read_text()).get("cells", {}).items():
            if cell not in cbs6:
                continue
            for path, v in leaves(blk):
                rows.append({"artifact": f"r06/threshold-split:{cell}.{path}", "value": v,
                             "script": "scripts/threshold_split.py", **cbs6[cell], "script_commit": script_commit,
                             "non_decisional": True, "post_hoc": "added after the revision-06 verdicts were read"})
    fl = res / "family-levels"                         # OB-34 (non-decisional; scripts/family_levels.py), per cell
    if fl.is_dir():
        for f in sorted(fl.glob("*.json")):
            for path, v in leaves(json.loads(f.read_text())):
                rows.append({"artifact": f"family-levels:{f.stem}.{path}", "value": v, "script": "scripts/family_levels.py",
                             **cell_base(f.stem)})
    uc = res / "unit-checks.json"                       # OB-19/OB-20/OB-11 disclosures: label and commissioning facts
    if uc.is_file():
        for path, v in leaves(json.loads(uc.read_text())):
            rows.append({"artifact": f"unit-checks:{path}", "value": v, "script": "scripts/unit_checks.py", "source": "design",
                         "file": "P3-experiments/results/unit-checks.json", "key": path, "revision": 5,
                         "script_commit": script_commit,
                         "note": "from gate/commission.json person_checks and the PAD-UFES-20 table manifest"})
    # as-reported facts about inputs this paper did not produce (OB-40), each with its citation
    rows.append({"artifact": "as-reported:monet_pretraining_pairs", "value": 105550, "source": "as-reported",
                 "cite": "rwMONET2024 (Kim et al., Nature Medicine 30:1154-1165, 2024; github.com/suinleelab/MONET)",
                 "revision": 5, "note": "dermatology image-text pairs MONET was pretrained on"})
    rows += design_rows()
    out = {"paper": "tone-support-fairness-01", "stamped_revision": max(allrevs), "revisions": sorted(set(allrevs)),
           "verdicts_r04": verdicts_r04, "verdicts_r06": verdicts_r06,
           "verdicts": {k: v.get("verdict", v.get("branch_on_null", "descriptive")) if isinstance(v, dict) else v for k, v in ver.items()},
           "rows": rows}
    (res / "results-index.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"results-index.json: {len(rows)} rows from {len(run_ids)} runs (commit {commits[0][:7]}, {base['executor']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
