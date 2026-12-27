"""Data commission (labels only, before any model output): patient x class cells per tone, the reference
stratum t0, the best-case Clopper-Pearson width each endpoint could reach (k = 0 or k = n) at the
endpoint-family level, the person checks of data/prepare.py.

    python scripts/commission.py --table-dir <runs_root>/<slug>/prepared --out ../gate/commission.json
"""
from __future__ import annotations

import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from tsf import analysis as A, constants as K, data   # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    meta = json.loads((Path(a.table_dir) / "meta.json").read_text())
    T = data.load(a.table_dir, meta["table_sha256"])
    C = A.Cells(T, T.y)
    n_endpoints = len(K.HEADS) * len(K.TONES) * len(K.MEASURES)
    lvl = 1 - K.ALPHA / n_endpoints
    cells = {}
    for ti, t in enumerate(K.TONES):
        for m in K.MEASURES:
            n = len(C.members(ti, m))
            best = min(A.cp_width(0, n, lvl), A.cp_width(n, n, lvl)) if n else 1.0
            cells[f"{t}|{m}"] = {"n_patients": n, "n_images": int(len(C.image_members(ti, m))),
                                 "best_case_sim_width": best, "can_pass_w": bool(best < K.DECISION_WIDTH)}
    npos = {t: cells[f"{t}|Se"]["n_patients"] for t in K.RELEASED_TONES}
    rows = list(csv.DictReader(open(Path(a.table_dir) / "manifest.csv")))
    out = {"table_sha256": T.sha256, "n_images": len(rows), "n_patients": len(T.PATIENTS), "n_lesions": int(len(T.lesion_y)),
           "n_cells": int(len(C.cell_patient)), "conflict_cells": C.conflicts, "endpoint_family_level": lvl,
           "reference_tone": max(npos, key=lambda t: (npos[t], -K.TONES.index(t))), "cells_by_tone_measure": cells,
           "n_required_worst_case": A.n_required(K.DECISION_WIDTH, lvl),
           "images_by_biopsy_and_target": {f"{b}|{y}": c for (b, y), c in Counter((r["biopsed"], r["y"]) for r in rows).items()},
           "person_checks": meta["person_checks"], "lesion_ids_reused_across_patients": meta["lesion_ids_reused_across_patients"],
           "tone_conflict_patients": meta["tone_conflict_patients"]}
    lab = {r["img_id"]: (r["diagnostic"], r["y"]) for r in rows}
    pairs = [[x, lab[x][0], z, lab[z][0], lab[x][1] != lab[z][1]] for x, z in meta["person_checks"]["byte_identical_pairs_same_patient"]]
    out["byte_identical_same_patient_pairs_labels"] = pairs
    out["byte_identical_same_patient_pairs_opposite_target"] = sum(p[4] for p in pairs)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(out["reference_tone"], {k: (v["n_patients"], round(v["best_case_sim_width"], 3)) for k, v in cells.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
