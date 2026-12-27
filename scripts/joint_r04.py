"""Revision 04's joint verdicts over the three new cells (P2-consolidate/claims.md §Revision 04), computed, not read.

    python scripts/joint_r04.py --cells-root ../results/r04 --name verdicts.json --out ../results/r04/joint.json
    python scripts/joint_r04.py --cells-root ../gate/r04 --name rule-dry-run.json --out ../gate/r04/joint-dry-run.json  # pilot

Per-cell evaluability (D-014): H1 in a cell is evaluable only if the same aggregation on the cell's no-tone-effect null
reads REFUTED (H1_null.branch_on_null); otherwise the cell's H1 is NOT EVALUABLE.
C1: over the evaluable cells — NOT EVALUABLE if none; CONFIRMED iff all CONFIRMED; REFUTED iff all REFUTED; else MIXED.
C2: over the cells where H2 is evaluable (not NOT EVALUABLE): NOT EVALUABLE if none; CONFIRMED iff all evaluable
cells CONFIRMED; REFUTED iff all evaluable cells REFUTED; otherwise MIXED.
The cell set is fixed by name (CELLS_R04); the script refuses if any cell's verdict file is missing, so no cell can
be dropped after the fact. Revision 03's cell (PAD x ResNet-18) is reported beside the joint verdict, not in it.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

CELLS_R04 = ("pad-monet", "hiba-resnet", "hiba-monet")


def h1_effective(h1: str, null_branch: str) -> str:
    """D-014: a cell's H1 counts only where its own no-tone-effect null reaches the agreement branch."""
    return h1 if null_branch == "REFUTED" else "NOT EVALUABLE"


def joint_c1(v: dict) -> str:
    ev = [v[c] for c in CELLS_R04 if v[c] != "NOT EVALUABLE"]
    if not ev:
        return "NOT EVALUABLE"
    if all(x == "CONFIRMED" for x in ev):
        return "CONFIRMED"
    if all(x == "REFUTED" for x in ev):
        return "REFUTED"
    return "MIXED"


def joint_c2(v: dict) -> str:
    ev = [v[c] for c in CELLS_R04 if v[c] != "NOT EVALUABLE"]
    if not ev:
        return "NOT EVALUABLE"
    if all(x == "CONFIRMED" for x in ev):
        return "CONFIRMED"
    if all(x == "REFUTED" for x in ev):
        return "REFUTED"
    return "MIXED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-root", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--r03", default=None, help="revision 03's verdicts.json, reported beside the joint verdict")
    a = ap.parse_args()
    root = Path(a.cells_root)
    miss = [c for c in CELLS_R04 if not (root / c / a.name).is_file()]
    if miss:
        raise SystemExit(f"missing cell verdicts: {miss} — the joint verdict needs every declared cell")
    V = {c: json.loads((root / c / a.name).read_text()) for c in CELLS_R04}
    h1_raw = {c: V[c]["H1"]["verdict"] for c in CELLS_R04}
    null = {c: V[c]["H1_null"]["branch_on_null"] for c in CELLS_R04}
    if all("H1s" in V[c] for c in CELLS_R04):          # revision 05 (D-015): the supported-only per-cell H1
        h1 = {c: V[c]["H1s"]["verdict"] for c in CELLS_R04}
        rule = "revision 05: H1s (supported-only, 20-permutation null evaluability)"
    else:                                               # revision 04 (D-014), kept for the record
        h1 = {c: h1_effective(h1_raw[c], null[c]) for c in CELLS_R04}
        rule = "revision 04: H1 with single-permutation null evaluability"
    h2 = {c: V[c]["H2"]["verdict"] for c in CELLS_R04}
    out = {"rule": rule, "cells": list(CELLS_R04), "H1_by_cell": h1, "H1_rev03_rule_branch_by_cell": h1_raw,
           "H1_evaluable_by_cell": {c: h1[c] != "NOT EVALUABLE" for c in CELLS_R04},
           "n_cells_H1_evaluable": sum(h1[c] != "NOT EVALUABLE" for c in CELLS_R04), "H2_by_cell": h2,
           "H1_max_D_by_cell": {c: V[c]["H1"].get("max_D") for c in CELLS_R04},
           "H1_null_by_cell": null,
           "H1_null_max_D_by_cell": {c: V[c]["H1_null"].get("max_D_null") for c in CELLS_R04},
           "C1_joint": joint_c1(h1), "C2_joint": joint_c2(h2),
           "n_cells_H1_confirmed": sum(x == "CONFIRMED" for x in h1.values()),
           "n_cells_H2_refuted": sum(x == "REFUTED" for x in h2.values())}
    if a.r03:
        r3 = json.loads(Path(a.r03).read_text())
        out["revision_03_pad_resnet"] = {"H1": r3["H1"]["verdict"], "H2": r3["H2"]["verdict"]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("H1_by_cell", "C1_joint", "H2_by_cell", "C2_joint")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
