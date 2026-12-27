"""Revision 06's joint verdicts over the six cells (P2-consolidate/claims.md §Revision 06), computed, not read.

    python scripts/joint_r06.py --cells-root ../results/r06 --name verdicts.json --out ../results/r06/joint.json

C1: H1 per cell is H1r06 (revision 05's H1s on the family-size-rule block); over the evaluable cells — NOT EVALUABLE
if none; CONFIRMED iff all CONFIRMED; REFUTED iff all REFUTED; otherwise MIXED. C2: H2 per cell, over the cells where
it is evaluable, the same structure. The cell set is fixed by name (constants.CELLS_R06); the script refuses if any
cell's verdict file is missing, so no cell can be dropped after the fact. The declared readings (arms CC, BC,
declared family, per seed) are carried beside the joint verdict and decide nothing.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsf import constants as K   # noqa: E402


def joint(v: dict) -> str:
    ev = [x for x in v.values() if x != "NOT EVALUABLE"]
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
    ap.add_argument("--cells", nargs="+", default=list(K.CELLS_R06), help="pilot dry runs only: a subset")
    a = ap.parse_args()
    root = Path(a.cells_root)
    miss = [c for c in a.cells if not (root / c / a.name).is_file()]
    if miss:
        raise SystemExit(f"missing cell verdicts: {miss} — the joint verdict needs every declared cell")
    V = {c: json.loads((root / c / a.name).read_text()) for c in a.cells}
    h1 = {c: V[c]["H1r06"]["verdict"] for c in a.cells}
    h2 = {c: V[c]["H2"]["verdict"] for c in a.cells}
    out = {"rule": "revision 06: H1r06 (family-size rule) per cell; joint over evaluable cells", "cells": a.cells,
           "complete_cell_set": sorted(a.cells) == sorted(K.CELLS_R06),
           "H1_by_cell": h1, "H1_evaluable_by_cell": {c: h1[c] != "NOT EVALUABLE" for c in a.cells},
           "n_cells_H1_evaluable": sum(h1[c] != "NOT EVALUABLE" for c in a.cells),
           "sources_H1_evaluable": sorted({c.split("-")[0] for c in a.cells if h1[c] != "NOT EVALUABLE"}),
           "H2_by_cell": h2, "C1_joint": joint(h1), "C2_joint": joint(h2),
           "family_size_by_cell": {c: V[c]["H1r06"]["family_size"] for c in a.cells},
           "readings_by_cell": {c: {k: (x["branch"] if "branch" in x else x.get("share_equal_to_consensus"))
                                    for k, x in V[c]["R06_readings"].items()} for c in a.cells}}
    if not out["complete_cell_set"]:      # rule audit r06, G-2: no joint verdict over a subset of the declared cells
        out["C1_joint"] = out["C2_joint"] = None
        out["note"] = "subset of the declared cells (pilot dry run): joint verdicts withheld"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("H1_by_cell", "C1_joint", "H2_by_cell", "C2_joint")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
