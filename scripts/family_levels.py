"""OB-34 (non-decisional): C1 read at alternative family sizes of the restricted analysis — a post-processing of the
stamped aggregation, on the stored campaign outputs, through the same `aggregate.rq3_block`.

    python scripts/family_levels.py --runs '<runs_root>/runs/campaign/rep-*' --cell pad-resnet --out ../results/family-levels/pad-resnet.json

Levels: declared 1 - 0.05/20; 1 - 0.05/8 (the decisional set); 1 - 0.05/k with k = the comparisons whose restricted
interval is computable (both endpoints supported). For each level: D_c (every disagreement; revision 03's rule) and
D^sup_c (supported only; revision 05's rule) over the decisional comparisons, and the branch each rule gives
(evaluability of the revision-05 reading is taken from the stamped aggregate, unchanged). No rule reads this file.
"""
from __future__ import annotations

import argparse, glob, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import aggregate as AG  # noqa: E402
from tsf import constants as K, rules  # noqa: E402

CAPT = {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--cell", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    orig = AG.rq3_block

    def wrapped(per_rep, comps, t0, t0i, sup, lvlR, n_pb, n_ib):
        res = orig(per_rep, comps, t0, t0i, sup, lvlR, n_pb, n_ib)
        if "levels" not in CAPT:                    # the first call is the stamped analysis of the outputs
            dec = [AG.EP(h, t, m) for h, t, m in comps if t0 == K.DECISIONAL_REFERENCE and t in K.DECISIONAL_TONES]
            k = sum(1 for h, t, m in comps if AG.EP(h, t0, m) in sup and AG.EP(h, t, m) in sup)
            CAPT["k"] = k; CAPT["levels"] = {}
            for name, L in (("declared_20", lvlR), ("decisional_8", 1 - K.ALPHA / 8), (f"computable_{k}", 1 - K.ALPHA / max(k, 1))):
                Dl, det = res if name == "declared_20" else orig(per_rep, comps, t0, t0i, sup, L, n_pb, n_ib)
                Dsup, S = AG.supported_disagree(det, dec)
                CAPT["levels"][name] = {"level": L, "D": {c: int(Dl[c]) for c in dec}, "D_sup": Dsup, "S": S}
        return res

    AG.rq3_block = wrapped
    K.N_NULL_PERMS = 0                                # the twenty-permutation null is not needed here
    dirs = sorted(d for d in glob.glob(a.runs) if (Path(d) / "run.json").is_file())
    AG.aggregate(dirs)
    R = len(dirs) if len(dirs) > 1 else None
    out = {"cell": a.cell, "k_computable": CAPT["k"], "levels": {}}
    for name, v in CAPT["levels"].items():
        Rn = 10
        mD, ceil = rules._counts(Rn)
        b03 = rules._branch(v["D"], Rn)
        bsup = rules._branch(v["D_sup"], Rn)
        out["levels"][name] = {**v, "branch_rev03_rule": b03, "branch_supported_only": bsup,
                               "max_D": max(v["D"].values()), "max_D_sup": max(v["D_sup"].values())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(a.cell, "k =", CAPT["k"], {n: (x["branch_rev03_rule"], x["branch_supported_only"], x["max_D"], x["max_D_sup"]) for n, x in out["levels"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
