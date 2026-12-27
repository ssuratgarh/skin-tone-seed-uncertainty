"""Non-decisional: which single ingredient of the restricted analysis removes a naive tone conclusion.

    python scripts/ingredients.py --agg ../results/aggregate.json --out ../results/ingredients.json

For every comparison and repetition the aggregate records the naive conclusion and the conclusion when ONE
ingredient is switched to the restricted analysis's choice (`single_ingredient_conclusions`: unit_only = patient
units, strata_only = supported strata only, interval_only = simultaneous interval). Here, over the repetitions in
which the two full analyses disagree (D), count for each ingredient how often switching it alone already removes
the naive conclusion (its single-ingredient conclusion is 0 or differs from the naive one). Read from the aggregate
by script; never typed. No rule reads this file.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

ING = ("unit_only", "strata_only", "interval_only")


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--agg", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    agg = json.loads(Path(a.agg).read_text())
    out = {"source": a.agg, "by_comparison": {}}
    for set_name in ("decisional_comparisons", "descriptive_comparisons"):
        for c in agg["rq3"][set_name]:
            reps = agg["rq3"]["per_rep"][c]
            dis = [r for r in reps if r["disagree"]]
            row = {"set": set_name.split("_")[0], "D": len(dis), "R": len(reps),
                   "kind_counts": {k: sum(str(r["kind"]) == k for r in dis) for k in sorted({str(r["kind"]) for r in dis})}}
            for g in ING:
                row[f"{g}_removes"] = sum(1 for r in dis if r["single_ingredient_conclusions"][g] != r["conclusion_naive"])
            out["by_comparison"][c] = row
    tot = {g: sum(v[f"{g}_removes"] for v in out["by_comparison"].values() if v["set"] == "decisional") for g in ING}
    out["decisional_totals"] = {"D_total": sum(v["D"] for v in out["by_comparison"].values() if v["set"] == "decisional"),
                                **{f"{g}_removes": tot[g] for g in ING}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["decisional_totals"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
