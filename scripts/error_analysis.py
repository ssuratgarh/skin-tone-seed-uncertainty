"""Non-decisional error analysis of C1 per cell: where the two analyses part, and why.

    python scripts/error_analysis.py --results ../results --out ../results/error-analysis.json

For every decisional comparison with a supported restricted side in at least one repetition, and for each cell:
the naive tone gap (mean, min, max over repetitions), the mean width of the common analysis's pointwise image
interval and of the restricted analysis's simultaneous patient interval (estimable repetitions only), their ratio,
and counts of repetitions in which (a) the naive interval excludes zero while the restricted one covers it and
(b) the naive gap is smaller than half the restricted width (no restricted conclusion is possible at that gap).
Read from each cell's stamped aggregate; nothing here enters a rule.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

CELLS = {"pad-resnet": "aggregate.json", "pad-monet": "r04/pad-monet/aggregate.json",
         "hiba-resnet": "r04/hiba-resnet/aggregate.json", "hiba-monet": "r04/hiba-monet/aggregate.json"}


CELLS_R06 = ["pad-resnet", "pad-monet", "hiba-resnet", "hiba-monet", "midas-resnet", "midas-monet"]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--r06", action="store_true", help="revision 06: the six cells under results/r06/<cell>/, restricted "
                    "intervals at each cell's family-size level (the r06 block of the aggregate)")
    a = ap.parse_args(); R = Path(a.results)
    out = {}
    cells = {c: f"r06/{c}/aggregate.json" for c in CELLS_R06} if a.r06 else CELLS
    for cell, f in cells.items():
        if not (R / f).is_file():
            continue
        agg = json.loads((R / f).read_text())
        blk = agg["r06"] if a.r06 else agg["rq3"]
        dec = agg["r06"]["decisional_comparisons"] if a.r06 else agg["rq3"]["decisional_comparisons"]
        per = blk["rq3"]["per_rep"] if a.r06 else blk["per_rep"]
        rows = {}
        for c in dec:
            pr = per[c]
            est = [r for r in pr if r["restricted_estimable"]]
            if not est:
                continue
            g = np.array([r["tone_gap_naive"] for r in pr], float)
            wn = np.array([r["naive_ci"][1] - r["naive_ci"][0] for r in est], float)
            wr = np.array([r["restricted_ci"][1] - r["restricted_ci"][0] for r in est], float)
            excl = sum(1 for r in est if r["conclusion_naive"] != 0 and r["conclusion_restricted"] == 0)
            small = sum(1 for r in est if abs(r["tone_gap_naive"]) < (r["restricted_ci"][1] - r["restricted_ci"][0]) / 2)
            rows[c] = {"naive_gap_mean": float(g.mean()), "naive_gap_min": float(g.min()), "naive_gap_max": float(g.max()),
                       "naive_width_mean": float(wn.mean()), "restricted_width_mean": float(wr.mean()),
                       "width_ratio": float(wr.mean() / wn.mean()), "estimable_repetitions": len(est),
                       "naive_concludes_restricted_not": int(excl), "gap_below_restricted_half_width": int(small),
                       "naive_concludes": int(sum(1 for r in pr if r["conclusion_naive"] != 0)),
                       "restricted_concludes": int(sum(1 for r in pr if r["conclusion_restricted"] != 0))}
        if a.r06:   # rule audit r06 RA06-2 (OB-56): composition of the supported repetition-comparisons of the cell
            pairs = [r for c in dec for r in per[c] if r["restricted_estimable"]]
            kn = lambda r: r["conclusion_naive"]; kr = lambda r: r["conclusion_restricted"]
            rows["composition"] = {"supported_pairs": len(pairs),
                                   "both_no_gap": sum(1 for r in pairs if kn(r) == 0 and kr(r) == 0),
                                   "both_same_gap": sum(1 for r in pairs if kn(r) != 0 and kn(r) == kr(r)),
                                   "naive_only": sum(1 for r in pairs if kn(r) != 0 and kr(r) == 0),
                                   "restricted_only": sum(1 for r in pairs if kn(r) == 0 and kr(r) != 0),
                                   "opposite_gaps": sum(1 for r in pairs if kn(r) != 0 and kr(r) != 0 and kn(r) != kr(r))}
        out[cell] = rows
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for cell, rows in out.items():
        for c, r in rows.items():
            if "Se" in c:
                print(cell, c, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
