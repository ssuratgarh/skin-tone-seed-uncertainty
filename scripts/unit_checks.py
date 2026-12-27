"""Unit-choice disclosures for PAD-UFES-20 (OB-19, OB-20), counted from the commissioning record and the table manifest.

    python scripts/unit_checks.py --commission ../gate/commission.json --manifest <runs_root>/prepared/manifest.csv \
        --out ../results/unit-checks.json

- byte-identical photographs under two lesions of the same patient, and how many of those pairs have opposite classes;
- patient identifiers whose recorded age varies by at least 10 years across their images (and the largest spread).
Descriptive; no rule reads it.
"""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commission", required=True); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    com = json.loads(Path(a.commission).read_text()); pc = com["person_checks"]
    bt = com["images_by_biopsy_and_target"]          # "<biopsied>|<y>" -> images (OB-11: verification is not ignorable)
    with open(a.manifest, newline="") as f:
        y = {r["img_id"]: int(r["y"]) for r in csv.DictReader(f)}
    pairs = pc["byte_identical_pairs_same_patient"]
    hist = {int(k): v for k, v in pc["age_spread_within_patient"]["histogram"].items()}
    out = {"pad_byte_identical_pairs_same_patient": len(pairs),
           "pad_byte_identical_pairs_opposite_class": sum(1 for p, q in pairs if y[p] != y[q]),
           "pad_byte_identical_pairs_across_patients": len(pc["byte_identical_pairs_across_patients"]),
           "pad_patients_age_spread_ge10": sum(v for k, v in hist.items() if k >= 10),
           "pad_age_spread_min_of_those": min(k for k in hist if k >= 10),
           "pad_age_spread_max": pc["age_spread_within_patient"]["max_years"],
           "pad_negative_images_not_biopsied": int(bt.get("False|0", 0)),
           "pad_negative_images_biopsied": int(bt.get("True|0", 0)),
           "pad_positive_images_biopsied": int(bt.get("True|1", 0)),
           "pad_positive_images_not_biopsied": int(bt.get("False|1", 0))}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n"); print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
