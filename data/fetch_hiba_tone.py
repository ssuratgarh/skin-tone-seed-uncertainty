#!/usr/bin/env python3
"""Revision 04: fetch the ISIC Archive metadata of HIBA (collection 251) — Fitzpatrick type, patient and lesion
ids, diagnoses — into <out>/isic-251-metadata.json (one record per image, as the API returns it, sorted by
isic_id), with the retrieval time. Public API v2, no credentials. Images are NOT fetched here: they are read in
place from the sibling paper's verified download and checked against its per-file SHA-256 (prepare_r04.py).
"""
from __future__ import annotations

import argparse, hashlib, json, time, urllib.request
from pathlib import Path

API = "https://api.isic-archive.com/api/v2/images/search/?collections=251&limit=100"


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    url, recs = API, []
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        recs += d["results"]; url = d.get("next")
    recs.sort(key=lambda r: r["isic_id"])
    body = {"source": API, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n": len(recs),
            "records": [{"isic_id": r["isic_id"], "copyright_license": r.get("copyright_license"),
                         "metadata": r["metadata"]} for r in recs]}
    p = out / "isic-251-metadata.json"
    p.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(f"{len(recs)} records -> {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
