#!/usr/bin/env python3
"""Revision 04 descriptor tables, one per new cell (source x representation), in revision 03's table format
(manifest.csv + features.npy + meta.json; tsf.data.load reads them unchanged).

    pad-monet    PAD-UFES-20, MONET 768-d   : revision 03's PAD manifest, MONET rows re-ordered to it by image id
    hiba-resnet  HIBA, ImageNet ResNet-18   : the HIBA manifest below, descriptors by THIS code's extractor
                                              (src/tsf/descriptors.py, the extractor of revision 03's PAD table)
    hiba-monet   HIBA, MONET 768-d          : the HIBA manifest below, MONET rows re-ordered to it by image id

HIBA manifest: the 1,270 dermoscopic images; Fitzpatrick type per image from the ISIC metadata
(fetch_hiba_tone.py), a patient whose released types differ is NA (revision 03's conflict rule); y by PAD's
rule transferred (diagnosis_3 in the configured positive set), checked against the sibling's records;
biopsed = diagnosis_confirm_type is histopathology. Every input file is checked against its pinned SHA-256.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, shutil, sys, time  # noqa: F401
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsf import constants as K  # noqa: E402
from tsf.paths import expand  # noqa: E402
from tsf.descriptors import sha256_bytes, sha256_file  # noqa: E402

HEADER = ["row", "img_id", "patient_id", "lesion_id", "lesion_key", "patient_idx", "lesion_idx",
          "diagnostic", "y", "tone", "biopsed", "image_sha256", "archive"]


def check(p, want, what):
    got = sha256_file(p)
    if got != want:
        raise SystemExit(f"{what} {p}: sha256 {got} != pinned {want}")
    return got


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_table(out: Path, rows: list[dict], feats: np.ndarray, meta: dict):
    out.mkdir(parents=True, exist_ok=True)
    man = out / "manifest.csv"
    with open(man, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(HEADER)
        for r in rows:
            w.writerow([r[k] for k in HEADER])
    np.save(out / "features.npy", feats.astype(np.float32))
    ms, fs = sha256_file(man), sha256_file(out / "features.npy")
    meta.update({"manifest_sha256": ms, "features_sha256": fs,
                 "table_sha256": sha256_bytes(f"{ms}\n{fs}\n".encode()), "shape": list(feats.shape),
                 "counts": counts(rows)})
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"out": str(out), "table_sha256": meta["table_sha256"], "shape": meta["shape"]}))


def counts(rows):
    by = {}
    for t in K.TONES:
        rs = [r for r in rows if r["tone"] == t]
        by[t] = {"images": len(rs), "patients": len({r["patient_id"] for r in rs}),
                 "positive_patients": len({r["patient_id"] for r in rs if int(r["y"]) == 1}),
                 "negative_patients": len({r["patient_id"] for r in rs if int(r["y"]) == 0})}
    return {"images": len(rows), "patients": len({r["patient_id"] for r in rows}),
            "lesions": len({r["lesion_key"] for r in rows}), "by_tone": by}


def reorder(feat_path, rec_path, ids):
    F = np.load(feat_path)
    order = {r["img_id"]: i for i, r in enumerate(read_csv(rec_path))}
    if set(order) != set(ids):
        raise SystemExit(f"{rec_path}: image set differs from the manifest")
    return F[[order[i] for i in ids]]


def crop_identical_merges(images_dir: Path, recs) -> tuple[dict, list]:
    """Person check (instrument gate F-R04-1): images whose preprocessed tensors (this code's ResNet-18 transform:
    resize 256, centre crop 224, normalise) are byte-identical are the same image; if they carry two released
    patient ids, those ids are one person. Returns {patient_id: merged_id} (union-find, merged id = the sorted ids
    joined by '+') and the list of identical pairs found."""
    import torch
    from PIL import Image
    from torchvision.models import ResNet18_Weights
    tf = ResNet18_Weights.IMAGENET1K_V1.transforms()
    by_hash, pairs = {}, []
    for i, c, _ in recs:
        x = tf(Image.open(images_dir / f"{i}.jpg").convert("RGB"))
        h = hashlib.sha256(x.numpy().astype(np.float32).tobytes()).hexdigest()
        if h in by_hash:
            pairs.append({"images": [by_hash[h][0], i], "patients": [by_hash[h][1], c["patient_id"]]})
        else:
            by_hash[h] = (i, c["patient_id"])
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for pr in pairs:
        a, b = (find(p) for p in pr["patients"])
        if a != b:
            parent[max(a, b)] = min(a, b)
    groups = {}
    for p in {c["patient_id"] for _, c, _ in recs}:
        groups.setdefault(find(p), set()).add(p)
    merged = {p: "+".join(sorted(g)) for g in groups.values() for p in g}
    return merged, pairs


def hiba_rows(cfg):
    h = cfg["hiba"]
    check(h["manifest"], h["manifest_sha256"], "HIBA manifest")
    man = {r["isic_id"]: r for r in read_csv(h["manifest"])}
    md_path = Path(h["metadata_dir"]) / "isic-251-metadata.json"
    md = {r["isic_id"]: r["metadata"] for r in json.loads(md_path.read_text())["records"]}
    ids = sorted(man)
    pos = set(h["positive_diagnosis_3"])
    tones_p, recs = {}, []
    for i in ids:
        c = md[i]["clinical"]
        if c.get("patient_id") != man[i]["patient_id"] or c.get("lesion_id") != man[i]["lesion_id"]:
            raise SystemExit(f"{i}: ids differ between the ISIC metadata and the verified manifest")
        ft = c.get("fitzpatrick_skin_type")
        if ft is not None and ft not in K.RELEASED_TONES:
            raise SystemExit(f"{i}: unknown Fitzpatrick value {ft!r}")
        if ft:
            tones_p.setdefault(c["patient_id"], set()).add(ft)
        recs.append((i, c, ft))
    merged, pairs = crop_identical_merges(Path(h["images_dir"]), recs)
    # the sibling paper's verified grouping must agree with the merge found here (one source of person identity)
    sib_rows = read_csv(Path(cfg["monet"]["hiba_dir"]) / "records.csv")
    sib_groups = {}
    for r in sib_rows:
        sib_groups.setdefault(r["group"], set()).add(r["patient_id"])
    ours = {}
    for p, m in merged.items():
        ours.setdefault(m, set()).add(p)
    if sorted(map(sorted, ours.values())) != sorted(map(sorted, sib_groups.values())):
        raise SystemExit("person grouping differs from the sibling's verified grouping")
    tones_m = {}
    for p, ts in tones_p.items():
        tones_m.setdefault(merged[p], set()).update(ts)
    conflicts = sorted(p for p, s in tones_m.items() if len(s) > 1)
    patients = sorted(set(merged.values()))
    lesions = sorted({merged[c["patient_id"]] + "|" + c["lesion_id"] for _, c, _ in recs})
    pidx = {p: k for k, p in enumerate(patients)}; lidx = {l: k for k, l in enumerate(lesions)}
    rows = []
    for n, (i, c, ft) in enumerate(recs):
        p = merged[c["patient_id"]]; lk = p + "|" + c["lesion_id"]
        rows.append({"row": n, "img_id": i, "patient_id": p, "lesion_id": c["lesion_id"], "lesion_key": lk,
                     "patient_idx": pidx[p], "lesion_idx": lidx[lk], "diagnostic": c.get("diagnosis_3") or c.get("diagnosis_1"),
                     "y": int(c.get("diagnosis_3") in pos),
                     # revision 03's rule, at the merged person: a cell's tone is the PERSON's released type; a person
                     # whose released types differ is NA; a person with none is NA. (On both sources no released id
                     # mixes typed and untyped images; after the merge, one person does, and takes its single type.)
                     "tone": "NA" if (p in conflicts or p not in tones_m) else next(iter(tones_m[p])),
                     "biopsed": c.get("diagnosis_confirm_type") == "histopathology",
                     "image_sha256": man[i]["file_sha256"], "archive": "isic-collection-251"})
    sib = {r["img_id"]: int(r["y"]) for r in read_csv(Path(cfg["monet"]["hiba_dir"]) / "records.csv")}
    bad = [r["img_id"] for r in rows if sib.get(r["img_id"]) != r["y"]]
    if bad:
        raise SystemExit(f"{len(bad)} HIBA labels differ from the sibling's verified records, e.g. {bad[:3]}")
    return rows, {"metadata_file": str(md_path), "metadata_sha256": sha256_file(md_path),
                  "tone_conflict_patients": conflicts, "crop_identical_pairs": pairs,
                  "merged_persons": sorted({m for m in merged.values() if "+" in m}),
                  "released_patient_ids": len(merged), "persons": len(patients), "manifest_source": h["manifest"],
                  "manifest_source_sha256": h["manifest_sha256"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data-r04.yaml")
    ap.add_argument("--cell", required=True, choices=["pad-monet", "hiba-resnet", "hiba-monet"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = expand(yaml.safe_load(Path(a.config).read_text()))
    t0 = time.time(); mo = cfg["monet"]
    meta = {"design_revision": 4, "cell": a.cell, "config_sha256": sha256_file(a.config)}
    if a.cell == "pad-monet":
        pd = Path(cfg["pad_resnet_dir"])
        rows = read_csv(pd / "manifest.csv")
        check(Path(mo["pad_dir"]) / "features.npy", mo["pad_features_sha256"], "MONET PAD features")
        check(Path(mo["pad_dir"]) / "records.csv", mo["pad_records_sha256"], "MONET PAD records")
        F = reorder(Path(mo["pad_dir"]) / "features.npy", Path(mo["pad_dir"]) / "records.csv", [r["img_id"] for r in rows])
        meta.update({"source": "PAD-UFES-20", "representation": "MONET image encoder, 768-d (sibling table, re-ordered)",
                     "manifest_from": str(pd / "manifest.csv"), "monet_meta": json.loads((Path(mo["pad_dir"]) / "meta.json").read_text()).get("extractor")})
    else:
        rows, hm = hiba_rows(cfg); meta.update(hm); meta["source"] = "HIBA (ISIC collection 251, dermoscopic)"
        ids = [r["img_id"] for r in rows]
        if a.cell == "hiba-monet":
            check(Path(mo["hiba_dir"]) / "features.npy", mo["hiba_features_sha256"], "MONET HIBA features")
            check(Path(mo["hiba_dir"]) / "records.csv", mo["hiba_records_sha256"], "MONET HIBA records")
            F = reorder(Path(mo["hiba_dir"]) / "features.npy", Path(mo["hiba_dir"]) / "records.csv", ids)
            meta.update({"representation": "MONET image encoder, 768-d (sibling table, re-ordered)",
                         "monet_meta": json.loads((Path(mo["hiba_dir"]) / "meta.json").read_text()).get("extractor")})
        else:
            from tsf.descriptors import Extractor
            ex = Extractor(threads=int(cfg["threads"])); bs = int(cfg["batch"])
            F = np.zeros((len(rows), 512), dtype=np.float32)
            idir = Path(cfg["hiba"]["images_dir"])
            for s in range(0, len(rows), bs):
                chunk = rows[s:s + bs]; blobs = []
                for r in chunk:
                    b = (idir / f"{r['img_id']}.jpg").read_bytes()
                    if sha256_bytes(b) != r["image_sha256"]:
                        raise SystemExit(f"{r['img_id']}: image bytes differ from the verified manifest")
                    blobs.append(b)
                F[s:s + len(chunk)] = ex.batch(blobs)
                if s // bs % 10 == 0:
                    print(f"{s + len(chunk)}/{len(rows)} images, {time.time() - t0:.0f}s", flush=True)
            meta.update({"representation": "ImageNet ResNet-18, 512-d (this code's extractor)", "extractor": ex.describe()})
    meta["build_wall_s"] = time.time() - t0
    write_table(Path(a.out), rows, F, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
