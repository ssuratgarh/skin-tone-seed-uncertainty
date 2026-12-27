"""PAD-UFES-20 raw files -> manifest.csv + features.npy (512-d frozen ResNet-18) + meta.json.

    python data/prepare.py --config configs/data.yaml --out <runs_root>/<slug>/prepared

Reads the three image archives and metadata.csv IN PLACE, read-only (members are read from the zip,
never extracted); verifies each archive against the SHA-256 the Mendeley Data record publishes;
hashes every image; builds the descriptor table; and runs the person checks (A-D1): attribute
consistency within a patient id, byte-identical images across patient ids, and near-duplicate
descriptors across patient ids. The table hash = sha256("<manifest sha256>\\n<features sha256>\\n").
Deterministic: same files, same library versions, same thread count -> same hash.
"""
from __future__ import annotations

import argparse, csv, io, json, os, sys, time, zipfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsf import constants as K                      # noqa: E402
from tsf.paths import expand                         # noqa: E402
from tsf.descriptors import Extractor, sha256_bytes, sha256_file   # noqa: E402

TONE_OF = {"1.0": "I", "2.0": "II", "3.0": "III", "4.0": "IV", "5.0": "V", "6.0": "VI"}


def _lesion_owners(rows) -> dict:
    own: dict[str, set] = {}
    for r in rows:
        own.setdefault(r["lesion_id"], set()).add(r["patient_id"])
    return own


def read_metadata(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def person_checks(rows: list[dict], feats: np.ndarray, img_sha: list[str]) -> dict:
    by_p: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_p.setdefault(r["patient_id"], []).append(i)
    out = {"attributes_inconsistent_within_patient": {}}
    for col in ("gender", "fitspatrick", "background_father", "background_mother", "smoke", "drink",
                "skin_cancer_history", "cancer_history"):
        n = sum(1 for idx in by_p.values() if len({rows[i][col] for i in idx}) > 1)
        out["attributes_inconsistent_within_patient"][col] = n
    spreads = [max(int(rows[i]["age"]) for i in idx) - min(int(rows[i]["age"]) for i in idx) for idx in by_p.values()]
    out["age_spread_within_patient"] = {"patients_with_spread": int(sum(s > 0 for s in spreads)),
                                         "max_years": int(max(spreads)),
                                         "histogram": {str(k): int(sum(s == k for s in spreads)) for k in sorted(set(spreads))}}
    # byte-identical images
    seen: dict[str, int] = {}
    dup_same, dup_cross = [], []
    for i, h in enumerate(img_sha):
        if h in seen:
            j = seen[h]
            (dup_same if rows[i]["patient_id"] == rows[j]["patient_id"] else dup_cross).append([rows[j]["img_id"], rows[i]["img_id"]])
        else:
            seen[h] = i
    out["byte_identical_pairs_same_patient"] = dup_same
    out["byte_identical_pairs_across_patients"] = dup_cross
    # near-duplicate descriptors: cosine similarity, across vs within patient and within lesion
    Z = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    S = Z @ Z.T
    pid = np.array([r["patient_id"] for r in rows])
    les = np.array([r["patient_id"] + "|" + r["lesion_id"] for r in rows])
    iu = np.triu_indices(len(rows), 1)
    s = S[iu]
    same_p = pid[iu[0]] == pid[iu[1]]
    same_l = les[iu[0]] == les[iu[1]]
    cross = ~same_p
    q = lambda a: {k: float(np.quantile(a, v)) for k, v in (("min", 0), ("median", .5), ("p99", .99), ("max", 1))} if len(a) else None
    out["cosine_within_lesion"] = q(s[same_l])
    out["cosine_same_patient_other_lesion"] = q(s[same_p & ~same_l])
    out["cosine_across_patients"] = q(s[cross])
    thr = float(np.quantile(s[same_l], 0.5)) if same_l.any() else 0.99
    order = np.argsort(-s[cross])[:25]
    a, b = iu[0][cross][order], iu[1][cross][order]
    out["top_cross_patient_pairs"] = [{"a": rows[i]["img_id"], "b": rows[j]["img_id"], "cosine": float(S[i, j]),
                                       "a_meta": [rows[i]["age"], rows[i]["gender"], rows[i]["region"], rows[i]["diagnostic"]],
                                       "b_meta": [rows[j]["age"], rows[j]["gender"], rows[j]["region"], rows[j]["diagnostic"]]}
                                      for i, j in zip(a, b)]
    out["cross_patient_pairs_above_within_lesion_median"] = {"threshold": thr, "n_pairs": int((s[cross] >= thr).sum())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N images only (determinism test)")
    a = ap.parse_args(argv)
    cfg = expand(yaml.safe_load(Path(a.config).read_text()))
    src = Path(cfg["source_dir"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    zips = {}
    for name, want in cfg["zips"].items():
        got = sha256_file(src / name)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} != published {want}")
        zips[name] = got
    meta_sha = sha256_file(src / cfg["metadata"])
    rows = read_metadata(src / cfg["metadata"])
    member = {}
    for name in cfg["zips"]:
        with zipfile.ZipFile(src / name) as z:
            for m in z.namelist():
                if m.endswith(".png"):
                    member[os.path.basename(m)] = (name, m)
    missing = [r["img_id"] for r in rows if r["img_id"] not in member]
    if missing:
        raise SystemExit(f"{len(missing)} metadata images not in the archives, e.g. {missing[:3]}")
    if len(member) != len(rows):
        raise SystemExit(f"archives hold {len(member)} images, metadata {len(rows)}")
    rows.sort(key=lambda r: r["img_id"])
    if a.limit:
        rows = rows[: a.limit]
    # tone per patient: released types I-VI; a patient whose released types differ is NA (conflict rule)
    tones_p: dict[str, set] = {}
    for r in rows:
        if r["fitspatrick"]:
            tones_p.setdefault(r["patient_id"], set()).add(TONE_OF[r["fitspatrick"]])
    conflicts = sorted(p for p, s in tones_p.items() if len(s) > 1)
    ex = Extractor(threads=int(cfg["threads"]))
    feats = np.zeros((len(rows), 512), dtype=np.float32)
    img_sha = []
    zf = {name: zipfile.ZipFile(src / name) for name in cfg["zips"]}
    bs = int(cfg["batch"])
    for s in range(0, len(rows), bs):
        chunk = rows[s:s + bs]
        blobs = [zf[member[r["img_id"]][0]].read(member[r["img_id"]][1]) for r in chunk]
        img_sha += [sha256_bytes(b) for b in blobs]
        feats[s:s + len(chunk)] = ex.batch(blobs)
        if s // bs % 10 == 0:
            print(f"{s + len(chunk)}/{len(rows)} images, {time.time() - t0:.0f}s", flush=True)
    patients = sorted({r["patient_id"] for r in rows})
    lesions = sorted({r["patient_id"] + "|" + r["lesion_id"] for r in rows})
    pidx = {p: i for i, p in enumerate(patients)}
    lidx = {l: i for i, l in enumerate(lesions)}
    man = out / "manifest.csv"
    with open(man, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "img_id", "patient_id", "lesion_id", "lesion_key", "patient_idx", "lesion_idx",
                    "diagnostic", "y", "tone", "biopsed", "image_sha256", "archive"])
        for i, r in enumerate(rows):
            p = r["patient_id"]
            t = "NA" if (p in conflicts or not r["fitspatrick"]) else TONE_OF[r["fitspatrick"]]
            if r["diagnostic"] not in K.POSITIVE_DIAGNOSES + K.NEGATIVE_DIAGNOSES:
                raise SystemExit(f"unknown diagnosis {r['diagnostic']}")
            lk = p + "|" + r["lesion_id"]
            w.writerow([i, r["img_id"], p, r["lesion_id"], lk, pidx[p], lidx[lk], r["diagnostic"],
                        int(r["diagnostic"] in K.POSITIVE_DIAGNOSES), t, r["biopsed"], img_sha[i], member[r["img_id"]][0]])
    np.save(out / "features.npy", feats)
    man_sha, feat_sha = sha256_file(man), sha256_file(out / "features.npy")
    table_sha = sha256_bytes(f"{man_sha}\n{feat_sha}\n".encode())
    lesion_diag = {}
    for r in rows:
        lesion_diag.setdefault(r["patient_id"] + "|" + r["lesion_id"], set()).add(r["diagnostic"])
    meta = {"dataset": cfg["dataset"], "upstream": cfg["upstream"], "licence": cfg["licence"],
            "source_dir": str(src), "archives_sha256": zips, "metadata_sha256": meta_sha,
            "n_images": len(rows), "n_patients": len(patients), "n_lesions": len(lesions),
            "lesions_with_two_diagnoses": int(sum(len(v) > 1 for v in lesion_diag.values())),
            "lesion_ids_reused_across_patients": sum(1 for v in _lesion_owners(rows).values() if len(v) > 1),
            "tone_conflict_patients": conflicts,
            "images_sha256_list_sha256": sha256_bytes("".join(f"{r['img_id']}:{h}\n" for r, h in zip(rows, img_sha)).encode()),
            "manifest_sha256": man_sha, "features_sha256": feat_sha, "table_sha256": table_sha,
            "extractor": ex.describe(), "build_wall_s": time.time() - t0,
            "person_checks": person_checks(rows, feats, img_sha) if not a.limit else None,
            "limit": a.limit}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("n_images", "n_patients", "n_lesions", "table_sha256", "build_wall_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
