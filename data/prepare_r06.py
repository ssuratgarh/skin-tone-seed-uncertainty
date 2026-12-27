#!/usr/bin/env python3
"""Revision 06 descriptor tables for MRA-MIDAS (D-025), in revision 03's table format (manifest.csv + features.npy +
meta.json; tsf.data.load reads them unchanged).

    midas-resnet  MIDAS clinical photographs, ImageNet ResNet-18 512-d : THIS code's extractor (src/tsf/descriptors.py)
    midas-monet   the same manifest, MONET 768-d                       : the sibling paper's pinned MONET extractor,
                                                                         run under its venv (read-only use)

Manifest rule (experiment-design.md §Revision 06; P1-identify/midas/midas-check.md):
  * rows of release_midas.csv with midas_iscontrol == "no" and midas_distance in the configured acquisitions;
  * class from midas_path (PAD-UFES-20's rule transferred); excluded paths and unlisted paths counted, not used;
  * patient = midas_record_id; lesion = (patient, midas_location, midas_path);
  * tone = the patient's released Fitzpatrick type (roman prefix of midas_fitzpatrick); a blank row does not contradict
    a released type; two different released types -> NA (revision 03's conflict rule);
  * the release's file names do not always match the files Redivis serves (case, .jpg/.jpeg, a "_cropped" variant):
    exact name, else a unique case-insensitive name, else a unique same-stem file that no release row names exactly;
    an ambiguous or missing file excludes the row (counted);
  * every file's MD5 equals the base64 md5_hash of Redivis's file index (data_index.csv) before it is read;
  * person check (instrument gate r04, F-R04-1): images whose ResNet-18-preprocessed tensors are byte-identical are one
    image; two record ids holding such a pair are one patient (union-find; reported).
Nothing of MIDAS leaves runs_root (Stanford research-use terms).
"""
from __future__ import annotations

import argparse, base64, csv, hashlib, json, os, subprocess, sys, time  # noqa: F401
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsf import constants as K  # noqa: E402
from tsf.paths import expand  # noqa: E402
from tsf.descriptors import sha256_bytes, sha256_file  # noqa: E402

HEADER = ["row", "img_id", "patient_id", "lesion_id", "lesion_key", "patient_idx", "lesion_idx",
          "diagnostic", "y", "tone", "biopsed", "image_sha256", "archive"]
ROMAN = [("vi ", "VI"), ("iv ", "IV"), ("v ", "V"), ("iii ", "III"), ("ii ", "II"), ("i ", "I")]


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def tone_of(s: str) -> str | None:
    for k, v in ROMAN:
        if s.startswith(k):
            return v
    return None


def stem(name: str) -> str:
    s = name.lower().rsplit(".", 1)[0]
    return s.replace("_cropped", "")


def resolve_files(rel, data_dir: Path):
    """release file name -> path relative to data/ (see the module docstring); returns (map, unresolved names)."""
    disk = {}
    for root, _, fs in os.walk(data_dir):
        for f in fs:
            rp = os.path.relpath(os.path.join(root, f), data_dir)
            if rp.startswith(".ipynb_checkpoints"):
                continue                      # notebook checkpoint copies, never named by a release row
            disk.setdefault(f, []).append(rp)
    names = [r["midas_file_name"] for r in rel]
    exact = {n for n in names if n in disk and len(disk[n]) == 1}
    unref = {f for f in disk if f not in set(names)}
    low, by_stem = {}, {}
    for f in unref:
        low.setdefault(f.lower(), []).append(f)
        by_stem.setdefault(stem(f), []).append(f)
    out, unresolved, how = {}, [], {"exact": 0, "case": 0, "stem": 0}
    used = set()
    for n in names:
        if n in exact:
            out[n] = disk[n][0]; how["exact"] += 1; continue
        c = low.get(n.lower(), [])
        kind = "case"
        if len(c) != 1:
            c = by_stem.get(stem(n), []); kind = "stem"
        if len(c) == 1 and c[0] not in used:
            out[n] = disk[c[0]][0]; used.add(c[0]); how[kind] += 1
        else:
            unresolved.append(n)
    return out, unresolved, how


def md5_index(d: Path):
    return {r["file_name"]: base64.b64decode(r["md5_hash"]).hex() for r in read_csv(d / "data_index.csv")}


def crop_hash(path: Path) -> str:
    from PIL import Image
    from torchvision.models import ResNet18_Weights
    if not hasattr(crop_hash, "tf"):
        crop_hash.tf = ResNet18_Weights.IMAGENET1K_V1.transforms()
    x = crop_hash.tf(Image.open(path).convert("RGB"))
    return hashlib.sha256(x.numpy().astype(np.float32).tobytes()).hexdigest()


def union(groups_pairs, ids):
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in groups_pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for p in ids:
        groups.setdefault(find(p), set()).add(p)
    return {p: "+".join(sorted(g, key=int)) for g in groups.values() for p in g}


def midas_rows(cfg):
    m = cfg["midas"]; d = Path(m["dir"])
    for f, k in (("release_midas.csv", "release_csv_sha256"), ("data_index.csv", "index_csv_sha256")):
        if sha256_file(d / f) != m[k]:
            raise SystemExit(f"{f}: sha256 differs from the pinned {m[k]}")
    rel = read_csv(d / "release_midas.csv")
    fmap, unresolved, how = resolve_files(rel, d / "data")
    md5 = md5_index(d)
    pos, neg, exc = set(m["positive_path"]), set(m["negative_path"]), set(m["excluded_path"])
    excluded = {}
    def drop(why):
        excluded[why] = excluded.get(why, 0) + 1
    # patient tone over ALL of the patient's rows (a released type is a patient attribute)
    ptypes = {}
    for r in rel:
        t = tone_of(r["midas_fitzpatrick"])
        if t:
            ptypes.setdefault(r["midas_record_id"], set()).add(t)
    keep = []
    for r in rel:
        if r["midas_iscontrol"] != "no":
            drop("control"); continue
        if r["midas_distance"] not in m["acquisitions"]:
            drop("acquisition " + r["midas_distance"]); continue
        p = r["midas_path"]
        if p in exc:
            drop("path " + p); continue
        if p not in pos | neg:
            drop("path " + (p or "blank")); continue
        if r["midas_file_name"] not in fmap:
            drop("file unresolved"); continue
        keep.append(r)
    data = d / "data"
    pairs, by_hash, info, same_patient = [], {}, {}, []
    t0 = time.time()
    for k, r in enumerate(keep):
        rp = fmap[r["midas_file_name"]]
        b = (data / rp).read_bytes()
        if hashlib.md5(b).hexdigest() != md5.get(rp):
            raise SystemExit(f"{rp}: MD5 differs from Redivis's file index")
        h = crop_hash(data / rp)
        info[r["midas_file_name"]] = (rp, sha256_bytes(b))
        if h in by_hash and by_hash[h][1] != r["midas_record_id"]:
            pairs.append({"images": [by_hash[h][0], r["midas_file_name"]],
                          "patients": [by_hash[h][1], r["midas_record_id"]]})
        elif h in by_hash:
            same_patient.append([by_hash[h][0], r["midas_file_name"]])
        by_hash.setdefault(h, (r["midas_file_name"], r["midas_record_id"]))
        if k % 250 == 0:
            print(f"person check {k}/{len(keep)}, {time.time() - t0:.0f}s", flush=True)
    merged = union([tuple(p["patients"]) for p in pairs], {r["midas_record_id"] for r in keep})
    mtypes = {}
    for pid, mid in merged.items():
        mtypes.setdefault(mid, set()).update(ptypes.get(pid, set()))
    patients = sorted(set(merged.values()), key=lambda s: int(s.split("+")[0]))
    lkey = lambda r: merged[r["midas_record_id"]] + "|" + r["midas_location"].strip() + "|" + r["midas_path"]
    lesions = sorted({lkey(r) for r in keep})
    pidx = {p: i for i, p in enumerate(patients)}; lidx = {l: i for i, l in enumerate(lesions)}
    keep.sort(key=lambda r: (pidx[merged[r["midas_record_id"]]], lkey(r), r["midas_distance"], r["midas_file_name"]))
    rows = []
    for n, r in enumerate(keep):
        mid = merged[r["midas_record_id"]]; ts = mtypes.get(mid, set())
        rows.append({"row": n, "img_id": r["midas_file_name"], "patient_id": mid,
                     "lesion_id": r["midas_location"].strip() + "|" + r["midas_path"], "lesion_key": lkey(r),
                     "patient_idx": pidx[mid], "lesion_idx": lidx[lkey(r)], "diagnostic": r["midas_path"],
                     "y": int(r["midas_path"] in pos), "tone": next(iter(ts)) if len(ts) == 1 else "NA",
                     "biopsed": True, "image_sha256": info[r["midas_file_name"]][1],
                     "archive": "mra-midas/data/" + info[r["midas_file_name"]][0]})
    meta = {"source": "MRA-MIDAS (Stanford release, Redivis dpx2-44ejgtftb v1.0), clinical photographs 15 cm / 30 cm",
            "release_csv_sha256": m["release_csv_sha256"], "index_csv_sha256": m["index_csv_sha256"],
            "excluded_images": excluded, "file_resolution": how, "unresolved_release_names": len(unresolved),
            "crop_identical_pairs": pairs, "crop_identical_same_patient": same_patient, "merged_persons": sorted({v for v in merged.values() if "+" in v}),
            "tone_conflict_patients": sorted(p for p, s in mtypes.items() if len(s) > 1),
            "record_ids": len(merged), "persons": len(patients)}
    return rows, meta


def counts(rows):
    by = {}
    for t in K.TONES:
        rs = [r for r in rows if r["tone"] == t]
        by[t] = {"images": len(rs), "patients": len({r["patient_id"] for r in rs}),
                 "positive_patients": len({r["patient_id"] for r in rs if int(r["y"]) == 1}),
                 "negative_patients": len({r["patient_id"] for r in rs if int(r["y"]) == 0})}
    return {"images": len(rows), "patients": len({r["patient_id"] for r in rows}),
            "lesions": len({r["lesion_key"] for r in rows}), "by_tone": by}


def write_table(out: Path, rows, feats, meta):
    out.mkdir(parents=True, exist_ok=True)
    man = out / "manifest.csv"
    with open(man, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(HEADER)
        for r in rows:
            w.writerow([r[k] for k in HEADER])
    np.save(out / "features.npy", feats.astype(np.float32))
    ms, fs = sha256_file(man), sha256_file(out / "features.npy")
    meta.update({"manifest_sha256": ms, "features_sha256": fs, "table_sha256": sha256_bytes(f"{ms}\n{fs}\n".encode()),
                 "shape": list(feats.shape), "counts": counts(rows)})
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"out": str(out), "table_sha256": meta["table_sha256"], "shape": meta["shape"]}))


def monet_features(cfg, rows, data_root: Path):
    """Run the sibling's dews.descriptors_monet.extract under its own venv on these images, in manifest order."""
    mo = cfg["monet"]
    sib_cfg = expand(yaml.safe_load((Path(mo["sibling_code"]) / mo["sibling_config"]).read_text()))
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"tsf-midas-monet-{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "paths.json").write_text(json.dumps([str(data_root / r["archive"].split("mra-midas/data/", 1)[1]) for r in rows]))
    (tmp / "ex.json").write_text(json.dumps({"ex": sib_cfg["extractor"], "weights_dir": sib_cfg["weights_dir"]}))
    code = ("import json,sys,numpy as np; sys.path.insert(0, sys.argv[1] + '/src');"
            "from dews.descriptors_monet import extract;"
            "P=json.load(open(sys.argv[2]+'/paths.json')); E=json.load(open(sys.argv[2]+'/ex.json'));"
            "F,info=extract(((p,open(p,'rb').read()) for p in P), E['ex'], E['weights_dir']);"
            "np.save(sys.argv[2]+'/F.npy',F); json.dump(info,open(sys.argv[2]+'/info.json','w'))")
    subprocess.run([mo["python"], "-I", "-c", code, mo["sibling_code"], str(tmp)], check=True, cwd=str(tmp))
    F = np.load(tmp / "F.npy")
    info = json.loads((tmp / "info.json").read_text())
    for r, i in zip(rows, info):
        if i["file_sha256"] != r["image_sha256"]:
            raise SystemExit(f"{r['img_id']}: MONET read different bytes")
    sib = sib_cfg["extractor"]
    return F, {"representation": "MONET image encoder, 768-d (the sibling's pinned extractor, its venv)",
               "monet_extractor": {k: sib[k] for k in sib}, "monet_weights_dir": sib_cfg["weights_dir"],
               "monet_weights_commit": sib_cfg.get("weights_commit"), "monet_python": mo["python"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data-r06.yaml")
    ap.add_argument("--cell", required=True, choices=["midas-resnet", "midas-monet"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest-from", help="midas-monet: the midas-resnet table directory (same manifest)")
    a = ap.parse_args()
    cfg = expand(yaml.safe_load(Path(a.config).read_text()))
    t0 = time.time()
    meta = {"design_revision": 6, "cell": a.cell, "config_sha256": sha256_file(a.config)}
    data_root = Path(cfg["midas"]["dir"]) / "data"
    if a.cell == "midas-resnet":
        rows, mm = midas_rows(cfg); meta.update(mm)
        from tsf.descriptors import Extractor
        ex = Extractor(threads=int(cfg["threads"])); bs = int(cfg["batch"])
        F = np.zeros((len(rows), 512), dtype=np.float32)
        for s in range(0, len(rows), bs):
            chunk = rows[s:s + bs]
            blobs = [(data_root / r["archive"].split("mra-midas/data/", 1)[1]).read_bytes() for r in chunk]
            for r, b in zip(chunk, blobs):
                if sha256_bytes(b) != r["image_sha256"]:
                    raise SystemExit(f"{r['img_id']}: bytes changed since the manifest was built")
            F[s:s + len(chunk)] = ex.batch(blobs)
            if s // bs % 10 == 0:
                print(f"{s + len(chunk)}/{len(rows)} images, {time.time() - t0:.0f}s", flush=True)
        meta.update({"representation": "ImageNet ResNet-18, 512-d (this code's extractor)", "extractor": ex.describe()})
    else:
        src = Path(a.manifest_from)
        rows = read_csv(src / "manifest.csv")
        smeta = json.loads((src / "meta.json").read_text())
        F, mm = monet_features(cfg, rows, data_root); meta.update(mm)
        meta.update({k: smeta[k] for k in ("source", "excluded_images", "file_resolution", "crop_identical_pairs",
                                           "crop_identical_same_patient", "merged_persons", "tone_conflict_patients",
                                           "record_ids", "persons")})
        meta["manifest_from"] = str(src / "manifest.csv"); meta["manifest_from_sha256"] = smeta["manifest_sha256"]
    meta["build_wall_s"] = time.time() - t0
    write_table(Path(a.out), rows, F, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
