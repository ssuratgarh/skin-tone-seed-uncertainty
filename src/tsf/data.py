"""Load the hashed descriptor table written by data/prepare.py; refuse a table whose hash differs."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as K


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Table:
    X: np.ndarray            # (n_images, 512) float32  features
    y: np.ndarray            # (n_images,) 0/1        y of the image's lesion
    patient: np.ndarray      # (n_images,) patient index
    lesion: np.ndarray       # (n_images,) lesion index (patient_id|lesion_id)
    tone: np.ndarray         # (n_images,) index into K.TONES (6 = NA)
    img_id: list
    PATIENTS: list
    lesion_y: np.ndarray     # (n_lesions,)
    lesion_patient: np.ndarray
    lesion_tone: np.ndarray
    patient_y: np.ndarray    # 1 if the patient holds any positive lesion (stratification label)
    sha256: str


def load(table_dir, want_sha: str | None) -> Table:
    from .paths import expand   # a config's table_dir may name ${TSF_RUNS} (release copy); a no-op otherwise
    d = Path(expand(str(table_dir)))
    man_sha, feat_sha = _sha(d / "manifest.csv"), _sha(d / "features.npy")
    got = hashlib.sha256(f"{man_sha}\n{feat_sha}\n".encode()).hexdigest()
    if want_sha is not None and got != want_sha:
        raise SystemExit(f"descriptor table {d}: sha256 {got} != pinned {want_sha}")
    with open(d / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.load(d / "features.npy")
    y = np.array([int(r["y"]) for r in rows], dtype=np.int64)
    patient = np.array([int(r["patient_idx"]) for r in rows], dtype=np.int64)
    lesion = np.array([int(r["lesion_idx"]) for r in rows], dtype=np.int64)
    tone = np.array([K.TONES.index(r["tone"]) for r in rows], dtype=np.int64)
    n_p, n_l = patient.max() + 1, lesion.max() + 1
    PATIENTS = [None] * n_p
    for r in rows:
        PATIENTS[int(r["patient_idx"])] = r["patient_id"]
    lesion_y = np.full(n_l, -1); lesion_patient = np.full(n_l, -1); lesion_tone = np.full(n_l, -1)
    for i in range(len(rows)):
        l = lesion[i]
        if lesion_y[l] not in (-1, y[i]) or lesion_patient[l] not in (-1, patient[i]):
            raise SystemExit(f"lesion {l} is inconsistent across its images")
        lesion_y[l], lesion_patient[l], lesion_tone[l] = y[i], patient[i], tone[i]
    patient_y = np.zeros(n_p, dtype=np.int64)
    np.maximum.at(patient_y, patient, y)
    return Table(X, y, patient, lesion, tone, [r["img_id"] for r in rows], PATIENTS,
                 lesion_y, lesion_patient, lesion_tone, patient_y, got)
