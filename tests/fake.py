"""A small synthetic Table for unit tests only (never a result, never a run)."""
import numpy as np

from tsf.data import Table


def fake_table(n_patients=60, seed=0, signal=1.0):
    rng = np.random.default_rng(seed)
    X, y, pat, les, tone = [], [], [], [], []
    l = 0
    for p in range(n_patients):
        t = int(rng.integers(0, 7))
        for _ in range(int(rng.integers(1, 3))):          # lesions
            yl = int(rng.random() < 0.5)
            for _ in range(int(rng.integers(1, 3))):      # images
                x = rng.normal(0, 1, 512).astype(np.float32)
                x[:8] += signal * (2 * yl - 1)
                X.append(x); y.append(yl); pat.append(p); les.append(l); tone.append(t)
            l += 1
    X = np.array(X, dtype=np.float32); y = np.array(y); pat = np.array(pat); les = np.array(les); tone = np.array(tone)
    lesion_y = np.zeros(l, int); lesion_patient = np.zeros(l, int); lesion_tone = np.zeros(l, int)
    lesion_y[les] = y; lesion_patient[les] = pat; lesion_tone[les] = tone
    patient_y = np.zeros(n_patients, int); np.maximum.at(patient_y, pat, y)
    return Table(X, y, pat, les, tone, [f"img{i}" for i in range(len(y))], [f"P{p}" for p in range(n_patients)],
                 lesion_y, lesion_patient, lesion_tone, patient_y, "fake")
