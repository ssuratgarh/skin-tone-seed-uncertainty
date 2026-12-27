"""Instrument gate F-R04-1 (revision 04): HIBA images that are identical after preprocessing but carry two released
patient ids belong to ONE person in the table, so no repetition can put the same image content on both sides of a
fold. Runs on the built HIBA tables (skips if they are absent)."""
import csv, hashlib, json, os, unittest
from pathlib import Path

import numpy as np

RUNS = Path(os.path.expandvars(os.environ.get("TSF_RUNS", "${TSF_RUNS}")))
CELLS = ("hiba-resnet", "hiba-monet")


def manifest(cell):
    p = RUNS / f"prepared-r04-{cell}" / "manifest.csv"
    if not p.is_file():
        raise unittest.SkipTest(f"{p} not built")
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


class TestHibaGroups(unittest.TestCase):
    def test_hiba_cross_id_crop_duplicates_share_one_group(self):
        for cell in CELLS:
            rows = manifest(cell)
            meta = json.loads((RUNS / f"prepared-r04-{cell}" / "meta.json").read_text())
            pairs = meta["crop_identical_pairs"]
            self.assertGreaterEqual(len(pairs), 1, "the known crop-identical pair must be found")
            person = {r["img_id"]: r["patient_id"] for r in rows}
            for pr in pairs:
                a, b = pr["images"]
                self.assertEqual(person[a], person[b], f"{cell}: {a} and {b} are one image under two persons")

    def test_folds_keep_merged_person_together(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from tsf import data, partition, constants as K
        for cell in CELLS:
            manifest(cell)                                   # skips when the table is not built yet
            meta = json.loads((RUNS / f"prepared-r04-{cell}" / "meta.json").read_text())
            T = data.load(RUNS / f"prepared-r04-{cell}", meta["table_sha256"])
            idx = {i: k for k, i in enumerate(T.img_id)}
            for seed in K.PARTITION_SEEDS + K.PILOT_PARTITION_SEEDS:
                fold = partition.patient_folds(np.arange(len(T.PATIENTS)), T.patient_y, seed)
                for pr in meta["crop_identical_pairs"]:
                    a, b = (idx[i] for i in pr["images"])
                    self.assertEqual(fold[T.patient[a]], fold[T.patient[b]], f"{cell} seed {seed}")


if __name__ == "__main__":
    unittest.main()
