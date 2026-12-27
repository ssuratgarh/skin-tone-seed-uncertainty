"""Generate every config from constants + the pinned table hash (the matrix is data, not code).

    python scripts/gen_configs.py [--table-dir DIR]

configs/pilot/    rep-9650, rep-9651, rep-9652: three pilot repetitions, ERM and GRL at fixed settings,
                  training seeds 9651-9670 (the pilot range declared at P2).
configs/gate/     rerun-9650 (probe 0: bit-identical re-run) and permuted-labels (trivial case).
configs/campaign/ rep-9601 ... rep-9610 with training seeds 9621-9640 — DECISIONAL, refused by tsf.run
                  unless TSF_STAMPED_REVISION is set.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from tsf import constants as K   # noqa: E402

RUNS = "${TSF_RUNS}"
REVISION = 3


def base(td, sha, phase, seeds, train_seeds, **kw):
    c = {"design_revision": REVISION, "phase": phase, "seeds": list(seeds), "train_seeds": list(train_seeds),
         "heads": list(K.HEADS),
         "fixed": {"hidden_width": K.HIDDEN_WIDTH, "epochs": K.N_EPOCHS, "batch": K.BATCH_SIZE, "lr": K.LEARNING_RATE,
                   "weight_decay": K.WEIGHT_DECAY, "lambda_adv": K.LAMBDA_ADV, "threshold": K.THRESHOLD, "n_folds": K.N_FOLDS},
         "analysis": {"alpha": K.ALPHA, "decision_width": K.DECISION_WIDTH, "seed_share_max": K.SEED_SHARE_MAX,
                      "n_patient_boot": K.N_PATIENT_BOOT, "n_image_boot": K.N_IMAGE_BOOT, "n_two_stage_boot": K.N_TWO_STAGE_BOOT,
                      "boot_seed_base": K.BOOT_SEED_BASE},
         "table_dir": td, "table_sha256": sha}
    c.update(kw)
    return c


def write(p: Path, c: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(c, sort_keys=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-dir", default=f"{RUNS}/prepared")
    a = ap.parse_args(argv)
    meta = json.loads((Path(a.table_dir) / "meta.json").read_text())
    sha, td = meta["table_sha256"], a.table_dir
    for d in ("pilot", "gate", "campaign"):
        for f in (CODE / "configs" / d).glob("*.yaml"):
            if not f.name.startswith(("r04-", "r06-")):  # revisions 04 and 06 own theirs (gen_configs_r04/_r06.py);
                # repro-check 2026-12-17: without "r06-" here `make data` removed the revision-06 configs
                f.unlink()
    for s in K.PILOT_PARTITION_SEEDS:
        write(CODE / f"configs/pilot/rep-{s}.yaml", base(td, sha, "pilot", [s], K.PILOT_TRAIN_SEEDS))
    s0 = K.PILOT_PARTITION_SEEDS[0]
    write(CODE / f"configs/gate/rerun-{s0}.yaml", base(td, sha, "gate", [s0], K.PILOT_TRAIN_SEEDS))
    write(CODE / "configs/gate/permuted-labels.yaml", base(td, sha, "gate", [s0], K.PILOT_TRAIN_SEEDS[:3], label_permutation_seed=s0))
    for s in K.PARTITION_SEEDS:
        write(CODE / f"configs/campaign/rep-{s}.yaml", base(td, sha, "campaign", [s], K.TRAIN_SEEDS))
    print(f"configs written against table {sha[:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
