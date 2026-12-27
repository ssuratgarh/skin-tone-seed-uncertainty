"""Entry point: one config -> one run directory (one or more cross-fit repetitions).

    python -m tsf.run --config configs/pilot/rep-9650.yaml --out <runs_root>/<slug>/runs

Writes <out>/<phase>/<config stem>/: run.json, metrics.json (per-seed lesion macro-F1, selected
epochs — measured values only) and outputs.npz (out-of-fold image probabilities P[seed, head, image]
and the label vector used, per repetition) — the material every analysis reads. Resumable: a run
whose metrics.json exists at the same clean commit and config hash is skipped.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import yaml

from . import constants as K, data, manifest
from .paths import expand
from .partition import run_repetition


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg_path = Path(a.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    commit, dirty = manifest.git_state()
    rdir = Path(a.out) / cfg["phase"] / cfg_path.stem
    if (rdir / "metrics.json").exists() and (rdir / "run.json").exists():
        old = json.loads((rdir / "run.json").read_text())
        if old.get("commit") == commit and not old.get("dirty") and not dirty and old.get("config_sha256") == cfg_hash:
            print(f"skip {rdir} (complete at {commit[:10]})"); return 0
    if int(cfg["design_revision"]) < 1:
        raise SystemExit("config carries no design_revision")
    if cfg["phase"] == "campaign" and os.environ.get("TSF_STAMPED_REVISION") != str(cfg["design_revision"]):
        raise SystemExit("campaign configs run only under a stamp: set TSF_STAMPED_REVISION to the stamped revision")
    want = {"hidden_width": K.HIDDEN_WIDTH, "epochs": K.N_EPOCHS, "batch": K.BATCH_SIZE, "lr": K.LEARNING_RATE,
            "weight_decay": K.WEIGHT_DECAY, "lambda_adv": K.LAMBDA_ADV, "threshold": K.THRESHOLD, "n_folds": K.N_FOLDS}
    if cfg.get("fixed") != want:
        raise SystemExit(f"config 'fixed' block {cfg.get('fixed')} differs from the code's constants {want}")
    ex = manifest.executor()
    rdir.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z"); t0 = time.time()
    table_dir = os.environ.get("TSF_TABLE_DIR") or expand(cfg["table_dir"])
    T = data.load(table_dir, cfg["table_sha256"])
    reps, arrays = [], {}
    for s in cfg["seeds"]:
        t1 = time.time()
        P, summ, y = run_repetition(T, int(s), [int(x) for x in cfg["train_seeds"]], list(cfg["heads"]),
                                    label_perm_seed=cfg.get("label_permutation_seed"))
        summ["seed"] = int(s); summ["wall_s"] = time.time() - t1
        reps.append(summ)
        arrays[f"{s}|P"] = P; arrays[f"{s}|y"] = y
        print(f"repetition {s}: {summ['wall_s']:.1f}s", flush=True)
    wall = time.time() - t0
    np.savez_compressed(rdir / "outputs.npz", **arrays)
    (rdir / "metrics.json").write_text(json.dumps({"per_repetition": reps}) + "\n")
    env = manifest.env_info()
    run = {"run_id": f"{cfg['phase']}/{cfg_path.stem}", "cmd": " ".join([sys.executable, "-m", "tsf.run"] + (argv or sys.argv[1:])),
           "config": cfg, "config_path": str(cfg_path), "config_sha256": cfg_hash,
           "seed": int(cfg["seeds"][0]), "seeds": [int(s) for s in cfg["seeds"]], "train_seeds": cfg["train_seeds"],
           "commit": commit, "dirty": dirty, "revision": int(cfg["design_revision"]), "executor": ex,
           "image_digest": None, "hardware": manifest.hardware(), "cores": int(os.environ.get("TSF_CORES", "1")),
           "wall_time_s": wall, "env_hash": env["env_hash"], "env": env["packages"], "table_sha256": T.sha256,
           "table_dir_used": str(table_dir), "account": os.environ.get("PI_ACCOUNT"), "pbs_job": os.environ.get("PBS_JOBID"),
           "started_at": started, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "decisional": cfg["phase"] == "campaign"}
    (rdir / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
