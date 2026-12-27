"""Revision 06 configs (D-024/D-025): six cells re-fitted on fresh repetitions; the MIDAS pilot and probes.

    python scripts/gen_configs_r06.py

configs/pilot/r06-<midas cell>-rep-{9750..9759}   NON-decisional MIDAS pilot, training seeds 9751-9770
configs/gate/r06-<midas cell>-rerun-9750          bit-identical re-run probe
configs/gate/r06-<midas cell>-permuted-labels     trivial-case probe
configs/campaign/r06-<cell>-rep-{9701..9710}      DECISIONAL, training seeds 9721-9740, all six cells; refused by
                                                  tsf.run unless TSF_STAMPED_REVISION=6
Tables: pad-resnet = revision 03's (configs/data.yaml); pad-monet, hiba-* = revision 04's; midas-* = data/prepare_r06.py.
"""
from __future__ import annotations

import os

import json, sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts")); sys.path.insert(0, str(CODE / "src"))
import gen_configs as G   # noqa: E402
from tsf import constants as K   # noqa: E402

REVISION = 6


def table_dir(cell: str) -> str:
    if cell == "pad-resnet":
        return f"{G.RUNS}/prepared"
    return f"{G.RUNS}/prepared-r0{6 if cell.startswith('midas') else 4}-{cell}"


def main() -> int:
    G.REVISION = REVISION
    for d in ("pilot", "gate", "campaign"):
        for f in (CODE / "configs" / d).glob("r06-*.yaml"):
            f.unlink()
    for cell in K.CELLS_R06:
        td = table_dir(cell)
        sha = json.loads((Path(os.path.expandvars(td)) / "meta.json").read_text())["table_sha256"]
        if cell.startswith("midas"):
            for s in K.PILOT_PARTITION_SEEDS_R06:
                G.write(CODE / f"configs/pilot/r06-{cell}-rep-{s}.yaml",
                        G.base(td, sha, "pilot", [s], K.PILOT_TRAIN_SEEDS_R06, cell=cell))
            s0 = K.PILOT_PARTITION_SEEDS_R06[0]
            G.write(CODE / f"configs/gate/r06-{cell}-rerun-{s0}.yaml",
                    G.base(td, sha, "gate", [s0], K.PILOT_TRAIN_SEEDS_R06, cell=cell))
            G.write(CODE / f"configs/gate/r06-{cell}-permuted-labels.yaml",
                    G.base(td, sha, "gate", [s0], K.PILOT_TRAIN_SEEDS_R06[:3], label_permutation_seed=s0, cell=cell))
        for s in K.PARTITION_SEEDS_R06:
            G.write(CODE / f"configs/campaign/r06-{cell}-rep-{s}.yaml",
                    G.base(td, sha, "campaign", [s], K.TRAIN_SEEDS_R06, cell=cell))
        print(f"{cell}: configs against table {sha[:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
