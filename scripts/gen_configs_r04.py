"""Revision 04 configs: the three new cells (source x representation), each with revision 03's matrix.

    python scripts/gen_configs_r04.py

configs/pilot/r04-<cell>-rep-{9650..9659}        NON-decisional pilot (9653-9659: R = 10 reachability), training seeds 9651-9670
configs/gate/r04-<cell>-rerun-9650               bit-identical re-run probe
configs/gate/r04-<cell>-permuted-labels          trivial-case probe
configs/campaign/r04-<cell>-rep-{9601..9610}     DECISIONAL, training seeds 9621-9640; refused by tsf.run unless
                                                 TSF_STAMPED_REVISION=5
Cells and their tables (data/prepare_r04.py): pad-monet, hiba-resnet, hiba-monet. The fourth cell, pad-resnet,
is revision 03's campaign (configs/campaign/rep-*), judged under stamp-v03 and not re-run.
"""
from __future__ import annotations

import os

import json, sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts")); sys.path.insert(0, str(CODE / "src"))
import gen_configs as G   # noqa: E402
from tsf import constants as K   # noqa: E402

CELLS = ("pad-monet", "hiba-resnet", "hiba-monet")
# revision 04 reachability pilot: 7 more NON-decisional repetitions per cell inside the pilot range P2 declared
# (9650-9670), so the no-tone-effect null can be read at the campaign's R = 10 before the stamp
PILOT_EXT = tuple(range(9653, 9660))
REVISION = 4            # pilot and gate configs: the revision they ran under (fits unchanged since)
CAMPAIGN_REVISION = 5   # D-015: the campaign runs under stamp-v05


def main() -> int:
    G.REVISION = REVISION
    for d in ("pilot", "gate", "campaign"):
        for f in (CODE / "configs" / d).glob("r04-*.yaml"):
            f.unlink()
    for cell in CELLS:
        td = f"{G.RUNS}/prepared-r04-{cell}"
        sha = json.loads((Path(os.path.expandvars(td)) / "meta.json").read_text())["table_sha256"]
        for s in K.PILOT_PARTITION_SEEDS + PILOT_EXT:
            G.write(CODE / f"configs/pilot/r04-{cell}-rep-{s}.yaml", G.base(td, sha, "pilot", [s], K.PILOT_TRAIN_SEEDS, cell=cell))
        s0 = K.PILOT_PARTITION_SEEDS[0]
        G.write(CODE / f"configs/gate/r04-{cell}-rerun-{s0}.yaml", G.base(td, sha, "gate", [s0], K.PILOT_TRAIN_SEEDS, cell=cell))
        G.write(CODE / f"configs/gate/r04-{cell}-permuted-labels.yaml",
                G.base(td, sha, "gate", [s0], K.PILOT_TRAIN_SEEDS[:3], label_permutation_seed=s0, cell=cell))
        G.REVISION = CAMPAIGN_REVISION
        for s in K.PARTITION_SEEDS:
            G.write(CODE / f"configs/campaign/r04-{cell}-rep-{s}.yaml", G.base(td, sha, "campaign", [s], K.TRAIN_SEEDS, cell=cell))
        G.REVISION = REVISION
        print(f"{cell}: configs against table {sha[:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
