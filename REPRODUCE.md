# REPRODUCE — `tone-support-fairness-01`

Three stamped campaigns: revision 03 (`stamp-v03`, PAD-UFES-20 × ResNet-18, 10 repetitions), revision 05
(`stamp-v05`, PAD-UFES-20 × MONET, HIBA × ResNet-18, HIBA × MONET, 10 repetitions each) and revision 06 (`stamp-v06`,
all six cells {PAD-UFES-20, HIBA, MRA-MIDAS} × {ResNet-18, MONET} on fresh repetitions 9701–9710, the paper's headline).
MRA-MIDAS is obtained by the reader from Stanford AIMI (Redivis dataset dpx2-44ejgtftb v1.0, research-use terms); no
MRA-MIDAS byte, row or derived table is distributed with this code. Every printed number is a row
of `../results/results-index.json`; `make numbers` regenerates the manuscript macros, tables and figures from it.

## Environment (the campaign's, OB-22)

Executor `cpu-only` (research-srv desktop), Python 3.14, the pins in `requirements.txt` (numpy 2.5.4, scipy 1.18.1,
scikit-learn 1.9.1, pandas 3.1.0, Pillow 13.0.0, PyYAML 6.0.3, torch 2.13.0+cpu, torchvision 0.28.0+cpu); figures in a
second venv with matplotlib 3.11.2. The `upes-hpc` fallback (`legacy34-py311`, torch 2.6.0) is a different environment
and is not the one the campaigns ran in. Clean-container check: `P3-experiments/repro-check.md`.

## One path, in order

```
make env                                    # venv under runs_root (never in the synced tree)
make data                                   # PAD-UFES-20 -> ResNet-18 table; its SHA-256 is pinned in configs/
make data-r04                               # HIBA tone metadata (ISIC API, collection 251) + the three added tables
make data-r06                               # MRA-MIDAS -> two tables; then regenerates every r06 config (run it LAST:
                                            # `make data` removes other revisions' configs before commit 3900a4c)
git status --short configs                  # must print nothing: every rebuilt table matches its pinned hash
make test
TSF_STAMPED_REVISION=3 make campaign-r03    # 10 decisional repetitions (revision 03)
TSF_STAMPED_REVISION=5 make campaign-r04    # 30 decisional repetitions (revision 05)
TSF_STAMPED_REVISION=6 make campaign-r06    # 60 decisional repetitions (revision 06; commit 33b1275)
make aggregate aggregate-r04 aggregate-r06  # stamped aggregation and rules -> ../results/ (r06 -> ../results/r06/)
make numbers                                # error analysis, unit checks, family levels, index, macros, tables, figures
```

`make all` is the revision-03 path as first stamped. `make campaign` globs every campaign config and is refused for the
revision-05 configs under `TSF_STAMPED_REVISION=3`; use the two targets above. The MONET descriptors are read from the
companion study's pinned tables (`configs/data-r04.yaml`), not recomputed here; MRA-MIDAS's MONET table is extracted
with the companion study's extractor and venv (`configs/data-r06.yaml`), which this repository does not ship.

## Expected values and tolerances

| Artifact | Command | Expected | Tolerance |
|---|---|---|---|
| descriptor tables (6) | `make data data-r04 data-r06` | the `table_sha256` in each `configs/*/…yaml` (PAD × R18 `214ac2f8…`, MIDAS × R18 `c5fc60d3…`, MIDAS × MONET `f413445c…`) | bit-identical at 1 thread with the pinned torch/torchvision/Pillow |
| run outputs (`outputs.npz`, `metrics.json`) | `make campaign-r03 campaign-r04` | the stored runs under `runs_root/runs/campaign/` | bit-identical in the pinned environment |
| aggregates and verdicts | `make aggregate aggregate-r04` | `../results/{aggregate,verdicts,ingredients}.json`, `../results/r04/<cell>/…`, `r04/joint.json` | identical (bootstrap draws are seeded per draw, repetition and purpose) |
| verdicts | same | C1 (r03) CONFIRMED, C2 (r03) REFUTED; C1 (r05) REFUTED over 1 evaluable cell (PAD × MONET), HIBA cells NOT EVALUABLE; C2 (r05) REFUTED in 3 of 3; C1 (r06) MIXED over 2 evaluable cells (PAD × R18 CONFIRMED at D^sup = 8 = m_D, PAD × MONET REFUTED; HIBA and MIDAS NOT EVALUABLE), C2 (r06) REFUTED in 6 of 6 | exact |
| r06 aggregates and verdicts | `make aggregate-r06` | `../results/r06/<cell>/{aggregate,verdicts,ingredients}.json`, `verdicts.md`, `r06/joint.json` | identical except `cost.*` (reproduced 2026-12-17, repro-check §Revision 06) |
| printed core-hours (`\resSix*CoreH`, `\res*CoreH`) | any campaign | host-load dependent | not reproducible values; the 2026-12-17 container measured about 3× the host |
| error analysis, family levels, unit checks | `make numbers` | `../results/{error-analysis.json, family-levels/*.json, unit-checks.json}` | identical |
| results index, macros, tables | `make numbers` | `../results/results-index.json` values, `../../manuscript/results.tex`, `../../P4-draft/tables/*.tex` | identical values; provenance fields (commit, script commit) follow the checkout |
| figures | `make numbers` | `../../P4-draft/figures/*.pdf` | same plotted values; PDF bytes may differ by embedded timestamps |

## Clean container (OB-65, OB-67)

- **Image:** `docker.io/library/python@sha256:fdf871d39d588d384e803adde1436664fd3edef1edee65e75385d6336ab6f55b`
  (python:3.14-slim, image id `4b302a36e2e5…`; `podman image inspect` recorded in the repro logs).
- **Environment:** `pip install -r requirements.lock.txt` installs the full set observed in that container, where all
  60 revision-06 runs, every table and every r06 result reproduced bit-identically (2026-12-17). `requirements.txt`
  keeps the direct pins that `make env` uses.
- **Invocation:** the round-03 check (2026-12-18) saved its `podman run` line as `runs_root/repro-20261218/run.sh`
  (network off; the runs root and the inputs mounted read-only; a fresh clone of this repository). Run manifests
  written on the host carry `image_digest: null` because those runs were not containerised; the container checks
  record the digest in their logs.
- **Round-03 re-analyses (non-decisional):** `scripts/recipe_components.py`, `scripts/threshold_reset.py`,
  `scripts/threshold_split.py` each read the stored outputs and `results/r06/<cell>/aggregate.json`, e.g.
  `PYTHONPATH=src python scripts/threshold_split.py --results ../results/r06 --runs-root $RUNS/runs/campaign --out ../results/r06/threshold-split.json`.
