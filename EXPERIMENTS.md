# Experiments — the order to run things in

Everything ran on one workstation (`cpu-only`: AMD Ryzen 5 7600, 6 cores / 12 threads, no GPU), one thread per run,
deterministic algorithms. A decisional run takes about 45 s wall-clock; each campaign below is about 0.1 h.

## 0. Layout and environment

The scripts write beside the code base, as in the research tree. Make this layout once:

    mkdir -p work/P3-experiments work/P4-draft/tables work/P4-draft/figures work/manuscript
    cp -r code work/P3-experiments/code && cp -r stamp-v03 stamp-v05 stamp-v06 work/P3-experiments/
    cd work/P3-experiments/code

Export four roots (no path is written into the code; `src/tsf/paths.py` expands them and stops on an unset one):

    export TSF_RUNS=/path/to/tsf-runs                     # tables, runs, venvs, torch home (several GB)
    export TSF_DATA=/path/to/datasets                     # see DATASETS.md
    export TSF_COMPANION_RUNS=/path/to/companion-runs     # the companion code base's runs root
    export TSF_COMPANION_CODE=/path/to/companion/code     # the companion code base's checkout

    make env          # python3 -m venv ${TSF_RUNS}/venv + requirements.txt (Python 3.14)
    make test         # 49 unit tests, seconds

`requirements.txt` holds the direct pins (numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0, Pillow 13.0.0,
PyYAML 6.0.3, torch 2.13.0+cpu, torchvision 0.28.0+cpu); `requirements.lock.txt` is the full set of the clean
container (`python:3.14-slim`, digest in `REPRODUCE.md`) in which every revision-06 run reproduced bit-identically.
Figures use a second venv, `${TSF_RUNS}/venv-fig`, with matplotlib 3.11.2.

## 1. Data — in this order

| step | command | wall-clock (paper's executor) | produces |
|---|---|---|---|
| PAD-UFES-20 × ResNet-18 | `make data` | 173 s | `${TSF_RUNS}/prepared`, revision-03 configs |
| HIBA tone metadata, PAD × MONET, HIBA × ResNet-18, HIBA × MONET | `make data-r04` | 160 s | `${TSF_RUNS}/prepared-r04-*`, revision-05 configs |
| MRA-MIDAS × ResNet-18, × MONET | `make data-r06` | 1,254 s | `${TSF_RUNS}/prepared-r06-midas-*`, **every** revision-06 config |

After `make data`, the label-only commission (read by `make numbers`):

    mkdir -p ../gate && PYTHONPATH=src ${TSF_RUNS}/venv/bin/python scripts/commission.py --table-dir ${TSF_RUNS}/prepared --out ../gate/commission.json

Run `make data-r06` **last**: it regenerates the revision-06 configs, and `make data` rewrites the configs of its own
revision. Then `git diff configs` (or a checksum of `configs/`) must show nothing: each rebuilt table matched its
pinned hash.

## 2. Sanity

`make test`, and the hash check above. A table that is not the paper's is refused before any model trains.

## 3. The campaigns (decisional; refused unless `TSF_STAMPED_REVISION` names the stamp)

| campaign | command | runs | wall-clock | produces |
|---|---|---|---|---|
| revision 03 (PAD × ResNet-18) | `TSF_STAMPED_REVISION=3 make campaign-r03` | 10 | 0.12 h | `${TSF_RUNS}/runs/campaign/rep-96*` |
| revision 05 (three added cells) | `TSF_STAMPED_REVISION=5 make campaign-r04` | 30 | 0.29 h | `…/r04-<cell>-rep-96*` |
| revision 06 (six cells, headline) | `TSF_STAMPED_REVISION=6 make campaign-r06` | 60 | 0.70 h | `…/r06-<cell>-rep-97*` |

Core-hours equal wall-clock hours here (one core per run). Then the stamped aggregation and rules:

    make aggregate aggregate-r04 aggregate-r06      # -> ../results/ (verdicts.json, joint.json per revision)

Expected verdicts: C2 REFUTED in every cell of every revision; C1 CONFIRMED (revision 03), REFUTED over one evaluable
cell (revision 05), MIXED over two evaluable cells (revision 06: PAD × ResNet-18 CONFIRMED, PAD × MONET REFUTED;
HIBA and MRA-MIDAS NOT EVALUABLE).

## 4. Non-decisional re-analyses, tables and figures

    PYTHONPATH=src ${TSF_RUNS}/venv/bin/python scripts/recipe_components.py  --results ../results/r06 --runs-root ${TSF_RUNS}/runs/campaign --out ../results/r06/recipe-components.json
    PYTHONPATH=src ${TSF_RUNS}/venv/bin/python scripts/threshold_reset.py    --results ../results/r06 --runs-root ${TSF_RUNS}/runs/campaign --out ../results/r06/threshold-reset.json
    PYTHONPATH=src ${TSF_RUNS}/venv/bin/python scripts/threshold_split.py    --results ../results/r06 --runs-root ${TSF_RUNS}/runs/campaign --out ../results/r06/threshold-split.json
    make numbers      # error analysis, family levels, results index, manuscript macros, tables, figures

`make numbers` writes `../results/results-index.json`, `../../manuscript/results.tex` and every table and figure the
paper prints, from the results alone, so a number here and a number in the paper cannot disagree. (`make probes`,
`probes-r04`, `probes-r06` and the pilot targets re-run the instrument gates; they decide nothing.)

## The fixed part

Seeds, partitions, thresholds, the decision width and the decision rules live in `configs/` and `src/tsf/constants.py`
and are the paper's **stamped** designs (`stamp-v03`, `stamp-v05`, `stamp-v06`, beside the code). A run refuses a
config whose fixed block differs from the constants. Changing a seed or a threshold changes what a result means: a
verdict obtained that way is no longer the paper's.
