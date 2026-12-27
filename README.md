# Code — One Training Run Understates the Uncertainty of Skin-Tone Subgroup Estimates

Standalone code for the paper *One Training Run Understates the Uncertainty of Skin-Tone Subgroup Estimates: Seeds,
Patients and Support for Frozen-Feature Classifiers on Three Dermatology Sources*.

Two fixed heads (empirical risk minimisation, and the same head with a diagnosis-conditioned tone adversary) are
trained on frozen descriptors (ImageNet ResNet-18; MONET) of three sources (PAD-UFES-20, HIBA, MRA-MIDAS), cross-fitted
over patients with ten repetitions × twenty training seeds per cell. The same outputs are then audited: estimability
of every patient-level tone endpoint, each endpoint's seed half-width against its patient-bootstrap half-width (C2),
and a naive per-image analysis against a patient-level, support-restricted, simultaneous one (C1). No head is ranked.

Start with `DATASETS.md` (what to download, licences, access), then `EXPERIMENTS.md` (environment, order, commands,
wall-clock). `REPRODUCE.md` lists the expected outputs and tolerances and the clean-container image.

    src/tsf/      the package: data loading and hash checks, partitions, heads, analyses, stamped rules
    data/         table builders (PAD-UFES-20; HIBA and MONET re-ordering; MRA-MIDAS)
    scripts/      config generators, aggregation, rules, re-analyses, results index, macros, tables, figures
    configs/      every run's config (seeds, fixed settings, pinned table hashes)
    tests/        unit tests (`make test`)

Licence of this code: MIT (`LICENSE`). The data and the MONET weights keep their own licences (`DATASETS.md`):
CC BY 4.0 for PAD-UFES-20 and HIBA, the Stanford research-use terms for MRA-MIDAS, CC BY-NC-SA 4.0 for MONET.
