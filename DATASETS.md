# Datasets

Three dermatology sources, each read with two frozen representations (six cells). No image, metadata row or
derived table of any source is distributed with this code: every source is fetched by the reader from its
provider, and every table this code builds is checked against the SHA-256 pinned in `configs/` before a run reads
it. A table whose hash differs is refused (`tsf.data.load`), so a reader knows at once whether they hold the
paper's data.

Put the downloads under one directory and export it as `TSF_DATA` (see `EXPERIMENTS.md`, Environment):

    ${TSF_DATA}/pad-ufes-20/     imgs_part_1.zip imgs_part_2.zip imgs_part_3.zip metadata.csv
    ${TSF_DATA}/mra-midas/       the release CSV and index CSV and the image folders, as Redivis delivers them

## PAD-UFES-20 (cells PAD × ResNet-18, PAD × MONET)

- **What:** smartphone photographs of skin lesions with clinician-recorded Fitzpatrick type and patient and lesion
  identifiers; 2,298 images of 1,373 patients. Read by `make data` (ResNet-18 table) and `make data-r04` (MONET table).
- **Where:** Mendeley Data, version 1, `doi:10.17632/zr7vgbcyr2.1`, https://data.mendeley.com/datasets/zr7vgbcyr2/1
  (canonical; no mirror is used).
- **Licence:** CC BY 4.0, as the Mendeley Data record states. Cite: Pacheco et al., *Data in Brief* 32:106221 (2020).
- **Components:** TAKEN — the three image archives and `metadata.csv`. SKIPPED — nothing else is read.
- **Integrity:** the archives' SHA-256 published by the record are pinned in `configs/data.yaml`
  (`0ab44f60…2dca`, `e2d9a3cb…a60b`, `ecc4ef10…0d2c`); the built ResNet-18 table must hash to
  `214ac2f81f85f871e52e4044a29ec6bbeac20bedbd5c01b4db673639ba737176`.
- **Access:** open download, no registration.

## HIBA — Hospital Italiano de Buenos Aires (cells HIBA × ResNet-18, HIBA × MONET)

- **What:** dermoscopic images of the ISIC Archive collection 251 (1,270 dermoscopic of 1,616 images; the 346
  clinical images are another modality and are not used), with a Fitzpatrick type and a patient identifier per image.
- **Where:** ISIC Archive, collection 251, `doi:10.34970/587329`, fetched through the public ISIC API by the companion
  code base (below; its `make r03-fetch`), and the tone metadata by this code (`data/fetch_hiba_tone.py`, `make data-r04`).
- **Licence:** CC BY 4.0. Cite: Ricci Lara et al., *Scientific Data* 10:712 (2023).
- **Integrity:** the companion's manifest `40f4e55a…156f` (`configs/data-r04.yaml`); built tables `a8b64a02…` (ResNet-18)
  and `58c796a0…` (MONET), pinned in the r04/r06 configs.
- **Access:** open, through the ISIC API; no registration.

## MRA-MIDAS (cells MIDAS × ResNet-18, MIDAS × MONET)

- **What:** the Stanford release of the Multimodal Image Dataset for AI-based Skin Cancer: biopsy-confirmed lesions
  photographed clinically (15 cm and 30 cm) and dermoscopically, with a Fitzpatrick type and a record identifier per
  patient. This code reads the two clinical acquisitions only and excludes, counted, unbiopsied controls, dermoscopic and
  patient-portal images, "malignant, other" lesions and file names that resolve to no file (`configs/data-r06.yaml`).
- **Where:** Stanford AIMI on Redivis, dataset `dpx2-44ejgtftb`, version 1.0 (`doi:10.71718/15nz-jv40`).
  Cite: Chiou et al., medRxiv `doi:10.1101/2024.06.27.24309562` (2024).
- **Licence and conditions, as the provider states them:** Stanford University School of Medicine Dataset Research Use
  Terms — non-commercial research use, no redistribution. Read the terms on the Redivis page before downloading; this
  code keeps every derived table under `${TSF_RUNS}` and writes nothing from this source elsewhere.
- **Access procedure:** create a Redivis account, request access to the dataset on its page and accept the research-use
  terms; the provider reviews each request, so **access is not immediate: request it before anything else**, and run
  the PAD-UFES-20 and HIBA cells while it is pending.
- **Integrity:** release CSV `ee26aabd…e881` and index CSV `f20a4347…e0e8` (`configs/data-r06.yaml`); built tables
  `c5fc60d3…` (ResNet-18) and `f413445c…` (MONET).

## Representations

- **ResNet-18 (ImageNet):** torchvision `ResNet18_Weights.IMAGENET1K_V1`, the weights' own transform, the 512-d pooled
  layer; downloaded by torchvision into `${TSF_RUNS}/torch-home` on first use (BSD-3-Clause, torchvision).
- **MONET:** CLIP ViT-L/14 image encoder, 768-d projected image embedding; Kim et al., *Nat. Med.* 30:1154 (2024);
  Hugging Face `suinleelab/monet` at commit `1d1efd0b8d61bde82cde22d2e93c28d73441f29e`; **CC BY-NC-SA 4.0,
  non-commercial**; weights are not redistributed. The MONET tables of PAD-UFES-20 and HIBA are built by the companion
  code base and re-ordered here to this study's manifests by image id; the MIDAS MONET table is extracted here with the
  companion's pinned extractor run in the companion's environment (`data/prepare_r06.py`).

## The companion code base

The HIBA images and manifest and the MONET extractor come from the companion study's code base
(`dermatology-error-weight-stability-01`, released alongside this one). Check it out at the commit named in its
release, export its checkout as `TSF_COMPANION_CODE` and its runs root as `TSF_COMPANION_RUNS`, and run its
`make env`, `make r03-fetch`, `make r03-data` and its MONET (revision 04) data targets first; its `DATASETS.md` gives
the details. This code then reads `${TSF_COMPANION_RUNS}/prepared-r04-pad`, `…/prepared-r04-hiba` and
`…/data/hiba/` read-only and checks each against the hashes in `configs/data-r04.yaml`.
