# Independent dataset source review

Prepared 6 December 2026. No new classifier was trained or evaluated, and no new held-out model performance was inspected.

## Selected candidate

Women's E-Commerce Clothing Reviews is a suitable independent text-plus-tabular classification candidate. The target is the recorded binary `Recommended IND`, with `Title` and `Review Text`, reviewer `Age`, and three product-category fields as proposed predictors. It is independent of the railway corpus but does not validate temporal railway generalization.

The original Kaggle uploader describes anonymized commercial reviews and identifies the underlying commercial source as anonymous. The uploader advertises **CC0: Public Domain**. The live page requires JavaScript for readable content through this environment; the search service's primary-page retrieval returned the uploader's schema, provenance, and license fields. This verifies the published metadata claim, not ownership of the original commercial material.

Primary source: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

The Gu and Budhkar (2021) paper uses this dataset for recommendation classification. Its official code repository distributes a full CSV copy and links the upstream Kaggle dataset. That copy offers a credential-free pinned download route. The repository's Apache-2.0 software license is separate from the dataset's advertised upstream terms.

Paper: https://aclanthology.org/2021.maiworkshop-1.10.pdf

Author repository: https://github.com/georgian-io/Multimodal-Toolkit

## Pinned acquisition identity

- Repository commit: `a9df7291491b9fbcfd2c578eab73390a15868f75`
- Commit author date reported by GitHub: 30 October 2024.
- Path: `datasets/Womens_Clothing_E-Commerce_Reviews/Womens Clothing E-Commerce Reviews.csv`
- Bytes: `8483448`
- Git blob SHA-1: `fbc03e5353458fd51f9eae90a2d0eb6ec8d2418f`
- Expected rows from upstream metadata: `23486`
- Credential-free URL: https://raw.githubusercontent.com/georgian-io/Multimodal-Toolkit/a9df7291491b9fbcfd2c578eab73390a15868f75/datasets/Womens_Clothing_E-Commerce_Reviews/Womens%20Clothing%20E-Commerce%20Reviews.csv

The GitHub connector verified the raw header, blob identity, file size in the repository tree, and pinned commit. The data-audit script verifies the downloaded object's Git blob framing and hash, then records SHA-256. Its source identity is the pinned authors' mirror; it does not claim byte identity with a separately downloaded Kaggle archive. The similarly named `original_data.csv` in the repository is a different byte object and is deliberately not accepted by this script.

## Predictor and grouping decisions

The authors' published `column_info.json` includes `Rating`, `Age`, and `Positive Feedback Count` as numerical predictors. The proposed independent experiment excludes `Rating` because it is a concurrent outcome proxy and excludes `Positive Feedback Count` because it describes later responses from other customers. These are prospective protocol choices for this new task, not claims that the original binary target is mathematically identical to the rating. They also mean this experiment would not reproduce the published clothing results exactly.

`Clothing ID` and the source row index are identity/grouping fields, excluded from predictors. There are no timestamps in the schema. A product-grouped evaluation would test generalization across product groups, with explicit duplicate-text controls. It would not be a temporal split or a prospective recommendation forecast.

The delivered audit forms two candidate component graphs: shared nonmissing `Clothing ID` plus identical normalized `(Title, Review Text)` pairs, and shared product identifiers plus identical nonblank normalized review bodies. It reports conflicting labels, changed-title duplicate bodies, and component sizes without selecting either policy or creating splits. The body-only graph's title-only rows have product edges only. Aggressive duplicate grouping can create large connected components. The audit flags any component above 70% as blocking an unsplit 70/15/15 allocation candidate and also flags insufficient class-supporting groups for a three-way both-class allocation. The 70/15/15 fractions are a feasibility reference, not a frozen split.

Training-only imputation, scaling, and category vocabularies must be fitted after the split is frozen. The audit does not fit processors or choose a model from outcomes.

## Deliverable checks

The acquisition/audit script is `railway_independent_data_audit_20261206.py`. It uses only the Python standard library and supports `--csv` for an exact local copy. It writes the CSV to `private_inputs` within a new output folder, then writes metadata and a review ZIP that excludes dataset rows and raw narratives. It creates no training/validation/test files.

All 14 local tests pass, including changed-title body duplicates, generic-body giant-component flags, a synthetic full export, refusal to overwrite an existing audit directory, rejection of altered source bytes, duplicate/product transitivity, conflicting labels, numeric validity, and narrative exclusion. Python 3.8 syntax checks pass. The actual 23,486-row CSV has not been downloaded or audited in this workspace.

## Alternative routes

The AutoGluon authors' benchmark repository also includes a clothing task, but it changes the target to rating regression and distributes modified versions under CC BY-NC-SA with upstream terms retained. It is therefore not the preferred source for the proposed binary recommendation task.

Benchmark provenance/license: https://github.com/sxjscience/automl_multimodal_benchmark

A Hugging Face repack is publicly available with a CC0 dataset card, but uses Parquet and introduces an additional repack/provenance layer. The authors' original CSV mirror is simpler for the existing Python 3.8 environment.

Repack card: https://huggingface.co/datasets/chibifire/kaggle-womens-ecom-clothing-reviews
