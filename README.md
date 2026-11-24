# DiaFed — thesis experiment repository

This repository organizes the **existing** notebook experiments from the supplied thesis archive; it does not claim to contain a newly tested/re-runnable Python package. The repository should remain **private until thesis submission**.

## Notebook order

1. `01_followup_audit.ipynb` — follow-up horizon feasibility
2. `02_data_cleaning_eda.ipynb` — cleaning, cohort and EDA
3. `03_client_preparation.ipynb` — federated client and feature preparation
4. `04_survival_fedavg_and_baselines.ipynb` — survival Flower FedAvg/FedProx and baselines (also covers intended stage 05)
5. `06_feature_heterogeneity.ipynb` — union-schema feature masks
6. `07_diafed.ipynb` — correlated-anchor DiaFed experiment
7. `08_data_scarcity.ipynb` — data-scarcity experiment
8. `08b_data_scarcity_early_stopping.ipynb` — early stopping validation fix
9. `09_core_features.ipynb` — clinical core features sensitivity
10. `10_fixed_3year.ipynb` — fixed three-year sensitivity
11. `11_no_pooled_client.ipynb` — removing pooled client sensitivity
12. `12_bootstrap_scalability.ipynb` — bootstrap and scalability

## Existing results

Original saved notebook outputs (model logs, aggregate tables, and figures) have been **retained where they passed an automated privacy filter**; outputs mentioning patient IDs and other suspect dumps were removed. No experiments were rerun and no numeric results were invented. The original, unchanged archive is the definitive private backup. Additional original CSV and PNG artifacts are under `results/tables/<stage>/` and `results/figures/<stage>/`.

## Dataset

The dataset is **not checked in**. See [`data/README.md`](data/README.md) and the original Dryad DOI https://doi.org/10.5061/dryad.ft8750v.

## Reproducibility and security

Notebook paths still refer to earlier Colab/Jupyter environments; `config/settings.yaml` is a starter template and is not yet wired into them. `requirements.txt` is likewise a placeholder pending recovery of actually tested package versions. Notebook-derived functions are now extracted to `src/`, but notebooks have not been switched over to import them or regression-tested.

**Before sharing publicly, manually inspect every notebook output, figure and CSV for possible reidentification, small-cell disclosures, sensitive metadata, and data-source terms.** Filename and column-name screening alone is not sufficient. A private GitHub repository is not a substitute for access control or data sharing approval.

See `docs/FILE_AUDIT.md` for details of retained and excluded artifacts.

## View saved results on GitHub

Open notebooks directly: saved, screened execution outputs are shown within them. See [visible-results inventory](docs/VISIBLE_RESULTS_INDEX.md) and [upload checklist](docs/UPLOAD_CHECKLIST.md). Training runs have not been repeated.

## Source modules and supplementary documentation

`src/` contains six extracted Python modules, preserving original notebook function bodies and per-definition provenance. These modules are **not yet an independently runnable package** because some functions use runtime notebook globals. See [source map](docs/SRC_FUNCTION_MAP.md), [experiment guide](docs/EXPERIMENTS.md), [reproducibility notes](docs/REPRODUCIBILITY.md), and [upload checklist](docs/UPLOAD_CHECKLIST.md).

