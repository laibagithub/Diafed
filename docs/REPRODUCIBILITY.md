# Reproducibility status and safe rerun process

## What is already present

- The original experiment notebooks retain selected **saved executed outputs**, including aggregate metrics and visualizations.
- The `results/` directory includes pre-existing selected aggregate CSV files and figures from the source archive.
- The `src/` folder now holds source-extracted code with provenance comments.

## What is **not yet verified**

- No notebook was rerun as part of this repository preparation.
- Notebook code still references Google Colab paths such as `/content/drive/MyDrive`, and intermediate checkpoint/split files not stored here.
- `src/` has not been integrated with notebook imports or regression-tested; many functions depend on notebook-global state.
- The non-Flower Python package version pins are proposed environment starting points, not proven original versions.

## Rerun safely

1. Download the permitted Dryad source data and place it under `data/` locally. Never commit records, IDs, or patient-level predictions.
2. Recover checkpoint/intermediate data from your local private experiment archive as required by the notebooks.
3. Create a virtual environment, install `requirements.txt`, then inspect notebook install/setup cells for compatibility.
4. Update a **local copy** of the notebook paths to match your environment (or mount your own Colab Drive).
5. Rerun notebooks in the order listed in `docs/EXPERIMENTS.md`; compare aggregate metrics to retained results.
6. Only commit reviewed notebook outputs and tables, after patient-level privacy inspection.

`config/settings.yaml` documents intended common paths and known settings. Existing notebooks **do not yet automatically read this config**.
