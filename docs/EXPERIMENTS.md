# DiaFed experimental stages

The repository contains **12 real notebook files**. The stage number `05` is a markdown pointer because its baseline runs are already in notebook `04`; `08b` is a separate early-stopping validation follow-up. Do not interpret filenames as 12 independent newly executed training runs.

| Run order | Notebook | Experiment |
|---|---|---|
| 1 | `01_followup_audit.ipynb` | Follow-up horizon feasibility and cohort audit |
| 2 | `02_data_cleaning_eda.ipynb` | Cleaning, missingness, cohort summaries, EDA |
| 3 | `03_client_preparation.ipynb` | Patient/client splits and feature availability |
| 4 | `04_survival_fedavg_and_baselines.ipynb` | Local, centralized, FedAvg/FedProx survival comparisons; also covers stage 05 |
| 5 | `06_feature_heterogeneity.ipynb` | Feature-mask / union-schema heterogeneity |
| 6 | `07_diafed.ipynb` | DiaFed heterogeneous architectures and correlated synthetic-anchor distillation |
| 7 | `08_data_scarcity.ipynb` | Scarcity sensitivity |
| 8 | `08b_data_scarcity_early_stopping.ipynb` | Early-stopping follow-up |
| 9 | `09_core_features.ipynb` | Reduced clinical feature set |
| 10 | `10_fixed_3year.ipynb` | Fixed three-year target sensitivity |
| 11 | `11_no_pooled_client.ipynb` | Removing pooled client |
| 12 | `12_bootstrap_scalability.ipynb` | Bootstrap and scaling/communication analysis |

For actual numerical results and figures, open the saved outputs inside each notebook and check `results/`. No scientific results were newly calculated in preparing this package.
