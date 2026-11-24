# Extracted source-function inventory

Each item below is copied from an existing notebook without changing its function body. Source cell numbers are 1-based. Some definitions require notebook-global state and **have not been independently executed**.

| Python module | Function / class | Notebook of origin | Cell |
|---|---|---|---|
| `data_loading.py` | `unique_match` | `04_survival_fedavg_and_baselines.ipynb` | `5` |
| `preprocessing.py` | `calculate_client_availability` | `02_data_cleaning_eda.ipynb` | `21` |
| `preprocessing.py` | `split_70_15_15` | `03_client_preparation.ipynb` | `5` |
| `preprocessing.py` | `client_missing_percent` | `03_client_preparation.ipynb` | `7` |
| `preprocessing.py` | `unavailable_from_percent` | `03_client_preparation.ipynb` | `7` |
| `preprocessing.py` | `transform_numeric` | `03_client_preparation.ipynb` | `15` |
| `preprocessing.py` | `output_columns` | `03_client_preparation.ipynb` | `15` |
| `preprocessing.py` | `apply_preprocessing` | `03_client_preparation.ipynb` | `15` |
| `survival_model.py` | `expanded` | `04_survival_fedavg_and_baselines.ipynb` | `11` |
| `survival_model.py` | `HazardMLP` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `survival_model.py` | `new_model` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `survival_model.py` | `get_params` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `survival_model.py` | `set_params` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `survival_model.py` | `train_survival` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `survival_model.py` | `hazard_predictions` | `04_survival_fedavg_and_baselines.ipynb` | `15` |
| `survival_model.py` | `survival_predictions` | `04_survival_fedavg_and_baselines.ipynb` | `15` |
| `federated_clients.py` | `SurvivalClient` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `federated_clients.py` | `RecordingStrategy` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `federated_clients.py` | `flower_model` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `federated_clients.py` | `pool_training` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `federated_clients.py` | `train_local_models` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `federated_clients.py` | `train_centralized` | `04_survival_fedavg_and_baselines.ipynb` | `13` |
| `diafed.py` | `HeteroHazard` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `new_hetero` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `local_feature_selection` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `local_mask_groups` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `assign_arch` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `covariance_anchors` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `hazard_logits` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `fit_one_round` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `distill_one_round` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `AnchorStrategy` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `AnchorSurvivalClient` | `07_diafed.ipynb` | `11` |
| `diafed.py` | `run_diafed` | `07_diafed.ipynb` | `11` |
| `metrics.py` | `km_censor` | `04_survival_fedavg_and_baselines.ipynb` | `15` |
| `metrics.py` | `censor_G` | `04_survival_fedavg_and_baselines.ipynb` | `15` |
| `metrics.py` | `patient_metrics` | `04_survival_fedavg_and_baselines.ipynb` | `15` |
| `metrics.py` | `bootstrap_ci` | `04_survival_fedavg_and_baselines.ipynb` | `15` |
| `metrics.py` | `metrics_fixed` | `10_fixed_3year.ipynb` | `16` |
| `metrics.py` | `ci_fixed` | `10_fixed_3year.ipynb` | `16` |
