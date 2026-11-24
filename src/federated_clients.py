"""DiaFed thesis: source-extracted reference definitions.

These functions/classes were transcribed from existing executed notebooks.
IMPORTANT: Most depend on notebook-level global variables and upstream dataset
structures. This is a provenance-preserving code library, NOT a validated
standalone implementation. See docs/SRC_FUNCTION_MAP.md and docs/REPRODUCIBILITY.md.
The executed notebooks are currently the authoritative experimental workflow.
"""

from __future__ import annotations
from pathlib import Path
from collections import OrderedDict
import os, json, random, gc, time, math, warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from lifelines.utils import concordance_index

from flwr.client import NumPyClient
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.simulation import start_simulation


# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition SurvivalClient
class SurvivalClient(NumPyClient):
    def __init__(self,data,seed,client_index,prox_mu):
        self.data=data;self.seed=seed;self.client_index=client_index;self.prox_mu=prox_mu
    def get_parameters(self,config):
        return get_params(new_model(self.data[0].shape[1],self.seed))
    def fit(self,params,config):
        model=new_model(self.data[0].shape[1],self.seed)
        set_params(model,params)
        r=int(config['server_round'])
        model=train_survival(model,self.data,self.seed+100003*r+101*self.client_index,
             epochs=LOCAL_EPOCHS,global_weights=([p.detach().cpu().numpy().copy() for p in model.parameters()] if self.prox_mu else None),
             mu=self.prox_mu)
        return get_params(model),len(self.data[1]),{'events':float(self.data[1].sum())}
    def evaluate(self,params,config):return 0.,len(self.data[1]),{}

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition RecordingStrategy
class RecordingStrategy(FedAvg):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);self.traces=[];self.final_parameters=None
    def aggregate_fit(self,r,results,failures):
        assert len(failures)==0, f'Flower failures: round {r}: {failures}'
        p,met=super().aggregate_fit(r,results,failures)
        self.traces.append({'round':r,'responding_clients':len(results),'failures':len(failures)})
        self.final_parameters=p
        return p,met

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition flower_model
def flower_model(design,seed,method):
    names=sorted(TRAIN[design]);width=len(COLUMNS[design])+N_INTERVALS
    def client_fn(context:Context):
        k=int(context.node_config['partition-id'])
        return SurvivalClient(TRAIN[design][names[k]],seed,k,MU if method=='FedProx' else 0.).to_client()
    strategy=RecordingStrategy(fraction_fit=1.0,fraction_evaluate=0.0,
        min_fit_clients=len(names),min_available_clients=len(names),accept_failures=False,
        initial_parameters=ndarrays_to_parameters(get_params(new_model(width,seed))),
        on_fit_config_fn=lambda r:{'server_round':int(r)})
    history=start_simulation(client_fn=client_fn,num_clients=len(names),
        config=ServerConfig(num_rounds=ROUNDS),strategy=strategy,
        client_resources={'num_cpus':1.0,'num_gpus':0.5 if DEVICE.type=='cuda' else 0.0},
        ray_init_args={'include_dashboard':False,'ignore_reinit_error':True,
                       'num_cpus':min(4,max(2,os.cpu_count() or 2))})
    assert len(strategy.traces)==ROUNDS and all(x['responding_clients']==len(names) for x in strategy.traces)
    model=new_model(width,seed)
    set_params(model,parameters_to_ndarrays(strategy.final_parameters))
    model.eval()
    return model,strategy.traces

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition pool_training
def pool_training(design):
    parts=[TRAIN[design][c] for c in sorted(TRAIN[design])]
    return tuple(np.concatenate([p[j] for p in parts],axis=0) for j in range(3))

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition train_local_models
def train_local_models(design,seed):
    models={}
    for i,c in enumerate(sorted(TRAIN[design])):
        model=new_model(len(COLUMNS[design])+N_INTERVALS,seed+101*i)
        models[c]=train_survival(model,TRAIN[design][c],seed+101*i,epochs=ROUNDS*LOCAL_EPOCHS)
    return models

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition train_centralized
def train_centralized(design,seed):
    model=new_model(len(COLUMNS[design])+N_INTERVALS,seed)
    return train_survival(model,pool_training(design),seed,epochs=ROUNDS*LOCAL_EPOCHS)
