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


# Interval definitions match the original survival notebooks.
BOUNDS = np.array([0., 2., 2.5, 3., 4., np.inf])
INTERVAL_WIDTHS = np.array([2., .5, .5, 1., 1.], dtype=np.float64)
N_INTERVALS = len(BOUNDS) - 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 11, definition expanded
def expanded(X,t,e):
    rr=[]; yy=[]; jj=[]; exposure=[]
    t=np.asarray(t,dtype=float);e=np.asarray(e,dtype=int)
    assert np.all(np.isfinite(t)) and np.all(t>0)
    for i,(ti,ei) in enumerate(zip(t,e)):
        # Exact-boundary events belong to the interval ending on the boundary.
        last=int(np.searchsorted(BOUNDS[1:-1],ti,side='left'))
        for j in range(last+1):
            elapsed=min(ti,BOUNDS[j+1])-BOUNDS[j]
            if elapsed <= 1e-10:continue
            rr.append(i);jj.append(j)
            exposure.append(float(elapsed / INTERVAL_WIDTHS[j]))
            yy.append(int(ei==1 and j==last))
    rr=np.asarray(rr,dtype=np.int64);jj=np.asarray(jj,dtype=np.int64)
    yy=np.asarray(yy,dtype=np.float32);exposure=np.asarray(exposure,dtype=np.float32)
    assert len(rr)>0 and np.isfinite(exposure).all() and (exposure>0).all()
    assert int(yy.sum())==int(e.sum()),'Every event must occur exactly once'
    xx=np.concatenate([X[rr],np.eye(N_INTERVALS,dtype=np.float32)[jj]],axis=1).astype(np.float32)
    return xx,yy,rr,jj,exposure

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition HazardMLP
class HazardMLP(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).view(-1)

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition new_model
def new_model(width,seed):
    torch.manual_seed(int(seed))
    return HazardMLP(width).to(DEVICE)

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition get_params
def get_params(model):
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition set_params
def set_params(model,arrays):
    old=list(model.state_dict().keys())
    assert len(old)==len(arrays)
    model.load_state_dict(OrderedDict((k,torch.as_tensor(a.copy())) for k,a in zip(old,arrays)),strict=True)

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 13, definition train_survival
def train_survival(model,train_data,seed,epochs=1,global_weights=None,mu=0.):
    x,y,exposure=train_data
    assert np.isfinite(x).all() and (exposure>0).all()
    optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    refs=None
    if mu>0:
        assert global_weights is not None
        refs=[torch.as_tensor(p,device=DEVICE,dtype=t.dtype) for p,t in zip(global_weights,model.parameters())]
    model.train()
    for ep in range(epochs):
        rng=np.random.default_rng(seed+ep*10007)
        order=rng.permutation(len(y))
        for k in range(0,len(y),MODEL_BATCH):
            idx=order[k:k+MODEL_BATCH]
            xb=torch.as_tensor(x[idx],device=DEVICE)
            yb=torch.as_tensor(y[idx],device=DEVICE)
            frac=torch.as_tensor(exposure[idx],device=DEVICE)
            z=model(xb)
            ls=F.logsigmoid(-z)*frac
            log_event=torch.log((-torch.expm1(ls)).clamp(min=1e-12))
            loss=-torch.where(yb>0.5,log_event,ls).mean()
            if refs is not None:
                loss=loss+mu/2*sum(torch.sum((p-r)**2) for p,r in zip(model.parameters(),refs))
            optimizer.zero_grad();loss.backward();optimizer.step()
    model.eval()
    return model

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 15, definition hazard_predictions
@torch.no_grad()
def hazard_predictions(model,X):
    out=[]
    for j in range(N_INTERVALS):
        z=np.zeros((len(X),N_INTERVALS),dtype=np.float32);z[:,j]=1
        xx=np.concatenate([X,z],axis=1)
        chunks=[]
        for a in range(0,len(xx),4096):
            chunks.append(torch.sigmoid(model(torch.from_numpy(xx[a:a+4096]).to(DEVICE))).cpu().numpy())
        out.append(np.concatenate(chunks))
    return np.clip(np.stack(out,axis=1),1e-6,1-1e-6)

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 15, definition survival_predictions
def survival_predictions(hazards):
    # Conditional survival through completed intervals.
    survive=np.cumprod(1-hazards,axis=1)
    risk3=1-survive[:,2]
    # Integral of survival to 5 years, with constant rate in each interval.
    widths=INTERVAL_WIDTHS
    prev=np.column_stack([np.ones(len(hazards)),survive[:,:-1]])
    rate=-np.log1p(-hazards)
    rmst=np.sum(prev*widths[None,:]*(-np.expm1(-rate))/np.maximum(rate,1e-12),axis=1)
    return risk3,rmst
