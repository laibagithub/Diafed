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


# Same interval widths as the original survival evaluation cells.
INTERVAL_WIDTHS = np.array([2., .5, .5, 1., 1.], dtype=np.float64)
N_INTERVALS = len(INTERVAL_WIDTHS)


# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 15, definition km_censor
def km_censor(t,e):
    u=np.unique(t)
    counts=np.array([(t>=v).sum() for v in u],dtype=float)
    deaths=np.array([((t==v)&(e==0)).sum() for v in u],dtype=float)
    return u,np.cumprod(1-deaths/np.maximum(counts,1))

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 15, definition censor_G
def censor_G(km,x,before=False):
    u,pr=km
    idx=np.searchsorted(u,np.asarray(x),side='left' if before else 'right')-1
    return np.where(idx>=0,pr[np.clip(idx,0,len(pr)-1)],1.)

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 15, definition patient_metrics
def patient_metrics(t,e,risk,rmst,km,three=3.):
    t=np.asarray(t);e=np.asarray(e)
    try:c=float(concordance_index(t,rmst,e)) if (e.sum()>=2 and len(np.unique(t))>1) else np.nan
    except Exception:c=np.nan
    case=(e==1)&(t<=three)
    ctrl=(t>three)|((t==three)&(e==0))
    known=case|ctrl
    w=np.zeros(len(t),dtype=float)
    w[case]=1/np.maximum(censor_G(km,t[case],before=True),.02)
    w[ctrl]=1/np.maximum(censor_G(km,np.repeat(three,ctrl.sum())),.02)
    try:a=float(roc_auc_score(case[known].astype(int),risk[known],sample_weight=w[known])) if case.sum()>0 and ctrl.sum()>0 else np.nan
    except Exception:a=np.nan
    observed=float(np.sum(w[case])/len(t))
    predicted=float(np.mean(risk))
    return {'c_index':c,'auc_3y_ipcw':a,'predicted_risk_3y':predicted,
            'observed_risk_3y_ipcw':observed,'calibration_difference':predicted-observed,
            'events_by_3y':int(case.sum()),'controls_at_3y':int(ctrl.sum()),
            'known_at_3y':int(known.sum())}

# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 15, definition bootstrap_ci
def bootstrap_ci(t,e,risk,rmst,km,seed,n=BOOTSTRAPS):
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(n):
        ix=rng.integers(0,len(t),size=len(t))
        v=patient_metrics(t[ix],e[ix],risk[ix],rmst[ix],km)
        samples.append(v)
    frame=pd.DataFrame(samples)
    return {f'{key}_{side}':float(frame[key].quantile(q)) for key in
            ['c_index','auc_3y_ipcw','predicted_risk_3y','observed_risk_3y_ipcw','calibration_difference']
            for side,q in [('ci_low',.025),('ci_high',.975)]}

# Source: notebooks/10_fixed_3year.ipynb — cell 16, definition metrics_fixed
def metrics_fixed(y,p,w):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    auc=float(roc_auc_score(y,p,sample_weight=w)) if len(np.unique(y))==2 else np.nan
    obs=float(np.average(y,weights=w))
    pred=float(np.average(p,weights=w))
    return {'auc_3y_ipcw':auc,'observed_risk_3y':obs,'predicted_risk_3y':pred,
            'calibration_difference':pred-obs,'events_by_3y':int(y.sum()),'n_known':len(y)}

# Source: notebooks/10_fixed_3year.ipynb — cell 16, definition ci_fixed
def ci_fixed(y,p,w,seed,n=BOOTSTRAPS):
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(n):
        idx=rng.integers(0,len(y),len(y))
        vals.append(metrics_fixed(y[idx],p[idx],w[idx]))
    z=pd.DataFrame(vals)
    return {f'{key}_ci_{side}':float(z[key].quantile(q)) for key in ['auc_3y_ipcw','calibration_difference'] for side,q in [('low',.025),('high',.975)]}
