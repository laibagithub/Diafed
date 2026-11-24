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


# Stage 3 architecture presets extracted from notebook 07.
ARCHS = {"Small_MLP": (16,), "Medium_MLP": (32, 16), "Deep_MLP": (64, 32, 16)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Source: notebooks/07_diafed.ipynb — cell 11, definition HeteroHazard
class HeteroHazard(nn.Module):
    def __init__(self,width,hidden):
        super().__init__()
        layers=[]; last=width
        for h in hidden:
            layers.extend([nn.Linear(last,h),nn.ReLU()]);last=h
        layers.append(nn.Linear(last,1))
        self.net=nn.Sequential(*layers)
    def forward(self,x):return self.net(x).reshape(-1)

# Source: notebooks/07_diafed.ipynb — cell 11, definition new_hetero
def new_hetero(width,architecture,seed):
    torch.manual_seed(int(seed))
    return HeteroHazard(width,ARCHS[architecture]).to(DEVICE)

# Source: notebooks/07_diafed.ipynb — cell 11, definition local_feature_selection
def local_feature_selection(design,scenario,client):
    # Keep only source features genuinely available at the client under the selected scenario;
    # include each selected feature's availability flag; keep time one-hot in a separate suffix.
    row=meta[(meta.Experiment==design)&(meta.Scenario==scenario)&(meta.Client==client)]
    assert len(row)==1
    kept={x.strip() for x in str(row.iloc[0].Predictors).split(',') if x.strip()}
    flag_base=len(FEATURE_COLUMNS[design])-len(RAW_FEATURES)
    idx=sorted({j for feature in kept for j in FEATURE_BLOCKS[design][feature]}
               | {flag_base+RAW_FEATURES.index(feature) for feature in kept})
    assert len(idx)>0
    return np.asarray(idx,dtype=np.int64)

# Source: notebooks/07_diafed.ipynb — cell 11, definition local_mask_groups
def local_mask_groups(design,client,selection):
    # For each retained raw feature, identify local encoded indices and its availability flag.
    kept=set(selection.tolist())
    flag_base=len(FEATURE_COLUMNS[design])-len(RAW_FEATURES)
    reverse={int(global_col):local_col for local_col,global_col in enumerate(selection)}
    groups=[]
    for j,raw in enumerate(RAW_FEATURES):
        flag=flag_base+j
        if flag in kept:
            cols=[reverse[g] for g in FEATURE_BLOCKS[design][raw] if g in kept]
            groups.append((cols,reverse[flag]))
    return groups

# Source: notebooks/07_diafed.ipynb — cell 11, definition assign_arch
def assign_arch(participants,design):
    counts={name:len(DATA[design]['shared'][name]['train'][1]) for name in participants}
    ordered=sorted(participants,key=lambda c:(-counts[c],c))
    result={c: ['Deep_MLP','Medium_MLP','Small_MLP'][min(2,(i*3)//len(ordered))]
            for i,c in enumerate(ordered)}
    assert len(set(result.values()))==3
    return result

# Source: notebooks/07_diafed.ipynb — cell 11, definition covariance_anchors
def covariance_anchors(design,scenario,participants,seed):
    # Each client's observed training matrix contributes ONLY n, sum, and X.T @ X.
    # This is a simulated federated sufficient-statistics exchange, not private data export.
    width=len(FEATURE_COLUMNS[design]); n_total=0
    sx=np.zeros(width,np.float64);sxx=np.zeros((width,width),np.float64)
    fingerprints=[]
    for c in participants:
        x=DATA[design][scenario][c]['train'][0].astype(np.float64)
        n=len(x);n_total+=n;sx+=x.sum(axis=0);sxx+=x.T@x
        fingerprints.append({'client':c,'train_patients':n,'summary_dimensions':width})
    mu=sx/n_total
    cov=(sxx-n_total*np.outer(mu,mu))/max(1,n_total-1)
    cov=(cov+cov.T)/2
    cov=np.nan_to_num(cov)
    diag=np.maximum(np.diag(cov),1e-7)
    cov=(1-COV_SHRINK)*cov+COV_SHRINK*np.diag(diag)
    eigen,vec=np.linalg.eigh(cov)
    eigen=np.maximum(eigen,0)
    rng=np.random.default_rng(seed+19001)
    x=(rng.normal(size=(ANCHOR_COUNT,width))*(np.sqrt(eigen)[None,:]))@vec.T+mu
    # Conditional site-availability flags must be discrete. Copy a client feature-availability
    # template (not a patient record) and zero unavailable blocks as in Checkpoint 3.
    flags_start=width-len(RAW_FEATURES)
    profiles=np.stack([DATA[design][scenario][c]['train'][0][0,flags_start:] for c in participants])
    sampled=profiles[rng.integers(len(profiles),size=ANCHOR_COUNT)]
    x[:,flags_start:]=sampled
    for j,f in enumerate(RAW_FEATURES):
        block=FEATURE_BLOCKS[design][f]

        if block:
            rows=np.where(sampled[:,j]<.5)[0]
            x[rows[:,None],np.asarray(block)[None,:]]=0.
    # Binary encoded inputs represent clinical categorical indicators, not unrestricted Gaussians.
    # Quantize one-hot/binary flags and clip extreme continuous synthetic values.
    for col_i,name in enumerate(FEATURE_COLUMNS[design][:flags_start]):
        if '__' in name or name in ('sex','smoking','drinking','family_history'):
            x[:,col_i]=(x[:,col_i]>.5).astype(float)
        else:
            lo=mu[col_i]-4*np.sqrt(diag[col_i]);hi=mu[col_i]+4*np.sqrt(diag[col_i])
            x[:,col_i]=np.clip(x[:,col_i],lo,hi)
    assert np.isfinite(x).all()
    return x.astype(np.float32),pd.DataFrame(fingerprints),{'n':n_total,'width':width,
       'corr_summary_frobenius':float(np.linalg.norm(cov-np.diag(np.diag(cov))))}

# Source: notebooks/07_diafed.ipynb — cell 11, definition hazard_logits
def hazard_logits(model,xx):
    model.eval()
    with torch.no_grad():
        outputs=[]
        for start in range(0,len(xx),4096):
            outputs.append(model(torch.from_numpy(xx[start:start+4096]).to(DEVICE)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)

# Source: notebooks/07_diafed.ipynb — cell 11, definition fit_one_round
def fit_one_round(model,x,y,exposure,seed,learning_rate=LR,epochs=1,mask_groups=None):
    opt=torch.optim.Adam(model.parameters(),lr=learning_rate)
    model.train()
    for ep in range(epochs):
        idx=np.random.default_rng(seed+ep*10009).permutation(len(y))
        for k in range(0,len(idx),BATCH_SIZE):
            batch=idx[k:k+BATCH_SIZE]
            bx=torch.as_tensor(x[batch],device=DEVICE)
            by=torch.as_tensor(y[batch],device=DEVICE)
            fr=torch.as_tensor(exposure[batch],device=DEVICE)
            if mask_groups and MASK_PROB>0:
                bx=bx.clone()
                for cols,flag in mask_groups:
                    drop=(bx[:,flag]>.5) & (torch.rand(len(bx),device=DEVICE)<MASK_PROB)
                    if drop.any():
                        ids=torch.where(drop)[0]
                        if cols:
                            ci=torch.tensor(cols,dtype=torch.long,device=DEVICE)
                            bx[ids[:,None],ci[None,:]]=0.
                        bx[ids,flag]=0.
            z=model(bx)
            ls=F.logsigmoid(-z)*fr
            log_event=torch.log((-torch.expm1(ls)).clamp(min=1e-12))
            loss=-torch.where(by>.5,log_event,ls).mean()
            opt.zero_grad();loss.backward();opt.step()
    model.eval();return model

# Source: notebooks/07_diafed.ipynb — cell 11, definition distill_one_round
def distill_one_round(model,anchor_x,teacher,seed):
    # Binary-logit distillation, applied at every time interval with the same exposure unit.
    opt=torch.optim.Adam(model.parameters(),lr=DISTILL_LR)
    x=torch.from_numpy(anchor_x).to(DEVICE)
    target=torch.from_numpy(teacher).to(DEVICE)
    model.train()
    for epoch in range(DISTILL_EPOCHS):
        order=np.random.default_rng(seed+epoch).permutation(len(anchor_x))
        for start in range(0,len(order),BATCH_SIZE):
            ix=order[start:start+BATCH_SIZE]
            pred=model(x[ix])/TEMPERATURE
            tgt=torch.sigmoid(target[ix]/TEMPERATURE)
            loss=F.binary_cross_entropy_with_logits(pred,tgt)*(TEMPERATURE**2)*DISTILL_STRENGTH
            opt.zero_grad();loss.backward();opt.step()
    model.eval();return model

# Source: notebooks/07_diafed.ipynb — cell 11, definition AnchorStrategy
class AnchorStrategy(FedAvg):
    def __init__(self,count,**kwargs):
        super().__init__(**kwargs);self.count=int(count);self.traces=[];self.latest=None
    def aggregate_fit(self,round_number,results,failures):
        assert not failures, f'Flower client failures: {failures}'
        assert len(results)==self.min_fit_clients,(len(results),self.min_fit_clients)
        for _,r in results:
            p=parameters_to_ndarrays(r.parameters)
            assert len(p)==1 and p[0].shape==(self.count,) and np.isfinite(p[0]).all()
        output=super().aggregate_fit(round_number,results,failures)
        assert output[0] is not None
        self.latest=parameters_to_ndarrays(output[0])[0]
        self.traces.append({'round':round_number,'responding_clients':len(results),'failures':0,
                            'teacher_logit_sd':float(self.latest.std())})
        return output

# Source: notebooks/07_diafed.ipynb — cell 11, definition AnchorSurvivalClient
class AnchorSurvivalClient(NumPyClient):
    def __init__(self,train_data,width,arch,seed,cid,anchor_x,state_path,mask_groups):
        self.data=train_data;self.width=width;self.arch=arch;self.seed=seed
        self.cid=cid;self.anchor_x=anchor_x;self.state_path=state_path;self.mask_groups=mask_groups
    def _model(self):
        model=new_hetero(self.width,self.arch,self.seed+101*self.cid)
        if self.state_path.exists():
            model.load_state_dict(torch.load(self.state_path,map_location='cpu',weights_only=True))
        return model
    def get_parameters(self,config):
        return [np.zeros(len(self.anchor_x),dtype=np.float32)]
    def fit(self,parameters,config):
        round_no=int(config['server_round']);model=self._model()
        if round_no>1:
            teacher=np.asarray(parameters[0],dtype=np.float32)
            assert teacher.shape==(len(self.anchor_x),)
            model=distill_one_round(model,self.anchor_x,teacher,self.seed+round_no*233+self.cid)
        x,y,ex=self.data
        model=fit_one_round(model,x,y,ex,self.seed+round_no*100007+self.cid,epochs=LOCAL_EPOCHS,
                            mask_groups=self.mask_groups)
        self.state_path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},self.state_path)
        logits=hazard_logits(model,self.anchor_x)
        return [logits],len(y),{'train_events':float(y.sum())}
    def evaluate(self,parameters,config):return 0.,len(self.data[1]),{}

# Source: notebooks/07_diafed.ipynb — cell 11, definition run_diafed
def run_diafed(design,scenario,seed,train,selection,architectures,anchors,mask_groups):
    participants=sorted(train)
    directory=OUT/'client_states'/design/scenario/str(seed)
    directory.mkdir(parents=True,exist_ok=True)
    for file in directory.glob('*.pt'):file.unlink()
    # Anchor-row order: each of the N anchors receives exactly one time-interval input.
    rng=np.random.default_rng(seed+555)
    interval_ids=rng.integers(0,N_INTERVALS,size=len(anchors))
    anchor_times=np.eye(N_INTERVALS,dtype=np.float32)[interval_ids]
    def client_fn(context:Context):
        cid=int(context.node_config['partition-id']);name=participants[cid]
        idx=selection[name]
        anchor_local=np.concatenate([anchors[:,idx],anchor_times],axis=1).astype(np.float32)
        return AnchorSurvivalClient(train[name],len(idx)+N_INTERVALS,architectures[name],seed,cid,
                                    anchor_local,directory/(name+'.pt'),mask_groups[name]).to_client()
    strategy=AnchorStrategy(count=len(anchors),fraction_fit=1.0,fraction_evaluate=0.0,
        min_fit_clients=len(participants),min_available_clients=len(participants),
        accept_failures=False,on_fit_config_fn=lambda r:{'server_round':int(r)},
        initial_parameters=ndarrays_to_parameters([np.zeros(len(anchors),dtype=np.float32)]))
    history=start_simulation(client_fn=client_fn,num_clients=len(participants),
        config=ServerConfig(num_rounds=ROUNDS),strategy=strategy,
        client_resources={'num_cpus':1.,'num_gpus':0.5 if DEVICE.type=='cuda' else 0.},
        ray_init_args={'include_dashboard':False,'ignore_reinit_error':True,
                       'num_cpus':min(4,max(2,os.cpu_count() or 2))})
    assert len(strategy.traces)==ROUNDS
    trained={}
    for cid,name in enumerate(participants):
        path=directory/(name+'.pt')
        assert path.exists(),f'Missing trained model {path}'
        m=new_hetero(len(selection[name])+N_INTERVALS,architectures[name],seed+cid*101)
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval()
        trained[name]=m
    return trained,strategy.traces
