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


# Source: notebooks/02_data_cleaning_eda.ipynb — cell 21, definition calculate_client_availability
def calculate_client_availability(training_df, threshold_percent, features=feat):
    """Compute unavailable features from one client's TRAINING rows only."""
    assert training_df is not None and len(training_df)>0, 'Training partition required'
    if not set(features).issubset(training_df.columns):
        raise ValueError('Missing predictors in the supplied training partition')
    pct=training_df[list(features)].isna().mean()*100
    return {'threshold_missing_percent':float(threshold_percent),
            'unavailable_features':[f for f in features if pct.loc[f]>=threshold_percent],
            'missing_percent_training':pct.round(2).to_dict()}

# Source: notebooks/03_client_preparation.ipynb — cell 5, definition split_70_15_15
def split_70_15_15(df):
    ids = df.index.to_numpy()
    y = df.event_diabetes.to_numpy()
    # Two-stage 70/30, then equal portions of the 30% remainder.
    tr, rem = train_test_split(ids, test_size=0.30, random_state=SEED, stratify=y)
    val, te = train_test_split(rem, test_size=0.50, random_state=SEED,
                               stratify=df.loc[rem,'event_diabetes'])
    return {'train':np.asarray(tr), 'validation':np.asarray(val),'test':np.asarray(te)}

# Source: notebooks/03_client_preparation.ipynb — cell 7, definition client_missing_percent
def client_missing_percent(df):
    return (df[FEATURES].isna().mean()*100).astype(float)

# Source: notebooks/03_client_preparation.ipynb — cell 7, definition unavailable_from_percent
def unavailable_from_percent(pct, threshold):
    removed = {f for f in FEATURES if float(pct[f]) >= threshold}
    if max(float(pct['smoking']), float(pct['drinking'])) >= threshold:
        removed.update(['smoking','drinking'])
    else:
        removed.difference_update(['smoking','drinking'])
    return removed

# Source: notebooks/03_client_preparation.ipynb — cell 15, definition transform_numeric
def transform_numeric(series,feature,design):
    x=pd.to_numeric(series,errors='coerce').astype(float)
    if feature in LOG_FEATURES_BY_DESIGN[design]:
        if x.dropna().lt(0).any():
            raise ValueError('Negative value in log feature '+feature)
        return np.log1p(x)
    return x

# Source: notebooks/03_client_preparation.ipynb — cell 15, definition output_columns
def output_columns(features):
    cols=[]
    for f in features:
        if f in NUMERIC:
            cols.extend([f,f+'__missing'])
        else:
            # Unknown is also the indicator of a missing categorical observation.
            cols.extend([f+'__'+label for label in CATEGORIES[f]])
    return cols

# Source: notebooks/03_client_preparation.ipynb — cell 15, definition apply_preprocessing
def apply_preprocessing(raw,features,medians,stats,design,selected_columns=None):
    """Use fitted medians/scaler only. selected_columns is learned on TRAIN only."""
    z=pd.DataFrame(index=raw.index)
    for f in features:
        if f in NUMERIC:
            original=transform_numeric(raw[f],f,design)
            z[f+'__missing']=original.isna().astype('int8')
            if f not in medians or not np.isfinite(medians[f]):
                raise ValueError('No usable training-derived median for '+f)
            filled=original.fillna(medians[f]).astype(float)
            mu,sd=stats[f]
            z[f]=((filled-mu)/sd).astype('float32')
        else:
            v=raw[f].map(lambda x:'Unknown' if pd.isna(x) else
                         str(int(x)) if float(x).is_integer() else str(x))
            v=v.where(v.isin(CATEGORIES[f]),'Unknown')
            for label in CATEGORIES[f]:
                z[f+'__'+label]=(v==label).astype('int8')
    z=z[output_columns(features)]
    if selected_columns is not None:
        z=z.reindex(columns=selected_columns,fill_value=0)
    return z
