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


# Simple, path-explicit reader for the published workbook. No I/O at import time.
def load_workbook(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read an Excel workbook stored locally (never committed to the repository)."""
    return pd.read_excel(Path(path), **kwargs)

def load_audited_data(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read a locally-generated audited CSV (possibly gzip-compressed)."""
    return pd.read_csv(Path(path), **kwargs)


# Source: notebooks/04_survival_fedavg_and_baselines.ipynb — cell 5, definition unique_match
def unique_match(filename, folders):
    finds=[]
    for parent in folders:
        if parent.exists():
            finds.extend([x for x in parent.rglob(filename) if x.is_file()])
    finds=sorted(set(finds))
    if len(finds)!=1:
        raise FileNotFoundError(f'Expected exactly one {filename}, found {len(finds)}: {finds[:8]}')
    return finds[0]
