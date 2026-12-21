"""Sensor-only native preprocessing and explicit evaluation metadata."""
import numpy as np
import pandas as pd
from .eligibility import ROOT,CFG,load,labels,onset,consecutive
S5=CFG["configs"]["S5"]
OPTIONS=CFG["stage_09b"]
OUT=ROOT/OPTIONS["data"]
CONTEXTS=CFG["contexts_seconds"]
LOCAL=OPTIONS["local_reference_seconds"]

def clean(raw):
    values=np.array(raw,dtype=float,copy=True)
    values[~np.isfinite(values)]=np.nan
    return values

def spans(clock):
    breaks=np.flatnonzero(np.diff(clock.to_numpy(dtype="datetime64[ns]"))!=np.timedelta64(1,"s"))+1
    return zip(np.r_[0,breaks],np.r_[breaks,len(clock)])

def recording(r):
    raw=load(r,S5)
    raw=raw.loc[raw.timestamp>=r.owner_start]
    t=pd.DatetimeIndex(raw.timestamp)
    assert len(t)==r.owned_seconds and t.is_unique and t.is_monotonic_increasing
    stage=labels(raw,r.folder_class)
    return t,clean(raw[S5]),stage,raw["class"].to_numpy(dtype=float,na_value=np.nan)

def initialization(x,certified_seconds):
    """A caller supplies external certification of the first block, once per recording."""
    if certified_seconds<LOCAL or len(x)<LOCAL:
        return np.full(len(S5),np.nan),np.full(len(S5),np.nan)
    b=x[:LOCAL]
    mu=b.mean(0);sd=b.std(0,ddof=1)
    sd=np.where(sd>1e-8*np.maximum(1,abs(mu)),sd,np.nan)
    return mu,sd

def adaptive_center(values):
    """Use the last complete observations before the current reading, without label gating."""
    return pd.Series(values).shift().rolling(LOCAL,min_periods=LOCAL).mean()

def metadata(clock,stage,original):
    i,status,_=onset(stage)
    return pd.DataFrame(dict(timestamp=clock,label=original,stage=stage.astype("int8"),
        target=np.select([stage==0,stage<3],[0,1],default=-1).astype("int8"),
        observed_onset=clock[i] if i is not None else pd.NaT,
        onset_observable=status=="observable",onset_status=status))

