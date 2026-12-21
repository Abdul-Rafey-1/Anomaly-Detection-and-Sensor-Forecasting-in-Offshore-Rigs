"""Metadata ownership and the sealed-well guard for Module C."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import yaml
from src.data_loader import ROOT, settings, dataset_info, open_instance, read_columns
from src.preprocessing import consecutive

CONFIG=ROOT/"config/phase_09.yaml"
CFG=yaml.safe_load(CONFIG.read_text())
SOURCE=ROOT/settings()["dataset"]
TABLES=ROOT/CFG["tables"]
FIGS=ROOT/CFG["figures"]
INI=dataset_info(SOURCE)
NAMES={int(INI[s.strip()]["LABEL"]):INI[s.strip()]["DESCRIPTION"]
       for s in INI["EVENTS"]["NAMES"].split(",")}
SENSORS=[s for s in INI["PARQUET_FILE_PROPERTIES"] if s not in ["timestamp","class","state"]]
STAGES=["normal","transient","developed","unknown"]

def save(name, data):
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(data).to_csv(TABLES/(name+".csv"),index=False,float_format="%.12g")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def population():
    d=pd.read_csv(ROOT/CFG["inventory"],parse_dates=["start","end","owner_start","onset_time"])
    m=pd.read_csv(ROOT/CFG["split_manifest"])
    assert m.groupby("well").split.nunique().max()==1
    fixed=m.groupby("well").split.first()
    assert len(d)==1119 and d.well.nunique()==40 and d.instance.is_unique and d.source.eq("real").all()
    assert d.class_name.eq(d.folder_class.map(NAMES)).all()
    d["existing_split"]=d.well.map(fixed).fillna("unassigned")
    d["split"]=d.existing_split
    # The six additions have no labelled onset. Keep their audit in development.
    new=d[d.existing_split.eq("unassigned")]
    assert new.onset_time.isna().all()
    d.loc[new.index,"split"]="train"
    d["assignment"]=np.where(d.existing_split.eq("unassigned"),"proposed","Stage 8D retained")
    assert fixed[fixed=="test"].size==6 and d.groupby("well").split.nunique().max()==1
    for _,g in d.sort_values(["well","start","instance"]).groupby("well"):
        frontier=None
        for r in g.itertuples():
            assert r.owner_start==(max(r.start,frontier+pd.Timedelta(seconds=1)) if frontier is not None else r.start)
            frontier=max(frontier,r.end) if frontier is not None else r.end
    return d

def load(r,sensors=()):
    if r.split=="test":
        raise ValueError("Reserved well")
    path=(SOURCE/r.instance).resolve()
    assert path.parent==SOURCE.resolve()/str(r.folder_class) and path.name.startswith(r.well+"_")
    with open_instance(path) as f:
        assert f.metadata.num_rows==r.rows
        return read_columns(f,["timestamp","class",*sensors])

def labels(raw,folder):
    y=raw["class"].to_numpy(dtype=float,na_value=np.nan)
    valid=[0,folder,100+folder] if folder and INI[next(s for s in INI.sections() if INI[s].get("LABEL")==str(folder))].getboolean("TRANSIENT",fallback=False) else [0,folder]
    assert np.isin(y[np.isfinite(y)],valid).all() and not np.isinf(y).any()
    return np.select([y==0,y>100,(y>0)&(y<100)],[0,1,2],default=3)

def onset(stage):
    abnormal=np.flatnonzero(np.isin(stage,[1,2]))
    if not len(abnormal):return None,"no labelled anomaly",0
    i=int(abnormal[0])
    n=int(consecutive(stage[:i]==0)[-1]) if i else 0
    if n:return i,"observable",n
    return i,("interval censored by unknown" if (stage[:i]==0).any() else "left censored"),0

def aggregate(clock,stage,x,step):
    """Right-closed exact native bins. Mixed labels stay separate from homogeneous stages."""
    if len(clock)<step:return clock[:0],stage[:0],x[:0]
    ticks=clock.to_numpy(dtype="datetime64[s]").astype("int64")
    ends=np.flatnonzero((ticks%step==0)&(np.arange(len(x))>=step-1))
    ix=ends[:,None]+np.arange(1-step,1)
    assert (ticks[ix[:,-1]]-ticks[ix[:,0]]==step-1).all()
    vals=x[ix]; y=stage[ix]
    lab=np.where((y==y[:,-1:]).all(1),y[:,-1],4)
    return clock[ends],lab,vals.mean(1)

