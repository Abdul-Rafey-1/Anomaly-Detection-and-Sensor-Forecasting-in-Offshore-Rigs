"""Native 3W temporal features and first-onset labels; one recording per call."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .data_loader import ROOT, settings, open_instance, read_columns
from .preprocessing import consecutive

CFG = settings()
P = CFG["phase2"]
B = CFG["module_b"]
SENSORS = P["primary_candidates"]
HORIZONS = [P["primary_horizon"], P["secondary_horizon"]]
W = P["input_seconds"] + 1
STRIDE = B["stride_seconds"]
TABLES, FIGS = (ROOT / CFG[k] for k in ("tables","figures"))
CACHE = ROOT / B["feature_cache"]
LEVEL = [f"{s}_{k}" for s in SENSORS for k in ["latest","mean"]]
CHANGE = [f"{s}_{k}" for s in SENSORS for k in ["sd","net","max_rate"]]
SETS = {"levels":LEVEL,"changes":CHANGE,"combined":LEVEL+CHANGE}


def load(instance):
    with open_instance(ROOT/P["processed"]/instance) as f:
        return read_columns(f,["timestamp","class","evaluation_owner",*SENSORS])


def check_clock(frame):
    t = pd.DatetimeIndex(frame.timestamp)
    if t.hasnans or not (np.diff(t.to_numpy(dtype="datetime64[ns]"))==np.timedelta64(1,"s")).all():
        raise ValueError("Supply a single recording with consecutive 1-second timestamps.")
    return t


def temporal_features(frame, positions):
    """Summarize inclusive [t-60,t] in Pa and degrees Celsius. No labels required."""
    check_clock(frame)
    pos = np.asarray(positions,dtype=int)
    if np.any(pos<W-1) or np.any(pos>=len(frame)):
        raise ValueError("Each origin requires 61 available readings.")
    cols = {}
    for s in SENSORS:
        if len(pos)==0:
            return pd.DataFrame(columns=LEVEL+CHANGE,dtype=float)
        windows = sliding_window_view(frame[s].to_numpy(dtype=float),W)[pos-W+1]
        if not np.isfinite(windows).all():
            raise ValueError("Missing or infinite input in a requested window.")
        cols[s+"_latest"] = windows[:,-1]
        cols[s+"_mean"] = windows.mean(axis=1)
        cols[s+"_sd"] = windows.std(axis=1,ddof=1)
        cols[s+"_net"] = windows[:,-1]-windows[:,0]
        cols[s+"_max_rate"] = np.abs(np.diff(windows,axis=1)).max(axis=1)
    return pd.DataFrame(cols)


def labelled_origins(frame):
    t = check_clock(frame)
    owner = frame.evaluation_owner.to_numpy(dtype=bool)
    labels = frame["class"].to_numpy(dtype=float,na_value=np.nan)
    normal = owner & (labels==0)
    complete = np.isfinite(frame[SENSORS].to_numpy(dtype=float)).all(axis=1)
    hist = consecutive(normal & complete)>=W
    normal_ahead = consecutive(normal[::-1])[::-1]
    tick = np.arange(len(t))
    abnormal = np.flatnonzero(np.isfinite(labels)&(labels!=0))
    onset = int(abnormal[0]) if len(abnormal) else len(t)
    grid = t.to_numpy(dtype="datetime64[s]").astype("int64") % STRIDE == 0
    pos = np.flatnonzero(hist & grid & (tick<onset))
    target, exposure = {}, {}
    for h in HORIZONS:
        negative = hist & (tick+h<onset) & (normal_ahead>=h+1)
        # For negatives each sampled origin owns up to one stride of consecutive
        # eligible negative seconds. Truncate at gaps, onset risk windows or censoring.
        seconds = np.minimum(STRIDE,consecutive(negative[::-1])[::-1])
        positive = np.zeros(len(t),dtype=bool)
        if onset<len(t) and owner[onset]:
            positive = hist & (tick<onset) & (tick+h>=onset) & (normal_ahead>=onset-tick)
        target[h] = np.where(positive[pos],1,np.where(negative[pos],0,-1))
        exposure[h] = seconds[pos]
    keep = np.logical_or.reduce([target[h]>=0 for h in HORIZONS])
    out = temporal_features(frame,pos[keep])
    out["origin"] = t[pos[keep]]
    out["onset"] = t[onset] if onset<len(t) else pd.NaT
    for h in HORIZONS:
        out[f"y{h}"] = target[h][keep].astype("int8")
        out[f"seconds{h}"] = exposure[h][keep]
    return out


def build_split(split):
    manifest = pd.read_csv(TABLES/"split_manifest.csv")
    selected = manifest[(manifest.split==split)&(manifest.source==P["source"])&manifest.folder_class.isin(P["classes"])]
    rng = np.random.default_rng(P["seed"])
    parts,counts = [],[]
    for r in selected.itertuples():
        g = labelled_origins(load(r.instance))
        g = g.assign(instance=r.instance,well=r.well,folder=r.folder_class)
        draw = rng.random(len(g)) if split=="train" else np.zeros(len(g))
        for h in HORIZONS:
            y = g[f"y{h}"]
            use = (y==1) | ((y==0)&(draw<B["training_negative_fraction"]))
            g[f"use{h}"] = use
            counts.append(dict(split=split,instance=r.instance,well=r.well,folder=r.folder_class,horizon=h,
                positives=int((y==1).sum()),negatives=int((y==0).sum()),retained_negative=int(((y==0)&use).sum()),
                negative_seconds=int(g[f"seconds{h}"].sum())))
        keep = g[[f"use{h}" for h in HORIZONS]].any(axis=1)
        if keep.any():
            parts.append(g.loc[keep])
    data = pd.concat(parts,ignore_index=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    data.to_parquet(CACHE/f"{split}.parquet",index=False)
    inventory = pd.DataFrame(counts)
    inventory.to_csv(CACHE/f"{split}_counts.csv",index=False)
    return data,inventory

