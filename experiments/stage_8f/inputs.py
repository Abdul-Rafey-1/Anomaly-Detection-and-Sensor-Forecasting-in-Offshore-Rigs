"""Stage 8F-A development allow-list and strict right-closed one-minute resampling."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.data_loader import ROOT, settings, open_instance, read_columns
from src.preprocessing import consecutive

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE/"config.yaml").read_text())
SOURCE = ROOT/settings()["dataset"]
MANIFEST = ROOT/CFG["manifest"]
DATA, TABLES, FIGS = [ROOT/CFG[k] for k in ("data","tables","figures")]
SENSORS = CFG["sensors"]
MINUTE = CFG["bin_seconds"]
assert MINUTE==60 and CFG["sample_seconds"]==1 and CFG["min_complete"]==2


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def save(name,rows):
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(TABLES/f"{name}.csv",index=False,float_format="%.12g")


def table(name):
    return pd.read_csv(TABLES/f"{name}.csv")


def population():
    m = pd.read_csv(MANIFEST,parse_dates=["start","end","owner_start","onset_time"])
    assert m.instance.is_unique and m.groupby("well").split.nunique().max()==1
    assert m.groupby("split").well.nunique().to_dict()=={"train":23,"validation":5,"test":6}
    assert CFG["development"]==["train","validation"] and CFG["classes"]==[0,6,7,8,9]
    # Only administrative split and class counts come from the reserved group.
    assert m.folder_class.isin([6,7,8,9]).sum()==70
    dev = m[m.split.isin(CFG["development"])]
    d = dev[dev.folder_class.isin(CFG["classes"])].copy()
    assert d.source.eq("real").all() and set(d.well).isdisjoint(m[m.split=="test"].well)
    assert not d.dropna(subset=["onset_time"]).duplicated(["well","onset_time"]).any()
    assert d.onset_time.notna().sum()==58
    return dev[["well","split"]].drop_duplicates(),d.sort_values(["well","start","instance"])


WELLS,FILES = population()
INDEX = FILES.set_index("instance",drop=False)


def path_for(instance):
    if instance not in INDEX.index:
        raise ValueError("Only in-scope development files can be opened")
    path = (SOURCE/instance).resolve()
    r = INDEX.loc[instance]
    assert path.parent==SOURCE.resolve()/str(r.folder_class) and path.name.startswith(r.well+"_")
    return path


def native(instance):
    """Return the owned pre-onset clock, normal mask and unfilled S5 readings."""
    path = path_for(instance)
    r = INDEX.loc[instance]
    with open_instance(path) as f:
        raw = read_columns(f,["timestamp","class",*SENSORS])
    time = pd.DatetimeIndex(raw.timestamp)
    assert time[0]==r.start and time[-1]==r.end and len(time)==r.rows
    assert (np.diff(time.to_numpy())==np.timedelta64(1,"s")).all()
    labels = raw["class"].to_numpy(dtype=float,na_value=np.nan)
    bad = np.flatnonzero(np.isfinite(labels)&(labels!=0))
    stop = int(bad[0]) if len(bad) else len(time)
    if len(bad):
        assert time[stop]==r.onset_time and labels[stop]==r.onset_label and time[stop]>=r.owner_start
    else:
        assert pd.isna(r.onset_time) and r.folder_class==0
    begin = time.searchsorted(r.owner_start)
    time = time[begin:stop]
    normal = labels[begin:stop]==0
    assert normal.sum()==r.normal_s
    x = raw.iloc[begin:stop][SENSORS].to_numpy(dtype=float,copy=True)
    x[~normal] = np.nan
    return time,normal,x


def bins(time,normal,x):
    """At each clock minute t use only t-59,...,t. Reject partially labelled bins."""
    ticks = time.to_numpy(dtype="datetime64[s]").astype("int64")
    ends = np.flatnonzero((ticks%MINUTE==0)&(consecutive(normal)>=MINUTE))
    # Non-overlapping bins are computed inside this file only.
    chunk = x[ends[:,None]+np.arange(1-MINUTE,1)]
    present = np.isfinite(chunk)
    counts = present.sum(axis=1)
    complete = counts==MINUTE
    means = np.where(complete,np.where(present,chunk,0.).sum(axis=1)/MINUTE,np.nan)
    data = {"origin":time[ends]}
    for j,name in enumerate(SENSORS):
        data[name] = means[:,j]
        data[name+"_missing_fraction"] = (MINUTE-counts[:,j])/MINUTE
        data[name+"_complete"] = complete[:,j]
    return pd.DataFrame(data)


def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    inventory,minutes = [],[]
    for r in FILES.itertuples():
        time,normal,x = native(r.instance)
        event = pd.notna(r.onset_time)
        history = int(consecutive(normal)[-1]) if event else None
        if event:
            # Independently recover at least one old 120 s / within 300 s S5 origin.
            lead = len(time)-np.arange(len(time))
            grid = time.to_numpy(dtype="datetime64[s]").astype("int64")%15==0
            available = sum(consecutive(np.isfinite(v))>=121 for v in x.T)
            assert (grid & (lead<=300) & (lead<=history) & (available>=2)).any()
        b = bins(time,normal,x)
        minutes.append(b.assign(instance=r.instance,well=r.well,folder=r.folder_class,
                                onset=r.onset_time,original_split=r.split))
        inventory.append(dict(instance=r.instance,well=r.well,folder=r.folder_class,split=r.split,
            owner_start=r.owner_start,onset=r.onset_time,onset_label=r.onset_label,
            history_s=history,normal_s=normal.sum(),minutes=len(b),sha256=digest(path_for(r.instance))))
    d = pd.concat(minutes,ignore_index=True)
    assert not d.duplicated(["well","origin"]).any()
    d.to_parquet(DATA/"minutes.parquet",index=False,compression="zstd")
    save("development_inputs",inventory)
    save("development_wells",WELLS.merge(FILES.groupby("well").agg(
        recordings=("instance","size"),events=("onset_time","count")),on="well",how="left").fillna(0))
    print("Verified development input files",len(inventory),"full normal bins",len(d),flush=True)


if __name__=="__main__":
    prepare()

