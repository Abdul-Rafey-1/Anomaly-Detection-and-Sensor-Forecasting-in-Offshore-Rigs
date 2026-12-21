"""Separate all-eligible-class data store. No estimators or score generation."""
from itertools import product
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .expanded_feature_engineering import (STORE, WINDOWS, HORIZONS, SENSORS, CONFIGS,
    origin_metadata, feature_block, history, check_clock, read, SPLITS, consecutive)
from .feature_engineering import TABLES, ROOT, P, STRIDE
from .stage8a_data import FOLDS, SEED, META, KEY, columns
from .all_class_assessment import POLICIES

DATA = ROOT/"data/interim/stage_8d"
MODELS = ROOT/"models/stage_8d"
CURRENT = P["classes"]
CLASSES = [0,1,2,5,6,7,8,9]
MANIFEST = TABLES/"stage8d_split_manifest.csv"


def save(key, rows):
    pd.DataFrame(rows).to_csv(TABLES/f"stage8d_{key}.csv",index=False)


def inventory():
    # Re-read native labels independently of Stage 8C outcomes and sensor values.
    inv = pd.read_csv(TABLES/"inventory.csv",parse_dates=["start","end"])
    old = pd.read_csv(TABLES/"split_manifest.csv",parse_dates=["owner_start"])
    assert old.groupby("well").split.nunique().max()==1
    inv = inv[inv.source.eq("real")].sort_values(["well","start","instance"])
    found = []
    for r in inv.itertuples():
        if not r.folder_class:
            continue
        raw = read(r.instance,["timestamp","class"])
        clock = check_clock(raw)
        y = raw["class"].to_numpy(dtype=float,na_value=np.nan)
        abnormal = np.flatnonzero(np.isfinite(y)&(y!=0))
        if not len(abnormal):
            continue
        t = abnormal[0]
        if t and y[t-1]==0:
            n = int(consecutive(y[:t]==0)[-1])
            if n>=360:
                found.append(dict(instance=r.instance,onset_time=clock[t],onset_label=int(y[t]),
                                  onset_row=t,history_s=n))
    positives = pd.DataFrame(found)
    prior = pd.read_csv(TABLES/"all_class_inventory.csv")
    assert len(positives)==107 and set(positives.instance)==set(prior[prior.owned_history_s>0].instance)
    keep = inv[inv.folder_class.eq(0)|inv.instance.isin(positives.instance)]
    fields = ["instance","source","well","folder_class","start","end","rows"]
    d = keep[fields].merge(positives,on="instance",how="left",validate="one_to_one")
    assert set(d.folder_class)==set(CLASSES) and d.folder_class.eq(9).sum()==14
    assert not d.dropna(subset=["onset_time"]).duplicated(["well","onset_time"]).any()
    d["original_split"] = d.well.map(old.groupby("well").split.first()).fillna("unassigned")
    d["original_file"] = d.instance.isin(old.instance)
    assert d.original_file.sum()==len(old)
    # Earliest start, filename tie-break. Only included intervals compete for ownership.
    last = d.groupby("well").end.transform(lambda s:s.cummax().shift())+pd.Timedelta(seconds=1)
    d["owner_start"] = d.start.where(last.isna() | (last<d.start),last)
    d["normal_s"] = d.instance.map(old.set_index("instance").normal_seconds)
    for r in d.itertuples():
        if r.folder_class:
            n = min(r.history_s,(r.onset_time-r.owner_start).total_seconds())
            assert n>=360
            d.at[r.Index,"normal_s"] = n
        if r.original_file:
            original = old.loc[old.instance.eq(r.instance),"owner_start"].item()
            if original!=r.owner_start:
                raw = read(r.instance,["timestamp","class"])
                changed = raw.timestamp.ge(original)!=raw.timestamp.ge(r.owner_start)
                assert raw.loc[changed,"class"].isna().all()
    return d


def allocate(d):
    """Enumerate 3^8 assignments. Eligibility is label based. Freeze old well IDs."""
    wells = sorted(d[d.original_split.eq("unassigned")].well.unique())
    assert len(wells)==8
    target = np.array(P["split_fractions"])
    def counts(g):
        return [g.onset_time.count(),g.folder_class.eq(5).sum(),g.folder_class.eq(9).sum(),
                g.normal_s.sum(),g.well.nunique()]
    added = np.array([counts(d[d.well==w]) for w in wells])
    fixed = np.array([counts(d[d.original_split==s]) for s in SPLITS])
    rng = np.random.default_rng(SEED)
    def loss(a):
        return np.square(a/a.sum(axis=0)-target[:,None]).sum()
    candidates = []
    for choice in product(range(3),repeat=len(wells)):
        totals = np.eye(3)[list(choice)].T @ added
        if (totals[:,1:3]==0).any():
            continue
        # Global and new-well targets. Classes 5 and 9 occur only on new wells.
        cost = loss(fixed+totals)+loss(totals[:,[0,3,4]])
        candidates.append((round(cost,12),rng.random(),choice))
    cost,_,choice = min(candidates)
    print("Feasible allocations",len(candidates),"loss",cost,flush=True)
    mapping = {w:SPLITS[i] for w,i in zip(wells,choice)}
    d["split"] = d.well.map(mapping).fillna(d.original_split)
    # Preserve original 8A folds. Spread added training events over the three folds.
    folds = FOLDS.copy()
    train = d[d.split=="train"]
    extra = sorted(set(train.well)-set(folds))
    def fold_cost(seq):
        by = train.well.map({**folds,**dict(zip(extra,seq))})
        a = np.array([counts(train[by==f]) for f in [1,2,3]])
        return np.square(a/a.sum(axis=0)-1/3).sum()
    order = min(product([1,2,3],repeat=len(extra)),key=fold_cost)
    folds.update(zip(extra,order))
    d["fold"] = d.well.map(folds).fillna(0).astype(int)
    assert (d.fold.gt(0)==d.split.eq("train")).all()
    save("split_manifest",d)
    print(d.groupby(["split","folder_class"]).size(),flush=True)
    return d


def build(part, split, w):
    """Stream old features unchanged, then append only new 7B feature blocks."""
    legacy = STORE/f"{split}_{w}.parquet"
    path = DATA/f"{split}_{w}.parquet"
    with pq.ParquetFile(legacy) as source, pq.ParquetWriter(
            path.with_suffix(".tmp"),source.schema_arrow,compression="zstd",
            use_dictionary=["instance","well","folder"]) as out:
        old_ids = set(part[part.original_file].instance)
        for block in source.iter_batches(batch_size=32768):
            assert set(block.column("instance").unique().to_pylist())<=old_ids
            out.write_batch(block)
        for r in part[~part.original_file].itertuples():
            clock,normal,x = history(r)
            positions,meta = origin_metadata(clock,normal,x,True,w)
            assert normal.sum()==r.normal_s
            meta = meta.assign(instance=r.instance,folder=r.folder_class,well=r.well,onset=r.onset_time)
            for i in range(0,len(meta),1024):
                f = feature_block(x,positions[i:i+1024],w)
                block = pd.concat([meta.iloc[i:i+1024].reset_index(drop=True),f],axis=1)
                out.write_table(pa.Table.from_pandas(block,schema=source.schema_arrow,preserve_index=False))
    path.with_suffix(".tmp").replace(path)
    print(split,w,"ready",flush=True)


def describe(d,split,w):
    # Only metadata and completeness flags are needed for coverage, including test.
    keys = sorted(set(k for _,_,k in POLICIES))
    fields = META+keys+[f"y{h}" for h in HORIZONS]+columns("S6","missing")
    fields += [f"seconds_{k}_{h}" for k in keys for h in HORIZONS]
    data = pd.read_parquet(DATA/f"{split}_{w}.parquet",columns=fields)
    assert not data.duplicated(["well","origin"]).any()
    assert data.well.eq(data.instance.map(d.set_index("instance").well)).all()
    rows,quality = [],[]
    for h in HORIZONS:
        valid = data[data[f"y{h}"]>=0]
        for name,policy,k in POLICIES:
            x = valid[valid[k]]
            pos = x[f"y{h}"].eq(1)
            weight = pd.DataFrame(dict(positives=pos.astype(int),negatives=(~pos).astype(int),
                seconds=x[f"seconds_{k}_{h}"].astype(int),folder=x.folder,well=x.well))
            hits = x[pos].drop_duplicates("instance")
            base = dict(split=split,window=w,horizon=h,configuration=name,policy=policy)
            for label in ["all","folder","well","fold"]:
                if label=="fold" and split!="train":
                    continue
                if label in ["fold","all"]:
                    values = d.set_index("well").fold.to_dict()
                    weight[label] = weight.well.map(values) if label=="fold" else "all"
                    hits = hits.assign(**{label:hits.well.map(values) if label=="fold" else "all"})
                levels = ["all"] if label=="all" else sorted(d[label if label!="folder" else "folder_class"].unique())
                agg = weight.groupby(label)[["positives","negatives","seconds"]].sum().reindex(levels,fill_value=0)
                agg["events"] = hits.groupby(label).size()
                agg["event_wells"] = hits.groupby(label).well.nunique()
                agg["monitored_wells"] = weight.groupby(label).well.nunique()
                agg = agg.fillna(0).astype(int)
                agg["normal_hours"] = agg.seconds/3600
                agg["negative_per_positive"] = agg.negatives/agg.positives.replace(0,np.nan)
                rows.extend(agg.rename_axis("value").reset_index().assign(by=label,**base).to_dict("records"))
        for folder,g in [("all",valid),*valid.groupby("folder")]:
            for s in SENSORS:
                complete = g[s+"_incomplete"].eq(0)
                quality.append(dict(split=split,window=w,horizon=h,folder=folder,sensor=s,
                    s6_origins=len(g),complete=complete.sum(),fraction=complete.mean(),
                    events=g.loc[complete & g[f"y{h}"].eq(1),"instance"].nunique()))
    return rows,quality


def run():
    DATA.mkdir(exist_ok=True,parents=True)
    d = allocate(inventory())
    rows,quality = [],[]
    for split in SPLITS:
        part = d[d.split==split]
        for w in [120,60,300]:
            build(part,split,w)
        for w in WINDOWS:
            summary,sensors = describe(part,split,w)
            rows.extend(summary)
            quality.extend(sensors)
    save("split_coverage",rows)
    save("sensor_coverage",quality)


if __name__=="__main__":
    run()

