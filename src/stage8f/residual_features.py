"""Separate forecast-error block, keyed to the complete 8F-B origin grid."""
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import table,save
from .temporal_features import read,KEY
from .forecasters import OUT, C, F, R, W, SENSORS, METHODS

CORE = {"bias":"mean standardized error", "sd":"sample SD of standardized errors",
        "positive":"peak upward CUSUM", "negative":"peak downward CUSUM magnitude"}
EXTRA = {"absolute":"mean absolute standardized error", "slope":"OLS slope per minute",
         "sum":"sum of standardized errors"}
STATS = [*CORE,*EXTRA]


def cusum(z):
    """Each row is one contiguous window. Propagate missingness to the end."""
    up,down = np.zeros_like(z),np.zeros_like(z)
    drift = C["cusum_allowance_sd"]
    for j in range(z.shape[1]):
        up[:,j] = np.maximum(0,(up[:,j-1] if j else 0)+z[:,j]-drift)
        down[:,j] = np.maximum(0,(down[:,j-1] if j else 0)-z[:,j]-drift)
    return up,down


def block(z):
    assert z.shape[1]==W
    up,down = cusum(z)
    t = np.arange(W)-(W-1)/2
    return np.column_stack([z.mean(1),z.std(1,ddof=1),up.max(1),down.max(1),
        np.abs(z).mean(1),(z*t).sum(1)/(t@t),z.sum(1)])


def read_fc(name):
    return pd.read_parquet(OUT/f"{name}.parquet")


def rolling(frame, meta, method):
    """Join on instance and target minute. Never cross run boundaries."""
    index = pd.MultiIndex.from_arrays([frame.instance,frame.timestamp])
    end = index.get_indexer(pd.MultiIndex.from_frame(meta[KEY]))
    result = np.full((len(meta),len(STATS)),np.nan)
    valid = np.flatnonzero(end>=W-1)
    i = end[valid]
    run = frame.groupby(["instance","start"],sort=False).ngroup().to_numpy()
    valid = valid[run[i]==run[i-W+1]]
    z = frame[method+"_z"].to_numpy()
    for chunk in np.array_split(valid, max(1,len(valid)//10000)):
        result[chunk] = block(z[end[chunk,None]+np.arange(1-W,1)])
    return result


def coverage(meta, counts):
    rows=[]
    for name,n in counts.items():
        for folder in ["all",0,6,7,8,9]:
            use = n>=2
            if folder!="all":
                use = use & meta.folder.eq(folder)
            g = meta[use]
            pos = g[g.target==1]
            rows.append(dict(view=name,folder=folder,origins=len(g),wells=g.well.nunique(),
                positives=len(pos),negatives=len(g)-len(pos),events=pos.instance.nunique(),
                event_wells=pos.well.nunique(),normal_hours=g.normal_seconds.sum()/3600))
    save("forecaster_coverage",rows)
    # Keep an explicit audit of lost event opportunities and normal seconds by file.
    ledger = meta[["instance","well","folder","onset"]].drop_duplicates().set_index("instance")
    for view in ["raw","trailing","initialized","fitted","selected"]:
        g = meta[counts[view]>=2]
        for key in ["target","normal_seconds"]:
            ledger[view+"_"+key] = g.groupby("instance")[key].sum().reindex(ledger.index,fill_value=0)
        first = g[g.target==1].groupby("instance").origin.min()
        ledger[view+"_lead_s"] = (ledger.onset-first).dt.total_seconds()
    save("residual_recording_coverage",ledger.reset_index())
    print(pd.DataFrame(rows).query("folder=='all'").to_string(index=False))


def build():
    meta,flags,base = read("origins"),read("optional"),read("trailing_features")
    assert meta[KEY].equals(flags[KEY]) and meta[KEY].equals(base[KEY])
    choices = table("forecaster_selection")
    output,extra,availability = {},{},{}
    n = len(meta)
    counts = {"raw":flags.raw_available,"trailing":flags.trailing_available,
              "initialized":np.zeros(n,int),"fitted":np.zeros(n,int),
              **{m:np.zeros(n,int) for m in [*METHODS,"selected"]}}
    names = [s+"_"+v for s in SENSORS for v in CORE]
    # Keep the comparison block for fault files only. Never feed it into model selection.
    fault = meta.folder.ne(0).to_numpy()
    comparisons = []
    for s in SENSORS:
        d = pd.read_parquet(OUT/"forecasts.parquet",filters=[("sensor","=",s)])
        active = base[s+"_mean"].notna().to_numpy()
        selected = meta.well.map(choices[choices.sensor==s].set_index("held_out").method)
        assert selected.notna().all()
        index = pd.MultiIndex.from_arrays([d.instance,d.timestamp])
        ix = index.get_indexer(pd.MultiIndex.from_frame(meta[KEY]))
        age = ((d.timestamp-d.start).dt.total_seconds()/60+1).to_numpy()
        ready = active & (ix>=0) & (age[ix]>=F+R+W)
        counts["initialized"] += ready
        current = np.full((n,len(STATS)),np.nan)
        for method in METHODS:
            vals = rolling(d,meta,method)
            vals[~active] = np.nan
            use = selected.eq(method).to_numpy()
            current[use] = vals[use]
            counts["fitted"] += ready & use & d[method].notna().to_numpy()[ix]
            counts[method] += np.isfinite(vals[:,0])
            comparisons.append(pd.DataFrame(vals[fault],columns=STATS).assign(
                row=meta.index[fault],sensor=s,method=method))
        counts["selected"] += np.isfinite(current[:,0])
        for j,k in enumerate(STATS):
            (output if k in CORE else extra)[s+"_"+k] = current[:,j]
        availability[s] = np.isfinite(current[:,0])
    assert list(output)==names
    for name,values in [("residual_features",output),("residual_candidates",extra),
                        ("availability",{**availability,**counts})]:
        a = pd.concat([meta[KEY],pd.DataFrame(values)],axis=1)
        a.to_parquet(OUT/f"{name}.parquet",index=False,compression="zstd")
    pd.concat(comparisons,ignore_index=True).to_parquet(OUT/"comparison_features.parquet",
                                                       compression="zstd",index=False)
    coverage(meta,counts)
    defs = [dict(feature=s+"_"+k,sensor=s,description=v,retained=k in CORE)
            for s in SENSORS for k,v in {**CORE,**EXTRA}.items()]
    save("residual_feature_definitions",defs)
    sample = meta.target.eq(0)&meta.origin.dt.minute.isin([0,30])&(counts["selected"]>=2)
    corr = pd.DataFrame({**output,**extra})[sample].corr("spearman",min_periods=100)
    save("residual_correlations",corr.rename_axis("feature").reset_index())


def matrix():
    """Exploratory cross-fitted block only. Re-select within outer training folds in future."""
    a,b,c,m = read("trailing_features"),read_fc("residual_features"),read_fc("availability"),read("origins")
    assert all(x[KEY].equals(m[KEY]) for x in (a,b,c))
    valid = c.selected.ge(2)
    features = pd.concat([a.drop(columns=KEY),b.drop(columns=KEY).add_prefix("res_")],axis=1)
    return features[valid],m.loc[valid,"target"],m.loc[valid].drop(columns="target")


if __name__=="__main__":
    build()

