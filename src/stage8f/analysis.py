"""Descriptive development screens. No fitted selector or forecast."""
import numpy as np
import pandas as pd
from .temporal_features import METHODS, SENSORS, KEY, OUT, EXTRA, read, save, OPT
from experiments.stage_8f.inputs import table

D = OPT["diagnostics"]


def coverage(meta, flags, data):
    rows, availability = [], []
    for method, x in data.items():
        use = flags[method+"_available"].ge(2)
        for folder in ["all",0,6,7,8,9]:
            group = use if folder=="all" else use & meta.folder.eq(folder)
            g = meta[group]
            pos = g[g.target==1]
            rows.append(dict(method=method, folder=folder, origins=len(g), wells=g.well.nunique(),
                positives=len(pos), negatives=len(g)-len(pos), events=pos.instance.nunique(),
                event_wells=pos.well.nunique(), normal_hours=g.normal_seconds.sum()/3600))
        for feature in x:
            present = x[feature].notna()
            availability.append(dict(method=method, feature=feature, available=present.sum(),
                fraction_all=present.mean(), fraction_usable=present[use].mean(),
                events=meta.loc[use & present & meta.target.eq(1),"instance"].nunique()))
    save("normalization_coverage", rows)
    save("feature_availability", availability)


def distribution(meta, data, sample):
    """Compare identical normal origins on a fixed half-hour grid. Give each well equal weight."""
    rows = []
    for s in SENSORS:
        col = s+"_mean"
        common = sample & pd.concat([d[col] for d in data.values()],axis=1).notna().all(axis=1)
        well = meta.loc[common,"well"]
        for method,d in data.items():
            x = d.loc[common,col]
            ranks = x.rank(pct=True)
            # Fraction of rank variance due to differences in well means, weighted equally.
            group = ranks.groupby(well)
            centers = group.mean()
            between = centers.var(ddof=0)
            within = group.var(ddof=0).mean()
            rows.append(dict(sensor=s, method=method, n=len(x), wells=well.nunique(),
                p05=x.quantile(.05), median=x.median(), p95=x.quantile(.95),
                abs_p99=x.abs().quantile(.99), between_rank_fraction=between/(within+between),
                small_wells=(group.size()<5).sum()))
    save("normalization_diagnostics", rows)


def redundancy(meta, data, sample, prefix=""):
    pairs, removed = [], []
    for method, frame in data.items():
        extra = read(method+"_candidates")
        assert meta[KEY].equals(extra[KEY])
        use = sample & frame.filter(regex="_mean$").count(axis=1).ge(2)
        x = pd.concat([frame.loc[use], extra.loc[use].drop(columns=KEY)],axis=1)
        corr = x.corr("spearman", min_periods=D["min_rows"])
        present = x.notna().astype(int)
        n = present.T @ present
        wells = sum((a.T @ a > 0).astype(int) for _,a in present.groupby(meta.loc[use,"well"]))
        for i, a in enumerate(x):
            for b in x.columns[i+1:]:
                r = corr.loc[a,b]
                count = wells.loc[a,b]
                pairs.append(dict(method=method, a=a, b=b, n=n.loc[a,b], wells=count, rho=r,
                    near_duplicate=abs(r)>=D["abs_spearman"] and count>=D["min_wells"]))
        reasons = dict(latest="Single endpoint sensitive to noise", ewma="Second level summary with smoothing choice",
                       net="Endpoint change uses only two values", range="Extreme-sensitive spread",
                       recent10="Keep one recent contrast for a shorter response time")
        for s in SENSORS:
            for k, keep in zip(EXTRA, ["mean","mean","slope","sd","recent"]):
                a,b = s+"_"+k, s+"_"+keep
                r = corr.loc[a,b]
                duplicate = abs(r)>=D["abs_spearman"] and wells.loc[a,b]>=D["min_wells"]
                removed.append(dict(method=method, candidate=a, retained=b, rho=r, n=n.loc[a,b],
                                    wells=wells.loc[a,b], near_duplicate=duplicate, reason=reasons[k]))
    save(prefix+"feature_redundancy", pairs)
    save(prefix+"removed_features", removed)


def paired(meta, flags, data):
    """First scheduled positive vs exactly one hour earlier in the same recording."""
    import pyarrow.parquet as pq
    mu = pq.read_table(OUT/"trailing_windows.parquet", columns=[s+"_mean" for s in SENSORS]).to_pandas()
    index = pd.MultiIndex.from_frame(meta[KEY])
    first = meta[meta.target==1].drop_duplicates("instance")
    control = index.get_indexer(pd.MultiIndex.from_arrays([first.instance, first.origin-pd.Timedelta(hours=1)]))
    both = flags[["fixed_available","trailing_available"]].ge(2).all(axis=1)
    rows = []
    for i,j in zip(first.index,control):
        if j < 0 or not (both[i] and both[j]):
            continue
        assert meta.target[j]==0
        for s in SENSORS:
            k = s+"_mean"
            if any(d[k].iloc[[i,j]].isna().any() for d in data.values()):
                continue
            row = dict(instance=meta.instance[i], well=meta.well[i], folder=meta.folder[i], sensor=s,
                       lead_s=(meta.onset[i]-meta.origin[i]).total_seconds())
            for method,d in data.items():
                for stat in ["mean","sd","slope","recent"]:
                    v = d[s+"_"+stat]
                    row[method+"_"+stat+"_change"] = v[i]-v[j]
            row["recentered_change"] = row["raw_mean_change"]-(mu[k][i]-mu[k][j])
            rows.append(row)
    a = pd.DataFrame(rows)
    save("paired_changes",a)
    a["attenuated"] = a.recentered_change.abs() < a.raw_mean_change.abs()
    a["reversed"] = a.recentered_change*a.raw_mean_change < 0
    a["up"] = a.raw_mean_change > 0
    a["slope_up"] = a.raw_slope_change > 0
    summary = a.groupby(["folder","sensor"]).agg(events=("instance","size"), wells=("well","nunique"),
        median_change=("raw_mean_change","median"), up=("up","sum"), slope_up=("slope_up","sum"),
        attenuated=("attenuated","sum"), reversed=("reversed","sum"),
        fixed_change=("fixed_mean_change","median"), trailing_change=("trailing_mean_change","median"))
    save("paired_summary",summary.reset_index())


def run():
    meta, flags = read("origins"), read("optional")
    data = {}
    for m in METHODS:
        d = read(m+"_features")
        assert d[KEY].equals(meta[KEY])
        data[m] = d.drop(columns=KEY)
    coverage(meta, flags, data)
    sample = meta.target.eq(0) & meta.origin.dt.minute.isin([0,30])
    common = sample & flags[["fixed_available","trailing_available"]].ge(2).all(axis=1)
    distribution(meta, data, common)
    redundancy(meta, data, sample)
    redundancy(meta, data, sample & meta.split.eq("train"), "original_train_")
    paired(meta,flags,data)
    print(table("normalization_coverage").to_string(index=False))


if __name__ == "__main__":
    run()

