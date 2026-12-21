"""Build 23 core features. Keep diagnostics, optional indicators and labels separate."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .normalization import SENSORS, W, OPT, OUT, inputs, commission, histories, normalize, usable, save

CORE = {"mean":"30-minute mean", "sd":"sample standard deviation", "slope":"OLS slope per minute",
        "recent":"last 5-minute mean minus 30-minute mean"}
CROSS = {"pressure_drop":"P-TPT minus P-MON-CKP mean pressure difference. For z use change from reference difference divided by root sum of reference variances",
         "pressure_corr":"Pearson correlation of P-TPT and P-MON-CKP",
         "pt_corr":"Pearson correlation of P-TPT and T-TPT"}
EXTRA = ["latest", "ewma", "net", "range", "recent10"]
METHODS = ["raw", "fixed", "trailing"]
KEY = ["instance", "origin"]


def features(x, raw, reference=None):
    """Arrays are origin x minute x sensor. Undefined values propagate without filling."""
    time = np.arange(W) - (W-1)/2
    mean = x.mean(axis=1)
    center = x-mean[:, None, :]
    center = np.where((np.ptp(x, axis=1)==0)[:, None, :], 0., center)
    sd = np.sqrt((center**2).sum(axis=1)/(W-1))
    slope = (center*time[None, :, None]).sum(axis=1)/(time @ time)
    weight = 2.**(time/OPT["diagnostics"]["ewma_half_life_min"])
    recent = x[:, -OPT["recent_min"]:].mean(axis=1)-mean
    values = dict(mean=mean, sd=sd, slope=slope, recent=recent, latest=x[:, -1],
                  ewma=(x*weight[None, :, None]).sum(axis=1)/weight.sum(),
                  net=x[:, -1]-x[:, 0], range=np.ptp(x, axis=1), recent10=x[:, -10:].mean(axis=1)-mean)
    out = {s+"_"+k:values[k][:, j] for j, s in enumerate(SENSORS) for k in CORE}
    drop = raw[:, :, 0].mean(axis=1)-raw[:, :, 3].mean(axis=1)
    if reference is not None:
        mu, sigma, _ = reference
        scale = np.hypot(sigma[:, 0], sigma[:, 3])
        both = usable(mu, sigma)[:, [0,3]].all(axis=1)
        drop = (drop-(mu[:, 0]-mu[:, 3]))/np.where(both, scale, np.nan)
    out["pressure_drop"] = drop
    varying = usable(raw.mean(axis=1), raw.std(axis=1, ddof=1))
    for name, j in [("pressure_corr", 3), ("pt_corr", 1)]:
        denom = (W-1)*sd[:, 0]*sd[:, j]
        ok = varying[:, 0] & varying[:, j] & (denom > 0)
        num = (center[:, :, 0]*center[:, :, j]).sum(axis=1)
        out[name] = np.clip(num/np.where(ok, denom, np.nan), -1, 1)
    extra = {s+"_"+k:values[k][:, j] for j, s in enumerate(SENSORS) for k in EXTRA}
    return pd.DataFrame(out), pd.DataFrame(extra)


def write_windows(writer, name, keys, x, ref):
    cols = {k:pa.array(keys[k]) for k in KEY}
    for j,s in enumerate(SENSORS):
        for values,k in zip(ref, ("mean","sd","end")):
            cols[s+"_"+k] = pa.array(values[:, j])
        cols[s] = pa.FixedSizeListArray.from_arrays(pa.array(x[:, :, j].ravel()), W)
    batch = pa.table(cols)
    if name not in writer:
        writer[name] = pq.ParquetWriter(OUT/f"{name}_windows.parquet", batch.schema,
                                        compression="zstd", use_dictionary=False)
    writer[name].write_table(batch)


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    bins, grid = inputs()
    # Stage 8F-A's owned verified-normal archive stands in for commissioning evidence.
    frames = bins[["well","instance","origin",*SENSORS]]
    blocks = commission(frames)
    save("commissioning_blocks", list(blocks.values()))
    files = bins.groupby("instance", sort=False)
    writer, optional, keys = {}, [], []
    core, extras = {k:[] for k in METHODS}, {k:[] for k in METHODS}
    try:
        for name, g in grid.groupby("instance", sort=False):
            f = files.get_group(name)
            raw, refs, idx = histories(f[frames.columns], g.origin, blocks)
            complete = np.isfinite(raw).all(axis=1)
            assert np.array_equal(complete, g[SENSORS].to_numpy())
            info = g.drop(columns=[*SENSORS,"local_minutes","stride_min"]).copy()
            info["split"] = f.original_split.iloc[0]
            info["onset"] = f.onset.iloc[0]
            keys.append(info)
            flags = {}
            for j, s in enumerate(SENSORS):
                miss = f[s+"_missing_fraction"].to_numpy()[idx[:, None]+np.arange(1-W, 1)]
                flags[s+"_missing_fraction"] = miss.mean(axis=1)
                flags[s+"_incomplete"] = ~complete[:, j]
            for method in METHODS:
                ref = refs.get(method)
                x = raw if ref is None else normalize(raw, ref)
                flags[method+"_available"] = np.isfinite(x).all(axis=1).sum(axis=1)
                a, b = features(x, raw, ref)
                core[method].append(a)
                extras[method].append(b)
                if ref is not None:
                    write_windows(writer, method, g, x, ref)
            optional.append(pd.DataFrame(flags))
    finally:
        for w in writer.values():
            w.close()
    meta = pd.concat(keys, ignore_index=True)
    def store(name, frame):
        frame.to_parquet(OUT/f"{name}.parquet", compression="zstd", index=False)
    store("origins", meta)
    def keyed(name, pieces):
        store(name, pd.concat([meta[KEY], pd.concat(pieces, ignore_index=True)], axis=1))
    keyed("optional", optional)
    for method in METHODS:
        keyed(method+"_features", core[method])
        keyed(method+"_candidates", extras[method])
    defs = [(s+"_"+k, "core", v) for s in SENSORS for k,v in CORE.items()]
    defs += [(k,"cross",v) for k,v in CROSS.items()]
    for key in flags:
        description = ("fraction missing over 1800 native readings" if key.endswith("fraction") else
                       "any missing native reading" if key.endswith("incomplete") else
                       "complete channels with usable scale if normalized")
        defs.append((key,"optional",description))
    save("feature_definitions", pd.DataFrame(defs, columns=["feature","group","definition"]))
    print("Materialized",len(meta),"origins with",len(CORE)*5+len(CROSS),"core features per method")


def read(name):
    return pd.read_parquet(OUT/f"{name}.parquet")


def matrix(method):
    """Return X, y and metadata for origins with two usable histories. No optional columns."""
    if method not in METHODS:
        raise ValueError(method)
    meta, flags, x = read("origins"), read("optional"), read(method+"_features")
    assert meta[KEY].equals(x[KEY]) and meta[KEY].equals(flags[KEY])
    ok = flags[method+"_available"] >= 2
    return x.loc[ok].drop(columns=KEY), meta.loc[ok,"target"], meta.loc[ok].drop(columns="target")


if __name__ == "__main__":
    build()

