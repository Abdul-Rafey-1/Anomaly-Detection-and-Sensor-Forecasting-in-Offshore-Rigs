"""8F-B only. Rebuild independent checks from development labels and time slices."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from experiments.stage_8f.inputs import (FILES, MANIFEST, INDEX, open_instance, read_columns,
                                         path_for, consecutive, table)
from .normalization import inputs, commission, histories, normalize, MIN, B, W, OUT, SENSORS
from .temporal_features import KEY, features, read, matrix, METHODS


def replay():
    t = pd.date_range("2020-01-01", periods=125, freq="min")
    f = pd.DataFrame(dict(origin=t, instance="a", well="w"))
    for j,s in enumerate(SENSORS):
        f[s] = 10+j+np.arange(len(t))**2 + np.sin(np.arange(len(t))*(j+1))

    def at(frame, method, origin=t[92]):
        raw, refs, _ = histories(frame, [origin], commission(frame))
        ref = refs[method]
        z = normalize(raw,ref)
        return z, ref, features(z,raw,ref)[0]

    perturbed = f.copy()
    perturbed.loc[93:, SENSORS] = -1e8
    for method in ["fixed","trailing"]:
        z, ref, x = at(f,method)
        for g in (perturbed, f.iloc[:93]):
            other, stats, result = at(g,method)
            np.testing.assert_equal(other,z)
            for r,q in zip(ref,stats):
                np.testing.assert_equal(r,q)
            pd.testing.assert_frame_equal(result,x)
        # Change the entire input. No baseline statistic may change.
        g = f.copy()
        g.loc[63:92,SENSORS] *= 7
        for a,b in zip(ref,at(g,method)[1]):
            np.testing.assert_equal(a,b)
        assert np.isfinite(x.to_numpy()).all()
        y = f.iloc[63:93][SENSORS].to_numpy()
        pre = f.iloc[:30] if method=="fixed" else f.iloc[33:63]
        v = pre[SENSORS].to_numpy()
        np.testing.assert_allclose(z[0],(y-v.mean(0))/v.std(0,ddof=1))
        np.testing.assert_allclose(x["P-TPT_slope"],np.polyfit(np.arange(W),z[0,:,0],1)[0])
        np.testing.assert_allclose(x["P-TPT_recent"],z[0,-5:,0].mean()-z[0,:,0].mean())
        np.testing.assert_allclose(x.pt_corr,np.corrcoef(y[:,0],y[:,1])[0,1])
        np.testing.assert_allclose(x.pressure_corr,np.corrcoef(y[:,0],y[:,3])[0,1])
        drop = y[:,0]-y[:,3]
        np.testing.assert_allclose(x.pressure_drop,
            (drop.mean()-(v[:,0]-v[:,3]).mean())/np.hypot(v[:,0].std(ddof=1),v[:,3].std(ddof=1)))
        for value in (5.,np.nan,1.+np.arange(125)*1e-12):
            assert np.isnan(at(f.assign(**{"P-TPT":value}),method)[0][0,:,0]).all()
        g = f.copy()
        g.loc[63:92,"P-TPT"] = 7
        a = at(g,method)[2]
        assert a["P-TPT_sd"][0]==a["P-TPT_slope"][0]==0 and a.pt_corr.isna().all()
        g.loc[65,"T-TPT"] = np.nan
        assert np.isnan(at(g,method)[0][0,:,1]).all()
        assert np.isnan(at(f,method,t[58])[0]).all()

    assert np.isnan(at(f.drop(40),"trailing")[0]).all()
    assert np.isfinite(at(f.drop(40),"trailing",t[100])[0]).all()
    try:
        at(f.drop(80),"trailing")
    except ValueError:
        pass
    else:
        raise AssertionError("Crossed missing input minute")
    restarted = f.iloc[55:].assign(instance="b")
    raw,refs,_ = histories(restarted,[t[92]],commission(f.iloc[:55]))
    assert np.isfinite(normalize(raw,refs["fixed"])).all()
    assert np.isnan(normalize(raw,refs["trailing"])).all()
    other = restarted.assign(well="other")
    assert np.isnan(histories(other,[t[92]],commission(f.iloc[:55]))[1]["fixed"][0]).all()
    print("Passed perturbation, truncation, isolation, boundaries, missing/flat and cross-feature tests")


def check_targets(m):
    # Independent native label replay. No reserved instance can pass path_for.
    for name,g in m.groupby("instance"):
        r = INDEX.loc[name]
        with open_instance(path_for(name)) as src:
            labels = read_columns(src,["class"])["class"].to_numpy(dtype=float,na_value=np.nan)
        idx = ((g.origin-r.start).dt.total_seconds()).to_numpy(dtype=int)
        assert (g.origin.dt.second==0).all() and (g.origin-30*MIN>=r.owner_start).all()
        assert (consecutive(labels==0)[idx]>=1801).all()
        abnormal = np.flatnonzero(np.isfinite(labels)&(labels!=0))
        if abnormal.size:
            onset = abnormal[0]
            assert (g.onset==r.start+pd.Timedelta(seconds=int(onset))).all() and (idx<onset).all()
        else:
            onset = len(labels)+901
            assert g.onset.isna().all()
        assert np.array_equal(onset-idx<=900,g.target.to_numpy())
        # All seconds until the horizon or first abnormal sample are known normal.
        stop = np.minimum(idx+900,onset-1)
        assert (stop<len(labels)).all() and (consecutive(labels==0)[stop]>=stop-idx+1).all()
    print("Replayed all target intervals against development labels")


def stored(check_native=True):
    bins, grid = inputs()
    meta = read("origins")
    flags = read("optional")
    assert meta[KEY].equals(flags[KEY]) and len(meta)==145862
    cols = KEY+["well","folder","normal_seconds","target"]
    pd.testing.assert_frame_equal(meta[cols].sort_values(KEY,ignore_index=True),
                                  grid[cols].sort_values(KEY,ignore_index=True))
    roster = pd.read_csv(MANIFEST)
    reserved = roster[roster.split=="test"]
    assert reserved.well.nunique()==6 and set(meta.well).isdisjoint(reserved.well)
    assert (meta.split.to_numpy()==INDEX.loc[meta.instance,"split"].to_numpy()).all()
    for name in reserved.instance:
        try:
            path_for(name)
        except ValueError:
            continue
        raise AssertionError("Reserved path allowed")
    if check_native:
        check_targets(meta)
    ledger = commission(bins)
    frames = bins.groupby("instance")
    for method in METHODS:
        x,y,info = matrix(method)
        assert x.shape[1]==23 and not np.isinf(x.to_numpy()).any()
        assert (x.filter(regex="_mean$").count(axis=1)>=2).all()
        row = table("normalization_coverage").query("method==@method and folder=='all'").iloc[0]
        assert row.origins==len(y) and y.sum()==row.positives
        assert info[y==1].instance.nunique()==row.events
        if method=="raw":
            continue
        p = pq.ParquetFile(OUT/f"{method}_windows.parquet")
        # Each row group is a recording. Verify stored windows and moments against minute slices.
        values = read(method+"_features")
        for k,(name,g) in enumerate(meta.groupby("instance",sort=False)):
            b = p.read_row_group(k)
            assert b["instance"][0].as_py()==name and np.array_equal(b["origin"].to_numpy(),g.origin)
            f = frames.get_group(name)
            idx = pd.DatetimeIndex(f.origin).get_indexer(g.origin)
            positions = idx[:,None]-np.arange(29,-1,-1)
            for s in SENSORS:
                end = b[s+"_end"].to_numpy()
                filled = ~np.isnat(end)
                edge = (g.origin-30*MIN).to_numpy()
                assert (end[filled]<=edge[filled]).all()
                if method=="trailing":
                    assert np.array_equal(end[filled],edge[filled])
                elif filled.any():
                    block = ledger[(g.well.iloc[0],s)]
                    assert (end[filled]==block["end"].to_datetime64()).all()
                z = b[s].combine_chunks().values.to_numpy().reshape(-1,W)
                ok = np.isfinite(z).all(axis=1)
                assert (ok | np.isnan(z).all(axis=1)).all()
                mu,sd = b[s+"_mean"].to_numpy(),b[s+"_sd"].to_numpy()
                native = f[s].to_numpy()[positions]
                expected = np.isfinite(native).all(axis=1) & (sd>1e-8*np.maximum(1,abs(mu)))
                assert np.array_equal(ok,expected)
                np.testing.assert_allclose(z[ok],(native[ok]-mu[ok,None])/sd[ok,None])
                # Reducing contiguous and strided arrays can differ at machine precision near zero.
                np.testing.assert_allclose(z.mean(axis=1),values[s+"_mean"].to_numpy()[g.index],atol=1e-12)
                if filled.any():
                    if method=="trailing":
                        prior = f[s].to_numpy()[positions[filled]-30]
                        assert (f.origin.to_numpy()[positions[filled,0]-30]==
                                end[filled]-np.timedelta64(29,"m")).all()
                        np.testing.assert_allclose(mu[filled],prior.mean(axis=1))
                        np.testing.assert_allclose(sd[filled],prior.std(axis=1,ddof=1),atol=1e-8)
                    else:
                        np.testing.assert_allclose(mu[filled],block["mean"])
                        np.testing.assert_allclose(sd[filled],block["sd"])
                fraction = f[s+"_missing_fraction"].to_numpy()[positions].mean(axis=1)
                np.testing.assert_allclose(fraction,flags[s+"_missing_fraction"].to_numpy()[g.index])
                assert np.array_equal(fraction>0,flags[s+"_incomplete"].to_numpy()[g.index])
        print(method,"verified",len(x),"two-channel origins")


if __name__=="__main__":
    replay()
    stored()

