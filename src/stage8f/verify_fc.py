"""Independent replay, timing, cohort and artifact checks for 8F-C only."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import (ROOT,HERE,FIGS,TABLES,MANIFEST,INDEX,digest,
                                          table,path_for,WELLS,SENSORS)
from .forecasters import (METHODS,C,F,R,W,MIN,OUT,inputs,select,path,timeline,runs)
from .residual_features import block,cusum,read_fc,read,matrix,KEY
from .verify import replay as normalization_replay


def perturb():
    normalization_replay()
    rng = np.random.default_rng(C["seed"])
    x = 12 + rng.normal(size=140).cumsum()
    for method in METHODS:
        fit,p,e,z,mu,sd = timeline(x,method)
        assert np.isnan(z[:R]).all() and np.isfinite(z[R:]).all()
        np.testing.assert_allclose(z[R:],(e[R:]-e[:R].mean())/e[:R].std(ddof=1))
        for i in [F,F+R-1,F+R,89,99]:
            np.testing.assert_allclose(p[i-F],path(x[:i],method,fit,1)[0],atol=1e-10)
        changed = x.copy()
        changed[100:] += 500
        for y in [changed,x[:100]]:
            q,b,c,d,m,s = timeline(y,method)
            assert fit==q and mu==m and sd==s
            for left,right in [(b,p),(c,e),(d,z)]:
                np.testing.assert_equal(left[:70],right[:70])
            np.testing.assert_equal(block(d[40:70][None]),block(z[40:70][None]))
        # Perturb the first evaluated actual. Its forecast and earlier scale cannot change.
        changed = x.copy()
        changed[F+R:] -= 42
        _,b,c,d,m,s = timeline(changed,method)
        assert m==mu and s==sd and b[R]==p[R]
        np.testing.assert_allclose(c[R]-e[R],-42)
    values = np.array([[2.,-3.,1.,np.nan,2.]])
    up,down = cusum(values)
    np.testing.assert_equal(up,[[1.5,0,.5,np.nan,np.nan]])
    np.testing.assert_equal(down,[[0,2.5,1,np.nan,np.nan]])
    shifted = x[None].copy()
    shifted[:,20:] += 100
    for a,b in zip(cusum(x[None]),cusum(shifted)):
        np.testing.assert_equal(a[:,:20],b[:,:20])
    assert np.isnan(timeline(np.ones(100),"Naive")[3]).all()
    f = pd.DataFrame(dict(origin=pd.date_range("2025",periods=140,freq="min"),instance="a",x=x))
    f.loc[50,"x"] = np.nan
    assert [len(v) for v in runs(f.drop(85),"x")]==[50,34,54]
    try:
        list(runs(pd.concat([f,f.assign(instance="b")]),"x"))
    except AssertionError:
        pass
    else:
        raise AssertionError("A run crossed recordings")
    print("Verified forecast, normalization, reference, CUSUM, rolling feature and gap replay")


def validate():
    bins,grid = inputs()
    m,avail = read("origins"),read_fc("availability")
    cols = KEY+["target","normal_seconds","well","folder"]
    pd.testing.assert_frame_equal(grid[cols].sort_values(KEY,ignore_index=True),
                                  m[cols].sort_values(KEY,ignore_index=True))
    assert not m.duplicated(["well","origin"]).any()
    lead = (m.onset-m.origin).dt.total_seconds()
    assert (lead.dropna()>0).all() and (lead.le(900)==m.target.eq(1)).all()
    reserve = pd.read_csv(MANIFEST).query("split=='test'")
    assert reserve.well.nunique()==6 and set(WELLS.well).isdisjoint(reserve.well)
    for instance in reserve.instance:
        try:
            path_for(instance)
        except ValueError:
            continue
        raise AssertionError("Reserved path accepted")
    choices = table("forecaster_selection")
    scores = table("forecast_by_well")
    assert set(table("residual_diagnostics").folder)=={0}
    for well in WELLS.well:
        choice = choices[choices.held_out==well]
        changed = scores.copy()
        changed.loc[changed.well.eq(well),"mase"] = 1e9
        assert select(changed,[well]).method.tolist()==choice.method.tolist()
        assert all(well not in names.split() for names in choice.training_wells)
    d = read_fc("forecasts")
    assert set(d.instance)<=set(INDEX.index) and set(d.well).isdisjoint(reserve.well)
    assert not d.duplicated(["sensor","well","timestamp"]).any()
    assert (d.timestamp-d.origin==MIN).all() and (d.origin>=d.fit_end).all()
    assert (d.fit_end-d.start==(F-1)*MIN).all()
    assert (d.well.to_numpy()==INDEX.well.reindex(d.instance).to_numpy()).all()
    fit = read_fc("local_parameters")
    assert set(fit.instance)<=set(INDEX.index)
    metrics = table("forecast_metrics").set_index(["sensor","method"])
    assert set(d[d.folder.eq(0)].instance)==set(d[d.instance.str.startswith("0/")].instance)
    units = bins.set_index(KEY)
    features = read_fc("residual_features")
    base = read("trailing_features")
    for s in SENSORS:
        g=d[d.sensor==s].reset_index(drop=True)
        ids = pd.MultiIndex.from_arrays([g.instance,g.timestamp])
        raw = units[s].reindex(ids)
        np.testing.assert_equal(raw.to_numpy(),g.actual.to_numpy())
        assert (g.groupby(["instance","start"]).timestamp.diff().dropna()==MIN).all()
        normal = g[g.folder.eq(0) & (g.timestamp-g.fit_end>R*MIN)].copy()
        columns = [m+"_error" for m in METHODS]
        joint = normal.groupby(["instance","start"])[columns].count().min(axis=1)
        joint = joint[joint>=50].index
        normal = normal.set_index(["instance","start"]).loc[joint]
        for model in METHODS:
            v = normal[model+"_error"]
            saved = metrics.loc[(s,model)]
            assert len(v)==saved.minutes
            scales = fit[(fit.sensor==s)&(fit.method==model)].set_index(["instance","start"]).scale
            mse = np.sqrt((v**2).mean())
            scaled = v.abs().groupby(level=[0,1]).mean()/scales.reindex(joint).replace(0,np.nan)
            well = INDEX.well.reindex(scaled.index.get_level_values(0)).to_numpy()
            mase = scaled.groupby(well).median().mean()
            np.testing.assert_allclose([v.abs().mean(),mse,mase],[saved.mae,saved.rmse,saved.mase])
        # Check every model's saved reference and forecast residual timing.
        age = ((g.timestamp-g.fit_end)/MIN).to_numpy()
        assert age.min()==1
        selected = choices.query("sensor==@s").set_index("held_out").method
        z = np.full(len(g),np.nan)
        for model in METHODS:
            errors = g[model+"_error"].to_numpy()
            np.testing.assert_allclose(errors,g.actual-g[model],equal_nan=True)
            assert g.loc[age<=R,model+"_z"].isna().all()
            info = fit[(fit.method==model)&(fit.sensor==s)].set_index(["instance","start"])
            first = (age<=R)
            ref = g.loc[first].groupby(["instance","start"])[model+"_error"].agg(["mean","std","count"])
            ref = ref[ref["count"]==R]
            np.testing.assert_allclose(ref["mean"],info.loc[ref.index,"reference_mean"],atol=1e-8)
            np.testing.assert_allclose(ref["std"],info.loc[ref.index,"reference_sd"],atol=1e-8)
            meta = info.reindex(pd.MultiIndex.from_frame(g[["instance","start"]]))
            valid = g[model+"_z"].notna().to_numpy()
            assert (age[valid]>R).all()
            np.testing.assert_allclose(g.loc[valid,model+"_z"],(errors[valid]-
                meta.reference_mean.to_numpy()[valid])/meta.reference_sd.to_numpy()[valid])
            use = g.well.map(selected).eq(model).to_numpy()
            z[use]=g.loc[use,model+"_z"]
        # Independent rolling computation on each contiguous series.
        location = ids.get_indexer(pd.MultiIndex.from_frame(m[KEY]))
        use = (location>=0)&(age[location]>=R+W)&base[s+"_mean"].notna().to_numpy()
        idx = np.flatnonzero(use)
        a = z[location[idx,None]-np.arange(W-1,-1,-1)]
        expected = np.zeros(len(m),bool)
        expected[idx] = np.isfinite(a).all(axis=1)
        assert np.array_equal(expected,avail[s])
        np.testing.assert_allclose(features[s+"_bias"].to_numpy()[idx],a.mean(1),atol=1e-11)
        np.testing.assert_allclose(features[s+"_sd"].to_numpy()[idx],a.std(1,ddof=1),atol=1e-11)
        for sign,key in [(1,"positive"),(-1,"negative")]:
            # Peak one-sided CUSUM equals the greatest rise from a previous cumulative minimum.
            acc = np.column_stack([np.zeros(len(idx)),np.cumsum(sign*a-.5,axis=1)])
            peak = (acc-np.minimum.accumulate(acc,axis=1)).max(axis=1)
            np.testing.assert_allclose(features[s+"_"+key].to_numpy()[idx],peak,atol=1e-9)
    assert (avail[SENSORS].sum(axis=1)==avail.selected).all()
    x,y,keys = matrix()
    assert x.shape==(111358,43) and y.sum()==672 and keys[y==1].instance.nunique()==47
    assert keys[y==1].well.nunique()==18 and not np.isinf(x.to_numpy()).any()
    print("Checked all forecast times and residuals, selected windows, target keys and 28 held-out well exclusions")


def prior_hashes():
    archive = HERE/"archive_8fb"
    for version_name in ["archive_8fa","archive_8fb"]:
        directory = HERE/version_name
        doc=json.loads((directory/"reproducibility_manifest.json").read_text())
        for key,expected in doc["sha256"].items():
            p=ROOT/key
            if p in [HERE/"config.yaml", ROOT/"docs/PROJECT_STATUS.md"]:
                p=directory/p.name
            assert digest(p)==expected,key
    assert (HERE/"config.yaml").read_text().startswith((archive/"config.yaml").read_text().rstrip())
    for name,expected in doc["prior_fingerprints"].items():
        folder=ROOT/name
        h=hashlib.sha256()
        for p in sorted([folder] if folder.is_file() else folder.rglob("*")):
            key=p.relative_to(ROOT).as_posix()
            if not p.is_file() or any(t in key.lower() for t in
                ["stage_8f","08fa","08fb","08fc","src/stage8f/","project_status","__pycache__"]):
                continue
            h.update(key.encode())
            value=str((p.stat().st_size,p.stat().st_mtime_ns)) if name=="data" or p.suffix==".parquet" else digest(p)
            h.update(value.encode())
        assert h.hexdigest()==expected,name
    print("Verified archived A and B hashes and earlier workspace fingerprints")
    return doc


def manifest():
    old=prior_hashes()
    files = [MANIFEST,HERE/"config.yaml",*(HERE/"archive_8fb").glob("*"),
        ROOT/"docs/PHASE_08FC_REPORT.md",ROOT/"docs/PROJECT_STATUS.md",
        ROOT/"notebooks/08FC_forecast_residuals.ipynb",ROOT/"src/sensor_forecasting.py",
        ROOT/"src/series_diagnostics.py",*Path(__file__).parent.glob("*.py"),
        *OUT.glob("*.parquet"),*FIGS.glob("fc_*.png"),*TABLES.glob("*.csv")]
    hashes={f.relative_to(ROOT).as_posix():digest(f) for f in files}
    output=dict(stage="8F-C",parameters=C,seed=42,python=platform.python_version(),
        packages={k:version(k) for k in [*old["libraries"],"statsmodels","scipy"]},
        prior_manifest="archive_8fb/reproducibility_manifest.json",prior_fingerprints=old["prior_fingerprints"],
        reserved_sensor_files_opened=0,sha256=hashes)
    (HERE/"reproducibility_manifest.json").write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    print(len(hashes),"hashes saved")


if __name__=="__main__":
    perturb()
    validate()
    prior_hashes()

