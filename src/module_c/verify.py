"""Verify Stage 9A calculations and prior artifacts without opening reserved files."""
import json
import numpy as np
import pandas as pd
from .eligibility import *
from .summaries import table

def previous():
    here=ROOT/"experiments/stage_8f"
    current=json.loads((here/"reproducibility_manifest.json").read_text())
    checked=set()
    for file in [here/"reproducibility_manifest.json",*here.glob("archive_*/reproducibility_manifest.json")]:
        doc=json.loads(file.read_text())
        for name,h in doc["sha256"].items():
            if name.endswith(("PROJECT_STATUS.md","PHASE_08F_REPORT.md","stage_8f/config.yaml")):continue
            path=ROOT/name
            if (name,h) in checked:continue
            assert digest(path)==h,name
            checked.add((name,h))
    for name,expected in current["prior_fingerprints"].items():
        folder=ROOT/name;h=hashlib.sha256()
        for p in sorted([folder] if folder.is_file() else folder.rglob("*")):
            key=p.relative_to(ROOT).as_posix()
            if not p.is_file() or any(t in key.lower() for t in [
                "stage_8f","08fa","08fb","08fc","08fd","08fe","08ff","08fg","phase_08f_report",
                "src/stage8f/","project_status","__pycache__","phase_09","09a","src/module_c/"]):continue
            original=ROOT/"config/phase_09_prior_project_plan.md" if key=="docs/PROJECT_PLAN.md" else p
            val=str((p.stat().st_size,p.stat().st_mtime_ns)) if name=="data" or p.suffix==".parquet" else digest(original)
            h.update(key.encode());h.update(val.encode())
        assert h.hexdigest()==expected,name
    return len(checked)

def verify():
    d=population()
    a=table("anomaly_dataset_inventory")
    assert len(a)==1119 and a.well.nunique()==40
    assert list(a.instance)==list(d.instance)
    assert (a[STAGES].sum(axis=1)==a.rows).all()
    dev=a[a.split.ne("test")]
    assert (dev[["owned_"+s for s in STAGES]].sum(axis=1)==dev.owned).all()
    assert (a.owned<=a.rows).all()
    assert not dev.dropna(subset=["observed_onset"]).duplicated(["well","observed_onset"]).any()
    assert a[a.split.eq("test")].provenance.eq("sealed metadata").all()
    assert a[a.split.eq("test")].well.nunique()==6
    for r in d[d.split.eq("test")].drop_duplicates("well").itertuples():
        try:load(r)
        except ValueError:continue
        raise AssertionError("Reserved guard failed")
    for ids,g in a.groupby("well"):
        g=g.sort_values("owner_start")
        active=g[g.owned>0]
        ends=pd.to_datetime(active.end)
        assert (pd.to_datetime(active.owner_start).iloc[1:].to_numpy()>ends.iloc[:-1].to_numpy()).all()
    assert onset(np.array([3,2]))==(1,"left censored",0)
    assert onset(np.array([0,3,1]))==(2,"interval censored by unknown",0)
    assert onset(np.array([3,0,0,1,2]))==(3,"observable",2)
    assert onset(np.array([3,0]))==(None,"no labelled anomaly",0)
    clock=pd.date_range("2026-01-01",periods=181,freq="s");stage=np.zeros(181,int);stage[60]=1
    x=np.arange(181.,dtype=float)[:,None];x[61]=np.nan
    for k in CFG["resolutions_seconds"]:
        t,y,z=aggregate(clock,stage,x,k)
        if k==60:
            assert y.tolist()==[4,0,0] and np.isnan(z[1,0])
            np.testing.assert_allclose(z[[0,2],0],[30.5,150.5])
        altered=x.copy();altered[121:]+=1000
        fit=t<=clock[120]
        for c,l,v in [aggregate(clock,stage,altered,k),aggregate(clock[:121],stage[:121],x[:121],k)]:
            match=c<=clock[120]
            np.testing.assert_array_equal(t[fit],c[match]);np.testing.assert_equal(y[fit],l[match])
            np.testing.assert_equal(z[fit],v[match])
        # The EDA rolling mean and spread use a trailing reference only.
        def rolling(v):
            q=pd.Series(v[:,0]).rolling(60,min_periods=60)
            mean=q.mean()
            return pd.concat([mean-mean.shift(60),q.std()],axis=1)
        pd.testing.assert_frame_equal(rolling(x).iloc[:121],rolling(altered).iloc[:121])
        pd.testing.assert_frame_equal(rolling(x).iloc[:121],rolling(x[:121]))
    s=table("sensor_instance_coverage")
    assert set(s.well)<=set(d[d.split.eq("train")].well) and len(SENSORS)==27
    for r in d[(d.split=="train")&(d.owned_seconds>0)].drop_duplicates("folder_class").itertuples():
        f=load(r,SENSORS);owner=f.timestamp>=r.owner_start
        values=f.loc[owner,SENSORS].to_numpy(dtype=float,na_value=np.nan)
        saved=s[s.instance==r.instance].set_index("sensor").loc[SENSORS]
        np.testing.assert_equal(np.isfinite(values).sum(0),saved.finite.to_numpy())
    # Archived totals come from the pre-existing full audit, without opening sealed files.
    old=pd.read_csv(ROOT/"outputs/tables/labels.csv")
    old=old[(old.source=="real")&(old.field=="class")]
    val=pd.to_numeric(old.value,errors="coerce")
    expected=[old.loc[val.eq(0),"observations"].sum(),old.loc[val.gt(100),"observations"].sum(),
        old.loc[val.between(1,9),"observations"].sum(),old.loc[val.isna(),"observations"].sum()]
    np.testing.assert_equal(a[STAGES].sum().to_numpy(),expected)
    print("PASS native clock and label ledger, ownership, onset and censoring, 27-channel availability, causal bins and rolling replay, split/guard isolation")
    print("PASS prior manifest and workspace preservation,",previous(),"prior file hashes checked")

if __name__=="__main__":verify()

