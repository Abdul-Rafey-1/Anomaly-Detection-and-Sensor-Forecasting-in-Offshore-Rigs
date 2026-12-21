"""Stage 9B checks for native alignment, reference isolation and causal features."""
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .eligibility import ROOT,TABLES,population,load,digest
from .preprocessing import OUT,S5,CONTEXTS,LOCAL,clean,spans,initialization,metadata,recording,adaptive_center
from .temporal_features import CORE,window_features,evaluation_masks
from .normal_reference import fit_normal,transform
from .local_reference import commissioning_offset,local_masks,apply_registry

def preserve():
    old=json.loads((ROOT/"config/archive_09a/reproducibility_manifest.json").read_text())
    for name,h in old["sha256"].items():
        p=ROOT/name
        if name in ["config/phase_09.yaml","docs/PROJECT_STATUS.md"]:
            p=ROOT/"config/archive_09a"/p.name
        assert digest(p)==h,name
    here=ROOT/"experiments/stage_8f";checked=set()
    for f in [here/"reproducibility_manifest.json",*here.glob("archive_*/reproducibility_manifest.json")]:
        for name,h in json.loads(f.read_text())["sha256"].items():
            if name.endswith(("PROJECT_STATUS.md","PHASE_08F_REPORT.md","stage_8f/config.yaml")):continue
            if (name,h) not in checked:
                assert digest(ROOT/name)==h,name
                checked.add((name,h))
    return len(old["sha256"]),len(checked)

def synthetic():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(900,5))+np.arange(900.)[:,None]/1000
    x[:,2]=5;x[450,1]=np.inf;x=clean(x)
    assert np.isnan(x[450,1])
    for w in CONTEXTS:
        f,m=window_features(x,w,True)
        altered=x.copy();altered[650:]+=500
        for other in [altered,x[:650]]:
            v,b=window_features(other,w,True)
            pd.testing.assert_frame_equal(f.iloc[:650],v.iloc[:650],rtol=1e-6,atol=1e-6)
            pd.testing.assert_frame_equal(m.iloc[:650],b.iloc[:650])
        n=550;z=x[n-w:n+1,0]
        np.testing.assert_allclose(f.loc[n,"P-TPT_slope"],np.polyfit(np.arange(len(z)),z,1)[0],rtol=1e-5)
        np.testing.assert_allclose(f.loc[n,"P-TPT_sd"],z.std(ddof=1),rtol=1e-6)
        np.testing.assert_allclose(f.loc[n,"P-TPT_max_rate"],abs(np.diff(z)).max(),rtol=1e-6)
        assert f["P-ANULAR_sd"].iloc[-1]==0 and f["P-ANULAR_slope"].iloc[-1]==0
        assert f["T-TPT_latest"].iloc[450:451+w].isna().all()
    mu,sd=initialization(x,LOCAL)
    altered=x.copy();altered[LOCAL:]+=999
    np.testing.assert_equal(initialization(altered,LOCAL)[0],mu)
    assert np.isnan(sd[2]) and np.isnan(initialization(x,LOCAL-1)[1]).all()
    reference=adaptive_center(x[:,0])
    np.testing.assert_allclose(reference.iloc[650],x[350:650,0].mean())
    future=x.copy()
    future[650:]+=999
    pd.testing.assert_series_equal(reference.iloc[:651],adaptive_center(future[:,0]).iloc[:651])
    t=pd.date_range("2025",periods=len(x)+1,freq="s").delete(600)
    assert list(spans(t))==[(0,600),(600,900)]
    second,_=window_features(x[600:],60)
    assert second.iloc[:60][CORE].isna().all().all()
    y=np.r_[np.zeros(400,int),np.ones(300,int),np.full(200,2)]
    a=metadata(t,y,y);b=metadata(t,np.full(len(x),3),y)
    assert a.onset_observable.all() and not b.onset_observable.any()
    for frame in [a,b]:
        frame["S5_global"]=True
        frame["normal_fit"]=False
    assert evaluation_masks(a).inference.equals(evaluation_masks(b).inference)
    assert evaluation_masks(a).anomaly.sum()==500 and not evaluation_masks(b).anomaly.any()
    z=metadata(t,np.ones(len(t),int),y)
    assert not z.onset_observable.any() and z.onset_status.eq("left censored").all()
    cert=np.r_[np.full(70,3),np.zeros(400),np.ones(430)]
    assert commissioning_offset(cert,600)==70
    masks=local_masks(x,t,60,369,sd)
    assert not masks[:430].any() and masks[430:600].any() and not masks[600:].any()

def verify():
    synthetic()
    d=population();reserved=set(d[d.split.eq("test")].well)
    for r in d[d.split.eq("test")].drop_duplicates("well").itertuples():
        try:load(r)
        except ValueError:continue
        raise AssertionError("Reserved source guard failed")
    for w in CONTEXTS:
        for split in ["train","validation"]:
            source=pq.ParquetFile(OUT/f"{split}_{w}s.parquet")
            expect=d.loc[d.split.eq(split),"owned_seconds"].sum()
            assert source.metadata.num_rows==expect
            labels_seen=set();bad_windows=0
            cols=["well","target","stage","normal_fit","offset","S5_local","S5_global"]
            for batch in source.iter_batches(columns=cols,batch_size=100000):
                a=batch.to_pandas()
                assert set(a.well).isdisjoint(reserved)
                assert set(a.well)<=set(d[d.split.eq(split)].well)
                assert (a.S5_local<=a.S5_global).all()
                assert (a.loc[a.S5_local,"offset"]>=LOCAL+w).all()
                np.testing.assert_equal(a.target.to_numpy(),np.select([a.stage.eq(0),a.stage.lt(3)],[0,1],default=-1))
                assert a.loc[a.normal_fit,"target"].eq(0).all()
                if split=="validation":assert not a.normal_fit.any()
                bad_windows+=int((a.S5_global&a.target.eq(1)).sum())
                labels_seen.update(a.target.unique())
            assert bad_windows>0 and labels_seen=={-1,0,1}
        c=pd.read_parquet(OUT/f"normal_candidates_{w}s.parquet")
        assert c.normal_fit.all() and c.target.eq(0).all() and c.split.eq("train").all()
        # Independently check actual sampled normal histories against native labels.
        for r in c.drop_duplicates("well").itertuples():
            info=d[d.instance==r.instance].iloc[0]
            t,_,y,_=recording(info)
            ix=t.get_loc(r.timestamp)
            assert ix>=w and (y[ix-w:ix+1]==0).all()
        q=c[c.S5_global];stats=fit_normal(q,CORE)
        saved=pd.read_parquet(OUT/f"normal_S5_{w}s.parquet")
        pd.testing.assert_frame_equal(transform(q[CORE],stats).reset_index(drop=True),saved[CORE])
        for bad in [q.assign(split="validation"),q.assign(target=1)]:
            try:fit_normal(bad,CORE)
            except ValueError:continue
            raise AssertionError("Fit guard admitted invalid reference")
    e=pd.read_csv(TABLES/"detection_delay_eligibility.csv")
    assert not e.loc[e.onset_status.ne("observable"),"delay_eligible"].any()
    assert e.loc[e.onset_status.ne("observable"),"first_available"].isna().all()
    refs=pd.read_csv(TABLES/"normal_reference_instances.csv")
    chosen=refs[refs.usable].drop_duplicates("instance").head(12)
    for ref in chosen.itertuples():
        r=d[d.instance.eq(ref.instance)].iloc[0]
        clock,x,y,_=recording(r)
        start=clock.get_loc(pd.Timestamp(ref.reference_start))
        end=clock.get_loc(pd.Timestamp(ref.reference_end))
        assert end-start+1==LOCAL and (y[start:end+1]==0).all()
        small_end=min(len(y),end+130)
        f,m=window_features(x[:small_end],60)
        values=pd.DataFrame(dict(instance=r.instance,timestamp=clock[:small_end]))
        for s in S5:values[s+"_complete"]=m[s]
        replay=apply_registry(values,60,refs)
        expected=local_masks(x[:small_end],clock[:small_end],60,end,
                             refs[refs.instance.eq(r.instance)].set_index("sensor").loc[S5,"sd"])
        np.testing.assert_equal(replay[[s+"_local" for s in S5]].to_numpy(),expected)
    metadata_counts=preserve()
    print("PASS future and truncated replay, causal features, gaps, missing and constant channels, reference isolation")
    print("PASS native rows, label-independent features, abnormal retention, normal-only fit, delay censoring and sealed wells")
    print("PASS prior artifacts",metadata_counts)

if __name__=="__main__":verify()

