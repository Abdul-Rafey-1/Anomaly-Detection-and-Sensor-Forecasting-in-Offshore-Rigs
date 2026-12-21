"""Causality, frozen main artifacts and secondary population verification."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from experiments.stage_8f.inputs import ROOT,HERE,TABLES,DATA,SENSORS,FILES,MANIFEST,digest
from ..normalization import MIN
from ..calibration import threshold
from ..alarm_evaluation import alarms,metrics
from ..cluster_bootstrap import draws,evaluate,METRICS
from .features import compute,assemble
from .eligibility import OUT,T

def verify():
    clock=pd.date_range("2020",periods=210,freq="min")
    b=pd.DataFrame(dict(origin=clock,instance="a",well="w"))
    for j,s in enumerate(SENSORS):
        b[s]=100+j+np.arange(210)*.02+np.sin(np.arange(210)/(j+1))
        b[s+"_missing_fraction"]=0.
    g=pd.DataFrame(dict(origin=clock[119:180],instance="a",well="w",target=0))
    a=compute(b,g)
    changed=b.copy();changed.loc[171:,SENSORS]+=500
    for other in [changed,b.iloc[:171]]:
        replay=compute(other,g[g.origin<=clock[170]])
        pd.testing.assert_frame_equal(a[a.origin<=clock[170]].reset_index(drop=True),replay.reset_index(drop=True),
                                      check_exact=False,atol=1e-10,rtol=1e-10)
    row=a.iloc[-1];i=179
    for s in SENSORS:
        x=b[s].to_numpy();reference=x[i-89:i-59]
        z=(x[i-59:i+1]-reference.mean())/reference.std(ddof=1)
        np.testing.assert_allclose(row[s+"_mean"],z.mean())
        np.testing.assert_allclose(row[s+"_slope"],np.polyfit(np.arange(60),z,1)[0],atol=1e-10)
        np.testing.assert_allclose(row[s+"_recent"],z[-5:].mean()-z.mean())
        np.testing.assert_allclose(row["Naive__"+s+"_sum"],60*row["Naive__"+s+"_bias"])
    constant=b.copy();constant["P-TPT"]=5.
    assert compute(constant,g)["P-TPT_mean"].isna().all()
    missing=b.copy();missing.loc[160,"P-TPT"]=np.nan
    assert compute(missing,g).loc[compute(missing,g).origin>=clock[160],"P-TPT_mean"].isna().all()
    # Original strict native resampling boundaries.
    from experiments.stage_8f.inputs import bins
    t=pd.date_range("2020",periods=181,freq="s")
    x=np.tile(np.arange(181)[:,None],(1,5)).astype(float)
    sampled=bins(t,np.ones(181,bool),x)
    np.testing.assert_allclose(sampled[SENSORS[0]],[np.mean(x[1:61]),np.mean(x[61:121]),np.mean(x[121:181])])
    later=x.copy();later[121:]+=500
    pd.testing.assert_frame_equal(sampled.iloc[:2],bins(t,np.ones(181,bool),later).iloc[:2])
    pd.testing.assert_frame_equal(sampled.iloc[:2],bins(t[:121],np.ones(121,bool),x[:121]))
    roster=pd.read_csv(TABLES/"stage8f_outer_folds.csv")
    pd.testing.assert_frame_equal(roster,pd.read_csv(T/"stage8f_outer_folds.csv"))
    reserved=pd.read_csv(MANIFEST).query("split=='test'").well
    train=pd.read_parquet(OUT/"training_features.parquet")
    mon=pd.read_parquet(OUT/"monitoring_features.parquet")
    assert set(train.well).isdisjoint(reserved) and set(mon.well).isdisjoint(reserved)
    raw=pd.read_parquet(OUT/"eligibility.parquet")
    onset=FILES.set_index("instance").onset_time.reindex(raw.instance)
    lead=(onset.to_numpy()-raw.origin.to_numpy())/np.timedelta64(1,"s")
    assert np.array_equal(raw.target.to_numpy()==1,(lead>0)&(lead<=1800))
    assert not raw.duplicated(["well","origin"]).any() and raw.normal_seconds.between(0,60).all()
    previous=pd.read_csv(TABLES/"event_eligibility_audit.csv")
    expected=previous[(previous.configuration=="secondary")&(previous.stride_min==1)]
    actual=pd.read_csv(T/"event_eligibility.csv")
    actual=actual[actual.instance.isin(expected.instance)]
    for key in ["positives","negatives","exact_native","exact_grid","eligible"]:
        np.testing.assert_equal(expected.sort_values("instance")[key].to_numpy(),actual.sort_values("instance")[key].to_numpy())
    periods=pd.read_csv(T/"calibration_periods.csv",parse_dates=["restart"]).set_index("well")
    for w,q in mon.groupby("well"):
        assert (q[q.phase=="evaluation"].origin>=periods.loc[w,"restart"]+120*MIN).all()
        cal=q[q.phase=="calibration"]
        matured=cal.origin+30*MIN+pd.to_timedelta(cal.normal_seconds-1,unit="s")
        assert (matured<=periods.loc[w,"restart"]).all()
    scores=pd.read_parquet(OUT/"forest_scores.parquet")
    for modelpath in (ROOT/"models/stage_8f/8fg").glob("*.joblib"):
        bundle=joblib.load(modelpath);w=bundle["excluded_well"];variant=modelpath.stem.split("_")[-1]
        assert w not in bundle["training_wells"] and set(bundle["training_wells"]).isdisjoint(reserved)
        q=mon[mon.well==w];X,ok,_=assemble(q,[w],variant)
        reference=scores[(scores.well==w)&(scores.method==variant)]
        values=bundle["model"].predict_proba(X[ok])[:,1]
        np.testing.assert_allclose(values,reference.score,atol=0,rtol=0)
    preds=pd.concat([pd.read_parquet(OUT/n) for n in ["forest_predictions.parquet","statistical_predictions.parquet"]],ignore_index=True)
    assert not preds.duplicated(["method","well","origin","budget"]).any()
    primary=preds[preds.budget==.25]
    detector_scores=pd.read_parquet(OUT/"detector_scores.parquet")
    forest_scores=pd.read_parquet(OUT/"forest_scores.parquet")
    for (method,w),q in primary.groupby(["method","well"]):
        assert q.threshold.nunique()==1
        if method.startswith("RF-"):
            cal=forest_scores[(forest_scores.well==w)&forest_scores.method.eq(method)&forest_scores.phase.eq("calibration")]
            score=cal.score.to_numpy();k,n=1,1
        else:
            cal=detector_scores[(detector_scores.well==w)&detector_scores.phase.eq("calibration")&detector_scores[method].notna()]
            score=cal[method].to_numpy()
            k,n=int(q.k.iloc[0]),int(q.n.iloc[0])
        cut=threshold(cal,score,.25,k,n)
        assert q.threshold.eq(cut["threshold"]).all()
        flags,starts=alarms(q,q.score.to_numpy(),cut["threshold"],k,n)
        np.testing.assert_equal(flags,q.flag);np.testing.assert_equal(starts,q.start)
        assert (q.origin<q.onset).fillna(True).all() if q.onset.notna().all() else True
    counts=np.load(OUT/"bootstrap_well_multiplicities.npy")
    np.testing.assert_equal(counts,draws(roster.well.tolist()))
    assert counts.shape==(2000,28) and (counts.sum(1)==28).all()
    for method in ["RF-B","Zup","Constant"]:
        q=primary[primary.method==method];_,events=metrics(q,q.score.to_numpy(),q.flag.to_numpy(),q.start.to_numpy(),58)
        es=pd.DataFrame(events)
        eligible=FILES[FILES.onset_time.notna()].groupby("well").size().reindex(roster.well,fill_value=0).to_numpy()
        identity=evaluate(q,es,roster.well.tolist(),eligible,np.ones((1,28),int))
        point,_=metrics(q,q.score.to_numpy(),q.flag.to_numpy(),q.start.to_numpy(),58)
        for key in METRICS:np.testing.assert_allclose(identity[key][0],point[key],equal_nan=True,rtol=1e-10)
        ids=q.well.map({w:i for i,w in enumerate(roster.well)}).to_numpy()
        weight=counts[0,ids]
        expected_ap=average_precision_score(q.target,q.score,sample_weight=weight)
        saved=pd.read_parquet(OUT/f"bootstrap_full_{method}.parquet")
        np.testing.assert_allclose(expected_ap,saved.ap.iloc[0],rtol=1e-10)
    old=json.loads((HERE/"archive_8ff/reproducibility_manifest.json").read_text())
    for name,h in old["sha256"].items():
        p=ROOT/name
        if p in [ROOT/"docs/PROJECT_STATUS.md",ROOT/"docs/PHASE_08F_REPORT.md"]:p=HERE/"archive_8ff"/p.name
        assert digest(p)==h,name
    print("Verified secondary causality, 60-minute arithmetic, native targets, raw eligibility reproduction, folds, model inference, calibration separation, bootstrap and main preservation")
if __name__=="__main__":verify()

