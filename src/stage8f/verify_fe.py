"""Causality, training isolation, deterministic weights and frozen metric checks."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from experiments.stage_8f.inputs import ROOT,HERE,TABLES,MANIFEST,digest
from .fe_data import OUT,compute,assemble
from .normalization import inputs,MIN
from .random_forest import MODELS,PARAMS,weights,measure
from .alarm_evaluation import alarms
from .calibration import threshold

def verify():
    bins,grid=inputs()
    f=bins[bins.instance==bins.instance.iloc[0]].iloc[:180]
    g=grid[(grid.instance==f.instance.iloc[0])&(grid.origin<=f.origin.iloc[-1])].iloc[:120]
    end=g.origin.iloc[-10]
    original=compute(f,g)
    changed=f.copy();changed.loc[changed.origin>end,["P-TPT","T-TPT"]]*=1.1
    selected=g.origin<=end
    for other in [changed,f[f.origin<=end]]:
        replay=compute(other,g[selected])
        pd.testing.assert_frame_equal(original[selected].reset_index(drop=True),replay.reset_index(drop=True),
                                      check_exact=False,atol=1e-10,rtol=1e-10)
    assert (original.origin<=f.origin.max()).all()
    from .verify_fc import perturb
    perturb()
    roster=pd.read_csv(TABLES/"stage8f_outer_folds.csv")
    assert roster.well.nunique()==28 and roster.well.is_unique
    reserved=pd.read_csv(MANIFEST).query("split=='test'").well
    assert set(roster.well).isdisjoint(reserved)
    d=pd.read_parquet(OUT/"training_features.parquet")
    monitoring=pd.read_parquet(OUT/"monitoring_features.parquet")
    expected=grid.set_index(["instance","origin"]).target
    for frame in [d,monitoring]:
        keys=pd.MultiIndex.from_frame(frame[["instance","origin"]])
        np.testing.assert_equal(frame.target.to_numpy(),expected.reindex(keys).to_numpy())
    assert set(d.well)<=set(roster.well) and set(monitoring.well)<=set(roster.well)
    phases=pd.read_csv(TABLES/"calibration_periods.csv",parse_dates=["restart","calibration_end"]).set_index("well")
    for well,q in monitoring.groupby("well"):
        eval=q[q.phase=="evaluation"]
        assert (eval.origin>=phases.loc[well,"restart"]+90*MIN).all()
    bundles=sorted(MODELS.glob("*.joblib"))
    for path in bundles:
        b=joblib.load(path);well=b["excluded_well"]
        assert well not in b["training_wells"] and set(b["training_wells"]).isdisjoint(reserved)
        variant=path.stem.split("_")[-1]
        x,ok,recipe=assemble(d,[well],variant)
        assert x.columns.tolist()==b["features"] and recipe.to_dict()==b["forecasters"]
        assert all(b["model"].get_params()[key]==value for key,value in PARAMS.items())
    b=joblib.load(bundles[0]);well=b["excluded_well"];variant=bundles[0].stem.split("_")[-1]
    x,ok,_=assemble(d,[well],variant)
    _,shared,_=assemble(d,[well],"RF-B")
    ids=np.flatnonzero(ok&shared&d.well.ne(well))
    rng=np.random.default_rng(42);use=(d.target.iloc[ids].to_numpy()==1)|(rng.random(len(ids))<.05)
    ids=ids[use];sample=d.iloc[ids];w=weights(sample)
    for c in [0,1]:np.testing.assert_allclose(w[sample.target.to_numpy()==c].sum(),len(sample)/2)
    p=sample.assign(weight=w)
    masses=p[p.target==1].groupby(["well","instance"]).weight.sum()
    eventcounts=p[p.target==1].groupby("well").instance.nunique()
    normalized=masses*eventcounts.reindex(masses.index.get_level_values(0)).to_numpy()
    np.testing.assert_allclose(normalized,normalized.iloc[0])
    repeated=RandomForestClassifier(**PARAMS).fit(x.iloc[ids],sample.target,sample_weight=w)
    np.testing.assert_equal(repeated.feature_importances_,b["model"].feature_importances_)
    probe=x.iloc[ids[:100]]
    np.testing.assert_equal(repeated.predict_proba(probe),b["model"].predict_proba(probe))
    predictions=pd.read_parquet(OUT/"predictions.parquet")
    distribution=pd.read_csv(TABLES/"random_forest_training_distribution.csv")
    for _,q in distribution.groupby(["well","target"]):
        assert q.sampled_origins.nunique()==1 and q.original_origins.nunique()==1
    scores=pd.read_parquet(OUT/"scores.parquet")
    assert not predictions.duplicated(["method","well","instance","origin","budget"]).any()
    results=pd.read_csv(TABLES/"random_forest_metrics.csv").set_index("method")
    for (method,well,budget),q in predictions.groupby(["method","well","budget"]):
        cal=scores[(scores.method==method)&(scores.well==well)&scores.phase.eq("calibration")]
        t=threshold(cal,cal.score.to_numpy(),budget,1,1)
        assert q.threshold.eq(t["threshold"]).all()
        flag,start=alarms(q,q.score.to_numpy(),t["threshold"],1,1)
        np.testing.assert_equal(flag,q.flag);np.testing.assert_equal(start,q.start)
    for method,q in predictions[predictions.budget==.25].groupby("method"):
        r,_=measure(q)
        for key in ["ap","hits","events","false_per_hour","normal_hours"]:
            np.testing.assert_allclose(r[key],results.loc[method,key],rtol=1e-9,equal_nan=True)
    frozen=pd.read_parquet(ROOT/"data/interim/stage_8f/8fd/predictions.parquet",filters=[("budget","=",.25)])
    combined=pd.concat([predictions[predictions.budget==.25],frozen],ignore_index=True)
    counts=combined.groupby(["instance","origin"]).method.nunique()
    common=counts[counts==combined.method.nunique()].index
    reference=pd.read_csv(TABLES/"preliminary_model_baseline_comparison.csv").query("scope=='shared'").set_index("method")
    for method,q in combined.groupby("method"):
        g=q.set_index(["instance","origin"]).loc[common].reset_index()
        row,_=measure(g)
        for key in ["events","hits","normal_hours","ap"]:
            np.testing.assert_allclose(row[key],reference.loc[method,key],rtol=1e-9,equal_nan=True)
    old=json.loads((HERE/"archive_8fd/reproducibility_manifest.json").read_text())
    for name,h in old["sha256"].items():
        path=ROOT/name
        if path in [HERE/"config.yaml",ROOT/"docs/PROJECT_STATUS.md"]:path=HERE/"archive_8fd"/path.name
        assert digest(path)==h,name
    print("Verified causality, phase isolation, weights, deterministic refit, all frozen thresholds, metrics and prior artifacts")
if __name__=="__main__":verify()

