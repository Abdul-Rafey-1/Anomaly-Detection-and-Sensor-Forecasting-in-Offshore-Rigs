"""Independent replay, isolation and saved-result integrity checks for Stage 9D."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from .anomaly_calibration import alarm
from .anomaly_evaluation import cal_age, counts, events, ranking, well_frames
from .eligibility import CFG, CONFIG, FIGS, ROOT, TABLES, digest, load, population
from .forecast_residual_detectors import METHODS, OUT, fit_one, finite_paths, holt, module_a, robust
from .residual_scoring import segment
from . import verify_09b


def synthetic():
    rng=np.random.default_rng(CFG["seed"])
    x=2+np.cumsum(rng.normal(size=900))
    np.testing.assert_allclose(holt(x,.83,.27),module_a.holt_states(x,.83,.27),atol=1e-10)
    assert robust([0.,np.nan,0.],.001)==[0.,.001,2,True]
    for method in METHODS:
        fit=fit_one(x[:300],method)
        h=[1,5,30]
        baseline=finite_paths(x,method,fit,h,issued=True)
        altered=x.copy()
        altered[650:]+=500
        perturbed=finite_paths(altered,method,fit,h,issued=True)
        truncated=finite_paths(x[:650],method,fit,h,issued=True)
        for horizon in h:
            np.testing.assert_array_equal(baseline[horizon][:650],truncated[horizon])
            np.testing.assert_array_equal(baseline[horizon][:650+horizon],perturbed[horizon][:650+horizon])
            expected=module_a.forecast_path(x[:560],"ARIMA" if method.startswith("ARIMA") else method,fit,horizon)[-1]
            np.testing.assert_allclose(baseline[horizon][559+horizon],expected,atol=1e-8)
        gap=x.copy();gap[400]=np.nan
        p=finite_paths(gap,method,fit,[1],issued=True)[1]
        assert np.isfinite(p[400]) and np.isnan(p[401:461]).all()
    assert alarm(np.array([1.,1.,1.,1.]),0,(3,5),np.array([True,False,False,False]))[0].sum()==0
    score=np.array([0.,1,1,0,1,1,np.nan,1,1,1,1,1])
    reset=np.array([True]+[False]*10+[True])
    active, starts=alarm(score,.5,(3,5),reset)
    np.testing.assert_array_equal(np.flatnonzero(active),[4,5])
    np.testing.assert_array_equal(np.flatnonzero(starts),[4])
    stage=np.array([0,0,0,0,1,2,3,2,2,2,2,2])
    c=counts(stage,np.isfinite(score),active,starts)
    assert c["tn"]==4 and c["fp"]==0 and c["tp"]==2 and c["false_episodes"]==0
    clock=pd.date_range("2015",periods=len(score),freq="s")
    frame=pd.DataFrame(dict(stage=stage,timestamp=clock,instance="r"))
    inv=pd.DataFrame(dict(instance=["r"],transient=[1],developed=[6],folder=[7],
                      onset=[clock[4]],onset_status=["observable"])).set_index("instance")
    result=events(frame,np.isfinite(score),active,starts,inv,"well")[0]
    assert result["delay_seconds"]==0 and not result["already_active_at_onset"]
    early=active.copy(); early[3]=True
    onset_start=starts.copy();onset_start[3]=True;onset_start[4]=False
    r=events(frame,np.isfinite(score),early,onset_start,inv,"well")[0]
    assert r["already_active_at_onset"] and np.isnan(r["delay_seconds"])
    inv["onset_status"]="left censored"
    result=events(frame,np.isfinite(score),active,starts,inv,"well")[0]
    assert not result["delay_eligible"] and np.isnan(result["delay_seconds"])
    y=rng.random(300)>.75
    z=rng.integers(0,10,len(y))
    np.testing.assert_allclose(list(ranking(z,y).values()),
                              [average_precision_score(y,z),roc_auc_score(y,z)])


def prior_hashes():
    archive=ROOT/"config/archive_09d"
    def preserved_digest(path):
        if path==ROOT/"docs/PROJECT_PLAN.md":
            return digest(archive/path.name)
        return digest(path)
    with patch.object(verify_09b,"digest",preserved_digest):
        a,b=verify_09b.preserve()
    prior=json.loads((TABLES/"reproducibility_manifest_09b.json").read_text())["sha256"]
    amended={"config/phase_09.yaml","docs/PROJECT_STATUS.md"}
    for name,h in prior.items():
        path=archive/Path(name).name if name in amended else ROOT/name
        assert digest(path)==h,name
    return a,b,len(prior)


def verify(check_hashes=True):
    synthetic()
    p=population()
    settings=json.loads((OUT/"forecasters.json").read_text())
    thresholds=json.loads((OUT/"selected_detector.json").read_text())
    receipt=json.loads((OUT/"validation_inputs.json").read_text())
    assert all(digest(OUT/name)==h for name,h in receipt.items())
    assert thresholds["training_only"]
    assert set(settings["folds"])==set(p.loc[p.split=="train","well"])
    for well,fold in settings["folds"].items():
        assert well not in settings["models"][fold]["fit_wells"]
    assert set(settings["models"]["final"]["fit_wells"])==set(settings["folds"])
    primary=thresholds["primary"]
    chosen=thresholds["settings"][primary]
    training_scores=[]
    for _,frame in well_frames("train",[primary,"stage","normal_age"]):
        valid=frame.stage.eq(0)&frame.normal_age.ge(cal_age(primary))&frame[primary].notna()
        training_scores.append(frame.loc[valid,primary].to_numpy())
    expected_threshold=np.quantile(np.concatenate(training_scores),chosen["quantile"],method="higher")
    assert expected_threshold==chosen["threshold"]
    for r in p[p.split=="test"].drop_duplicates("well").itertuples():
        try:
            load(r)
        except ValueError:
            continue
        raise AssertionError("Sealed well read guard failed")
    for split in ["train","validation"]:
        expected=p[p.split==split].groupby("well").owned_seconds.sum().to_dict()
        paths=list((OUT/split).glob("*_scores.parquet"))
        assert {f.name.split("_")[0] for f in paths}==set(expected)
        for path in paths:
            well=path.name.split("_")[0]
            counterpart=path.with_name(path.name.replace("_scores","_forecasts"))
            first=pq.ParquetFile(path)
            forecast=pq.ParquetFile(counterpart)
            assert first.metadata.num_rows==forecast.metadata.num_rows==expected[well]
            g=forecast.read_row_group(0,columns=["timestamp","origin_1s","origin_5s","origin_30s"]).to_pandas()
            for h in [1,5,30]:
                assert ((g.timestamp-g[f"origin_{h}s"]).dt.total_seconds()==h).all()
    table=pd.read_csv(TABLES/"residual_detector_event_evaluation.csv")
    assert table.groupby(["split","method"]).instance.nunique().groupby(level=0).min().to_dict()=={
        "train":319,"validation":95}
    assert table.loc[table.onset_status.ne("observable"),"delay_seconds"].isna().all()
    assert (table.delay_seconds.dropna()>=0).all()
    metrics=pd.read_csv(TABLES/"forecast_residual_metrics.csv")
    np.testing.assert_allclose(metrics.normal_hours,(metrics.tn+metrics.fp)/3600)
    np.testing.assert_allclose(metrics.false_per_hour,metrics.false_episodes/metrics.normal_hours)
    # Scoring function has no operational label input. Replay end-to-end under a frozen kit.
    rng=np.random.default_rng(42)
    x=20+rng.normal(size=(900,5)).cumsum(0)
    x[350:354,2]=np.nan
    kit=settings["models"]["final"]["sensors"]
    full,*_=segment(x,kit,(0,300,len(x)))
    replay,*_=segment(x[:700],kit,(0,300,700))
    for k,v in full.items():
        np.testing.assert_allclose(v[:700],replay[k],equal_nan=True,rtol=1e-9)
    assert not np.isfinite(full["Naive_local"][:361]).any()
    constant,*_=segment(np.full_like(x,100.),kit,(0,300,len(x)))
    assert all(not np.isinf(v).any() for v in constant.values())
    print("PASS future perturbation, cutoff replay, issuance/target alignment and local isolation")
    print("PASS gaps, episode counting, exposure, censored delay, split guards and training-only threshold replay")
    if check_hashes:
        print("PASS prior hashes across 9A, earlier experiments and 9B",prior_hashes())


def manifest():
    prior=prior_hashes()
    files=[CONFIG,ROOT/"docs/PROJECT_PLAN.md",ROOT/"docs/PROJECT_STATUS.md",ROOT/"docs/PHASE_09D_REPORT.md",
           ROOT/"notebooks/09D_forecast_residual_anomaly_detection.ipynb",*OUT.rglob("*.json"),
           *OUT.rglob("*.parquet"),*(FIGS/"9d").glob("*.png"),*(ROOT/"config/archive_09d").glob("*")]
    names=["forecast_residual_detectors","residual_scoring","anomaly_evaluation","anomaly_calibration","verify_09d","figures_09d"]
    files.extend(ROOT/"src/module_c"/(name+".py") for name in names)
    prev=json.loads((TABLES/"reproducibility_manifest_09b.json").read_text())["sha256"]
    files.extend(p for p in TABLES.glob("*.csv") if p.relative_to(ROOT).as_posix() not in prev
                 and (p.name.startswith("residual_") or p.name in ["forecaster_comparison.csv","forecast_residual_metrics.csv"]))
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    doc=dict(stage="9D",seed=CFG["seed"],settings=CFG["stage_09d"],verified_prior_hashes=prior,
             reserved_files_opened=0,python=platform.python_version(),
             packages={p:version(p) for p in ["numpy","pandas","scipy","scikit-learn","statsmodels","pyarrow","matplotlib"]},
             sha256=hashes)
    (TABLES/"reproducibility_manifest_09d.json").write_text(json.dumps(doc,indent=2))
    print("Hashed",len(hashes),"Stage 9D inputs and artifacts")


if __name__=="__main__":
    import sys
    {"verify":verify,"manifest":manifest}[sys.argv[1]]()

