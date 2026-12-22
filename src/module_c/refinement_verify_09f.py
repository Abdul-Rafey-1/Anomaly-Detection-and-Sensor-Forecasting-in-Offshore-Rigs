"""Causal replay and reproduction checks for the separate Stage 9F experiment."""
import json
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .eligibility import ROOT,TABLES as OLD_TABLES,digest,population,load
from .forecast_residual_detectors import OUT as OLD,finite_paths
from .refinement_09f import CFG,CONFIG,FIGS,OUT,S5,TABLES,bank,score_span,well_ids
from .refinement_evaluation_09f import calibration_values,frames
from .verify_09d import prior_hashes


def synthetic(scales):
    rng=np.random.default_rng(CFG["seed"])
    values=1e4+rng.normal(size=(920,5)).cumsum(0)
    values[390,0]=np.nan
    values[710:,3]+=300
    b=bank()["models"]["final"]["sensors"]
    kit=scales["final"]["sensors"]
    def forecast(x):
        predicted={}
        for f in ["Naive","SES","Holt","ARIMA"]:
            names=[b[s]["arima"] if f=="ARIMA" else f for s in S5]
            predicted[f]=np.column_stack([finite_paths(x[:,j],name,b[s]["methods"][name]["params"],[1],issued=True)[1]
                                          for j,(s,name) in enumerate(zip(S5,names))])
        return predicted
    reference=(0,300)
    full=score_span(values,forecast(values),kit,reference)[0]
    assert np.isnan(full["fixed_normal"][:361]).all() and np.isfinite(full["fixed_normal"][361:]).any()
    changed=values.copy()
    changed[700:]*=1.4
    for past in [values[:700],changed]:
        result=score_span(past,forecast(past),kit,reference)[0]
        for key in full:
            np.testing.assert_allclose(result[key][:700],full[key][:700],equal_nan=True,rtol=1e-9)
    blank=score_span(values,forecast(values),kit,None)[0]
    assert np.isnan(blank["fixed_normal"]).all()
    # Constant channels and missing readings may be scored safely or remain unavailable.
    flat=np.full_like(values,120.)
    flat[:,0]=np.nan
    out=score_span(flat,forecast(flat),kit,reference)[0]
    assert all(not np.isinf(z).any() for z in out.values())
    assert np.isnan(out["S2_rmse"]).all()
    assert np.isfinite(out["floor_rmse"][-1])


def preservation():
    older=prior_hashes()
    legacy=json.loads((OLD_TABLES/"reproducibility_manifest_09d.json").read_text())
    docs={"docs/PROJECT_PLAN.md","docs/PROJECT_STATUS.md"}
    for name,h in legacy["sha256"].items():
        path=ROOT/name if name not in docs else ROOT/"config/archive_09f"/Path(name).name
        assert digest(path)==h,name
    return (*older,len(legacy["sha256"]))


def verify(check_prior=True):
    scales=json.loads((OUT/"scales.json").read_text())
    frozen=json.loads((OUT/"frozen.json").read_text())
    receipt=json.loads((OUT/"validation_receipt.json").read_text())
    assert receipt["frozen_sha256"]==digest(OUT/"frozen.json")
    assert frozen["scales_sha256"]==digest(OUT/"scales.json")
    assert frozen["stage9d_settings_sha256"]==digest(OLD/"selected_detector.json")
    synthetic(scales)
    settings=bank()
    for well,fold in settings["folds"].items():
        assert set(scales[fold]["fit_wells"])==set(settings["models"][fold]["fit_wells"])
        assert well not in scales[fold]["fit_wells"]
    assert set(scales["final"]["fit_wells"])==set(well_ids("train"))
    p=population()
    for r in p[p.split.eq("test")].drop_duplicates("well").itertuples():
        try:
            load(r)
        except ValueError:
            continue
        raise AssertionError("Reserved guard failed")
    for split,n in [("train",29),("validation",5)]:
        files=list((OUT/split).glob("*.parquet"))
        assert len(files)==n and set(x.stem for x in files)==set(well_ids(split))
        for f in files:
            assert pq.ParquetFile(f).metadata.num_rows==pq.ParquetFile(OLD/split/f"{f.stem}_scores.parquet").metadata.num_rows
    primary=frozen["primary"]
    for method in list(dict.fromkeys([primary,"floor_max","iqr_max","fixed_normal","single_P-JUS-CKGL"])):
        setting=frozen["settings"][method]
        if setting["threshold"] is not None:
            v=np.concatenate([calibration_values(d,method) for _,d in frames("train",[method,"normal_age"])])
            assert setting["threshold"]==np.quantile(v,setting["quantile"],method="higher")
    m=pd.read_csv(TABLES/"matched_comparison.csv")
    for _,g in m.groupby(["split","comparison"]):
        assert g[["normal_hours","abnormal_hours","monitored_events"]].nunique().eq(1).all()
    events=pd.read_csv(TABLES/"event_evaluation.csv")
    assert events.loc[events.onset_status.ne("observable"),"delay_seconds"].isna().all()
    full=pd.read_csv(TABLES/"metrics.csv")
    legacy=full[full.method.eq("stage9d")].set_index("split")
    old=pd.read_csv(OLD_TABLES/"forecast_residual_metrics.csv").query("method=='Naive_instant'").set_index("split")
    checks=["ap","roc_auc","tp","fp","tn","fn","detected_events","false_episodes","normal_hours","abnormal_hours"]
    np.testing.assert_allclose(legacy.loc[old.index,checks],old[checks])
    print("PASS future perturbation, truncated replay, commissioning bounds, missing values and split isolation")
    print("PASS threshold reconstruction, frozen validation receipt, matched exposure and exact 9D metric replay")
    if check_prior:
        print("PASS earlier fingerprints",preservation())


def manifest():
    prior=preservation()
    artifacts=[CONFIG,ROOT/"docs/PROJECT_PLAN.md",ROOT/"docs/PROJECT_STATUS.md",
               ROOT/"docs/PHASE_09F_REPORT.md",ROOT/"notebooks/09F_anomaly_detection_refinement.ipynb"]
    artifacts += list((ROOT/"src/module_c").glob("refinement*09f.py"))
    artifacts += list((ROOT/"config/archive_09f").glob("*"))
    artifacts += list(FIGS.glob("*.png"))+list(TABLES.glob("*.csv"))+list(OUT.rglob("*.parquet"))+list(OUT.glob("*.json"))
    result=dict(stage="9F",config=CFG,previous_fingerprints=prior,tests_sealed=6,python=platform.python_version(),
                package_versions={p:version(p) for p in ["numpy","pandas","scipy","pyarrow","statsmodels","scikit-learn","matplotlib"]},
                sha256={p.relative_to(ROOT).as_posix():digest(p) for p in artifacts})
    (TABLES/"reproducibility_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Recorded",len(result["sha256"]),"Stage 9F fingerprints")


if __name__=="__main__":
    {"verify":verify,"manifest":manifest}[sys.argv[1]]()
