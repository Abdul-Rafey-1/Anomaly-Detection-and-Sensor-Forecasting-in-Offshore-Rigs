"""Consolidate existing descriptive evidence and cross-stage context without fitting."""
import pandas as pd
import numpy as np
from experiments.stage_8f.inputs import TABLES,save

def run():
    from experiments.stage_8f.inputs import FILES
    final=pd.read_csv(TABLES/"final_class_performance.csv")
    cal=pd.read_csv(TABLES/"calibration_periods.csv").set_index("well").status
    failed=FILES[FILES.onset_time.notna() & FILES.well.map(cal).ne("ok")].groupby("folder_class").size()
    final["events_on_uncalibratable_wells"]=final.folder.map(failed).fillna(0).astype(int)
    availability=pd.read_csv(TABLES/"sensor_completeness.csv").query("configuration=='main' and stride_min==1")
    availability=availability.pivot(index="folder",columns="sensor",values="positive_complete_fraction")
    for sensor in availability.columns:
        final[sensor+"_positive_input_complete_fraction"]=final.folder.map(availability[sensor])
    save("final_class_performance",final)
    welltable=pd.read_csv(TABLES/"final_well_performance.csv")
    periods=pd.read_csv(TABLES/"calibration_periods.csv").set_index("well")
    welltable["calibration_status"]=welltable.well.map(periods.status)
    welltable["calibration_hours"]=welltable.well.map(periods.calibration_hours)
    save("final_well_performance",welltable)
    from .final_evaluation import read_predictions,assess
    events=[]
    for method,g in read_predictions().groupby("method"):
        _,e=assess(g)
        events.append(e.assign(method=method))
    events=pd.concat(events,ignore_index=True)
    save("final_event_evaluation",events)
    for name in ["final_class_performance","final_well_performance"]:
        d=pd.read_csv(TABLES/(name+".csv"))
        group="folder" if "class" in name else "well"
        leads=events[events.hit].groupby(["method",group]).lead_s.quantile([0,.25,.5,.75,1]).unstack()
        for q,label in [(0,"min"),(.25,"q1"),(.5,"median"),(.75,"q3"),(1,"max")]:
            d=d.drop(columns=[label+"_successful_lead_s"],errors="ignore")
            values=leads[q].rename(label+"_successful_lead_s").reset_index()
            d=d.merge(values,on=["method",group],how="left")
        save(name,d)
    evidence=[
      (1,"insufficient evidence","pressure variability","One of two training wells changed late; the other was flat",
       "Excluded from gradual-mechanism experiment; Stage 8D one-minute hit 1/2 is sparse"),
      (2,"weak or inconsistent","T-TPT slope","Short-horizon negative slopes weakened with longer history; class-2 hits concentrated on WELL-00011",
       "Excluded to focus the approved gradual scope; longer precursor evidence was inconsistent"),
      (3,"insufficient evidence","unavailable","No confirmed-normal lead-in before first abnormal label","Eligibility-based exclusion retained"),
      (4,"insufficient evidence","unavailable","No confirmed-normal lead-in before first abnormal label","Eligibility-based exclusion retained"),
      (5,"insufficient evidence","mixed sensors","Six Stage 8D training events on one well; no grouped S5 RF warnings",
       "Excluded gradual scope; no replicated 15-minute precursor evidence"),
      (6,"insufficient evidence","P-TPT, T-TPT","Two development wells originally; one matched residual event; opposite SD changes",
       "No calibrated alarm evaluation; quick restriction is not necessarily slowly developing"),
      (7,"weak or inconsistent","T-TPT, P-MON-CKP, P-ANULAR","Temperature slope/recent contrast/SD increased on four supported wells; choke pressure SD decreased on five; EWMA 1 warning overall",
       "Zup warnings concentrated on two wells; residual class-average SD often decreased"),
      (8,"consistent and promising","T-TPT variability","Temperature and residual SD increased on four supported wells across seven paired events",
       "Promising narrow descriptive signal only; bias mixed and alarm performance unreliable"),
      (9,"weak or inconsistent","P-JUS-CKGL, P-MON-CKP","Gas-lift pressure SD increased and choke pressure SD decreased on four supported wells across six paired events",
       "No calibrated evaluation; residual SD often decreased and changes can represent operations")]
    e=pd.DataFrame(evidence,columns=["folder","evidence_classification","sensors","findings","limitations_and_scope"])
    e["interpretation"]="Exploratory evidence of a particular measurement change, not operational forecasting"
    save("precursor_evidence_summary",e)
    hypotheses=[
     (1,"Longer histories capture more useful gradual precursors","inconclusive","No isolated controlled history-length comparison at 15 minutes; some slower variation exists but warnings remain weak"),
     (2,"Restricting mechanisms improves precursor consistency","inconclusive","Scope, sampling, lead and calibration all changed; class-8 variability replicated descriptively but several classes lack evaluated coverage"),
     (3,"Per-well normalization reduces operating-level differences","supported","Matched normal rank separation decreased for all S5 sensors in 8F-B; does not establish predictive benefit"),
     (4,"Per-well calibration improves alarm transfer","unsupported","All physical methods and forests violated at least one subsequent evaluation limit; no controlled global-vs-local superiority established"),
     (5,"Statistical baselines are competitive","partially supported","Zup warns on more shared events than any RF but fails alarm limits; no method establishes reliable deployment"),
     (6,"Forecast residuals add predictive information","unsupported","RF-B AP rises slightly but recall declines and false-alarm burden rises on controlled common training and evaluation")]
    save("hypothesis_assessment",pd.DataFrame(hypotheses,columns=["hypothesis","claim","assessment","reason"]))
    # Earlier test results are existing aggregate tables only. No test prediction file is opened.
    stages=[]
    a=pd.read_csv(TABLES.parent/"grouped_cv_results.csv")
    a=a[(a.horizon==300)&a.candidate.eq(True)]
    for r in a.itertuples():
        stages.append(dict(stage="8A",evaluation="grouped training development",method=r.model,
            events=r.events,hits=r.hits,ap=r.ap,prevalence=r.prevalence,false_per_hour=r.false_per_hour,
            sensor_seconds=1,history_seconds=r.history,horizon_seconds=300,stride_seconds=15,
            classes="0,2,7,8",threshold_policy="global frozen OOF cutoff",protocol="3 grouped training folds; separate validation",
            sensors=r.sensors,features=r.features))
    d=pd.read_csv(TABLES.parent/"stage8d_validation_metrics.csv")
    grouped=pd.read_csv(TABLES.parent/"stage8d_grouped_cv_results.csv")
    selected=set(d[(d.horizon==300)&d.research.eq(True)].trial)
    for r in grouped[grouped.trial.isin(selected)].itertuples():
        stages.append(dict(stage="8D",evaluation="grouped training development",method=r.model,
            events=r.events,hits=r.hits,ap=r.ap,prevalence=r.prevalence,false_per_hour=r.false_per_hour,
            sensor_seconds=1,history_seconds=120,horizon_seconds=300,stride_seconds=15,
            classes="0,1,2,5,6,7,8,9",threshold_policy="global OOF budget cutoff",
            protocol="3 grouped training folds on 23 wells; 79 events",sensors="S5",features="25 basic"))
    for r in d[(d.horizon==300)&d.research.eq(True)].itertuples():
        stages.append(dict(stage="8D",evaluation="existing validation development",method=r.model,
            events=r.events,hits=r.hits,ap=r.ap,prevalence=r.prevalence,false_per_hour=r.false_per_hour,
            sensor_seconds=1,history_seconds=120,horizon_seconds=300,stride_seconds=15,
            classes="0,1,2,5,6,7,8,9",threshold_policy="global OOF budget cutoff",protocol="3 grouped training folds, then 5 validation wells",
            sensors="S5",features="25 basic"))
    b=pd.read_csv(TABLES.parent/"stage8b_shared_comparison.csv")
    for r in b[(b.horizon==300)&b.scope.eq("shared")].itertuples():
        stages.append(dict(stage="8B",evaluation="previously inspected test aggregate, supplementary",method=r.model,
            events=r.eligible_events,hits=r.detected_events,ap=r.pr_auc_ap,prevalence=r.prevalence,false_per_hour=r.false_episodes_per_hour,
            sensor_seconds=1,history_seconds=60 if r.model=="RF" else 120,horizon_seconds=300,stride_seconds=15,
            classes="0,2,7,8",threshold_policy="global saved threshold",protocol="frozen test evaluation; no equivalence with 8F development",
            sensors="S2" if r.model=="RF" else "S5",features="short-context temporal"))
    f=pd.read_csv(TABLES/"shared_population_comparison.csv")
    for r in f.itertuples():
        stages.append(dict(stage="8F",evaluation="pooled development LO(W)O, shared",method=r.method,
            events=r.events,hits=r.hits,ap=r.ap,prevalence=r.prevalence,false_per_hour=r.false_per_hour,
            sensor_seconds=60,history_seconds=1800,horizon_seconds=900,stride_seconds=60,
            classes="0,6,7,8,9",threshold_policy="earlier 4h per-well; 1% flags and .25 episodes/h",
            protocol="28-well outer roster; 12 calibrated evaluation wells",sensors="S5",features="normalized temporal/residual/statistical"))
    save("previous_stage_comparison",stages)
    # Descriptive event overlap, no claim of matched forecast opportunities.
    old=pd.read_csv(TABLES.parent/"stage8d_event_evaluation.csv")
    old=old[(old.horizon==300)&old.trial.eq("300_120_broad_S5_basic_RF_well_deeper")&old.folder.isin([6,7,8,9])]
    new=pd.read_csv(TABLES/"random_forest_event_evaluation.csv")
    new=new[(new.budget==.25)&new.method.eq("RF-B")&new.monitored.eq(True)]
    overlap=old.merge(new[["instance","hit","lead_s"]],on="instance",suffixes=("_8d","_8f"))
    save("previous_stage_event_overlap",overlap)
if __name__=="__main__":run()

