"""Outer-well forests with local causal calibration and controlled feature groups."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from experiments.stage_8f.inputs import ROOT,TABLES,DATA,FILES,save
from .features import OUT,TEMP,RES,FLAGS,assemble
from ..calibration import threshold,BUDGETS
from ..alarm_evaluation import alarms,metrics

PARAMS=dict(n_estimators=64,max_depth=6,min_samples_leaf=5,max_features=.5,random_state=42,n_jobs=1)
from .eligibility import save
TABLES=TABLES/"secondary"
MODELS=ROOT/"models/stage_8f/8fg"
VARIANTS=["RF-A","RF-B","RF-C"]

def weights(d):
    y=d.target.to_numpy();w=np.ones(len(d))
    pos=d[y==1];neg=d[y==0]
    if len(pos):
        w[y==1]=1/(pos.groupby("instance").target.transform("size")*
                     pos.groupby("well").instance.transform("nunique"))
    if len(neg):w[y==0]=1/neg.groupby("well").target.transform("size")
    for c in [0,1]:
        if (y==c).any():w[y==c]*=len(d)/(2*w[y==c].sum())
    return w

def run():
    MODELS.mkdir(parents=True,exist_ok=True)
    train=pd.read_parquet(OUT/"training_features.parquet")
    monitoring=pd.read_parquet(OUT/"monitoring_features.parquet")
    folds=pd.read_csv(TABLES/"stage8f_outer_folds.csv")
    config=dict(parameters=PARAMS,negative_fraction=.05,persistence=[1,1],
        persistence_reason="predefined common rule; no model-specific tuning",
        feature_counts={"RF-A":23,"RF-B":43,"RF-C":55},
        history_min=60,horizon_min=30,reference_min=30,
        groups={"temporal":TEMP,"residual":RES,"missingness":FLAGS},
        preprocessing="native NaNs; no learned imputation, scaling or feature selection",
        training_population="common RF-B-eligible origins across all variants; identical draws and weights",
        outer_manifest="outputs/tables/stage_8f/stage8f_outer_folds.csv")
    old=json.loads((ROOT/"models/stage_8d/selection.json").read_text())
    prior=[v for v in old if v["trial"]["horizon"]==300 and v.get("role")=="research" and v["trial"]["model"]=="RF"][0]
    assert all(prior["parameters"][k]==v for k,v in PARAMS.items() if k!="n_jobs")
    (TABLES/"random_forest_configuration.json").write_text(json.dumps(config,indent=2)+"\n")
    scores=[];pred=[];thresholds=[];importance=[];distributions=[];coverage=[];permutation=[]
    for well in folds.well:
        for variant in VARIANTS:
            x,eligible,recipe=assemble(train,[well],variant)
            # Match training origins and draws across all ablations, including RF-A.
            _,shared_training,_=assemble(train,[well],"RF-B")
            fit=eligible & shared_training & train.well.ne(well)
            held=monitoring[monitoring.well==well]
            if held.empty:continue
            hx,hok,_=assemble(held,[well],variant)
            original=train[fit]
            # Reproduce the previous well/event-balanced draw on the in-fold population.
            rng=np.random.default_rng(42)
            ids=np.flatnonzero(fit)
            use=(train.target.iloc[ids].to_numpy()==1)|(rng.random(len(ids))<.05)
            ids=ids[use];sample=train.iloc[ids];w=weights(sample)
            if sample.target.nunique()<2:continue
            forest=RandomForestClassifier(**PARAMS)
            forest.fit(x.iloc[ids],sample.target,sample_weight=w)
            if well==monitoring.well.iloc[0]:
                # Training-fold diagnostic only, bounded and never used for selection.
                subset=ids[:5000]
                subset=np.unique(np.r_[subset,ids[train.target.iloc[ids].to_numpy()==1]])
                probe=x.iloc[subset].copy();labels=train.target.iloc[subset]
                baseline=average_precision_score(labels,forest.predict_proba(probe)[:,1])
                for group in ["temporal","residual","missingness"]:
                    cols=[c for c in probe if ("residual" if c.startswith("res_") else "temporal" if c in TEMP else "missingness")==group]
                    if not cols:continue
                    perturbed=probe.copy()
                    order=np.random.default_rng(42).permutation(len(probe))
                    perturbed[cols]=probe[cols].to_numpy()[order]
                    value=average_precision_score(labels,forest.predict_proba(perturbed)[:,1])
                    permutation.append(dict(excluded_well=well,variant=variant,group=group,
                        training_rows=len(probe),training_ap=baseline,permuted_ap=value,ap_drop=baseline-value))
            bundle=dict(model=forest,features=x.columns.tolist(),training_wells=sorted(sample.well.unique()),
                excluded_well=well,forecasters=recipe.to_dict(),parameters=PARAMS)
            joblib.dump(bundle,MODELS/f"{well}_{variant}.joblib",compress=3)
            original_classes=sorted(original.loc[original.target==1,"folder"].unique().tolist())
            for c in [0,1]:
                distributions.append(dict(well=well,variant=variant,target=c,
                    original_origins=int(original.target.eq(c).sum()),sampled_origins=int(sample.target.eq(c).sum()),
                    weight_mass=w[sample.target.to_numpy()==c].sum(),training_wells=sample.well.nunique(),
                    positive_classes=str(original_classes),absent_classes=str(sorted(set([6,7,8,9])-set(original_classes)))))
            for col,value in zip(x.columns,forest.feature_importances_):
                group="residual" if col.startswith("res_") else "temporal" if col in TEMP else "missingness"
                importance.append(dict(well=well,variant=variant,feature=col,group=group,importance=value))
            q=held[hok].copy();px=hx[hok]
            q["score"]=forest.predict_proba(px)[:,list(forest.classes_).index(1)]
            q["method"]=variant
            keep=["instance","well","folder","origin","onset","target","normal_seconds","phase","score","method"]
            scores.append(q[keep])
            cal=q[q.phase=="calibration"];ev=q[q.phase=="evaluation"]
            coverage.append(dict(well=well,method=variant,calibration_origins=len(cal),
                calibration_hours=cal.normal_seconds.sum()/3600,evaluation_origins=len(ev),
                monitored_events=ev[ev.target==1].instance.nunique(),
                normal_hours=ev.normal_seconds.sum()/3600,
                status="ok" if cal.normal_seconds.sum()>=14400 and len(ev) else "insufficient feature-complete calibration or evaluation"))
            if cal.normal_seconds.sum()<14400 or ev.empty:continue
            for budget in BUDGETS:
                cut=threshold(cal,cal.score.to_numpy(),budget,1,1)
                thresholds.append(dict(well=well,method=variant,budget=budget,**cut))
                flag,start=alarms(ev,ev.score.to_numpy(),cut["threshold"],1,1)
                p=ev[keep].copy();p["flag"]=flag;p["start"]=start;p["threshold"]=cut["threshold"];p["budget"]=budget
                pred.append(p)
            print(well,variant,"fit",len(ids),"evaluate",len(ev),flush=True)
    s=pd.concat(scores,ignore_index=True);p=pd.concat(pred,ignore_index=True)
    s.to_parquet(OUT/"forest_scores.parquet",index=False,compression="zstd")
    p.to_parquet(OUT/"forest_predictions.parquet",index=False,compression="zstd")
    save("random_forest_thresholds",thresholds);save("random_forest_feature_importance",importance)
    save("random_forest_training_distribution",distributions)
    full=folds[["well"]].merge(pd.DataFrame({"method":VARIANTS}),how="cross")
    cov=full.merge(pd.DataFrame(coverage),on=["well","method"],how="left")
    cov["status"]=cov.status.fillna("no approved Stage 8F-D calibration period")
    save("random_forest_coverage",cov)
    save("random_forest_group_permutation",permutation)
    summarize(p)
    compare(p)

def measure(q,total=58):
    r,e=metrics(q,q.score.to_numpy(),q.flag.to_numpy(),q.start.to_numpy(),total)
    leads=pd.Series([a["lead_s"] for a in e if a["hit"]],dtype=float)
    for key,value in leads.quantile([0,.25,.5,.75,1]).items():
        r[{0:"min_lead_s",.25:"q1_lead_s",.5:"median_lead_s",.75:"q3_lead_s",1:"max_lead_s"}[key]]=value
    r.update(eligible_events=total,missed_events=r["events"]-r["hits"],uncovered_events=total-r["events"])
    r["budget_violation"]=r["false_per_hour"]>.25 or r["normal_flag_fraction"]>.01
    return r,e

def summarize(p):
    rows=[];events=[];bywell=[];byclass=[]
    for (budget,method),q in p.groupby(["budget","method"]):
        r,e=measure(q);rows.append(dict(method=method,budget=budget,**r))
        population=FILES[FILES.onset_time.notna()][["instance","well","folder_class"]].rename(columns={"folder_class":"folder"})
        detail=population.merge(pd.DataFrame(e),how="left",on=["instance","well","folder"])
        detail["monitored"]=detail.hit.notna();detail["hit"]=detail.hit.fillna(False)
        events.append(detail.assign(method=method,budget=budget))
        for well,g in q.groupby("well"):
            total=int(population.well.eq(well).sum());r,_=measure(g,total)
            bywell.append(dict(well=well,method=method,budget=budget,**r))
        for c in [6,7,8,9]:
            g=q[q.folder==c];total=int(population.folder.eq(c).sum())
            if len(g):r,_=measure(g,total)
            else:r=dict(events=0,hits=0,eligible_events=total,uncovered_events=total,event_recall=np.nan)
            byclass.append(dict(folder=c,method=method,budget=budget,**r))
    a=pd.DataFrame(rows)
    save("random_forest_budget_sweep",a)
    save("random_forest_metrics",a[a.budget==.25])
    save("random_forest_event_evaluation",pd.concat(events))
    save("random_forest_class_performance",byclass);save("random_forest_well_performance",bywell)
    omission=[]
    for method,q in p[p.budget==.25].groupby("method"):
        for well in q.well.unique():
            r,_=measure(q[q.well!=well])
            omission.append(dict(method=method,omitted_well=well,**r))
    save("random_forest_omission_sensitivity",omission)
    print(a[a.budget==.25][["method","ap","prevalence","hits","events","false_per_hour"]].to_string(index=False))

def compare(p):
    rf=p[p.budget==.25]
    frozen=pd.read_parquet(OUT/"statistical_predictions.parquet",filters=[("budget","=",.25)])
    allp=pd.concat([rf,frozen],ignore_index=True)
    keys=allp.groupby(["instance","origin"]).method.nunique()
    shared=keys[keys==allp.method.nunique()].index
    rows=[]
    for method,q in allp.groupby("method"):
        g=q.set_index(["instance","origin"]).loc[shared].reset_index()
        r,_=measure(g);rows.append(dict(method=method,scope="shared",**r))
        r,_=measure(q);rows.append(dict(method=method,scope="full",**r))
    a=pd.DataFrame(rows)
    save("preliminary_model_baseline_comparison",a)
    save("random_forest_feature_ablation",a[(a.scope=="shared")&a.method.isin(VARIANTS)])

if __name__=="__main__":run()

