"""Freeze grouped training operating points and compare untouched Stage 9D predictions."""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .anomaly_calibration import alarm, history_age, quantile_grid
from .anomaly_evaluation import METADATA, counts, divide, event_summary, events, grouped_uncertainty, metrics, ranking, sum_counts
from .eligibility import TABLES as OLD_TABLES, digest
from .forecast_residual_detectors import OUT as OLD,WARMUP
from .refinement_09f import CFG, LEGACY, LOCAL, METHODS, OUT, PRIMARY, TABLES, W, save_json, table, well_ids


def frames(split,columns):
    for well in well_ids(split):
        yield well,pq.read_table(OUT/split/f"{well}.parquet",columns=list(dict.fromkeys(columns))).to_pandas()


def calibration_values(frame,method):
    score=frame[method].to_numpy()
    return score[(frame.normal_age.to_numpy()>=WARMUP+W+1)&np.isfinite(score)]


def inventory(split):
    return pd.read_csv(OLD_TABLES/f"residual_detector_{split}_inventory.csv",
                       parse_dates=["onset","first_labelled_abnormal"]).set_index("instance")


def compliant(row):
    return bool(row["false_per_hour"]<=CFG["max_false_episodes_per_hour"] and
                row["normal_flag_fraction"]<=CFG["max_normal_flag_fraction"])


def candidate_sweep(method):
    inv=inventory("train")
    source=[]
    normal=[]
    for well,d in frames("train",["instance","stage","normal_age","reset",method]):
        score=d[method].to_numpy()
        stage=d.stage.to_numpy()
        reset=d.reset.to_numpy()
        valid=np.isfinite(score)
        normal.append(calibration_values(d,method))
        codes,ids=pd.factorize(d.instance,sort=False)
        ab=valid&np.isin(stage,[1,2])
        n_events=int((inv.loc[ids,["transient","developed"]].sum(axis=1)>0).sum())
        source.append((score,stage,reset,valid,history_age(valid,reset),ab,
                       codes.astype("int32"),len(ids),n_events))
    normal=np.concatenate(normal)
    grid=quantile_grid(normal,CFG["quantiles"])
    rules=CFG["persistence"] if method in PRIMARY else [CFG["persistence"][0]]
    rows=[]
    for k,n in rules:
        for q,threshold in [*grid.items(),(None,np.inf)]:
            part,well_recall,hits=[],[],0
            for score,stage,reset,valid,age,ab,record,length,event_count in source:
                active,starts=alarm(score,threshold,(k,n),reset,age)
                part.append(counts(stage,valid,active,starts))
                detected=np.count_nonzero(np.bincount(record[ab&active],minlength=length))
                hits+=detected
                if event_count:
                    well_recall.append(detected/event_count)
            stats=metrics(sum_counts(part))
            rows.append(dict(method=method,quantile=q,threshold=None if np.isinf(threshold) else threshold,
                k=k,n=n,calibration_n=len(normal),events_detected=hits,
                well_macro_adjusted_recall=float(np.mean(well_recall)),budget_met=compliant(stats),**stats))
    return rows


def order(df):
    return df.sort_values(["well_macro_adjusted_recall","recall","false_per_hour","normal_flag_fraction","n","method"],
                          ascending=[False,False,True,True,True,True],kind="stable")


def freeze():
    result=[]
    for method in METHODS:
        if method in LEGACY:
            continue
        result.extend(candidate_sweep(method))
        print("Calibrated",method,flush=True)
    d=pd.DataFrame(result)
    table("training_threshold_grid",d)
    t={}
    for method,g in d.groupby("method"):
        pick=order(g[g.budget_met]).iloc[0]
        t[method]=dict(k=int(pick.k),n=int(pick.n),quantile=None if pd.isna(pick["quantile"]) else float(pick["quantile"]),
                       threshold=None if pd.isna(pick.threshold) else float(pick.threshold))
    previous=json.loads((OLD/"selected_detector.json").read_text())["settings"]
    t.update({k:previous[v] for k,v in LEGACY.items()})
    primary=order(d[d.budget_met&d.method.isin(PRIMARY)]).method.iloc[0]
    save_json("frozen",dict(primary=primary,settings=t,training_only=True,
              selection="Budget-compliant training well-macro coverage-adjusted event recall, then observation recall and lower alarm burden.",
              scales_sha256=digest(OUT/"scales.json"),config=CFG,
              stage9d_settings_sha256=digest(OLD/"selected_detector.json")))
    print("Primary",primary,t[primary],flush=True)


def state(frame,method,setting):
    score=frame[method].to_numpy()
    threshold=setting["threshold"]
    return alarm(score,np.inf if threshold is None else threshold,
                 (setting["k"],setting["n"]),frame.reset.to_numpy())


def pooled(parts,ev,scores,labels):
    summary=metrics(sum_counts(parts))
    r=ranking(np.concatenate(scores),np.concatenate(labels))
    return dict(**summary,**r,**event_summary(ev),budget_met=compliant(summary),
                ap_lift=divide(r["ap"],summary["prevalence"]))


def summarize(split,method,setting,inv,shared=None,per_class=False):
    aggregate=[[],[],[],[]]
    well_rows=[]
    classes={}
    for well,d in frames(split,[*METADATA,method,*(shared or [])]):
        score=d[method].to_numpy()
        y=d.stage.to_numpy()
        eligible=np.isfinite(score)
        active,starts=state(d,method,setting)
        if shared:
            eligible &= np.isfinite(d[shared].to_numpy()).all(1)
        part=counts(y,eligible,active,starts)
        ev=events(d,eligible,active,starts,inv,well)
        if shared:
            ev=[r for r in ev if r["monitored"]]
        mask=eligible&(y!=3)
        x,b=score[mask],y[mask]!=0
        for target,values in zip(aggregate,[[part],ev,[x],[b]]):
            target.extend(values)
        well_rows.append(dict(well=well,**pooled([part],ev,[x],[b])))
        if per_class:
            folders=d.instance.map(inv.folder).to_numpy()
            for folder in np.unique(folders):
                sel=folders==folder
                chosen=classes.setdefault(int(folder),[[],[],[],[],set()])
                chosen[0].append(counts(y[sel],eligible[sel],active[sel],starts[sel]))
                chosen[1].extend(r for r in ev if r["folder"]==folder)
                chosen[2].append(score[sel&mask])
                chosen[3].append(y[sel&mask]!=0)
                if (sel&mask).any():
                    chosen[4].add(well)
    overall=pooled(*aggregate)
    overall["wells"]=sum(r["normal_hours"]+r["abnormal_hours"]>0 for r in well_rows)
    by_class=[dict(folder=f,wells=len(z[4]),**pooled(*z[:4])) for f,z in sorted(classes.items())]
    for metric in ["event_recall","coverage_adjusted_recall","ap","f1","recall","false_per_hour"]:
        values=[r[metric] for r in well_rows if np.isfinite(r[metric])]
        overall["well_macro_"+metric]=np.mean(values) if values else np.nan
        values=[r[metric] for r in by_class if r["folder"]>0 and np.isfinite(r[metric])]
        overall["class_macro_"+metric]=np.mean(values) if values else np.nan
    return overall,well_rows,by_class,aggregate[1]


def sensitivity(frozen):
    """Validate prespecified frozen grid descriptively, with no new threshold selection."""
    split="validation"
    inv=inventory(split)
    primary=frozen["primary"]
    setting=frozen["settings"][primary]
    g=pd.read_csv(TABLES/"training_threshold_grid.csv").query("method==@primary")
    g=g[(g.k==setting["k"])&(g.n==setting["n"])]
    all_frames=list(frames(split,[*METADATA,primary]))
    rows=[]
    for r in g.itertuples():
        t=dict(k=r.k,n=r.n,threshold=None if pd.isna(r.threshold) else r.threshold)
        # Empirical quantiles are float32. Restore that exact cut after the CSV read.
        if t["threshold"] is not None:
            t["threshold"]=float(np.float32(t["threshold"]))
        parts,ev=[],[]
        for well,d in all_frames:
            eligible=np.isfinite(d[primary].to_numpy())
            active,starts=state(d,primary,t)
            parts.append(counts(d.stage.to_numpy(),eligible,active,starts))
            ev.extend(events(d,eligible,active,starts,inv,well))
        m=metrics(sum_counts(parts))
        rows.append(dict(quantile=r.quantile,threshold=t["threshold"],**m,**event_summary(ev),
                         budget_met=compliant(m)))
    table("validation_threshold_grid",rows)


def paired_intervals(a,b):
    cols=["detected_events","monitored_events","false_episodes","normal_hours"]
    l=pd.DataFrame(a).set_index("well").sort_index()
    r=pd.DataFrame(b).set_index("well").reindex(l.index)
    assert l[["monitored_events","normal_hours"]].equals(r[["monitored_events","normal_hours"]])
    rng=np.random.default_rng(CFG["seed"])
    draw=rng.integers(len(l),size=(CFG["bootstrap_replicates"],len(l)))
    x=l[cols].to_numpy()[draw].sum(1)
    y=r[cols].to_numpy()[draw].sum(1)
    rows=[]
    for metric,n,d in [("event_recall",0,1),("false_per_hour",2,3)]:
        v=np.divide(x[:,n]-y[:,n],x[:,d],out=np.full(len(x),np.nan),where=x[:,d]>0)
        usable=v[np.isfinite(v)]
        lo,hi=np.quantile(usable,[.025,.975]) if len(usable) else (np.nan,np.nan)
        rows.append(dict(metric=metric,lower=lo,upper=hi,wells=len(l),undefined=len(v)-len(usable)))
    return rows


def evaluate():
    frozen=json.loads((OUT/"frozen.json").read_text())
    receipt=json.loads((OUT/"validation_receipt.json").read_text())
    assert receipt["frozen_sha256"]==digest(OUT/"frozen.json")
    primary=frozen["primary"]
    full,well,class_rows,event_rows,ci,shared,paired=[],[],[],[],[],[],[]
    for split in ["train","validation"]:
        inv=inventory(split)
        for method in METHODS:
            setting=frozen["settings"][method]
            whole,by_well,by_class,ev=summarize(split,method,setting,inv,per_class=True)
            tag=dict(split=split,method=method)
            full.append(dict(**tag,**whole))
            well.extend(dict(**tag,**r) for r in by_well)
            class_rows.extend(dict(**tag,**r) for r in by_class)
            event_rows.extend(dict(**tag,**r) for r in ev)
            ci.extend(dict(**tag,**r) for r in grouped_uncertainty(by_well))
            print("Evaluated",split,method,flush=True)
        groups={"legacy_primary":[primary,"stage9d"],"local_fixed_vs_updated":LOCAL}
        for cohort,names in groups.items():
            matched={}
            for method in names:
                m,by_well,*_=summarize(split,method,frozen["settings"][method],inv,shared=names)
                matched[method]=by_well
                shared.append(dict(split=split,method=method,comparison=cohort,**m))
            first,second=names[:2]
            paired.extend(dict(split=split,comparison=cohort,method=first,reference=second,**r)
                          for r in paired_intervals(matched[first],matched[second]))
    for name,rows in [("metrics",full),("well_performance",well),("class_performance",class_rows),
        ("event_evaluation",event_rows),("well_cluster_intervals",ci),("matched_comparison",shared),
        ("paired_well_cluster_intervals",paired)]:
        table(name,rows)
    sensitivity(frozen)


if __name__=="__main__":
    command=sys.argv[1]
    if command=="sensitivity":
        sensitivity(json.loads((OUT/"frozen.json").read_text()))
    else:
        {"freeze":freeze,"evaluate":evaluate}[command]()
