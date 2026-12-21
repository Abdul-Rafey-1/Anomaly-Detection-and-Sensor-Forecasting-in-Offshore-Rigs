"""Episode, coverage, pointwise and censored onset evaluation on native scores."""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from .anomaly_calibration import alarm, history_age, quantile_grid
from .eligibility import CFG, TABLES, save
from .forecast_residual_detectors import C, OUT, WARMUP
from .residual_scoring import CORE, SCORE_NAMES

METADATA=["instance","stage","reset","normal_age","timestamp"]
WINDOWS=[5,15,30,60,300]
REFERENCES=["constant","no_alert","missingness"]


def well_frames(split, columns):
    for path in sorted((OUT/split).glob("*_scores.parquet")):
        yield path.name.split("_")[0],pq.read_table(path,columns=columns).to_pandas()


def counts(stage, eligible, active, starts):
    normal=eligible&(stage==0)
    abnormal=eligible&np.isin(stage,[1,2])
    return dict(tn=int((normal&~active).sum()),fp=int((normal&active).sum()),
        fn=int((abnormal&~active).sum()),tp=int((abnormal&active).sum()),
        false_episodes=int((normal&starts).sum()),
        transient=int((eligible&(stage==1)).sum()),transient_flagged=int((eligible&(stage==1)&active).sum()),
        developed=int((eligible&(stage==2)).sum()),developed_flagged=int((eligible&(stage==2)&active).sum()))


def divide(num,den):
    return num/den if den else np.nan


def metrics(c):
    tp,fp,fn,tn=[c[k] for k in ["tp","fp","fn","tn"]]
    return dict(**c,precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),
        f1=divide(2*tp,2*tp+fp+fn),normal_flag_fraction=divide(fp,fp+tn),
        false_per_hour=divide(c["false_episodes"]*3600,fp+tn),
        normal_hours=(fp+tn)/3600,abnormal_hours=(tp+fn)/3600,
        prevalence=divide(tp+fn,tp+fn+tn+fp),
        transient_observation_recall=divide(c["transient_flagged"],c["transient"]),
        developed_observation_recall=divide(c["developed_flagged"],c["developed"]))


def ranking(values, target):
    if len(values)==0 or not target.any():
        return dict(ap=np.nan,roc_auc=np.nan)
    # One score sort serves both rank metrics. Ties share a threshold.
    order=np.argsort(values,kind="stable")[::-1]
    scores=values[order]
    y=target[order]
    end=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(scores)-1]
    pos=np.cumsum(y,dtype=np.int32)[end]
    neg=end+1-pos
    precision=pos/(end+1)
    ap=np.sum(np.diff(pos,prepend=0)*precision)/pos[-1]
    auc=np.sum(np.diff(neg,prepend=0)*(pos+np.r_[0,pos[:-1]])/2)/(pos[-1]*neg[-1]) if neg[-1] else np.nan
    return dict(ap=float(ap),roc_auc=float(auc))


def events(frame, eligible, active, starts, inventory, well):
    stage=frame.stage.to_numpy()
    clock=frame.timestamp.to_numpy()
    instances=frame.instance.to_numpy()
    breaks=np.r_[0,np.flatnonzero(instances[1:]!=instances[:-1])+1,len(frame)]
    records=[]
    for a,b in zip(breaks[:-1],breaks[1:]):
        r=inventory.loc[instances[a]]
        if not r.transient+r.developed:
            continue
        abnormal=(stage[a:b]==1)|(stage[a:b]==2)
        supported=eligible[a:b]&abnormal
        hits=supported&active[a:b]
        observable=r.onset_status=="observable"
        at=np.searchsorted(clock[a:b],np.datetime64(r.onset)) if observable else None
        ready=bool(observable and at < b-a and clock[a+at]==np.datetime64(r.onset) and eligible[a+at])
        ongoing=bool(ready and active[a+at] and not starts[a+at])
        new=starts[a:b]&supported
        delay=(clock[a+np.argmax(new)]-np.datetime64(r.onset))/np.timedelta64(1,"s") if ready and new.any() else np.nan
        elapsed=(clock[a+np.argmax(hits)]-clock[a+np.argmax(eligible[a:b])])/np.timedelta64(1,"s") if not observable and hits.any() else np.nan
        records.append(dict(instance=instances[a],well=well,folder=r.folder,onset=r.onset,onset_status=r.onset_status,
            first_labelled_abnormal=getattr(r,"first_labelled_abnormal",r.onset),
            monitored=bool(supported.any()),detected=bool(hits.any()),delay_eligible=ready,
            already_active_at_onset=ongoing,delay_seconds=delay,
            elapsed_from_first_eligible_monitoring=elapsed,
            abnormal_recall=divide(hits.sum(),supported.sum()),
            abnormal_observations=int(supported.sum()),abnormal_flagged=int(hits.sum()),
            transient_monitored=bool((supported&(stage[a:b]==1)).any()),transient_detected=bool((hits&(stage[a:b]==1)).any()),
            developed_monitored=bool((supported&(stage[a:b]==2)).any()),developed_detected=bool((hits&(stage[a:b]==2)).any())))
    return records


def event_summary(e):
    count=len(e)
    monitored=sum(r["monitored"] for r in e)
    detected=sum(r["detected"] for r in e)
    delays=np.asarray([r["delay_seconds"] for r in e if np.isfinite(r["delay_seconds"])])
    ready=sum(r["delay_eligible"] for r in e)
    return dict(eligible_events=count,monitored_events=monitored,detected_events=detected,
        missed_events=monitored-detected,uncovered_events=count-monitored,event_recall=divide(detected,monitored),
        coverage_adjusted_recall=divide(detected,count),delay_eligible_events=ready,
        already_active_at_onset=sum(r["already_active_at_onset"] for r in e),
        new_detections_with_delay=len(delays),median_delay=np.median(delays) if len(delays) else np.nan,
        delay_q1=np.quantile(delays,.25) if len(delays) else np.nan,
        delay_q3=np.quantile(delays,.75) if len(delays) else np.nan,
        **{f"detected_within_{k}s":divide((delays<=k).sum(),ready) for k in WINDOWS},
        **{f"{stage}_event_recall":divide(sum(r[stage+"_detected"] for r in e),
                sum(r[stage+"_monitored"] for r in e)) for stage in ["transient","developed"]})


def sum_counts(items):
    return {k:sum(x[k] for x in items) for k in items[0]}


def cal_age(method):
    horizon=30 if "_h30" in method else 5 if "_h5" in method else 1
    context=300 if method.endswith("_300") else 120 if method.endswith("_120") else 60
    return WARMUP+horizon+context


def fitting_frames(method):
    frames=[]
    normal=[]
    for well,d in well_frames("train",["instance","stage","reset","normal_age",method]):
        value=d[method].to_numpy()
        stage=d.stage.to_numpy()
        reset=d.reset.to_numpy()
        normal.append(value[(stage==0)&(d.normal_age.to_numpy()>=cal_age(method))&np.isfinite(value)])
        # Factorize recording identities once for event summaries across operating points.
        record, ids=pd.factorize(d.instance,sort=False)
        frames.append((value,stage,reset,history_age(np.isfinite(value),reset),record,len(ids)))
    return frames,np.concatenate(normal)


def sweep(method):
    frames,normal=fitting_frames(method)
    thresholds=quantile_grid(normal,C["quantiles"]+C["budget_tail_quantiles"])
    settings=[tuple(p) for p in C["persistence"]] if method in CORE else [(1,1)]
    candidates=[(q,t) for q,t in thresholds.items()]
    candidates.append((1.,float(np.nanmax(normal))))
    rows=[]
    for k,n in settings:
        for q,threshold in candidates:
            if method=="no_alert":
                threshold=float("inf")
            population=[]
            event_hits=event_total=0
            well_recalls=[]
            for score,stage,reset,age,record,total in frames:
                eligible=np.isfinite(score)
                active,starts=alarm(score,threshold,(k,n),reset,age)
                population.append(counts(stage,eligible,active,starts))
                abnormal=eligible&((stage==1)|(stage==2))
                hits=int(np.count_nonzero(np.bincount(record[abnormal&active],minlength=total)))
                events_here=int(np.count_nonzero(np.bincount(record[abnormal],minlength=total)))
                event_hits+=hits
                event_total+=events_here
                if events_here:
                    well_recalls.append(hits/events_here)
            m=metrics(sum_counts(population))
            rows.append(dict(method=method,k=k,n=n,quantile=q,threshold=threshold,calibration_n=len(normal),
                event_hits=event_hits,monitored_events=event_total,event_recall=divide(event_hits,event_total),
                well_macro_event_recall=np.mean(well_recalls) if well_recalls else np.nan,
                compliant=m["false_per_hour"]<=C["max_false_episodes_per_hour"] and m["normal_flag_fraction"]<=C["max_normal_flag_fraction"],**m))
    return rows


def freeze():
    rows=[]
    for method in SCORE_NAMES:
        rows.extend(sweep(method))
        print("Calibrated",method,flush=True)
    d=pd.DataFrame(rows)
    settings={}
    for method,g in d.groupby("method"):
        use=g[g.compliant] if g.compliant.any() else g.sort_values(["false_per_hour","normal_flag_fraction"]).head(1)
        pick=use.sort_values(["well_macro_event_recall","event_recall","recall","false_per_hour","normal_flag_fraction","n","quantile"],
                             ascending=[False,False,False,True,True,True,True]).iloc[0]
        settings[method]={k:(int(pick[k]) if k in ["k","n"] else float(pick[k])) for k in ["k","n","quantile","threshold"]}
        if not np.isfinite(settings[method]["threshold"]):
            settings[method]["threshold"]=None
        settings[method]["training_budget_met"]=bool(pick.compliant)
    chosen=d[d.compliant&d.method.isin(CORE)].assign(simplicity=lambda x:x.method.map(dict(zip(CORE,range(len(CORE)))))).sort_values(
        ["well_macro_event_recall","event_recall","recall","false_per_hour","normal_flag_fraction","n","simplicity"],
        ascending=[False,False,False,True,True,True,True])
    if len(chosen):
        primary=chosen.method.iloc[0]
    else:
        primary="Naive_rmse"
    blob=dict(primary=primary,settings=settings,training_only=True,
              calibration=dict(quantiles=C["quantiles"]+C["budget_tail_quantiles"],
                               persistence=C["persistence"], strict_exceedance=True,
                               max_false_episodes_per_hour=C["max_false_episodes_per_hour"],
                               max_normal_flag_fraction=C["max_normal_flag_fraction"]))
    d.assign(split="train").to_csv(TABLES/"residual_detector_budget_sweep.csv",index=False,float_format="%.17g")
    save("residual_detector_thresholds",[dict(method=k,**v) for k,v in settings.items()])
    (OUT/"selected_detector.json").write_text(json.dumps(blob,indent=2,allow_nan=False))
    print("Frozen primary",primary,settings[primary],flush=True)


def reduce_scores(values,targets):
    return ranking(np.concatenate(values),np.concatenate(targets))


def configured_alarm(frame, method, setting):
    score=frame[method].to_numpy()
    threshold=setting["threshold"]
    return alarm(score,np.inf if threshold is None else threshold,
                 (setting["k"],setting["n"]),frame.reset.to_numpy())


def summarize_method(split,method,setting,inventory,shared=None,write_predictions=False):
    columns=sorted(set(METADATA+[method]+(shared or [])))
    total,per_well,per_class,events_all=[],[],[],[]
    pooled_x,pooled_y=[],[]
    class_samples={}
    source_map=inventory.folder.to_dict()
    for well,d in well_frames(split,columns):
        score=d[method].to_numpy()
        eligible=np.isfinite(score)
        active,starts=configured_alarm(d,method,setting)
        if shared:
            eligible &= np.isfinite(d[shared].to_numpy()).all(1)
        stage=d.stage.to_numpy()
        known=eligible&(stage!=3)
        part=counts(stage,eligible,active,starts)
        e=events(d,eligible,active,starts,inventory,well)
        if shared:
            e=[r for r in e if r["monitored"]]
        events_all.extend(e)
        total.append(part)
        x,y=score[known],stage[known]!=0
        pooled_x.append(x)
        pooled_y.append(y)
        per_well.append(dict(well=well,**metrics(part),**ranking(x,y),**event_summary(e)))
        if not shared:
            folders=d.instance.map(source_map).to_numpy()
            for c in np.unique(folders):
                in_class=folders==c
                c_score=score[in_class&known]
                c_label=stage[in_class&known]!=0
                data=class_samples.setdefault(int(c),[[],[],[],set()])
                data[0].append(counts(stage[in_class],eligible[in_class],active[in_class],starts[in_class]))
                data[1].append(c_score)
                data[2].append(c_label)
                if len(c_score):
                    data[3].add(well)
        if write_predictions:
            result=pa.table(dict(timestamp=d.timestamp,instance=d.instance.astype(str),stage=stage,
                score=score,eligible=eligible,active=active,alarm_start=starts))
            pq.write_table(result,OUT/split/f"{well}_primary_predictions.parquet",compression="zstd")
    for c,(items,x,y,wells) in class_samples.items():
        per_class.append(dict(folder=c,wells=len(wells),**metrics(sum_counts(items)),**reduce_scores(x,y),
            **event_summary([r for r in events_all if r["folder"]==c])))
    point=metrics(sum_counts(total))
    rank=reduce_scores(pooled_x,pooled_y)
    def macro(rows, key):
        finite=[r[key] for r in rows if np.isfinite(r[key])]
        return float(np.mean(finite)) if finite else np.nan
    pooled=dict(**point,**rank,**event_summary(events_all),
        ap_lift=divide(rank["ap"],point["prevalence"]),
        wells=sum(r["normal_hours"]+r["abnormal_hours"]>0 for r in per_well),
        budget_met=point["false_per_hour"]<=C["max_false_episodes_per_hour"]
                    and point["normal_flag_fraction"]<=C["max_normal_flag_fraction"])
    for key in ["ap","roc_auc","f1","event_recall","coverage_adjusted_recall","false_per_hour","normal_flag_fraction"]:
        pooled["class_macro_"+key]=macro([r for r in per_class if r["folder"]!=0],key)
        pooled["well_macro_"+key]=macro(per_well,key)
    return pooled,per_class,per_well,events_all


def grouped_uncertainty(rows):
    """Bootstrap exact event and alarm totals by whole well. AP is kept descriptive."""
    q=pd.DataFrame(rows)
    rng=np.random.default_rng(CFG["seed"])
    fields=["detected_events","monitored_events","eligible_events","false_episodes","fp","tn"]
    z=q[fields].to_numpy()
    pairs=[("event_recall",0,1,1),("coverage_adjusted_recall",0,2,1),
           ("false_per_hour",3,None,3600),("normal_flag_fraction",4,None,1)]
    cluster=z[rng.integers(len(z),size=(C["bootstrap_replicates"],len(z)))].sum(1)
    out=[]
    for metric,num,den,multiplier in pairs:
        divisor=cluster[:,den] if den is not None else cluster[:,4]+cluster[:,5]
        v=np.divide(cluster[:,num]*multiplier,divisor,out=np.full(len(cluster),np.nan),where=divisor>0)
        finite=v[np.isfinite(v)]
        low,high=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
        out.append(dict(metric=metric,wells=len(z),lower=low,upper=high,undefined=len(v)-len(finite)))
    return out


def evaluate():
    manifest=json.loads((OUT/"selected_detector.json").read_text())
    primary=manifest["primary"]
    settings=manifest["settings"]
    full,classes,wells,ev,shared_rows,intervals,omission=[],[],[],[],[],[],[]
    matched_main=CORE+REFERENCES
    matched_local=["Naive_local","ARIMA_local","Naive_rmse","ARIMA_rmse"]
    for split in ["train","validation"]:
        inv=pd.read_csv(TABLES/f"residual_detector_{split}_inventory.csv",parse_dates=["onset"]).set_index("instance")
        for method,setting in settings.items():
            tag=dict(split=split,method=method)
            pooled,pc,pw,pe=summarize_method(split,method,setting,inv,write_predictions=method==primary)
            full.append(dict(**tag,**pooled))
            classes.extend(dict(**tag,**row) for row in pc)
            wells.extend(dict(**tag,**row) for row in pw)
            ev.extend(dict(**tag,**row) for row in pe)
            if method in matched_main:
                stat,*_=summarize_method(split,method,setting,inv,shared=matched_main)
                shared_rows.append(dict(**tag,population="global_core_and_references",**stat))
            if method in matched_local:
                stat,*_=summarize_method(split,method,setting,inv,shared=matched_local)
                shared_rows.append(dict(**tag,population="global_local_matched",**stat))
            if method in set(CORE+REFERENCES+["Naive_local","ARIMA_local"]):
                intervals.extend(dict(**tag,**x) for x in grouped_uncertainty(pw))
            if method in [primary,"missingness","Naive_rmse","ARIMA_rmse"]:
                for remove in pw:
                    keep=[r for r in pw if r["well"]!=remove["well"]]
                    e=event_summary([r for r in pe if r["well"]!=remove["well"]])
                    n=sum(r["fp"]+r["tn"] for r in keep)
                    omission.append(dict(**tag,omitted_well=remove["well"],
                        false_per_hour=divide(3600*sum(r["false_episodes"] for r in keep),n),
                        normal_flag_fraction=divide(sum(r["fp"] for r in keep),n),**e))
            print("Evaluated",split,method,flush=True)
    save("forecast_residual_metrics",full)
    save("residual_detector_class_performance",classes)
    save("residual_detector_well_performance",wells)
    save("residual_detector_event_evaluation",ev)
    save("residual_detector_delay",[r for r in ev if r["delay_eligible"] or r["onset_status"]!="observable"])
    save("residual_detector_shared_comparison",shared_rows)
    save("residual_detector_bootstrap",intervals)
    save("residual_detector_omission",omission)
    coverage_cols=["split","method","wells","normal_hours","abnormal_hours","eligible_events",
                   "monitored_events","uncovered_events","delay_eligible_events"]
    save("residual_detector_coverage",pd.DataFrame(full)[coverage_cols])


def validation_sweep():
    """Evaluate the frozen quantile grid descriptively without changing the chosen row."""
    inv=pd.read_csv(TABLES/"residual_detector_validation_inventory.csv",
                    parse_dates=["onset"]).set_index("instance")
    history=pd.read_csv(TABLES/"residual_detector_budget_sweep.csv",float_precision="round_trip").query("split=='train'")
    frozen=json.loads((OUT/"selected_detector.json").read_text())["settings"]
    rows=[]
    for method in CORE:
        anchor=frozen[method]
        grid=history[(history.method==method)&(history.k==anchor["k"])&(history.n==anchor["n"])]
        frames=list(well_frames("validation",METADATA+[method]))
        for row in grid.itertuples():
            part,ev=[],[]
            for well,d in frames:
                score=d[method].to_numpy()
                eligible=np.isfinite(score)
                active,start=alarm(score,row.threshold,(row.k,row.n),d.reset.to_numpy())
                part.append(counts(d.stage.to_numpy(),eligible,active,start))
                ev.extend(events(d,eligible,active,start,inv,well))
            q=metrics(sum_counts(part))
            summary=event_summary(ev)
            rows.append(dict(split="validation",method=method,k=row.k,n=row.n,quantile=row.quantile,
                threshold=row.threshold,calibration_n=row.calibration_n,
                event_hits=summary["detected_events"],compliant=q["false_per_hour"]<=C["max_false_episodes_per_hour"] and
                q["normal_flag_fraction"]<=C["max_normal_flag_fraction"],**q,**summary))
    pd.concat([history,pd.DataFrame(rows)],ignore_index=True).to_csv(
        TABLES/"residual_detector_budget_sweep.csv",index=False,float_format="%.17g")


if __name__=="__main__":
    {"freeze":freeze,"evaluate":evaluate,"sweep":validation_sweep}[sys.argv[1]]()

