"""Frozen evaluation and main/secondary comparison with explicit target differences."""
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import DATA,TABLES,FILES
from ..final_evaluation import assess
from ..cluster_bootstrap import draws,evaluate,interval,METRICS
from .eligibility import save,OUT,T

def predictions():
    cols=["instance","well","folder","origin","onset","target","normal_seconds","method","score","flag","start","threshold","budget"]
    return pd.concat([pd.read_parquet(OUT/n,filters=[("budget","=",.25)],columns=cols)
           for n in ["statistical_predictions.parquet","forest_predictions.parquet"]],ignore_index=True)

def run():
    p=predictions();rows=[];classes=[];wells=[];events=[]
    roster=pd.read_csv(TABLES/"stage8f_outer_folds.csv").well.tolist()
    native=FILES[FILES.onset_time.notna()]
    eligible=native.groupby("well").size().reindex(roster,fill_value=0).to_numpy()
    counts=draws(roster);np.save(OUT/"bootstrap_well_multiplicities.npy",counts)
    cis=[];cal=pd.read_csv(T/"calibration_periods.csv").set_index("well")
    joint=p.groupby(["instance","origin"]).method.nunique()
    joint=joint[joint==p.method.nunique()].index
    for method,g in p.groupby("method"):
        q=g.sort_values(["well","origin"]).reset_index(drop=True)
        row,e=assess(q);row["configured_eligible_events"]=53
        row["calibration_failures"]=int(cal.status.ne("ok").sum())
        rows.append(dict(method=method,scope="full",**row))
        event=native[["instance","well","folder_class"]].rename(columns={"folder_class":"folder"}).merge(e,how="left",on=["instance","well","folder"])
        event["monitored"]=event.hit.notna();event["hit"]=event.hit.fillna(False)
        events.append(event.assign(method=method))
        for c in [6,7,8,9]:
            part=q[q.folder==c];base=native[native.folder_class==c]
            if len(part):r,_=assess(part,len(base))
            else:r=dict(eligible_events=len(base),monitored_events=0,warned_events=0,uncovered_events=len(base),event_recall=np.nan)
            classes.append(dict(method=method,folder=c,event_wells=part.loc[part.target==1,"well"].nunique(),**r))
        for w in roster:
            part=q[q.well==w];base=native[native.well==w]
            if len(part):r,_=assess(part,len(base))
            else:r=dict(eligible_events=len(base),monitored_events=0,uncovered_events=len(base))
            wells.append(dict(method=method,well=w,calibration_status=cal.loc[w,"status"],**r))
        for scope in ["full","shared_methods"]:
            f=q if scope=="full" else q.set_index(["instance","origin"]).loc[joint].reset_index()
            point,es=assess(f)
            if scope!="full":rows.append(dict(method=method,scope=scope,**point))
            # Reuse full results if the common population is exactly unchanged.
            if scope!="full" and len(f)==len(q):
                b=pd.read_parquet(OUT/f"bootstrap_full_{method}.parquet")
            else:b=evaluate(f,es,roster,eligible,counts)
            b.to_parquet(OUT/f"bootstrap_{scope}_{method}.parquet",index=False)
            for metric in METRICS:cis.append(dict(method=method,scope=scope,metric=metric,estimate=point[metric],**interval(b[metric])))
        print(method,"secondary bootstrap complete",flush=True)
    save("model_baseline_comparison",rows);save("class_performance",classes);save("well_performance",wells)
    save("event_evaluation",pd.concat(events));save("bootstrap_confidence_intervals",cis)
    budgets=pd.concat([pd.read_csv(T/"false_alarm_budget_sweep.csv"),pd.read_csv(T/"random_forest_budget_sweep.csv")],ignore_index=True)
    save("budget_sweep",budgets)
    compare(p)

def compare(secondary):
    from ..final_evaluation import read_predictions
    main=read_predictions()
    matched=[];full=[];bands=[];paired_ci=[]
    roster=pd.read_csv(TABLES/"stage8f_outer_folds.csv").well.tolist()
    population=FILES[FILES.onset_time.notna()]
    eligible=population.groupby("well").size().reindex(roster,fill_value=0).to_numpy()
    weights=np.load(OUT/"bootstrap_well_multiplicities.npy")
    for method,new in secondary.groupby("method"):
        old=main[main.method==method]
        keys=pd.MultiIndex.from_frame(new[["instance","origin"]]).intersection(pd.MultiIndex.from_frame(old[["instance","origin"]]))
        a=old.set_index(["instance","origin"]).loc[keys].reset_index()
        b=new.set_index(["instance","origin"]).loc[keys].reset_index()
        assert a[["instance","origin"]].equals(b[["instance","origin"]])
        event_ids=set(a.loc[a.target.eq(1),"instance"]) & set(b.loc[b.target.eq(1),"instance"])
        keep=a.folder.eq(0)|a.instance.isin(event_ids)
        a=a[keep].reset_index(drop=True);b=b[keep].reset_index(drop=True)
        normal=a.target.eq(0)&b.target.eq(0)
        # On joint negatives both designs require a fully known 30-minute normal future.
        # Use the minimum exposure credit, retaining starts from the original streams.
        credits=np.minimum(a.normal_seconds.to_numpy(),b.normal_seconds.to_numpy())
        paired={}
        for label,q,fullq in [("main",a,old),("secondary",b,new)]:
            r,_=assess(q)
            hours=credits[normal].sum()/3600
            r.update(joint_normal_hours=hours,joint_normal_false_per_hour=q.loc[normal,"start"].sum()/hours if hours else np.nan,
                joint_normal_flag_fraction=q.loc[normal,"flag"].mean(),
                warning_horizon_min=15 if label=="main" else 30,
                interpretation="shared origins, different targets; shared negative exposure separately reported")
            matched.append(dict(configuration=label,method=method,**r))
            if method in ["RF-B","Zup"]:
                point,es=assess(q)
                bs=evaluate(q,es,roster,eligible,weights)
                bs.to_parquet(OUT/f"matched_{label}_{method}_bootstrap.parquet",index=False)
                paired[label]=bs
            r,_=assess(fullq);full.append(dict(configuration=label,method=method,**r))
            for low,high in [(0,900),(900,1800)]:
                lead=(q.onset-q.origin).dt.total_seconds()
                selected=q[q.start&lead.gt(low)&lead.le(high)]
                bands.append(dict(method=method,configuration=label,lead_low_s=low,lead_high_s=high,
                    matched_events=q[q.onset.notna()].instance.nunique(),events_with_new_start=selected.instance.nunique(),
                    starts=len(selected),note="main starts at 15-30 minutes were false starts under its original 15-minute target"))
        if paired:
            for metric in METRICS:
                delta=paired["secondary"][metric]-paired["main"][metric]
                paired_ci.append(dict(method=method,metric=metric,direction="secondary minus main; target changes",**interval(delta)))
    save("matched_configuration_comparison",matched);save("full_configuration_comparison",full)
    save("lead_interval_comparison",bands)
    save("matched_bootstrap_differences",paired_ci)
if __name__=="__main__":run()

