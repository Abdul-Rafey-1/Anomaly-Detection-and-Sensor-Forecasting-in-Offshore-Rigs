"""Evaluation-only stage. No estimator or threshold fitting."""
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import DATA,TABLES,FILES,save
from .alarm_evaluation import metrics
from .cluster_bootstrap import draws,evaluate,interval,METRICS

OUT=DATA/"8ff"
def read_predictions():
    fields=["instance","well","folder","origin","onset","target","normal_seconds",
            "method","score","flag","start","threshold","budget"]
    frames=[pd.read_parquet(DATA/s/"predictions.parquet",filters=[("budget","=",.25)],columns=fields)
            for s in ["8fd","8fe"]]
    p=pd.concat(frames,ignore_index=True)
    assert not p.duplicated(["method","well","instance","origin"]).any()
    return p

def assess(q,total=58):
    row,e=metrics(q,q.score.to_numpy(),q.flag.to_numpy(),q.start.to_numpy(),total)
    row.update(eligible_events=total,monitored_events=row["events"],warned_events=row["hits"],
               missed_events=row["events"]-row["hits"],uncovered_events=total-row["events"],
               normal_origins_flagged_percent=100*row["normal_flag_fraction"],
               budget_compliant=row["false_per_hour"]<=.25 and row["normal_flag_fraction"]<=.01)
    return row,pd.DataFrame(e,columns=["instance","well","folder","hit","lead_s"])

def common(p):
    keys=p.groupby(["instance","origin"]).method.nunique()
    return keys[keys==p.method.nunique()].index

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    p=read_predictions();shared=common(p)
    wells=pd.read_csv(TABLES/"stage8f_outer_folds.csv").well.tolist()
    population=FILES[FILES.onset_time.notna()]
    eligible=population.groupby("well").size().reindex(wells,fill_value=0).to_numpy()
    weights=draws(wells)
    np.save(OUT/"well_multiplicities.npy",weights)
    rows=[];cis=[];boot={};classes=[];wellrows=[];sensitivity=[]
    cal=pd.read_csv(TABLES/"calibration_periods.csv").set_index("well")
    for scope in ["shared","full"]:
        for method,g in p.groupby("method"):
            q=g.set_index(["instance","origin"]).loc[shared].reset_index() if scope=="shared" else g.reset_index(drop=True)
            r,events=assess(q)
            r["calibration_failures"]=int(cal.status.ne("ok").sum())
            r["calibrated_without_later_evaluation"]=int((cal.status.eq("ok")&cal.evaluation_start.isna()).sum())
            rows.append(dict(scope=scope,method=method,**r))
            b=evaluate(q,events,wells,eligible,weights)
            b.to_parquet(OUT/f"{scope}_{method}_bootstrap.parquet",index=False)
            boot[scope,method]=b
            for metric in METRICS:
                cis.append(dict(scope=scope,method=method,metric=metric,estimate=r[metric],**interval(b[metric])))
            if scope=="full":
                for c in [6,7,8,9]:
                    part=q[q.folder==c];base=population[population.folder_class==c]
                    if len(part):a,es=assess(part,len(base))
                    else:a=dict(eligible_events=len(base),monitored_events=0,warned_events=0,
                                missed_events=0,uncovered_events=len(base),event_recall=np.nan,ap=np.nan)
                    a.update(eligible_event_wells=base.well.nunique(),
                        monitored_event_wells=part.loc[part.target==1,"well"].nunique(),
                        interpretation="descriptive; few independent event-bearing wells")
                    a["events_on_uncalibratable_wells"]=base.well.map(cal.status).ne("ok").sum()
                    classes.append(dict(folder=c,method=method,**a))
                for w in wells:
                    part=q[q.well==w];base=population[population.well==w]
                    if len(part):
                        a,_=assess(part,len(base))
                        a["calibration_hours"]=cal.loc[w,"calibration_hours"]
                        a["threshold"]=part.threshold.iloc[0]
                    else:a=dict(eligible_events=len(base),monitored_events=0,uncovered_events=len(base),
                                calibration_status=cal.loc[w,"status"])
                    wellrows.append(dict(well=w,method=method,**a))
            for w in wells:
                part=q[q.well!=w];base=population[population.well!=w]
                a,_=assess(part,len(base))
                sensitivity.append(dict(scope=scope,method=method,omitted_well=w,**a))
            print(scope,method,"bootstrap complete",flush=True)
    table=pd.DataFrame(rows)
    save("final_model_baseline_comparison",table)
    save("shared_population_comparison",table[table.scope=="shared"])
    save("full_population_comparison",table[table.scope=="full"])
    save("bootstrap_confidence_intervals",cis)
    pairs=[("RF-B","RF-A"),("RF-C","RF-B"),("RF-B","Zup"),
           ("ResidualSelected","Zup"),("ResidualSelected","ResidualNaive")]
    comparisons=[]
    for a,b in pairs:
        for metric in METRICS:
            delta=boot["shared",a][metric]-boot["shared",b][metric]
            point=table.set_index(["scope","method"]).loc[("shared",a),metric]-table.set_index(["scope","method"]).loc[("shared",b),metric]
            comparisons.append(dict(method_a=a,method_b=b,direction="a minus b",metric=metric,
                estimate_difference=point,**interval(delta)))
    save("paired_model_comparisons",comparisons)
    save("final_class_performance",classes);save("final_well_performance",wellrows)
    save("well_sensitivity",sensitivity)
    sweep=pd.concat([pd.read_csv(TABLES/"false_alarm_budget_sweep.csv"),
                     pd.read_csv(TABLES/"random_forest_budget_sweep.csv")],ignore_index=True)
    sweep["evaluation_budget_compliant"]=sweep.false_per_hour.le(.25)&sweep.normal_flag_fraction.le(.01)
    save("combined_budget_sweep",sweep)
if __name__=="__main__":run()

