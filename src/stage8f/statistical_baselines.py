"""Stage 8F-D. Separate commissioning, four-hour calibration, restarted evaluation."""
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from experiments.stage_8f.inputs import DATA,TABLES,WELLS,SENSORS,save,CFG
from .normalization import inputs,usable,MIN
from .forecasters import timeline,select
from .minute_diagnostics import runs
from .temporal_features import read,KEY
from .alarm_evaluation import alarms,metrics
from .calibration import threshold,BUDGETS,PERSISTENCE

OUT=DATA/"8fd"
DETECTORS=["Zabsolute","Zup","Zdown","EWMA","CUSUM","ResidualNaive","ResidualHolt","ResidualAR110","ResidualSelected"]
def summary(z):
    alpha=.2
    ew=np.zeros(z.shape[0]);up=ew.copy();down=ew.copy()
    for j in range(30):
        ew=alpha*z[:,j]+(1-alpha)*ew
        up=np.maximum(0,up+z[:,j]-.5)
        down=np.maximum(0,down-z[:,j]-.5)
    return np.column_stack([abs(z[:,-1]),z[:,-1],-z[:,-1],abs(ew),np.maximum(up,down)])
def phase(bins,grid,excluded):
    """Compute references within this phase, never carrying state across calibration."""
    scores=np.full((len(grid),len(DETECTORS)),np.nan)
    channels=np.full((len(grid),len(SENSORS),len(DETECTORS)),np.nan)
    choice=select(pd.read_csv(TABLES/"forecast_by_well.csv"),excluded).set_index("sensor").method
    for name,f in bins.groupby("instance",sort=False):
        dest=np.flatnonzero(grid.instance.eq(name))
        if not len(dest):continue
        for sidx,s in enumerate(SENSORS):
            for g in runs(f,s):
                if len(g)<90:continue
                x=g[s].to_numpy();clock=pd.DatetimeIndex(g.origin)
                idx=clock.get_indexer(grid.origin.iloc[dest])
                ready=idx>=89;where=dest[ready];ends=idx[ready]
                if not len(where):continue
                # Trailing reference entirely before the 30-minute input.
                ix=ends[:,None]+np.arange(-29,1)
                ref=x[ix-30];sd=ref.std(1,ddof=1);mu=ref.mean(1)
                z=(x[ix]-mu[:,None])/np.where(usable(mu,sd),sd,np.nan)[:,None]
                channels[where,sidx,:5]=summary(z)
                for method,j in [("Naive",5),("Holt",6),("AR110",7),(choice[s],8)]:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            fit,p,e,r,mean,scale=timeline(x,method)
                        rz=r[ix-30]
                        # magnitude + persistent bias + residual directional sum, all in SD units
                        v=summary(rz)
                        channels[where,sidx,j]=np.maximum.reduce([abs(rz.mean(1)),np.abs(rz).mean(1),v[:,4]/30])
                    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError):
                        continue
    for j in range(len(DETECTORS)):
        a=channels[:,:,j];complete=np.isfinite(a).sum(1)
        scores[:,j]=np.where(complete>=2,np.nansum(a,axis=1)/np.maximum(complete,1),np.nan)
    return pd.DataFrame(scores,index=grid.index,columns=DETECTORS)

def build():
    OUT.mkdir(exist_ok=True,parents=True)
    b,g=inputs();g=g.merge(read("origins")[KEY+["onset"]],on=KEY,validate="one_to_one")
    frames=[];periods=[]
    for well in WELLS.well:
        bg=b[b.well.eq(well)];gg=g[g.well.eq(well)].copy()
        if gg.empty:
            periods.append(dict(well=well,status="no origins"));continue
        raw=phase(bg,gg,[well])
        # First 240 available minute-grid origins, no outcome or score-value search.
        common=raw.notna().all(axis=1)
        available=gg[common]
        length=int(np.searchsorted(available.normal_seconds.cumsum(),14400))+1
        cal=available.iloc[:length]
        if cal.normal_seconds.sum()<4*3600 or not cal.target.eq(0).all():
            periods.append(dict(well=well,status="first four monitored hours not certified normal",
                                available_origins=len(cal)));continue
        end=cal.origin.iloc[-1]
        # Last outcome matures before a fresh 90-minute initialization and evaluation.
        restart=end+pd.Timedelta(minutes=16)
        ev=gg[gg.origin>=restart+90*MIN].copy()
        es=phase(bg[bg.origin>restart],ev,[well])
        cal=cal.assign(phase="calibration");ev=ev.assign(phase="evaluation")
        frames.append(pd.concat([cal.join(raw),ev.join(es)]))
        periods.append(dict(well=well,status="ok",calibration_start=cal.origin.iloc[0],
            calibration_end=end,restart=restart,evaluation_start=ev.origin.min(),
            calibration_hours=cal.normal_seconds.sum()/3600))
    save("calibration_periods",periods)
    d=pd.concat(frames,ignore_index=True).sort_values(["well","origin"]).reset_index(drop=True)
    d.to_parquet(OUT/"scores.parquet",index=False)
    save("stage8f_outer_folds",pd.DataFrame({"well":WELLS.well,"outer_fold":WELLS.well}))
    return d

def run(rebuild=True):
    d=build() if rebuild else pd.read_parquet(OUT/"scores.parquet")
    # Reuse the missingness-only random forest recipe, fitted separately for every held-out well.
    optional=read("optional").set_index(KEY)
    cols=[s+"_missing_fraction" for s in SENSORS]+[s+"_incomplete" for s in SENSORS]
    x=optional.reindex(pd.MultiIndex.from_frame(d[KEY]))[cols].to_numpy(dtype=float)
    d["Missingness"]=np.nan
    for well in d.well.unique():
        train=(d.well!=well)&d.phase.eq("evaluation")
        test=d.well.eq(well)
        if not train.any():continue
        ids=np.flatnonzero(train);positive=d.target.to_numpy()[ids]==1
        rng=np.random.default_rng(42)
        ids=ids[positive|(rng.random(len(ids))<.05)]
        model=make_pipeline(SimpleImputer(strategy="constant",fill_value=-1),
              RandomForestClassifier(n_estimators=64,max_depth=4,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=1))
        model.fit(x[ids],d.target.iloc[ids])
        if 1 in model[-1].classes_:
            d.loc[test,"Missingness"]=model.predict_proba(x[test])[:,list(model[-1].classes_).index(1)]
        else:d.loc[test,"Missingness"]=0.
    methods=DETECTORS+["Missingness","Constant","NoAlert"]
    d["Constant"]=.5;d["NoAlert"]=.5
    rows=[];pred=[];cuts=[]
    for well in d.well.unique():
        for method in methods:
            cal=d[(d.well==well)&d.phase.eq("calibration")&d[method].notna()].copy()
            ev=d[(d.well==well)&d.phase.eq("evaluation")&d[method].notna()].copy()
            if cal.normal_seconds.sum()<14400 or ev.empty:continue
            for budget in BUDGETS:
                for k,n in PERSISTENCE:
                    result=threshold(cal,cal[method].to_numpy(),budget,k,n)
                    cuts.append(dict(well=well,method=method,budget=budget,k=k,n=n,**result))
                    flag,start=alarms(ev,ev[method].to_numpy(),result["threshold"],k,n)
                    row,event=metrics(ev,ev[method].to_numpy(),flag,start,58)
                    rows.append(dict(well=well,method=method,budget=budget,k=k,n=n,**row))
    cuts=pd.DataFrame(cuts);out=pd.DataFrame(rows)
    save("per_well_thresholds",cuts);save("fd_inner_candidates",out)
    # Outer settings selected only from the other wells. Fixed detector families avoid learned feature selection.
    for well in d.well.unique():
        for method in methods:
            inner=out[(out.well!=well)&(out.method==method)&(out.budget==.25)]
            if inner.empty or method in ["Missingness","ResidualSelected"]:k,n=1,1
            else:
                rank=inner.groupby(["k","n"]).agg(hits=("hits","sum"),false=("false_episodes","sum"))
                k,n=rank.sort_values(["hits","false"],ascending=[False,True],kind="stable").index[0]
            for budget in BUDGETS:
                t=cuts[(cuts.well==well)&(cuts.method==method)&(cuts.budget==budget)&(cuts.k==k)&(cuts.n==n)]
                ev=d[(d.well==well)&d.phase.eq("evaluation")&d[method].notna()].copy()
                if t.empty or ev.empty:continue
                flag,start=alarms(ev,ev[method].to_numpy(),t.threshold.iloc[0],int(k),int(n))
                ev=ev[["instance","well","folder","origin","onset","target","normal_seconds"]].copy()
                ev["method"]=method;ev["score"]=d.loc[ev.index,method];ev["flag"]=flag;ev["start"]=start
                ev["threshold"]=t.threshold.iloc[0];ev["budget"]=budget;ev["k"]=k;ev["n"]=n
                pred.append(ev)
    p=pd.concat(pred,ignore_index=True)
    p.to_parquet(OUT/"predictions.parquet",index=False)
    d.to_parquet(OUT/"scores.parquet",index=False)
    results(p)

def results(p):
    from experiments.stage_8f.inputs import FILES
    population=FILES[FILES.onset_time.notna()]
    metrics_rows=[];events=[];wells=[];classes=[]
    for (budget,method),g in p.groupby(["budget","method"]):
        g=g.reset_index(drop=True)
        def measure(q):
            return metrics(q,q.score.to_numpy(),q.flag.to_numpy(),q.start.to_numpy(),58)
        row,e=measure(g);metrics_rows.append(dict(budget=budget,method=method,**row))
        events.extend(dict(budget=budget,method=method,**v) for v in e)
        for well,q in g.groupby("well"):
            r,_=measure(q)
            denominator=population.well.eq(well).sum()
            r["coverage_adjusted_recall"]=r["hits"]/denominator if denominator else np.nan
            wells.append(dict(budget=budget,method=method,well=well,**r))
        for c,q in g.groupby("folder"):
            r,_=measure(q)
            denominator=population.folder_class.eq(c).sum()
            r["coverage_adjusted_recall"]=r["hits"]/denominator if denominator else np.nan
            classes.append(dict(budget=budget,method=method,folder=c,**r))
    a=pd.DataFrame(metrics_rows)
    save("false_alarm_budget_sweep",a)
    save("statistical_baseline_metrics",a[a.budget.eq(.25)])
    save("statistical_baseline_event_evaluation",events)
    save("statistical_baseline_class_performance",classes)
    save("statistical_baseline_well_performance",wells)
    compliance=pd.DataFrame(wells)
    compliance["violates"]=compliance.false_per_hour.gt(compliance.budget)|compliance.normal_flag_fraction.gt(.01)
    save("calibration_budget_compliance",compliance)
    primary=p[p.budget==.25]
    keys=primary.groupby(["instance","origin"]).method.nunique()
    common=keys[keys==primary.method.nunique()].index
    shared=[]
    for method,g in primary.groupby("method"):
        q=g.set_index(["instance","origin"]).loc[common].reset_index()
        row,_=metrics(q,q.score.to_numpy(),q.flag.to_numpy(),q.start.to_numpy(),58)
        shared.append(dict(method=method,**row))
    save("statistical_baseline_shared_comparison",shared)
    save("fd_frozen_settings",p[["well","method","k","n"]].drop_duplicates())
    save("calibration_coverage",pd.DataFrame(wells).query("budget==.25"))
    print(a[a.budget==.25][["method","events","hits","ap","prevalence","false_per_hour","median_lead_s"]].to_string(index=False))
if __name__=="__main__":run()

