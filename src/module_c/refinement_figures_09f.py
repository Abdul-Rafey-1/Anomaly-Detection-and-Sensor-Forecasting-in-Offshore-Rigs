"""Presentation plots from frozen Stage 9F scores and saved Stage 9D forecasts."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .eligibility import TABLES as OLD_TABLES
from .figures_09d import intervals, units
from .refinement_09f import FIGS, OUT, S5, TABLES, records
from .refinement_evaluation_09f import frames, state

BLUE="#245b8c"
GOLD="#bf741c"
GREEN="#26756a"
RED="#a64046"


def read(name):
    return pd.read_csv(TABLES/(name+".csv"))


def finish(fig,name):
    FIGS.mkdir(exist_ok=True,parents=True)
    fig.savefig(FIGS/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)


def diagnostic():
    scale=read("scale_diagnostics").query("family=='Naive'")
    full=scale[scale.fold.eq("final")].set_index("sensor").loc[S5]
    extreme=read("legacy_extremes_by_well")
    wins=extreme.pivot_table(index="sensor",columns="stage",values="legacy_extreme_winners",aggfunc="sum").reindex(S5).fillna(0)
    fig,ax=plt.subplots(1,3,figsize=(15,4.4),layout="constrained")
    x=np.arange(5)
    for offset,key,label,color in [(-.24,"mad_scale","9D MAD",BLUE),(0,"iqr_scale","IQR",GOLD),
                                  (.24,"floor_scale","MAD with training floor",GREEN)]:
        y=full[key]/full.numerical_floor
        ax[0].bar(x+offset,y,width=.23,label=label,color=color)
    ax[0].set(yscale="log",ylabel="Effective scale / numerical floor",title="Final training reference scales")
    ax[0].legend(fontsize=8)
    bottom=np.zeros(5)
    for stage,color,name in [(0,BLUE,"Normal"),(1,GOLD,"Transient"),(2,RED,"Developed")]:
        values=wins[stage].to_numpy()
        ax[1].bar(x,values,bottom=bottom,label=name,color=color)
        bottom+=values
    ax[1].set(ylabel="Seconds above the frozen 9D threshold",title="Sensor supplying the maximum")
    ax[1].legend(fontsize=8)
    for j,sensor in enumerate(S5):
        g=extreme.query("sensor==@sensor and stage==0")
        ax[2].scatter(np.full(len(g),j),g.score_q99,color=BLUE,alpha=.52)
    ax[2].axhline(168114.359375,color=RED,ls="--",label="9D threshold")
    ax[2].set(yscale="symlog",ylabel="Per-well normal absolute score, 99th percentile",
              title="Cross-well variation in standardized errors")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set_xticks(x,S5,rotation=32,ha="right")
        a.grid(axis="y",alpha=.2)
    finish(fig,"scale_diagnosis")


def overview(primary):
    m=read("metrics").query("split=='validation'").set_index("method")
    shown=list(dict.fromkeys(["stage9d",primary,"iqr_max","floor_mean","Holt_rmse","ARIMA_rmse",
                             "single_P-JUS-CKGL","fixed_normal","local_Naive"]))
    labels=[s.replace("_"," ") for s in shown]
    fig,ax=plt.subplots(2,3,figsize=(16,8.5),layout="constrained")
    total=m.loc[shown]
    x=np.arange(len(total))
    for a,key,title in zip(ax.flat,["ap","coverage_adjusted_recall","recall","false_per_hour","normal_flag_fraction"],
        ["Average precision","Coverage-adjusted event recall","Abnormal seconds flagged",
         "False episodes per normal hour","Normal seconds flagged"]):
        a.bar(x,total[key],color=[GREEN if s==primary else BLUE for s in shown])
        a.set_xticks(x,labels,rotation=48,ha="right",fontsize=8)
        a.set_title(title)
        a.grid(axis="y",alpha=.2)
    ax[0,0].plot(x,total.prevalence,"k.",label="Prevalence")
    ax[0,0].legend()
    ax[1,0].axhline(.25,c="k",ls="--")
    ax[1,1].axhline(.01,c="k",ls="--")
    curve=read("validation_threshold_grid").dropna(subset=["quantile"])
    ax[1,2].plot(curve.false_per_hour,curve.coverage_adjusted_recall,"o-",c=GREEN)
    for r in curve.itertuples():
        ax[1,2].annotate(f"{r.quantile:g}",(r.false_per_hour,r.coverage_adjusted_recall),
                         xytext=(3,3),textcoords="offset points",fontsize=8)
    ax[1,2].axvline(.25,c="k",ls="--")
    ax[1,2].set(xlabel="False episodes per normal hour",ylabel="Detected / all events",
                title="Frozen training-quantile sensitivity")
    finish(fig,"validation_comparison")


def lookup(well,instance,method):
    matches=[]
    for d in records("validation",well,["Naive","SES","Holt","ARIMA"]):
        if d.instance.iloc[0]==instance:
            matches.append(d)
    return pd.concat(matches,ignore_index=True) if matches else pd.DataFrame()


def timelines(frozen):
    primary=frozen["primary"]
    setting=frozen["settings"][primary]
    e=read("event_evaluation").query("split=='validation' and method==@primary and monitored").sort_values(["folder","instance"])
    saved={}
    examples=[]
    for flag,title in [(True,"Detected event"),(False,"Missed event")]:
        d=e[e.detected.eq(flag)]
        if len(d):
            r=d.iloc[0]
            examples.append((r.well,r.instance,title))
    for well,d in frames("validation",["timestamp","instance","stage","reset",primary]):
        active,starts=state(d,primary,setting)
        d["active"],d["alarm_start"]=active,starts
        saved[well]=d
        tagged=d[d.alarm_start&d.stage.eq(0)]
        if len(tagged) and not any(t=="False alarm" for _,_,t in examples):
            examples.append((well,str(tagged.instance.iloc[0]),"False alarm"))
    if not examples:
        return
    fig,ax=plt.subplots(len(examples),3,figsize=(16,3.5*len(examples)),layout="constrained",squeeze=False)
    for axes,(well,instance,title) in zip(ax,examples):
        d=saved[well]
        d=d[d.instance.eq(instance)].copy()
        if title=="Detected event":
            hits=d.active&d.stage.isin([1,2])
        elif title=="False alarm":
            hits=d.alarm_start&d.stage.eq(0)
        else:
            hits=d[primary].notna()&d.stage.isin([1,2])
        center=d.loc[hits,"timestamp"].iloc[0]
        d=d[d.timestamp.between(center-pd.Timedelta(seconds=240),center+pd.Timedelta(seconds=300))]
        t=lookup(well,instance,primary)
        t=t[t.timestamp.between(d.timestamp.min(),d.timestamp.max())]
        chosen=[s for s in S5 if primary=="single_"+s]
        sensor=(chosen or [s for s in S5 if t[f"actual_{s}"].notna().any()])[0]
        family=next((f for f in ["Holt","ARIMA","SES"] if primary.startswith(f)),"Naive")
        axes[0].plot(t.timestamp,t[f"actual_{sensor}"],label="Actual",color=BLUE)
        axes[0].plot(t.timestamp,t[f"{family}_1_{sensor}"],label="One-step forecast",color=GOLD,ls=":")
        axes[0].set(title=f"{title} | {well} | {sensor}",ylabel=units(sensor))
        axes[0].legend(fontsize=8)
        axes[1].plot(t.timestamp,t[f"actual_{sensor}"]-t[f"{family}_1_{sensor}"],color=BLUE)
        axes[1].set(title="Arrival-time forecast residual",ylabel=units(sensor))
        axes[2].plot(d.timestamp,d[primary],color=BLUE,label=primary)
        if setting["threshold"] is not None:
            axes[2].axhline(setting["threshold"],color=RED,ls=":",label="Frozen threshold")
        hits=d.alarm_start
        axes[2].scatter(d.timestamp[hits],d.loc[hits,primary],marker="v",color=RED,label="Episode start",s=20,zorder=4)
        axes[2].legend(fontsize=8)
        axes[2].set_title("Score and alarm")
        event=e[e.instance.eq(instance)]
        onset=pd.to_datetime(event.onset.iloc[0]) if len(event) else pd.NaT
        for a in axes:
            intervals(a,d)
            if pd.notna(onset) and d.timestamp.min()<=onset<=d.timestamp.max():
                a.axvline(onset,color="black",ls="--")
            a.tick_params(axis="x",rotation=20)
    fig.suptitle("Frozen validation examples | normal green, transient amber, developed rose, unknown gray")
    finish(fig,"detection_timelines")


def commissioning_figure(frozen):
    e=read("event_evaluation").query("split=='validation' and method=='fixed_normal' and monitored")
    e=e.sort_values(["folder","instance"])
    if not len(e):
        return
    r=e[e.detected].iloc[0] if e.detected.any() else e.iloc[0]
    d=next(x for well,x in frames("validation",["timestamp","instance","stage","reset","fixed_normal","local_Naive"]) if well==r.well)
    d=d[d.instance.eq(r.instance)].copy()
    ref=pd.read_csv(OLD_TABLES/"normal_reference_instances.csv",parse_dates=["reference_start","reference_end"])
    reference=ref[ref.instance.eq(r.instance)].iloc[0]
    raw=lookup(r.well,r.instance,"fixed_normal")
    normal=raw[raw.timestamp.between(reference.reference_start,reference.reference_end)]
    sensor=next(s for s in S5 if normal[f"actual_{s}"].notna().all())
    level=normal[f"actual_{sensor}"].iloc[:150].median()
    first=d.loc[d.fixed_normal.notna()&d.stage.isin([1,2]),"timestamp"].iloc[0]
    active,starts=state(d,"fixed_normal",frozen["settings"]["fixed_normal"])
    target_start=d.loc[starts&d.stage.isin([1,2]),"timestamp"]
    center=target_start.iloc[0] if len(target_start) else first
    view=d.timestamp.between(center-pd.Timedelta(seconds=300),center+pd.Timedelta(seconds=480))
    x=d[view]
    ys=raw[raw.timestamp.between(x.timestamp.min(),x.timestamp.max())]
    fig,ax=plt.subplots(1,3,figsize=(15,4.4),layout="constrained")
    col=f"actual_{sensor}"
    ax[0].plot(normal.timestamp,normal[col],color=BLUE,label="Certified normal")
    ax[0].axvspan(normal.timestamp.iloc[0],normal.timestamp.iloc[149],color=BLUE,alpha=.16,label="Fit")
    ax[0].axvspan(normal.timestamp.iloc[150],normal.timestamp.iloc[-1],color=GOLD,alpha=.22,label="Residual scale")
    ax[0].set_title("Separate commissioning stages")
    ax[1].plot(ys.timestamp,ys[col],color=BLUE,label="Actual")
    ax[1].plot(ys.timestamp,ys[f"Naive_1_{sensor}"],ls=":",color=GOLD,label="Updated forecast")
    ax[1].axhline(level,color=GREEN,ls="--",label="Fixed forecast")
    ax[1].set_title(f"Later monitoring | {r.well} | {sensor}")
    for a in ax[:2]:
        a.set_ylabel(units(sensor))
    for method,color,label in [("fixed_normal",GREEN,"Fixed"),("local_Naive",GOLD,"Updated")]:
        setting=frozen["settings"][method]
        ax[2].plot(x.timestamp,x[method],color=color,label=label)
        if setting["threshold"] is not None:
            ax[2].axhline(setting["threshold"],color=color,ls=":",label=label+" threshold")
        _,starts=state(d,method,setting)
        selected=d[starts&view.to_numpy()]
        ax[2].scatter(selected.timestamp,selected[method],color=color,marker="v",s=18)
    ax[2].set(yscale="symlog",title="Matched local detector scores",ylabel="Trailing standardized RMSE")
    onset=pd.to_datetime(r.onset)
    for a in ax[1:]:
        intervals(a,x)
        if pd.notna(onset) and x.timestamp.min()<=onset<=x.timestamp.max():
            a.axvline(onset,color="black",ls="--",label="Observed onset")
    for a in ax:
        a.legend(fontsize=7)
        a.tick_params(axis="x",rotation=22)
    finish(fig,"fixed_and_updated")


def run():
    frozen=json.loads((OUT/"frozen.json").read_text())
    diagnostic()
    overview(frozen["primary"])
    timelines(frozen)
    commissioning_figure(frozen)


if __name__=="__main__":
    run()
