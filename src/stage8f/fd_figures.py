"""Saved development comparisons and deterministically chosen timelines."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from experiments.stage_8f.inputs import table,FIGS
from .statistical_baselines import OUT
def finish(fig,name):
    fig.savefig(FIGS/("fd_"+name+".png"),dpi=160,bbox_inches="tight");plt.close(fig)
def run():
    p=pd.read_parquet(OUT/"predictions.parquet")
    p=p[p.budget==.25]
    metrics=table("statistical_baseline_metrics")
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for a,key in zip(ax,["event_recall","false_per_hour"]):
        a.barh(metrics.method,metrics[key],color="#285884");a.set_xlabel(key);a.grid(alpha=.2)
    finish(fig,"comparison")
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    for method,g in p.groupby("method"):
        if g.target.sum():
            precision,recall,_=precision_recall_curve(g.target,g.score)
            ax.plot(recall,precision,label=method)
    ax.axhline(p[p.method=="Constant"].target.mean(),color="black",ls="--",label="Prevalence")
    ax.set(xlabel="Recall",ylabel="Precision",ylim=(0,1));ax.legend(fontsize=8,ncol=2)
    finish(fig,"pr")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    sweep=table("false_alarm_budget_sweep")
    for method,g in sweep.groupby("method"):
        for a,key in zip(ax,["event_recall","median_lead_s"]):
            a.plot(g.false_per_hour,g[key],".-",label=method)
            a.set(xlabel="Achieved false episodes/hour",ylabel=key)
    ax[1].legend(fontsize=7,ncol=2);finish(fig,"budget")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    well=table("statistical_baseline_well_performance").query("budget==.25")
    grid=well.pivot(index="well",columns="method",values="event_recall")
    im=ax[0].imshow(grid,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax[0].set_xticks(range(len(grid.columns)),grid.columns,rotation=90,fontsize=7)
    ax[0].set_yticks(range(len(grid)),grid.index,fontsize=7)
    ax[1].barh(grid.index,well.groupby("well").normal_hours.max().reindex(grid.index))
    ax[1].set_xlabel("Normal evaluation hours");fig.colorbar(im,ax=ax[0])
    finish(fig,"wells")
    periods=table("calibration_periods")
    scores=pd.read_parquet(OUT/"scores.parquet")
    fig,ax=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for a,method in zip(ax.flat,["Zabsolute","EWMA","CUSUM","ResidualSelected"]):
        g=scores[scores.phase=="calibration"]
        vals=[v[method].dropna().to_numpy() for _,v in g.groupby("well")]
        a.boxplot(vals,showfliers=False)
        t=table("per_well_thresholds").query("budget==.25 and k==1 and n==1 and method==@method")
        a.scatter(np.arange(1,len(vals)+1),t.set_index("well").reindex(sorted(g.well.unique())).threshold,color="red",s=15)
        a.set_title(method);a.set_xticks(range(1,len(vals)+1),sorted(g.well.unique()),rotation=90,fontsize=6)
    finish(fig,"calibration")
    # First available event/false start in lexical order for each requested category.
    events=table("statistical_baseline_event_evaluation").query("budget==.25")
    examples=[]
    for hit in [True,False]:
        e=events[events.hit.eq(hit)].sort_values(["instance","method"])
        if len(e):examples.append((e.iloc[0].well,e.iloc[0].instance))
    false=p[p.start & p.target.eq(0)].sort_values(["instance","origin"])
    if len(false):examples.append((false.well.iloc[0],false.instance.iloc[0]))
    fig,ax=plt.subplots(max(1,len(examples)),1,figsize=(12,3*max(1,len(examples))),layout="constrained",squeeze=False)
    for a,(well,name) in zip(ax.flat,examples):
        for method in ["Zabsolute","EWMA","CUSUM","ResidualSelected"]:
            q=p[(p.instance==name)&p.method.eq(method)]
            if q.empty:continue
            a.plot(q.origin,q.score/q.threshold,label=method)
            a.scatter(q.loc[q.start,"origin"],(q.score/q.threshold)[q.start],s=20,marker="x")
        q=p[p.instance==name]
        onset=q.onset.iloc[0]
        if pd.notna(onset):a.axvline(onset,color="black",ls="--",label="Native onset")
        a.axhline(1,color="gray");a.set_title(name);a.legend(fontsize=7,ncols=3);a.grid(alpha=.15)
    finish(fig,"timelines")
    effects=table("paired_feature_effects").query("lead_min==15 and wells>=4")
    effects=effects.sort_values(["folder","feature"]).groupby("folder").head(8)
    fig,ax=plt.subplots(figsize=(12,7),layout="constrained")
    ax.barh(effects.folder.astype(str)+" "+effects.feature,effects.effect_size)
    ax.set_xlabel("Median paired well difference / scaled MAD")
    ax.grid(alpha=.2);finish(fig,"effects")
    paired=table("fd_precursor_pairs").query("lead_min==15 and feature=='P-TPT_mean'")
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for j,stage in enumerate(["normal","prefault"]):
        for i,c in enumerate([6,7,8,9]):
            vals=paired[paired.folder==c].groupby("well")[stage].median()
            ax.scatter(i+j*.25+np.linspace(-.04,.04,len(vals)),vals,label=stage if i==0 else None)
    ax.set_xticks(range(4),["6","7","8","9"]);ax.set_ylabel("Normalized pressure mean by well")
    ax.legend();finish(fig,"distributions")
if __name__=="__main__":run()

