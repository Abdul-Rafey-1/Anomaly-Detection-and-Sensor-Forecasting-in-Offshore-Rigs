"""Student-facing comparisons from saved outer predictions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from experiments.stage_8f.inputs import FIGS,TABLES
from .random_forest import OUT
COLORS={"RF-A":"#275986","RF-B":"#bb551a","RF-C":"#007f71"}
def finish(fig,name):
    fig.savefig(FIGS/("fe_"+name+".png"),dpi=165,bbox_inches="tight");plt.close(fig)
def run():
    p=pd.read_parquet(OUT/"predictions.parquet");p=p[p.budget==.25]
    scores=pd.read_parquet(OUT/"scores.parquet")
    metric=pd.read_csv(TABLES/"random_forest_metrics.csv")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for method,g in p.groupby("method"):
        precision,recall,_=precision_recall_curve(g.target,g.score)
        ax[0].plot(recall,precision,label=method,color=COLORS[method])
        ax[0].axhline(g.target.mean(),ls=":",color=COLORS[method],alpha=.6)
    ax[0].set(xlabel="Recall",ylabel="Precision");ax[0].legend()
    for a in ax:a.grid(alpha=.2)
    for j,key in enumerate(["event_recall","normal_flag_fraction"]):
        ax[1].bar(np.arange(3)+j*.3,metric[key],.28,label=key)
    ax[1].set_xticks(np.arange(3)+.15,metric.method);ax[1].legend()
    finish(fig,"ablation")
    comparison=pd.read_csv(TABLES/"preliminary_model_baseline_comparison.csv").query("scope=='shared'")
    fig,ax=plt.subplots(1,2,figsize=(12,6),layout="constrained")
    for a,key in zip(ax,["event_recall","false_per_hour"]):
        a.barh(comparison.method,comparison[key],color=[COLORS.get(m,"#a9b6c5") for m in comparison.method])
        a.set_xlabel(key);a.grid(alpha=.2)
    ax[1].axvline(.25,color="red",ls="--")
    finish(fig,"baselines")
    budget=pd.read_csv(TABLES/"random_forest_budget_sweep.csv")
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for m,g in budget.groupby("method"):
        for a,key in zip(ax,["event_recall","median_lead_s"]):
            a.plot(g.false_per_hour,g[key],".-",label=m,color=COLORS[m])
            a.set(xlabel="Achieved false episodes/hour",ylabel=key);a.grid(alpha=.2)
    ax[0].legend();finish(fig,"budget")
    imp=pd.read_csv(TABLES/"random_forest_feature_importance.csv")
    fig,ax=plt.subplots(1,2,figsize=(12,6),layout="constrained")
    top=imp[imp.variant=="RF-B"].groupby("feature").importance.mean().nlargest(15).sort_values()
    ax[0].barh(top.index,top);ax[0].set_title("RF-B mean impurity importance")
    group=imp.groupby(["variant","group"]).importance.sum().unstack(fill_value=0)
    group=group.div(group.sum(axis=1),axis=0)
    group.plot.bar(stacked=True,ax=ax[1]);ax[1].set_title("Importance by feature group")
    finish(fig,"importance")
    event=pd.read_csv(TABLES/"random_forest_event_evaluation.csv").query("budget==.25")
    examples=[]
    for hit in [True,False]:
        e=event[event.hit.eq(hit)&event.monitored.eq(True)].sort_values(["instance","method"])
        if len(e):examples.append((e.instance.iloc[0],"warned" if hit else "missed"))
    q=p[p.start&p.target.eq(0)].sort_values(["instance","origin"])
    if len(q):examples.append((q.instance.iloc[0],"false start"))
    fig,ax=plt.subplots(max(1,len(examples)),1,figsize=(12,3*max(1,len(examples))),layout="constrained",squeeze=False)
    for a,(name,kind) in zip(ax.flat,examples):
        for m,g in p[p.instance==name].groupby("method"):
            a.plot(g.origin,g.score,color=COLORS[m],label=m)
            a.axhline(g.threshold.iloc[0],color=COLORS[m],ls="--",alpha=.6)
            a.scatter(g.loc[g.start,"origin"],g.loc[g.start,"score"],marker="x",c=COLORS[m])
        q=p[p.instance==name]
        onset=q.onset.iloc[0]
        if pd.notna(onset):a.axvline(onset,color="black",ls=":",label="Native onset")
        a.set_title(name+" / "+kind);a.set_ylabel("Uncalibrated score");a.legend(ncol=4,fontsize=8);a.grid(alpha=.2)
    finish(fig,"timelines")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for m,g in scores.groupby("method"):
        cal=g[g.phase=="calibration"]
        ax[0].hist(cal.score,bins=35,histtype="step",density=True,label=m,color=COLORS[m])
        e=event[(event.method==m)&event.hit.eq(True)]
        if len(e):ax[1].hist(e.lead_s,bins=10,alpha=.4,label=m,color=COLORS[m])
    ax[0].set(xlabel="Earlier calibration score",ylabel="Density");ax[0].legend()
    ax[1].set(xlabel="Successful warning lead (seconds)",ylabel="Events")
    finish(fig,"distributions")
    well=pd.read_csv(TABLES/"random_forest_well_performance.csv").query("budget==.25")
    fig,ax=plt.subplots(1,2,figsize=(12,6),layout="constrained")
    pivot=well.pivot(index="well",columns="method",values="event_recall")
    im=ax[0].imshow(pivot,aspect="auto",vmin=0,vmax=1,cmap="Blues")
    ax[0].set_yticks(range(len(pivot)),pivot.index,fontsize=8)
    ax[0].set_xticks(range(3),pivot.columns);ax[0].set_title("Event recall per well")
    for j,m in enumerate(COLORS):
        g=well[well.method==m].set_index("well").reindex(pivot.index)
        ax[1].barh(np.arange(len(pivot))+j*.23,g.normal_hours,.22,label=m,color=COLORS[m])
    ax[1].set_yticks(range(len(pivot)),pivot.index,fontsize=8)
    ax[1].set_xlabel("Normal monitoring hours");ax[1].legend()
    fig.colorbar(im,ax=ax[0]);finish(fig,"coverage")
    thresholds=pd.read_csv(TABLES/"random_forest_thresholds.csv").query("budget==.25")
    fig,ax=plt.subplots(3,1,figsize=(12,9),layout="constrained")
    for a,m in zip(ax,COLORS):
        g=scores[(scores.method==m)&scores.phase.eq("calibration")]
        groups=list(g.groupby("well"))
        a.boxplot([q.score.to_numpy() for _,q in groups],showfliers=False)
        cuts=thresholds[thresholds.method==m].set_index("well").reindex([w for w,_ in groups])
        a.scatter(np.arange(1,len(groups)+1),cuts.threshold,c="red",label="Frozen threshold")
        a.set_xticks(np.arange(1,len(groups)+1),[w for w,_ in groups],rotation=40,fontsize=7)
        a.set_title(m+" / earlier calibration only");a.legend()
    finish(fig,"thresholds")
    c=pd.read_csv(TABLES/"random_forest_class_performance.csv").query("budget==.25")
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for i,m in enumerate(COLORS):
        q=c[c.method==m].set_index("folder").reindex([6,7,8,9])
        bars=ax.bar(np.arange(4)+i*.25,q.event_recall,.24,label=m,color=COLORS[m])
        ax.bar_label(bars,labels=[f"{int(h)}/{int(e)}" for h,e in zip(q.hits,q.events)],fontsize=8)
    ax.set_xticks(np.arange(4)+.25,["6","7","8","9"]);ax.set_ylabel("Event recall; hits / monitored")
    ax.legend();finish(fig,"classes")
if __name__=="__main__":run()

