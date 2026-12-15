"""Module B figures. Read saved scores, never refit or adjust thresholds."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .feature_engineering import (TABLES,FIGS,CACHE,HORIZONS,STRIDE,SENSORS,W,load,temporal_features)


def save(fig,name):
    fig.savefig(FIGS/(name+".png"),dpi=160)
    plt.close(fig)


def feature_plot():
    m = pd.read_csv(TABLES/"fault_origin_inventory.csv")
    r = m[(m.split=="train") & (m.horizon==300) & (m.folder==2) & (m.positives>0)].iloc[0]
    d = load(r.instance)
    onset = int(np.flatnonzero(d["class"].fillna(0).ne(0))[0])
    lo,hi = max(0,onset-600),min(len(d),onset+121)
    rel = np.arange(lo,hi)-onset
    idx = np.arange(max(W-1,lo),onset,STRIDE)
    eligible = [i for i in idx if (d.iloc[i-W+1:i+1]["class"].eq(0).all()
                and d.evaluation_owner.iloc[i-W+1:i+1].all() and
                d[SENSORS].iloc[i-W+1:i+1].notna().all().all())]
    f = temporal_features(d,eligible)
    fig,axes = plt.subplots(2,4,figsize=(16,6.4),layout="constrained")
    for ax,s in zip(axes,SENSORS):
        scale,unit = (1e6,"MPa") if s=="P-TPT" else (1,"°C")
        ax[0].plot(rel,d[s].iloc[lo:hi]/scale,label="Native reading",lw=1)
        ax[0].plot(np.array(eligible)-onset,f[s+"_mean"]/scale,label="Trailing mean",lw=1)
        ax[0].legend(fontsize=8)
        ax[0].set(title=s,ylabel=unit)
        for panel,k,label in zip(ax[1:],["sd","net","max_rate"],["SD","Net change","Max absolute rate"]):
            panel.plot(np.array(eligible)-onset,f[s+"_"+k]/scale)
            panel.set(title=f"{s} · {label}",ylabel=unit+"/s" if k=="max_rate" else unit)
        for panel in ax:
            panel.axvline(0,ls="--",color="#b34435")
            panel.axvspan(-300,0,alpha=.08,color="orange")
            panel.set_xlabel("Seconds relative to first abnormal label")
    fig.suptitle(f"{r.instance} · trailing features stop before onset")
    save(fig,"fault_pre_onset_features")


def run():
    feature_plot()
    metric = pd.read_csv(TABLES/"fault_forecasting_metrics.csv",dtype={"folder":str})
    events = pd.read_csv(TABLES/"fault_event_evaluation.csv",parse_dates=["first_warning","onset"])
    imp = pd.read_csv(TABLES/"fault_feature_importance.csv")
    fig,axes = plt.subplots(2,2,figsize=(9,7),layout="constrained")
    pr,pax = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    examples = {}
    for split in ["test","validation"]:
        for j,h in enumerate(HORIZONS):
            i = ["validation","test"].index(split)
            m = metric[(metric.split==split)&(metric.horizon==h)&(metric.model=="RF")&(metric.folder=="all")].iloc[0]
            matrix = np.array([[m.tn,m.fp],[m.fn,m.tp]],dtype=int)
            ax = axes[i,j]
            ax.imshow(np.log1p(matrix),cmap="Blues")
            for (y,x),v in np.ndenumerate(matrix):
                ax.text(x,y,f"{v:,}",ha="center",va="center",color="white" if np.log1p(v)>np.log1p(matrix.max())*.6 else "black")
            ax.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="Actual",title=f"{split} · {h} s")
            g = pd.read_parquet(CACHE/f"scores_{split}_{h}.parquet")
            p,r,_ = precision_recall_curve(g.target,g.probability)
            ax = pax[i,j]
            ax.step(r,p,where="post",label=f"RF · AP {m.pr_auc_ap:.4f}")
            ax.axhline(m.prevalence,color="grey",ls="--",label="No-fault AP / prevalence")
            if m.tp+m.fp:
                ax.scatter(m.recall,m.precision,color="#b34435",label="Frozen threshold",zorder=4)
            ax.set(title=f"{split} · {h} s",xlabel="Recall",ylabel="Precision",ylim=(-.02,1.04))
            ax.legend(fontsize=8)
            e = events[(events.split==split)&(events.horizon==h)&(events.model=="RF")&events.eligible]
            for title, candidates in [("Successful warning",e[e.hit]),("Missed fault",e[~e.hit])]:
                if title not in examples and len(candidates):
                    row = candidates.iloc[0]
                    examples[title] = (split,h,row.instance,row.onset,g[g.instance.eq(row.instance)].copy(),m.threshold)
            false = g[g.episode_start & g.target.eq(0)]
            if "False alarm" not in examples and len(false):
                row = false.iloc[0]
                examples["False alarm"]=(split,h,row.instance,row.origin,g[g.instance.eq(row.instance)].copy(),m.threshold)
    save(fig,"fault_confusion"); save(pr,"fault_precision_recall")
    fig,axes = plt.subplots(1,len(examples),figsize=(5.1*len(examples),4),layout="constrained",squeeze=False)
    for ax,(title,(split,h,instance,center,g,threshold)) in zip(axes[0],examples.items()):
        rel = (g.origin-center).dt.total_seconds()
        ix = rel.between(-max(360,h+60),120)
        view = g[ix].set_index("origin").probability
        # Reindex only for plotting; missing/after-onset scores stay blank.
        if len(view):
            line = view.reindex(pd.date_range(view.index.min(),view.index.max(),freq=f"{STRIDE}s"))
            ax.step((line.index-center).total_seconds(),line,where="post",color="#246b84")
        ax.axhline(threshold,ls="--",color="orange",label="Threshold")
        starts = g[ix & g.episode_start]
        ax.scatter((starts.origin-center).dt.total_seconds(),starts.probability,color="#aa3752",s=25,label="Episode start")
        if title!="False alarm":
            ax.axvline(0,color="black",ls=":",label="Onset")
            ax.axvspan(-h,0,color="orange",alpha=.08)
        ax.set(title=f"{title} · {split} · {h} s\n{instance}",xlabel="Seconds relative to "+("false alarm start" if title=="False alarm" else "onset"),
               ylabel="RF positive-class score",ylim=(-.03,1.03),xlim=(-max(360,h+60),120))
        ax.legend(fontsize=8)
    save(fig,"fault_warning_examples")
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for j,h in enumerate(HORIZONS):
        top = imp[imp.horizon.eq(h)].sort_values("importance")
        axes[0,j].barh(top.feature,top.importance,color="#246b84")
        axes[0,j].set(title=f"{h} s forest",xlabel="Impurity-based feature importance")
        ax = axes[1,j]
        for split in ["validation","test"]:
            leads = events.loc[(events.horizon==h)&(events.model=="RF")&events.hit&(events.split==split),"lead_s"]
            if len(leads):
                ax.hist(leads,bins=np.linspace(0,h,11),alpha=.55,label=split)
        if ax.patches:
            ax.legend()
        else:
            ax.text(.5,.5,"No matched events",transform=ax.transAxes,ha="center")
        ax.set(title="First matched warning",xlabel="Lead time (s)",ylabel="Events",xlim=(0,h))
    save(fig,"fault_importance_leads")


if __name__=="__main__":
    run()

