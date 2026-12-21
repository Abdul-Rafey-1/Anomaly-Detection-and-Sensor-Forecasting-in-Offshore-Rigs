"""Publication figures for the isolated secondary experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from experiments.stage_8f.inputs import FIGS,TABLES
from ..normalization import inputs,MIN
from .eligibility import OUT,T
from .evaluation import predictions
F=FIGS/"secondary";F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
def table(name):return pd.read_csv(T/(name+".csv"))
def finish(fig,name):
    fig.savefig(F/(name+".png"),dpi=180,bbox_inches="tight");plt.close(fig)
def run():
    metric=table("model_baseline_comparison").query("scope=='full'")
    ci=table("bootstrap_confidence_intervals").query("scope=='full'")
    p=predictions();methods=["Zup","EWMA","ResidualSelected","RF-A","RF-B","RF-C"]
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    main=pd.read_csv(TABLES/"eligibility_by_class.csv").query("configuration=='main' and stride_min==1 and folder!='all'").set_index("folder")
    second=table("eligibility").query("folder!='all'").set_index("folder")
    for i,(label,g) in enumerate([("Main",main),("Secondary",second)]):
        ax[0].bar(np.arange(4)+i*.35,g.reindex(["6","7","8","9"]).events,.33,label=label)
    ax[0].set_xticks(np.arange(4)+.17,["6","7","8","9"]);ax[0].set_ylabel("Native eligible events");ax[0].legend()
    s=table("sensor_completeness").groupby(["folder","sensor"])[["complete_positive_inputs","positive_opportunities"]].sum()
    h=(s.complete_positive_inputs/s.positive_opportunities).unstack().reindex([6,7,8,9])
    im=ax[1].imshow(h,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax[1].set_xticks(range(5),h.columns,rotation=40,ha="right");ax[1].set_yticks(range(4),["6","7","8","9"])
    ax[1].set_title("Complete sensor fraction at pre-onset origins");fig.colorbar(im,ax=ax[1]);finish(fig,"eligibility")
    fig,ax=plt.subplots(1,2,figsize=(13,6),layout="constrained")
    for a,key in zip(ax,["event_recall","false_per_hour"]):
        g=ci[ci.metric==key].set_index("method").reindex(metric.method)
        for i,r in enumerate(g.itertuples()):
            a.plot([r.lower95,r.upper95],[i,i],c="#365e85");a.scatter(r.estimate,i,c="#c36322",s=20)
        a.set_yticks(range(len(metric)),metric.method);a.set_title(key+" / 95% well-cluster interval");a.grid(alpha=.2)
    ax[1].axvline(.25,c="red",ls="--");finish(fig,"baselines")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for method,g in p[p.method.isin(methods)].groupby("method"):
        precision,recall,_=precision_recall_curve(g.target,g.score)
        ax[0].plot(recall,precision,label=method)
        ax[0].axhline(g.target.mean(),ls=":",alpha=.3)
    ax[0].set(xlabel="Recall",ylabel="Precision");ax[0].legend(fontsize=8)
    rf=metric[metric.method.str.startswith("RF")]
    ax[1].bar(rf.method,rf.event_recall,color=["#365e85","#c36322","#007f71"])
    ax[1].set_ylabel("Full-population RF event recall");finish(fig,"ablation_pr")
    mainbudget=pd.concat([pd.read_csv(TABLES/"false_alarm_budget_sweep.csv"),pd.read_csv(TABLES/"random_forest_budget_sweep.csv")])
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for method in ["Zup","RF-A","RF-B","RF-C"]:
        for label,g,style in [("main",mainbudget,"--"),("secondary",table("budget_sweep"),"-")]:
            q=g[g.method==method]
            for a,key in zip(ax,["event_recall","median_lead_s"]):
                a.plot(q.false_per_hour,q[key],style,marker=".",label=method+" "+label)
                a.set(xlabel="Achieved false episodes/hour",ylabel=key);a.grid(alpha=.2)
    ax[0].axvline(.25,c="red",ls=":");ax[1].legend(fontsize=7,ncol=2)
    fig.suptitle("Horizon changes from 15 to 30 minutes; dashed main, solid secondary")
    finish(fig,"budgets")
    matched=table("matched_configuration_comparison")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    selected=["Zup","RF-A","RF-B","RF-C"]
    for i,label in enumerate(["main","secondary"]):
        g=matched[matched.configuration==label].set_index("method").reindex(selected)
        ax[0].bar(np.arange(4)+i*.32,g.event_recall,.31,label=label)
        ax[1].bar(np.arange(4)+i*.32,g.joint_normal_false_per_hour,.31,label=label)
    for a in ax:a.set_xticks(np.arange(4)+.16,selected);a.legend()
    ax[0].set_title("Shared events/origins, own target recall");ax[1].set_title("Identical joint-normal exposure burden")
    ax[1].axhline(.25,c="red",ls="--");finish(fig,"matched")
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    classes=table("class_performance")
    for m in selected:
        q=classes[classes.method==m].set_index("folder").reindex([6,7,8,9])
        ax[0].plot(range(4),q.event_recall,"o-",label=m)
    ax[0].set_xticks(range(4),["6","7","8","9"]);ax[0].set_ylabel("Class recall; no-event values undefined");ax[0].legend()
    well=table("well_performance")
    h=well[well.method.isin(selected)].pivot(index="well",columns="method",values="event_recall")
    ax[1].imshow(h,aspect="auto",vmin=0,vmax=1,cmap="Blues")
    ax[1].set_yticks(range(len(h)),h.index,fontsize=6);ax[1].set_xticks(range(len(h.columns)),h.columns)
    finish(fig,"classes_wells")
    effect=table("signal_existence_results").query("folder==8 and lead_min==30")
    effect=effect[effect.feature.isin(["T-TPT_sd","T-TPT_slope","res_T-TPT_sd","P-MON-CKP_sd"])]
    fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
    q=effect.pivot(index="feature",columns="configuration",values="effect_size")
    q.plot.barh(ax=ax);ax.set_title("Same class-8 events and 120-minute earlier controls, 30-minute lead")
    ax.set_xlabel("Median well difference / scaled MAD; exploratory");finish(fig,"precursors")
    events=table("event_evaluation")
    examples=[]
    for hit in [True,False]:
        q=events[events.hit.eq(hit)&events.monitored.eq(True)].sort_values(["instance","method"])
        if len(q):examples.append((q.instance.iloc[0],"warned" if hit else "missed"))
    q=p[p.start&p.target.eq(0)].sort_values(["instance","origin"])
    if len(q):examples.append((q.instance.iloc[0],"false start"))
    fig,ax=plt.subplots(len(examples),1,figsize=(12,3*len(examples)),layout="constrained",squeeze=False)
    for a,(name,kind) in zip(ax.flat,examples):
        for m,g in p[(p.instance==name)&p.method.isin(["RF-A","RF-B","RF-C"])].groupby("method"):
            a.plot(g.origin,g.score,label=m);a.axhline(g.threshold.iloc[0],ls="--",alpha=.5)
            a.scatter(g.loc[g.start,"origin"],g.loc[g.start,"score"],marker="x",s=20)
        q=p[p.instance==name];onset=q.onset.iloc[0]
        if pd.notna(onset):a.axvline(onset,c="black",ls=":",label="Native onset")
        a.set_title(name+" / "+kind+" / evaluated period");a.legend(ncol=4,fontsize=7);a.grid(alpha=.2)
    finish(fig,"timelines")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    c=table("calibration_periods")
    ax[0].barh(c.well,c.calibration_hours.fillna(0));ax[0].set_xlabel("Earlier eligible calibration hours; zero means unavailable")
    ax[0].tick_params(axis="y",labelsize=6)
    for m,g in events.groupby("method"):
        if m in selected:
            lead=g.loc[g.hit.eq(True),"lead_s"]
            if len(lead):ax[1].hist(lead,bins=np.arange(0,1801,150),histtype="step",label=m)
    ax[1].axvline(900,c="gray",ls="--");ax[1].set_xlabel("Successful warning lead (s)");ax[1].legend()
    finish(fig,"calibration_leads")
    bins,_=inputs();audit=table("event_eligibility").query("folder==8 and eligible==True").sort_values("instance")
    name=audit.instance.iloc[0];onset=pd.Timestamp(audit.onset.iloc[0]);origin=(onset-30*MIN).ceil("min")
    g=bins[(bins.instance==name)&bins.origin.between(origin-90*MIN,onset)]
    fig,ax=plt.subplots(2,1,figsize=(12,6),layout="constrained")
    for a,s in zip(ax,["P-TPT","T-TPT"]):
        a.plot(g.origin,g[s],c="#365e85");a.axvspan(origin-60*MIN,origin,color="#d59e69",alpha=.2,label="60-minute history")
        a.axvspan(origin-30*MIN,origin,color="#4b91ab",alpha=.2,label="30-minute history")
        a.axvline(origin,c="gray",ls="--",label="Forecast origin")
        a.axvline(onset,c="black",ls=":",label="Native onset")
        a.set_ylabel(s+" / "+("°C" if s=="T-TPT" else "Pa"));a.grid(alpha=.2)
    ax[0].legend(ncol=4,fontsize=8);fig.suptitle(name+" / readings after origin are contextual only")
    finish(fig,"histories")
if __name__=="__main__":run()

