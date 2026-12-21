"""Final plots use frozen predictions and computed well-cluster intervals only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import FIGS,TABLES
from .final_evaluation import read_predictions,common,assess

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.titlelocation":"left"})
def finish(fig,name):
    fig.savefig(FIGS/("ff_"+name+".png"),dpi=190,bbox_inches="tight");plt.close(fig)
def run():
    ci=pd.read_csv(TABLES/"bootstrap_confidence_intervals.csv").query("scope=='shared'")
    point=pd.read_csv(TABLES/"shared_population_comparison.csv").set_index("method")
    methods=point.index.tolist()
    colors={m:("#cb6325" if m.startswith("RF") else "#315d85") for m in methods}
    fig,ax=plt.subplots(2,2,figsize=(14,12),layout="constrained")
    for a,metric,title in zip(ax.flat,["ap","event_recall","false_per_hour","coverage_adjusted_recall"],
        ["Average precision; orange bars show prevalence","Event recall and 95% well-cluster interval",
         "False episodes/hour and 95% interval","Recall including uncovered development events"]):
        g=ci[ci.metric==metric].set_index("method").reindex(methods)
        for i,m in enumerate(methods):
            a.plot([g.lower95.iloc[i],g.upper95.iloc[i]],[i,i],color=colors[m],lw=2)
            a.scatter(g.estimate.iloc[i],i,c=colors[m],s=27,zorder=3)
        if metric=="ap":a.scatter(point.prevalence,range(len(methods)),marker="|",s=90,color="#d3921d")
        if metric=="false_per_hour":a.axvline(.25,color="red",ls="--")
        a.set_yticks(range(len(methods)),methods,fontsize=8);a.set_title(title,fontsize=11);a.grid(alpha=.18)
    finish(fig,"overall")
    pairs=pd.read_csv(TABLES/"paired_model_comparisons.csv")
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for a,metric in zip(ax,["ap","event_recall"]):
        g=pairs[pairs.metric==metric]
        for i,r in enumerate(g.itertuples()):
            a.plot([r.lower95,r.upper95],[i,i],c="#315d85",lw=3);a.scatter(r.estimate_difference,i,c="#c95d23",zorder=3)
        a.axvline(0,color="gray",ls="--")
        a.set_yticks(range(len(g)),g.method_a+" minus "+g.method_b,fontsize=8)
        a.set_title("Paired difference in "+metric);a.grid(alpha=.2)
    finish(fig,"paired")
    c=pd.read_csv(TABLES/"final_class_performance.csv")
    chosen=["Zup","EWMA","ResidualSelected","RF-A","RF-B","RF-C"]
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for j,m in enumerate(chosen):
        g=c[c.method==m].set_index("folder").reindex([6,7,8,9])
        ax[0].plot(range(4),g.event_recall,"o-",label=m)
        ax[1].plot(range(4),g.monitored_events,"o-",label=m)
    for a in ax:a.set_xticks(range(4),["Class 6","Class 7","Class 8","Class 9"]);a.grid(alpha=.2)
    ax[0].set_title("Descriptive recall; no class confidence claim")
    ax[1].set_title("Event coverage after initialization and calibration");ax[1].legend(fontsize=8,ncol=2)
    finish(fig,"classes")
    w=pd.read_csv(TABLES/"final_well_performance.csv")
    pivot=w.pivot(index="well",columns="method",values="event_recall")
    fig,ax=plt.subplots(figsize=(12,10),layout="constrained")
    im=ax.imshow(pivot,cmap="Blues",aspect="auto",vmin=0,vmax=1)
    ax.set_yticks(range(len(pivot)),pivot.index,fontsize=8)
    ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=75,ha="right",fontsize=8)
    ax.set_title("Per-well event recall; blanks have no monitored event")
    fig.colorbar(im,ax=ax,shrink=.6);finish(fig,"wells")
    p=read_predictions();keys=common(p)
    fig,ax=plt.subplots(figsize=(12,5),layout="constrained")
    values=[];names=[]
    for method,g in p.groupby("method"):
        q=g.set_index(["instance","origin"]).loc[keys].reset_index()
        _,e=assess(q);v=e.loc[e.hit,"lead_s"]
        if len(v):values.append(v.to_numpy());names.append(method)
    ax.boxplot(values,showfliers=True)
    for i,v in enumerate(values):ax.scatter(np.full(len(v),i+1)+np.linspace(-.07,.07,len(v)),v,s=22,color="#c95d23")
    ax.set_xticks(range(1,len(names)+1),names,rotation=30,ha="right")
    ax.set_ylabel("Seconds before exact native onset");ax.set_title("Successful leads only; sparse and conditional")
    ax.grid(alpha=.2);finish(fig,"leads")
    sweep=pd.read_csv(TABLES/"combined_budget_sweep.csv")
    fig,ax=plt.subplots(2,2,figsize=(13,9),layout="constrained")
    for m in chosen:
        g=sweep[sweep.method==m]
        ax[0,0].plot(g.false_per_hour,g.event_recall,"o-",label=m)
        ax[0,1].plot(g.false_per_hour,g.median_lead_s,"o-",label=m)
        ax[1,0].plot(g.normal_flag_fraction*100,g.event_recall,"o-",label=m)
        ax[1,1].plot(g.events/58,g.coverage_adjusted_recall,"o-",label=m)
    for a,title,x,y in [(ax[0,0],"Recall and false episodes","Achieved episodes/hour","Recall"),
        (ax[0,1],"Lead and false episodes","Achieved episodes/hour","Median lead (s)"),
        (ax[1,0],"Recall and flagged normal origins","Normal origins flagged (%)","Recall"),
        (ax[1,1],"Coverage-adjusted recall and coverage","Monitored / 58 eligible events","Warnings / 58")]:
        a.set(title=title,xlabel=x,ylabel=y);a.grid(alpha=.2)
    ax[0,0].axvline(.25,c="red",ls="--");ax[1,0].axvline(1,c="red",ls="--")
    ax[1,1].legend(fontsize=8,ncol=2);finish(fig,"budgets")
    counts=pd.read_csv(TABLES/"full_population_comparison.csv")
    fig,ax=plt.subplots(figsize=(13,6),layout="constrained")
    ax.barh(counts.method,counts.warned_events,label="Warned",color="#2d7688")
    ax.barh(counts.method,counts.missed_events,left=counts.warned_events,label="Monitored, missed",color="#bbcad4")
    ax.barh(counts.method,counts.uncovered_events,left=counts.monitored_events,label="Uncovered",color="#dbae7c")
    ax.set_xlabel("58 originally eligible development events");ax.legend(ncol=3,fontsize=8)
    finish(fig,"coverage")
    effects=pd.read_csv(TABLES/"paired_feature_effects.csv").query("lead_min==15 and wells>=4")
    effects=effects[effects.feature.isin(["T-TPT_slope","T-TPT_sd","P-MON-CKP_sd","res_T-TPT_sd","P-JUS-CKGL_sd"])]
    fig,ax=plt.subplots(figsize=(12,6),layout="constrained")
    ax.barh(effects.folder.astype(str)+" / "+effects.feature,effects.effect_size,color="#315d85")
    ax.axvline(0,c="gray");ax.set_title("Exploratory paired well effects; finite-support subset")
    ax.set_xlabel("Median difference / scaled MAD; no multiplicity-adjusted inference")
    finish(fig,"precursors")
    sensitivity=pd.read_csv(TABLES/"well_sensitivity.csv").query("scope=='shared'")
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for j,m in enumerate(chosen):
        g=sensitivity[sensitivity.method==m]
        for a,metric in zip(ax,["ap","event_recall"]):
            a.scatter(np.full(len(g),j)+np.linspace(-.08,.08,len(g)),g[metric],s=20)
            a.set_xticks(range(len(chosen)),chosen,rotation=40,ha="right");a.set_ylabel(metric)
            a.set_title("Omit one well without refitting");a.grid(alpha=.2)
    finish(fig,"sensitivity")
    previous=pd.read_csv(TABLES/"previous_stage_comparison.csv")
    fig,ax=plt.subplots(figsize=(13,6),layout="constrained")
    old=previous[previous.stage=="8D"]
    subset=pd.concat([old,previous[(previous.stage=="8F")&previous.method.isin(["RF-B","Zup"])]])
    labels=subset.stage+" / "+subset.method+"\n"+subset.evaluation
    ax.bar(range(len(subset)),subset.hits/subset.events,color=["#8f9fac"]*len(old)+["#c96928","#315d85"])
    ax.set_xticks(range(len(subset)),labels,fontsize=9)
    ax.set_ylabel("Event recall in different experimental protocols")
    ax.set_title("8D and 8F context; population, horizon and calibration changed together")
    finish(fig,"previous")
if __name__=="__main__":run()

