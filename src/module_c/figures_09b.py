"""Stage 9B plots sourced from training data and frozen descriptive summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from .eligibility import FIGS,population
from .preprocessing import OUT,S5,recording,LOCAL,initialization
from .temporal_features import CORE,window_features
from .normal_reference import read_table,standardized_levels
from .figures import COLORS,spans

DEST=FIGS/"9b"
def finish(fig,name):
    DEST.mkdir(exist_ok=True,parents=True)
    fig.savefig(DEST/(name+".png"),dpi=165,bbox_inches="tight")
    plt.close(fig)

def trajectories():
    pop=population().set_index("instance",drop=False)
    cases=read_table("raw_examples")
    names=[]
    for c,weak in [(2,False),(6,True),(4,False)]:
        g=cases[cases.folder==c]
        names.append(g.iloc[-1 if weak else 0].instance)
    scaling=read_table("anomaly_scaling_diagnostics").query("window==60 and configuration=='S5'")
    fig,ax=plt.subplots(3,4,figsize=(16,9),layout="constrained")
    for row,name in enumerate(names):
        r=pop.loc[name];t,x,y,_=recording(r)
        i=int(np.flatnonzero(np.isin(y,[1,2]))[0])
        sl=slice(max(0,i-400),min(len(y),i+450))
        tz=t[sl];z=x[sl];stage=y[sl]
        f,m=window_features(z,60)
        j=0
        unit="Pa"
        for a in ax[row]:
            spans(a,tz,stage);a.axvline(t[i],c="black",ls="--",lw=.8)
            a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"));a.tick_params(axis="x",labelrotation=28)
            a.grid(alpha=.18)
        a,b,c,d=ax[row]
        a.plot(tz,z[:,j],c="#263f68",lw=1,label="Native")
        a.plot(tz,f[S5[j]+"_latest"],c="#009780",ls="--",lw=1,label="Complete history")
        a.set_title(f"Class {r.folder_class} / {r.well} / P-TPT [{unit}]");a.legend(fontsize=7)
        v=pd.Series(z[:,j])
        b.plot(tz,v.rolling(61).mean(),label="Mean");b2=b.twinx()
        b2.plot(tz,f["P-TPT_sd"],c="#df7828",label="SD")
        b.set_title("Trailing mean and SD [Pa]");b.legend(fontsize=7);b2.legend(loc="lower right",fontsize=7)
        c.plot(tz,f["P-TPT_slope"],label="Slope")
        c.plot(tz,f["P-TPT_max_rate"],label="Max step")
        c.set_title("Trend and maximum rate [Pa/s]");c.legend(fontsize=7)
        levels=standardized_levels(f,scaling)
        d.plot(tz,levels["P-TPT_latest"],label="Global deviation")
        d.plot(tz,f.temperature_pressure_corr,label="P-TPT / T-TPT r")
        d.set_title("Normalized deviation and correlation");d.legend(fontsize=7)
    fig.suptitle("Training examples · normal green, transient amber, developed red, unknown gray")
    finish(fig,"trajectories")

def summary():
    d=pd.read_parquet(OUT/"descriptive.parquet")
    n=pd.read_parquet(OUT/"normal_S5_60s.parquet")
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    for j,s in enumerate(S5):
        q=n[s+"_latest"].dropna()
        axes[0].hist(q.clip(-7,7),bins=35,histtype="step",density=True,label=s)
    axes[0].set_title("Global robust training-normal levels (display clipped)");axes[0].legend(fontsize=7)
    v=d[d.window.eq(60)].groupby(["well","stage"])["P-TPT_max_rate"].median().reset_index()
    axes[1].boxplot([v.loc[v.stage.eq(i),"P-TPT_max_rate"].dropna()
                     for i in range(3)],tick_labels=["Normal","Transient","Developed"])
    axes[1].set_title("Well medians of maximum native rate [Pa/s]")
    a=read_table("reference_adaptation_comparison")
    for j,s in enumerate(S5):
        q=a[a.sensor==s]
        axes[2].scatter(q.fixed,q.adaptive,s=12,alpha=.55,label=s)
    axes[2].set(xscale="symlog",yscale="symlog",xlabel="Fixed absolute deviation",ylabel="Adaptive absolute deviation",title="Earlier 300 readings vs frozen normal block")
    low,high=axes[2].get_xlim();axes[2].plot([low,high],[low,high],c="gray",ls=":")
    axes[2].legend(fontsize=6)
    finish(fig,"references_and_stages")
    r=n[CORE].corr(method="spearman",min_periods=100)
    fig,ax=plt.subplots(figsize=(10,9),layout="constrained")
    im=ax.imshow(r,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(r)),r.columns,rotation=85,fontsize=6);ax.set_yticks(range(len(r)),r.columns,fontsize=6)
    ax.set_title("Spearman correlation on sampled training-normal windows")
    fig.colorbar(im,ax=ax,shrink=.7);finish(fig,"correlations")
    c=read_table("anomaly_context_comparison")
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for (s,m),g in c[c.configuration.isin(["S2","S5"])].groupby(["split","configuration"]):
        q=g[g.reference=="global"]
        axes[0].plot(q.window,q.abnormal_hours,"o-",label=s+" "+m)
    axes[0].set(xlabel="Elapsed context (s)",ylabel="Abnormal monitoring hours",title="Coverage under native sampling");axes[0].legend(fontsize=7)
    e=read_table("detection_delay_eligibility").query("window==60 and configuration=='S5'")
    e.groupby(["folder","reference"]).delay_eligible.sum().unstack().plot.bar(ax=axes[1])
    axes[1].set_title("Delay population with features at observed onset");axes[1].set_ylabel("Event recordings")
    q=read_table("anomaly_preprocessing_coverage").query("window==60 and split=='train' and reference=='global' and configuration=='S5'")
    q.set_index("folder")[["eligible_normal","eligible_transient","eligible_developed","missing_or_warmup"]].plot.bar(stacked=True,ax=axes[2],legend=False)
    axes[2].set_title("S5 training seconds by class");axes[2].legend(["Normal","Transient","Developed","Unavailable"],fontsize=7)
    finish(fig,"coverage")

if __name__=="__main__":trajectories();summary()

