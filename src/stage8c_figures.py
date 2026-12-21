"""Stage 8C coverage plots. Only training wells supply signal traces."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .feature_engineering import FIGS, TABLES
from .preprocessing import read

NAVY, GREEN, GOLD, RED = "#214b73", "#007b72", "#d89b31", "#ae3948"
CLASSES = np.arange(1,10)


def table(suffix):
    return pd.read_csv(TABLES/f"all_class_{suffix}.csv")


def save(fig, suffix, title):
    fig.suptitle(title, fontsize=15, weight="bold", color="#193753")
    fig.savefig(FIGS/f"stage8c_{suffix}.png",dpi=165,bbox_inches="tight")
    plt.close(fig)


def heat(ax, frame, title, pct=False):
    a = frame.to_numpy(dtype=float)
    upper = 100 if pct else np.nanmax(a)
    ax.imshow(a,cmap="BuGn",aspect="auto",vmin=0,vmax=upper)
    ax.set_facecolor("#eff1f5")
    ax.set_xticks(np.arange(frame.shape[1]), frame.columns, rotation=25 if pct else 0,
                  ha="right" if pct else "center")
    ax.set_yticks(np.arange(frame.shape[0]),frame.index)
    for (i,j),v in np.ndenumerate(a):
        label = "—" if np.isnan(v) else (f"{v:.1f}" if pct else str(int(v)))
        ax.text(j,i,label,ha="center",va="center",color="white" if v>.6*upper else "#18344a",fontsize=9)
    ax.set_title(title)
    ax.set_ylabel("Recording class")


def counts(f):
    fig,(a,b) = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    summary = table("summary").query("split=='all' and folder>0")
    data = f.query("window==120 and horizon==300 and folder>0")
    for i,(v,name,color) in enumerate([(summary.recordings,"Real files","#879db1"),
            (data[data.split=="all"].events,"Eligible anywhere",NAVY),
            (data[data.split=="train"].set_index("folder").events.reindex(CLASSES,fill_value=0),
             "Training eligible",GREEN)]):
        rect = a.barh(CLASSES+(i-1)*.26,v,.25,label=name,color=color)
        a.bar_label(rect,padding=2,fontsize=8)
    a.set_xscale("symlog",linthresh=10)
    a.set_xticks([0,5,10,30,100,300],["0","5","10","30","100","300"])
    a.set(yticks=CLASSES,xlim=(0,600),ylabel="Recording class",title="S5 any two  ·  120 s input, within 300 s",
          xlabel="Counts (log spacing beyond 10)")
    a.legend(frameon=False,fontsize=9,loc="lower right")
    a.invert_yaxis()
    d = table("inventory").dropna(subset=["onset_time"])
    rng = np.random.default_rng(42)
    for c,g in d.groupby("folder_class"):
        mins = g.owned_history_s/60
        b.scatter(mins,c+rng.uniform(-.17,.17,len(g)),alpha=.55,s=20,color=NAVY)
        b.plot(mins.median(),c,"|",ms=18,mew=3,color=RED)
    b.axvline(7,ls="--",color=GOLD,label="7 min required at exact 300 s")
    b.set_xscale("symlog",linthresh=5)
    b.set_xticks([0,5,15,60,300,1000,4000],["0","5","15","60","300","1,000","4,000"])
    b.set(yticks=CLASSES,xlim=(-.6,6000),ylim=(9.6,.4),title="Owned normal history  ·  red marks the median",
          xlabel="Minutes to onset (log spacing beyond 5)")
    b.legend(loc="upper left",frameon=False,fontsize=8)
    save(fig,"history","Real fault recordings  |  A labelled onset may have no normal history")


def sensors():
    d = table("sensor_coverage").query("split=='all'").copy()
    d["available"] = 100-d.missing_pct
    d["normal"] = 100-d.normal_missing_pct
    d["flat"] = 100*d.normal_flat_flags/(d.normal_rows-d.normal_missing).replace(0,np.nan)
    fig,axes = plt.subplots(1,3,figsize=(15,5.3),layout="constrained")
    for ax,key,title in zip(axes,["available","normal","flat"],
                  ["Full files · finite (%)","Owned normal · finite (%)","Normal finite · flat flag (%)"]):
        heat(ax,d.pivot(index="folder",columns="sensor",values=key),title,True)
    save(fig,"sensors","Sensor coverage  |  Dash means no qualifying observations")


def windows(f):
    fig,axes = plt.subplots(1,3,figsize=(14,5),layout="constrained")
    d = f.query("split=='all' and folder>0").copy()
    d["label"] = d.window.astype(str)+"\n"+d.horizon.astype(str)
    labels = [f"{w}\n{h}" for w in [60,120,300] for h in [60,300]]
    for ax,k,title in zip(axes,["events","exact_events","exact_grid_events"],
              ["Within horizon on 15 s grid","Exact lead at native second","Exact lead also on grid"]):
        heat(ax,d.pivot(index="folder",columns="label",values=k)[labels],title)
        ax.set_xlabel("History (top) and horizon (bottom) in seconds")
    save(fig,"windows","S5 any two  |  Eligible real events, including unassigned wells")


def reasons():
    d = table("exclusion_reasons").query("split=='all' and window==120 and horizon==300 and mode=='within'")
    names = ["no labelled onset","onset outside ownership","no normal history","incomplete sensors","eligible"]
    fig,axes = plt.subplots(1,3,figsize=(13,5),layout="constrained")
    for ax,(config,policy) in zip(axes,[("S2","complete"),("S5","complete"),("S5","any_two")]):
        subset = d[(d.configuration==config)&(d.policy==policy)]
        counts = subset.pivot(index="folder",columns="reason",values="recordings").reindex(columns=names).fillna(0)
        pct = 100*counts.div(counts.sum(axis=1),axis=0)
        left = np.zeros(9)
        for label,color in zip(names,["#71768d",RED,"#a6b7c8",GOLD,GREEN]):
            ax.barh(CLASSES,pct[label],left=left,label=label,color=color)
            left += pct[label]
        assert np.allclose(left,100)
        for c,n in counts.eligible.items():
            ax.text(103,c,str(int(n)),va="center",fontsize=9)
        ax.set(yticks=CLASSES,xlim=(0,116),ylabel="Recording class",xlabel="Share of files (%)",
               title=config+" · "+policy.replace("_"," "))
        ax.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=5,frameon=False)
    save(fig,"exclusions","120 s history, within 300 s  |  Numbers at right give eligible events")


def expansion():
    data = pd.read_csv(TABLES/"potential_class_expansion.csv")
    q = data.query("window==120 and configuration=='S5' and policy=='any_two'")
    order = ["current","add_1","add_6","all"]
    fig,axes = plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
    for i,(ax,metric,title) in enumerate(zip(axes,["events","positives","negative_per_positive"],
             ["Distinct events and event wells","Positive origins","Negative origins per positive"])):
        for j,h in enumerate([60,300]):
            g = q[q.horizon.eq(h)].set_index("scenario").loc[order]
            v = g[metric] if i or not j else g.event_wells
            name = (["Events","Wells"][j] if not i else f"{h} s")
            bars = ax.bar(np.arange(4)+(j-.5)*.39,v,width=.36,color=[NAVY,GREEN][j],label=name)
            ax.bar_label(bars,fmt="%.0f",padding=2,fontsize=8)
        ax.set_xticks(range(4),["Current","+ 1","+ 6","+ 1 & 6"])
        ax.legend(frameon=False,ncol=2,loc="upper center",fontsize=9)
        ax.set_ylim(0,ax.get_ylim()[1]*1.24)
        ax.set_title(title)
        ax.grid(axis="y",alpha=.2)
    save(fig,"expansion","Training scenarios  |  120 s history, any two complete S5 channels")


def traces():
    d = table("inventory").query("split=='train' and folder_class in [1,6] and owned_history_s>=900")
    examples = d.sort_values("instance").groupby(["folder_class","well"]).head(1)
    fig,axes = plt.subplots(2,len(examples),figsize=(14,5.2),layout="constrained",sharex=True)
    for col,r in enumerate(examples.itertuples()):
        raw = read(r.instance,["timestamp","class","P-TPT","T-TPT"])
        x = raw.iloc[int(r.onset_row)-900:int(r.onset_row)]
        assert x["class"].eq(0).all() and x.timestamp.min()>=pd.Timestamp(r.owner_start)
        for i,(sensor,scale) in enumerate([("P-TPT",1e6),("T-TPT",1)]):
            ax = axes[i,col]
            ax.plot(np.arange(-900,0),x[sensor]/scale,lw=1.15,color=NAVY)
            for h,color in [(300,GREEN),(60,GOLD)]:
                ax.axvspan(-h-120,-h,color=color,alpha=.18,label=f"{h} s lead")
                ax.axvline(-h,ls="--",color=color,lw=1)
            ax.axvline(0,color=RED,lw=2)
            ax.ticklabel_format(axis="y",useOffset=False,style="plain")
            ax.grid(alpha=.15)
            ax.set_xlim(-900,10)
            ax.set_xticks([-900,-600,-300,0])
            if col==0:
                ax.set_ylabel(["P-TPT (MPa)","T-TPT (°C)"][i])
            if i==0:
                ax.set_title(f"Class {r.folder_class} · {r.well}\n{r.onset_time}",fontsize=10)
            else:
                ax.set_xlabel("Seconds to onset")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    save(fig,"traces","Training examples  |  Shading shows 120 s histories ending at exact leads")


def run():
    f = table("forecasting_eligibility").query("configuration=='S5' and policy=='any_two'")
    counts(f)
    sensors()
    windows(f)
    reasons()
    expansion()
    traces()


if __name__=="__main__":
    run()

