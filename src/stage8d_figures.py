"""Stage 8D. Aggregate allocation charts and development-only model diagnostics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .feature_engineering import FIGS
from .stage8d_data import DATA, TABLES, CLASSES, MANIFEST, read

NAVY,TEAL,RED,GOLD = "#185683","#007c68","#aa3747","#d18a27"
COLORS = {"RF":NAVY,"XGB":TEAL,"LGBM":RED}
H = (300,60)


def table(key):
    return pd.read_csv(TABLES/f"stage8d_{key}.csv")


def scores(trial,split):
    assert split in ["validation","oof"]
    return pd.read_parquet(DATA/f"{split}_scores_{trial}.parquet")


def save(fig,key,title):
    fig.suptitle(title,color="#14304b",fontsize=15,weight="bold")
    fig.savefig(FIGS/f"stage8d_{key}.png",dpi=165,bbox_inches="tight")
    plt.close(fig)


def bars(ax,labels,series,title,fmt="%.0f"):
    for i,(name,v,color) in enumerate(series):
        w = .8/len(series)
        b = ax.bar(np.arange(len(labels))+(i-(len(series)-1)/2)*w,v,w*.95,label=name,color=color)
        ax.bar_label(b,fmt=fmt,fontsize=8,padding=2)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_title(title)
    ax.set_ylim(0,max(.01,ax.get_ylim()[1]*1.27))
    ax.legend(loc="upper center",frameon=False,fontsize=9,ncol=len(series))
    ax.grid(axis="y",alpha=.18)


def allocation(manifest):
    fig,axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    d = manifest[manifest.folder_class>0]
    counts = lambda f:f.folder_class.value_counts().reindex(CLASSES[1:],fill_value=0)
    bars(axes[0,0],CLASSES[1:],[("Previous",counts(d[d.original_file]),NAVY),("Expanded",counts(d),TEAL)],
         "Eligible events by class · S5 any two")
    splits = ["train","validation","test"]
    bars(axes[0,1],splits,[("Events",d.groupby("split").size()[splits],NAVY),
        ("All wells",manifest.groupby("split").well.nunique()[splits],GOLD),
        ("Event wells",d.groupby("split").well.nunique()[splits],TEAL)],"Whole-well allocation")
    x = pd.crosstab(d.split,d.folder_class).loc[splits]
    ax = axes[1,0]
    ax.imshow(x,aspect="auto",cmap="Blues")
    for (i,j),n in np.ndenumerate(x.to_numpy()):
        ax.text(j,i,n,ha="center",va="center",color="white" if n>13 else "#12283b")
    ax.set(yticks=range(3),yticklabels=splits,xticks=range(7),xticklabels=x.columns,
           title="Event support by fault class")
    data = table("matched_finalists").query("model=='RF' and split=='oof' and cutoff=='own_oof' and trained_on=='original'")
    new = table("classifier_comparison").query("research")
    def ratio(frame):
        return [1/frame[frame.horizon==h].prevalence.item()-1 for h in H]
    bars(axes[1,1],["300 s","60 s"],[("Previous",ratio(data),NAVY),("Expanded",ratio(new),TEAL)],
         "Training negatives per positive · 120 s history")
    save(fig,"population","Population and eligibility  |  Test counts describe coverage only")


def traces(manifest):
    d = manifest[(manifest.split=="train") & manifest.folder_class.isin([1,5,6,9])]
    d = d.sort_values("instance").drop_duplicates("folder_class").sort_values("folder_class")
    fig,axes = plt.subplots(2,4,figsize=(14,5),layout="constrained",sharex=True)
    for col,r in enumerate(d.itertuples()):
        raw = read(r.instance,["timestamp","class","P-TPT","T-TPT"])
        g = raw.iloc[int(r.onset_row)-900:int(r.onset_row)]
        assert g["class"].eq(0).all() and g.timestamp.min()>=pd.Timestamp(r.owner_start)
        for i,(s,scale) in enumerate([("P-TPT",1e6),("T-TPT",1)]):
            ax = axes[i,col]
            ax.plot(np.arange(-len(g),0),g[s]/scale,color=NAVY,lw=1.3)
            ax.axvspan(-420,-300,color=TEAL,alpha=.2,label="300 s lead")
            ax.axvspan(-180,-60,color=GOLD,alpha=.2,label="60 s lead")
            ax.axvline(0,color=RED,ls="--")
            ax.set(xlim=(-900,5),xticks=[-900,-600,-300,0])
            ax.ticklabel_format(axis="y",useOffset=False,style="plain")
            ax.grid(alpha=.2)
            if not i:
                ax.set_title(f"Class {r.folder_class} · {r.well}\n{r.onset_time}",fontsize=10)
            else:
                ax.set_xlabel("Seconds to onset")
            if not col:
                ax.set_ylabel(["P-TPT (MPa)","T-TPT (°C)"][i])
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",frameon=False,ncol=2)
    save(fig,"traces","Added classes on training wells  |  Shaded 120 s histories at exact native leads")


def comparison(v,c):
    fig,axes = plt.subplots(2,3,figsize=(13,6.8),layout="constrained")
    for i,h in enumerate(H):
        names = list(COLORS)
        val = v[v.finalist & v.horizon.eq(h)].set_index("model").loc[names]
        train = c[c.trial.isin(val.trial)].set_index("model").loc[names]
        for j,(label,field,fmt) in enumerate([("AP / prevalence","lift","%.2f"),
                ("Events warned (%)","rate","%.1f"),("False episodes per hour","false_per_hour","%.3f")]):
            series = []
            for name,d,color in [("Grouped",train,NAVY),("Validation",val,TEAL)]:
                d = d.assign(lift=d.ap/d.prevalence,rate=100*d.event_recall)
                series.append((name,d[field],color))
            ax = axes[i,j]
            bars(ax,names,series,f"{h} s · {label}",fmt)
            if j!=1:
                ax.axhline(1 if j==0 else .25,ls=":",color=RED)
    save(fig,"classifiers","S5 finalists  |  Dotted lines mark constant AP and the false-start limit")


def curves(v):
    fig,axes = plt.subplots(2,3,figsize=(14,7),layout="constrained")
    curves = table("thresholds")
    for i,h in enumerate(H):
        for r in v[v.finalist & v.horizon.eq(h)].itertuples():
            color = COLORS[r.model]
            for j,split in enumerate(["oof","validation"]):
                d = scores(r.trial,split)
                p,rec,_ = precision_recall_curve(d.target,d.score)
                ax = axes[i,j]
                ax.step(rec[:-1],100*p[:-1],where="post",label=r.model,color=color,lw=1.5)
                if r.model=="RF":
                    ax.axhline(100*d.target.mean(),color="0.3",ls="--",label="Prevalence")
                ax.set(xlabel="Recall",ylabel="Precision (%)",xlim=(0,1),
                       title=f"{h} s · "+["Grouped training","Validation"][j])
                ax.set_yscale("symlog",linthresh=.01)
            ax = axes[i,2]
            q = curves[(curves.trial==r.trial)&(curves.normal_flag_fraction<=.01)]
            # Upper envelope by budget. Keep the actual frozen threshold marked separately.
            q = q.sort_values("false_per_hour")
            ax.step(np.r_[q.false_per_hour,max(1,q.false_per_hour.max())],
                    100*np.r_[q.event_recall.cummax(),q.event_recall.max()],where="post",color=color,label=r.model)
            point = q.iloc[np.argmin(abs(q.threshold.to_numpy()-r.threshold))]
            ax.scatter(point.false_per_hour,point.event_recall*100,color=color,s=45,edgecolor="white",zorder=4)
            ax.set(title=f"{h} s · Grouped budget curve",xlabel="False-start budget per normal hour",
                   ylabel="Best event recall (%)",xlim=(0,1))
        axes[i,2].axvline(.25,color="0.4",ls="--")
        for ax in axes[i]:
            ax.grid(alpha=.18)
            ax.legend(fontsize=8,loc="upper right",framealpha=.8)
    save(fig,"curves","Precision–recall and grouped alarm budgets  |  Dots show frozen operating points")


def sensitivity(v):
    selected = v[v.research].trial
    fig,axes = plt.subplots(1,3,figsize=(14,5.7),layout="constrained",width_ratios=[1,1.3,1.7])
    for ax,name,title in zip(axes[:2],["class","well"],["Fault class","Training well"]):
        d = table(name+"_performance")
        d = d[d.trial.isin(selected)&d.split.eq("oof") & d.events.gt(0)].copy()
        d["h"] = d.trial.str.split("_").str[0]
        labels = sorted(d.value.unique())
        mat = d.pivot(index="value",columns="h",values="event_recall").loc[labels,["300","60"]]
        ax.imshow(mat,aspect="auto",cmap="BuGn",vmin=0,vmax=1)
        for r in d.itertuples():
            ax.text(int(r.h=="60"),labels.index(r.value),f"{r.hits}/{r.events}",ha="center",va="center",
                    color="white" if r.event_recall>.6 else "#132634",fontsize=9)
        ax.set(yticks=range(len(labels)),yticklabels=labels,xticks=[0,1],xticklabels=["300 s","60 s"],title=title)
    p = table("permutation")
    ax = axes[2]
    for i,h in enumerate(H):
        g = p[p.horizon==h].groupby("sensor").ap_drop.mean()
        base = v[v.research & v.horizon.eq(h)].ap.item()
        ax.barh(np.arange(len(g))+(i-.5)*.36,100*g/base,height=.35,color=[NAVY,TEAL][i],label=f"{h} s")
    ax.set_yticks(np.arange(len(g)),g.index)
    ax.axvline(0,color="0.3",lw=.8)
    ax.set(title="Validation permutation sensitivity",xlabel="Mean AP loss (% of original AP)")
    ax.legend(frameon=False)
    ax.grid(axis="x",alpha=.2)
    save(fig,"sensitivity","Research forests  |  Grouped hits / events and within-recording sensor shifts")


def timelines(v):
    fig,axes = plt.subplots(2,2,figsize=(12,6.4),layout="constrained")
    control = v[(v.model=="original")&(v.horizon==300)].iloc[0]
    old = scores(control.trial,"validation")
    hit = old[old.start & old.target.eq(1)].iloc[0]
    cases = [(control,"S2 control · warning"),(v[v.research & v.horizon.eq(300)].iloc[0],"S5 · missed"),
             (v[v.research & v.horizon.eq(60)].iloc[0],"S5 · missed"),
             (v[v.research & v.horizon.eq(60)].iloc[0],"S5 · false start")]
    for j,(ax,(r,title)) in enumerate(zip(axes.flat,cases)):
        d = scores(r.trial,"validation")
        if j<3:
            anchor = hit.onset
            g = d[d.instance==hit.instance]
            ax.axvspan(-r.horizon,0,color=GOLD,alpha=.18)
            ax.set_xlim(-330,5)
            ax.set_xlabel("Seconds relative to first transient")
        else:
            false = d[d.start & d.target.eq(0)]
            center = false.iloc[len(false)//2]
            anchor = center.origin
            g = d[(d.instance==center.instance) & ((d.origin-anchor).abs()<=pd.Timedelta(seconds=300))]
            ax.set_xlabel("Seconds relative to false start")
        x = (g.origin-anchor).dt.total_seconds()
        ax.scatter(x,g.score,s=16,color=NAVY,label="Score")
        ax.scatter(x[g.start],g.loc[g.start,"score"],marker="^",s=60,color=RED,label="New start")
        ax.axvline(0,color=RED,ls=":")
        ax.axhline(r.threshold,color="0.25",ls="--",label=f"Cut {r.threshold:.4f}")
        ax.set(title=f"{title} · {r.horizon} s · {g.well.iloc[0]} · {anchor}",ylabel="Uncalibrated score")
        ax.legend(fontsize=8,frameon=True,ncol=3,loc="upper left")
        ax.margins(y=.22)
        ax.grid(alpha=.17)
    save(fig,"timelines","Validation  |  Three views of one class-5 onset and a normal recording")


def matched():
    data = table("matched_finalists").query("cutoff=='own_oof' and model=='RF'")
    fig,axes = plt.subplots(2,2,figsize=(12,6),layout="constrained")
    for i,h in enumerate(H):
        d = data[data.horizon==h].sort_values(["split","events"])
        for j,(field,title,fmt) in enumerate([("ap","Average precision (%)","%.3f"),
                                             ("hits","Events warned","%.0f")]):
            series = [(name, d.loc[d.trained_on==key,field]*(100 if not j else 1),color)
                      for key,name,color in [("original","Original training",NAVY),("expanded","Expanded training",TEAL)]]
            bars(axes[i,j],["Grouped\n55 events","Validation\n5 events","Validation\n12 events"],
                 series,f"{h} s · {title}",fmt)
    save(fig,"matched","Same forest settings and held-out origins  |  Cutoffs developed on each training population")


def run():
    m = pd.read_csv(MANIFEST)
    v = table("validation_metrics")
    allocation(m)
    traces(m)
    comparison(v,table("classifier_comparison"))
    matched()
    curves(v)
    sensitivity(v)
    timelines(v)


if __name__=="__main__":
    run()

