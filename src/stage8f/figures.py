"""Development-only plots. The example is the first class-9 file with sustained joint support."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import FIGS, table
from .temporal_features import OUT, read, SENSORS, METHODS

BLUE, TEAL, GOLD = "#375986","#00806c","#c65816"
COLORS = [BLUE,GOLD,TEAL]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlelocation":"left","axes.titleweight":"bold",
                     "axes.labelcolor":"#233547","axes.formatter.useoffset":False,
                     "font.size":10,"legend.frameon":False})


def finish(fig, title, filename):
    fig.suptitle(title, fontsize=15, fontweight="bold",color="#16324a")
    fig.savefig(FIGS/("fb_"+filename+".png"), dpi=175,bbox_inches="tight")
    plt.close(fig)


def layout(n,m,h):
    return plt.subplots(n,m,figsize=(12,h),layout="constrained",squeeze=False)


def timed(ax):
    ax.axvspan(-15,0,color="#edc776",alpha=.22)
    ax.axvline(0,ls="--",color="#962e29")
    ax.set(xlim=(-180,3),xlabel="Minutes relative to onset")
    ax.grid(alpha=.18)


def traces(meta):
    name = "9/WELL-00042_20141217142745.parquet"
    g = meta.loc[meta.instance.eq(name)]
    t = (g.origin-g.onset).dt.total_seconds()/60
    s = "P-TPT"
    fig, ax = layout(3,1,7)
    fig2, a = layout(2,2,6)
    for i,(m,c) in enumerate(zip(METHODS,COLORS)):
        latest = read(m+"_candidates").loc[g.index,s+"_latest"]
        axis = ax[i,0]
        axis.plot(t, latest/1000 if i==0 else latest, color=c)
        axis.set_ylabel(["Pressure (kPa)","Fixed (SD)","Trailing (SD)"][i])
        timed(axis)
        if i:
            cols = [s+"_mean",s+"_sd"]
            stats = pd.read_parquet(OUT/f"{m}_windows.parquet",columns=cols).loc[g.index]
            for j,key in enumerate(cols):
                p = a[j,i-1]
                p.plot(t,stats[key]/1000,color=c)
                p.set_title(m.capitalize()+" reference "+["mean","SD"][j]+" (kPa)")
                timed(p)
    finish(fig,"WELL-00042  /  17 Dec 2014    •    P-TPT minute endpoints before class 9", "levels")
    finish(fig2,"WELL-00042    •    The local reference ends 30 minutes before each origin", "references")
    fig,ax = layout(2,2,6)
    x = read("trailing_features").loc[g.index]
    for a,key,title in zip(ax.flat[:3],[s+"_slope",s+"_recent","pressure_drop"],
          ["P-TPT trend (reference SD/min)","P-TPT last 5 minus 30 min (reference SD)",
           "TPT to choke pressure contrast (scaled)"]):
        a.plot(t,x[key],color=TEAL)
        a.set_title(title)
        timed(a)
    a = ax[1,1]
    a.plot(t,x.pt_corr,color=BLUE,label="T-TPT")
    a.plot(t,x.pressure_corr,color=GOLD,label="P-MON-CKP")
    a.legend(loc="lower left",ncols=2,fontsize=8)
    a.set_ylim(-1.25,1.05)
    a.set_title("30-minute Pearson correlation with P-TPT")
    timed(a)
    finish(fig,"WELL-00042    •    Trailing features  |  shaded last 15 minutes before class 9","features")


def summaries():
    fig,ax = layout(1,2,4.6)
    c = table("normalization_coverage")
    a = table("feature_availability")
    for j,(method,color) in enumerate(zip(METHODS,COLORS)):
        g = c[(c.method==method)&c.folder.isin(["6","7","8","9"])]
        bar = ax[0,0].bar(np.arange(4)+(j-1)*.26,g.events,.25,color=color,label=method.title())
        ax[0,0].bar_label(bar,fontsize=9)
        ratios = a[(a.method==method)&a.feature.str.endswith("_mean")].fraction_all
        ax[0,1].barh(np.arange(5)+(j-1)*.26,ratios*100,.25,color=color)
    ax[0,0].set(xticks=range(4),xticklabels=["6","7","8","9"],xlabel="Fault class",
                title="Events with two usable channels",ylim=(0,33))
    ax[0,0].legend(loc="upper right")
    ax[0,1].set(yticks=range(5),yticklabels=SENSORS,xlim=(0,100),
                title="Channel availability (% of all origins)")
    finish(fig,"Development coverage    •    145,862 original opportunities","coverage")

    d = table("normalization_diagnostics")
    pairs = table("paired_changes")
    fig,ax = layout(1,2,4.6)
    for k,(method,color) in enumerate(zip(METHODS,COLORS)):
        v = d[d.method==method].between_rank_fraction
        ax[0,0].barh(np.arange(5)+(k-1)*.25,v,.24,label=method.title(),color=color)
    ax[0,0].set(yticks=range(5),yticklabels=SENSORS,xlim=(0,1),title="Between-well share of rank variance")
    ax[0,0].legend(loc="lower right",fontsize=8)
    for i,s in enumerate(SENSORS):
        g = pairs[pairs.sensor==s]
        change = g.raw_mean_change
        moved = g.recentered_change
        for j,(v,color) in enumerate([(abs(moved)<abs(change),GOLD),(moved*change<0,BLUE)]):
            ax[0,1].barh(i+(j-.5)*.34,100*v.mean(),.33,color=color,
                         label=["Smaller","Reversed"][j] if i==0 else None)
    ax[0,1].set(yticks=range(5),yticklabels=SENSORS,xlim=(0,100),
          title="Effect of moving the center (% of pairs)")
    ax[0,1].legend(loc="lower right",fontsize=8)
    finish(fig,"Matched comparisons    •    Normal level separation and pre-onset changes","effects")


def correlations():
    r = table("feature_redundancy")
    d = table("removed_features")
    names = read("trailing_features").columns[2:]
    fig,ax = layout(1,2,6.5)
    for a,method in zip(ax.flat,["fixed","trailing"]):
        c = pd.DataFrame(np.eye(len(names)),index=names,columns=names)
        for row in r[r.method.eq(method)&r.a.isin(names)&r.b.isin(names)].itertuples():
            c.loc[row.a,row.b] = c.loc[row.b,row.a] = row.rho
        im = a.imshow(c,vmin=-1,vmax=1,cmap="RdBu_r")
        a.set_xticks(range(len(names)),names,rotation=90,fontsize=7)
        a.set_yticks(range(len(names)),names,fontsize=7)
        a.set_title(method.title())
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.65)
    finish(fig,"Spearman correlations    •    Normal development windows every 30 minutes","correlations")
    fig,ax = layout(1,3,4)
    for a,m in zip(ax.flat,METHODS):
        z = d[d.method==m].rho.to_numpy().reshape(5,5)
        a.imshow(z,cmap="Blues",vmin=.5,vmax=1)
        for i,j in np.ndindex(z.shape):
            a.text(j,i,f"{z[i,j]:.3f}",ha="center",va="center",fontsize=8,
                   color="white" if z[i,j]>.8 else "black")
        a.set_yticks(range(5),SENSORS,fontsize=8)
        a.set_xticks(range(5),["Latest / mean","EWMA / mean","Net / slope","Range / SD","10 vs 5 min"],rotation=35,ha="right",fontsize=8)
        a.set_title(m.title())
    finish(fig,"Screened pairs    •    Absolute Spearman correlation of 0.95 flags redundancy","redundancy")


def run():
    traces(read("origins"))
    summaries()
    correlations()


if __name__=="__main__":
    run()

