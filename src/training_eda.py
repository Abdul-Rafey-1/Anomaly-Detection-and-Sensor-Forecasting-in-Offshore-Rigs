"""Descriptive EDA on owned, explicitly labelled observations in training recordings."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_loader import ROOT, settings, open_instance, read_columns

CFG = settings()
PHASE = CFG["phase2"]
TABLES, FIGS = (ROOT/CFG[k] for k in ("tables","figures"))
SENSORS = PHASE["primary_candidates"] + [PHASE["additional_candidate"]]
UNITS = {"P-TPT":"MPa","T-TPT":"°C","P-MON-CKP":"MPa"}
COLORS = ["#196985","#c46624","#7765aa"]


def training():
    manifest = pd.read_csv(TABLES/"split_manifest.csv")
    return manifest.loc[manifest.split.eq("train") & manifest.source.eq("real") &
                        manifest.folder_class.isin(PHASE["classes"])].copy()


def recording(instance):
    cols = ["timestamp","class","state","evaluation_owner",*SENSORS]
    with open_instance(ROOT/PHASE["processed"]/instance) as f:
        d = read_columns(f,cols).set_index("timestamp")
    assert d.index.is_monotonic_increasing and d.index.is_unique
    for s in SENSORS:
        if UNITS[s]=="MPa":
            d[s] /= 1e6
    return d


def describe(m):
    rows, before = [], []
    for r in m.itertuples():
        df = recording(r.instance)
        d = df[df.evaluation_owner & df["class"].notna()]
        for label,g in d.groupby("class"):
            for s in SENSORS:
                x = g[s].dropna().to_numpy()
                stats = {}
                if len(x):
                    q1,med,q3 = np.quantile(x,[.25,.5,.75])
                    iqr = q3-q1
                    stats = dict(median=med,q1=q1,q3=q3,sd=x.std(),minimum=x.min(),maximum=x.max(),
                        fence_count=int(((x<q1-1.5*iqr)|(x>q3+1.5*iqr)).sum()))
                rows.append(dict(instance=r.instance,folder=r.folder_class,label=int(label),sensor=s,
                                 total=len(g),finite=len(x),**stats))
        if r.folder_class:
            for h in [300,60]:
                i = int(r.onset_row)-h
                g = df.iloc[i-60:i+1]
                if len(g)!=61 or not g.evaluation_owner.all() or not g["class"].eq(0).all():
                    continue
                for s in SENSORS:
                    x = g[s]
                    if x.notna().all():
                        before.append(dict(instance=r.instance,folder=r.folder_class,sensor=s,horizon_s=h,
                            mean=x.mean(),sd=x.std(),change=x.iloc[-1]-x.iloc[0],
                            peak_abs_rate=x.diff().abs().max()))
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES/"eda_stage_distributions.csv",index=False)
    pd.DataFrame(before).to_csv(TABLES/"eda_pre_onset.csv",index=False)
    return summary


def representatives(m):
    """Closest to class median duration; require shared sensor coverage in each stage."""
    chosen = {}
    for c,g in m[m.folder_class>0].groupby("folder_class"):
        ordered = g.assign(distance=(g.rows-g.rows.median()).abs()).sort_values(["distance","instance"])
        for r in ordered.itertuples():
            d = recording(r.instance)
            jointly = d.evaluation_owner & d[SENSORS[:2]].notna().all(axis=1)
            if {0,c,100+c} <= set(d.loc[jointly,"class"].dropna()):
                pre = d.iloc[int(r.onset_row)-600:int(r.onset_row)]
                if len(pre)==600 and pre.evaluation_owner.all() and pre["class"].eq(0).all() and pre[SENSORS[:2]].notna().all().all():
                    chosen[c] = r
                    break
    assert set(chosen)=={2,7,8}
    return chosen


def figures(summary, chosen):
    fig,axes = plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
    labels = [0,102,2,107,7,108,8]
    for s,ax in zip(SENSORS,axes):
        groups = [summary.loc[(summary.sensor==s)&(summary.label==lab),"median"].dropna() for lab in labels]
        ax.boxplot(groups,tick_labels=[str(i) for i in labels],showfliers=True)
        ax.set(title=s,ylabel=f"Recording-stage median ({UNITS[s]})",xlabel="Observation class")
    fig.savefig(FIGS/"eda_stage_levels.png",dpi=145)
    plt.close(fig)
    fig,axes = plt.subplots(3,3,figsize=(13,8),layout="constrained")
    roll,ra = plt.subplots(3,3,figsize=(13,8),layout="constrained",sharex=True)
    for row,(c,r) in enumerate(sorted(chosen.items())):
        d = recording(r.instance)
        onset = pd.Timestamp(r.onset_time)
        t = (d.index-onset).total_seconds()/3600
        mask = d.evaluation_owner & d["class"].notna()
        for j,s in enumerate(SENSORS):
            ax = axes[row,j]
            for lab,name,color in zip([0,100+c,c],["Normal","Transient","Developed"],COLORS):
                ax.plot(t,d[s].where(mask & d["class"].eq(lab)),color=color,label=name,lw=.8)
            if not d.loc[mask,s].notna().any():
                ax.text(.5,.5,"No observed readings",transform=ax.transAxes,ha="center")
            ax.set(title=f"Class {c} · {s}",ylabel=UNITS[s],xlabel="Hours from first abnormal label")
        pre = d.loc[onset-pd.Timedelta(seconds=600):onset-pd.Timedelta(seconds=1),"P-TPT"]
        minutes = (pre.index-onset).total_seconds()/60
        ra[row,0].plot(minutes,pre,color="lightgrey",label="Native")
        ra[row,0].plot(minutes,pre.rolling(61).mean(),color=COLORS[0],label="Trailing mean")
        ra[row,1].plot(minutes,pre.rolling(61).std(),color=COLORS[1])
        ra[row,2].plot(minutes,pre.diff(),color=COLORS[2])
        for ax,title,unit in zip(ra[row],["Pressure and mean","Rolling SD","One-second change"],
                                  ["MPa","MPa","MPa/s"]):
            ax.set(title=f"Class {c} · {title}",ylabel=unit,xlabel="Minutes before onset")
    axes[0,0].legend(fontsize=8)
    ra[0,0].legend(fontsize=8)
    fig.savefig(FIGS/"eda_fault_stages.png",dpi=145)
    roll.savefig(FIGS/"eda_pre_onset.png",dpi=145)
    plt.close("all")


def run():
    m = training()
    summary = describe(m)
    chosen = representatives(m)
    figures(summary,chosen)
    pd.DataFrame([dict(folder=c,instance=r.instance,onset=r.onset_time) for c,r in chosen.items()]).to_csv(
        TABLES/"eda_examples.csv",index=False)


if __name__=="__main__":
    run()

