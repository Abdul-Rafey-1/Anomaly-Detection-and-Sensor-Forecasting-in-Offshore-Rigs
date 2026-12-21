"""Descriptive plots from Stage 8B. No model fitting or threshold search."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .feature_engineering import FIGS, TABLES
from .frozen_fault_evaluation import PREDICTIONS, SYSTEMS, GAUGES
from .preprocessing import read

COLORS = {"RF": "#176692", "XGB": "#b44b1c"}
RED = "#a52845"
TEAL = "#14826d"


def table(name):
    return pd.read_csv(TABLES/f"stage8b_{name}.csv")


def save(fig, name, title):
    fig.suptitle(title, fontsize=15, weight="bold", color="#18354e")
    fig.savefig(FIGS/f"stage8b_{name}.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def comparison(metrics):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for ax, (field, title) in zip(axes.flat, [
            ("event_recall", "Events warned (%)"), ("normal_flag_pct", "Normal origins flagged (%)"),
            ("false_episodes_per_hour", "False starts per normal hour"),
            ("relative_ap", "Average precision / prevalence")]):
        for i, model in enumerate(SYSTEMS):
            m = metrics[metrics.model.eq(model)].sort_values(["horizon","scope"])
            v = m[field] * (100 if field == "event_recall" else 1)
            bars = ax.bar(np.arange(4) + (i-.5)*.38, v, .36, color=COLORS[model], label=model)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.set_xticks(range(4), [f"{h} s\n{s}" for h in [60,300] for s in ["full","shared"]])
        ax.set_title(title)
        ax.set_ylim(0, max(1.12, ax.get_ylim()[1]*1.15))
        if field == "relative_ap":
            ax.axhline(1, color="0.35", linestyle="--")
        ax.grid(axis="y", alpha=.2)
    axes[0,0].legend(frameon=False)
    save(fig, "comparison", "Frozen alert performance  |  Full and shared test populations")


def matrices(metrics):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.8), layout="constrained")
    for ax, r in zip(axes.flat, metrics.sort_values(["scope","horizon","model"]).itertuples()):
        counts = np.array([[r.tn,r.fp],[r.fn,r.tp]])
        ax.imshow(counts / counts.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        for (i,j), n in np.ndenumerate(counts):
            ax.text(j, i, f"{n:,}", ha="center", va="center", fontsize=13,
                    color="white" if n > counts[i].sum()*.52 else "black")
        ax.set_xticks([0,1], ["Quiet","Alert"])
        ax.set_yticks([0,1], ["Normal","At risk"])
        ax.set_title(f"{r.scope.title()}  ·  {r.model}  ·  {r.horizon} s")
    save(fig, "confusion", "Origin counts  |  Rows show actual target, shading shows each row's share")


def curves(grid):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout="constrained")
    for row, h in enumerate([60,300]):
        data = grid[grid.horizon.eq(h)]
        for ax, scope in zip(axes[row], ["full","shared"]):
            for model in SYSTEMS:
                keep = data[model+"_eligible"] if scope=="full" else data.RF_eligible & data.XGB_eligible
                d = data[keep]
                p, r, _ = precision_recall_curve(d.target, d[model+"_score"])
                ax.step(r[:-1], 100*p[:-1], where="post", label=model, color=COLORS[model], lw=2)
                if scope=="full" or model=="RF":
                    ax.axhline(100*d.target.mean(), color=COLORS[model] if scope=="full" else "0.35",
                               ls="--", lw=1.2, label=(model if scope=="full" else "Shared")+" prevalence")
            ax.set(title=f"{h} s  ·  {scope} origins", xlabel="Recall", ylabel="Precision (%)", xlim=(0,1))
            ax.set_ylim(bottom=0)
            ax.legend(loc="lower right", ncol=2, fontsize=8, framealpha=.85)
            ax.grid(alpha=.2)
    save(fig, "precision_recall", "Ranking by uncalibrated scores  |  Precision vs recall at observed score levels")


def coverage(details):
    fig, (a,b) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    d = table("sensor_coverage").query("history==120 and horizon==300 and well!='all'")
    m = d.pivot(index="well",columns="sensor",values="complete_pct")[GAUGES]
    a.imshow(m, cmap="BuGn", vmin=0, vmax=100, aspect="auto")
    a.set_xticks(range(5), GAUGES, rotation=22, ha="right")
    a.set_yticks(range(len(m)), m.index)
    for (i,j),v in np.ndenumerate(m.to_numpy()):
        a.text(j,i,f"{v:.2f}%",ha="center",va="center",color="white" if v>65 else "#132a47",fontsize=9)
    a.set_title("Complete 120 s histories by channel")
    rows = details.query("by=='well' and horizon==300 and scope=='full'")
    for i,(name,col) in enumerate([("Reference","#bcc4cc"),*COLORS.items()]):
        q = rows[rows.model.eq("RF" if not i else name)].sort_values("value")
        v = q.reference_hours if not i else q.normal_hours
        bars = b.barh(np.arange(4)+(i-1)*.26, v, .25, label=name, color=col)
        b.bar_label(bars,fmt="%.1f",padding=2,fontsize=8)
    b.set_yticks(range(4),m.index)
    b.invert_yaxis()
    b.set_xlim(0,315)
    b.legend(frameon=False, loc="lower right")
    b.set_title("Eligible normal hours on the 60 s reference grid")
    save(fig, "coverage", "Five-minute target  |  Monitoring gaps by well")


def events(details):
    fig, axes = plt.subplots(1,3,figsize=(12,4.1),layout="constrained",width_ratios=[1.2,1.15,1])
    for ax, by in zip(axes[:2],["well","folder"]):
        rows = details.query("by==@by and scope=='full'")
        labels = sorted(rows.value.unique())
        matrix = np.full((len(labels),4),np.nan)
        for r in rows.itertuples():
            i = labels.index(r.value)
            j = 2*int(r.horizon==300)+SYSTEMS.index(r.model)
            matrix[i,j] = r.event_recall
            txt = f"{int(r.detected_events)}/{r.eligible_events}" if r.eligible_events else (
                "gap" if r.reference_events else "—")
            ax.text(j,i,txt,ha="center",va="center",color="white" if r.event_recall>.2 else "#19283c")
        ax.set_facecolor("#f0f1f3")
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=.4,aspect="auto")
        ax.set_xticks(range(4),["RF\n60 s","XGB\n60 s","RF\n300 s","XGB\n300 s"])
        ax.set_yticks(range(len(labels)),labels)
        ax.set_title("By well" if by=="well" else "By folder class")
    e = table("event_evaluation").query("scope=='full' and status=='warned'")
    counts = e.lead_s.value_counts().sort_index()
    ax = axes[2]
    bars = ax.bar(counts.index,counts,width=1,color=COLORS["RF"])
    ax.bar_label(bars,padding=3)
    ax.set(xticks=counts.index,yticks=[0,1,2],ylim=(0,2.5),xlabel="Lead (seconds)",ylabel="Events",
           title="Matched starts · RF 60 s only")
    save(fig,"events","Warned / eligible events  |  Gap = uncovered event, dash = no event")


def examples(grid):
    # Fixed examples from the event and monitoring ledgers.
    successful = grid.query("horizon==60 and folder==7 and target==1 and RF_start").iloc[0]
    missed = grid.query("horizon==300 and folder==2 and target==1 and RF_eligible").iloc[0]
    false = grid.query("horizon==300 and folder==0 and RF_start and XGB_eligible")
    cases = [(successful, "RF warning", -180, 0), (missed, "Both missed", -420, 0),
             (false.iloc[len(false)//2], "RF false start", -180, 180)]
    fig, axes = plt.subplots(4,3,figsize=(13,8.4),sharex="col",layout="constrained")
    for col,(case, title, lo, hi) in enumerate(cases):
        event = pd.notna(case.onset)
        zero = case.onset if event else case.origin
        d = grid[grid.instance.eq(case.instance) & grid.horizon.eq(case.horizon)].set_index("origin")
        clock = pd.date_range(zero+pd.Timedelta(seconds=lo), zero+pd.Timedelta(seconds=hi),freq="s")
        raw = read(case.instance,["timestamp","P-TPT","T-TPT"]).set_index("timestamp").reindex(clock)
        if event:
            raw = raw.iloc[:-1]
        d = d.reindex(clock[clock.second%15==0])
        x = (d.index-zero).total_seconds()
        for i,ax in enumerate(axes[:,col]):
            if event:
                ax.axvspan(-case.horizon,0,color="#fbdb90",alpha=.35)
            ax.axvline(0,ls=":",lw=2,color=RED)
            if i<2:
                name = ["P-TPT","T-TPT"][i]
                ax.plot((raw.index-zero).total_seconds(),raw[name]/(1e6 if not i else 1),color=TEAL,lw=1.4)
                ax.ticklabel_format(axis="y", useOffset=False,style="plain")
                if col==0:
                    ax.set_ylabel(["P-TPT (MPa)","T-TPT (°C)"][i])
            else:
                system = SYSTEMS[i-2]
                score = d[system+"_score"]
                ax.plot(x,score,"o-",ms=3,color=COLORS[system])
                new = d[system+"_start"].fillna(False).to_numpy(bool)
                ax.scatter(x[new],score[new],s=62,marker="^",color=RED,zorder=4)
                cut = case[system+"_threshold"]
                ax.axhline(cut,color="0.3",ls="--",label=f"Cut {cut:.4f}")
                ax.legend(loc="lower left" if score.mean()>.5 else "upper left",fontsize=8)
                ax.set_ylim(-.04,1.05)
                if col==0:
                    ax.set_ylabel(system+" score")
            ax.grid(alpha=.18)
            ax.set_xlim(lo,hi+4)
        axes[0,col].set_title(f"{title}  ·  {case.horizon} s  ·  {case.well}\n{zero:%Y-%m-%d %H:%M:%S}")
        axes[-1,col].set_xlabel("Seconds from onset" if event else "Seconds from false start")
    save(fig,"examples","Uncalibrated scores  |  Gold marks the warning interval, triangles show new starts")


def run():
    metrics = pd.concat([table("test_metrics"),table("shared_comparison")])
    metrics = metrics[metrics.model.isin(SYSTEMS)].copy()
    metrics["relative_ap"] = metrics.pr_auc_ap / metrics.prevalence
    grid = pd.read_parquet(PREDICTIONS)
    details = table("well_class_breakdown")
    comparison(metrics)
    matrices(metrics)
    curves(grid)
    coverage(details)
    events(details)
    examples(grid)


if __name__ == "__main__":
    run()

