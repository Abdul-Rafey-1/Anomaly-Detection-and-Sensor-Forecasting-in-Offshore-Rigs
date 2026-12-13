"""Create Phase 1 charts from the audit and two original real recordings."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_loader import ROOT, settings, open_instance, read_columns


def run():
    cfg = settings()
    tables, figures = (ROOT / cfg[k] for k in ("tables","figures"))
    figures.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(tables / "inventory.csv")
    sensors = pd.read_csv(tables / "sensors.csv").set_index("sensor")
    colors = ["#236685", "#e5a13b", "#6f709e"]
    plt.rcParams.update({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False})

    def save(ax, name, title, xlabel, ylabel=""):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.figure.tight_layout()
        ax.figure.savefig(figures / (name + ".png"), dpi=160)
        plt.close(ax.figure)

    distribution = pd.crosstab(inv.class_name, inv.source).reindex(
        inv.drop_duplicates("folder_class").sort_values("folder_class").class_name
    )[["real","simulated","hand-drawn"]]
    ax = distribution.plot.barh(stacked=True,color=colors,figsize=(9,5))
    ax.invert_yaxis()
    save(ax,"classes","Recordings per folder class","Recordings")
    ax = inv.source.value_counts().plot.barh(color=colors,figsize=(7,3))
    ax.bar_label(ax.containers[0],padding=4)
    ax.margins(x=.12)
    save(ax,"sources","Origin of the recordings","Recordings")
    coverage = pd.DataFrame({"Missing observations": sensors.missing_pct,
        "Files with zero readings": 100*sensors.unavailable_files/sensors.files}).sort_values("Missing observations")
    ax = coverage.plot.barh(figsize=(9,10),color=[colors[0], colors[1]],width=.8)
    save(ax,"availability","Sensor coverage across all sources","Percent")
    cont = sensors[~sensors.index.str.startswith("ESTADO-")].sort_values("flat_run_files")
    ax = cont[["constant_files","flat_run_files"]].rename(columns={"constant_files":"Constant across observed values",
        "flat_run_files":f"Exact flat run ≥ {cfg['frozen_run_seconds']} s"}).plot.barh(figsize=(9,7),color=colors[:2])
    save(ax,"flatlines","Continuous sensors with unchanged readings","Recording count (flags can overlap)")
    fig, ax = plt.subplots(figsize=(8,4))
    for color, (source,g) in zip(colors, inv.groupby("source")):
        x = np.sort(g.duration_s/3600)
        ax.step(x, np.arange(1,len(x)+1)/len(x)*100,where="post",label=source,color=color)
    ax.set_xscale("log")
    ax.legend()
    save(ax,"durations","Recording length by source","Duration in hours (log scale)","Cumulative recordings (%)")
    fig, ax = plt.subplots(figsize=(9,5))
    f = inv[(inv.folder_class > 0) & (inv.source == "real") & (inv.onset_status == "labelled")]
    for c,g in f.groupby("folder_class"):
        x = np.sort(g.history_s/60)
        ax.step(x,np.arange(1,len(x)+1)/len(x)*100,where="post",label=f"{c} · {len(g)} files")
    ax.set_xscale("symlog",linthresh=1)
    ax.legend(ncols=2,fontsize=8)
    save(ax,"history","Contiguous normal history before first abnormal label · real wells",
         "History in minutes (linear to 1 min, then log)","Cumulative labelled recordings (%)")

    fig, axes = plt.subplots(3,1,figsize=(10,8),layout="constrained")
    sensor = "P-TPT"
    for idx,c in enumerate([0,2]):
        group = inv[(inv.source == "real") & (inv.folder_class == c)].copy()
        group["distance"] = (group.duration_s-group.duration_s.median()).abs()
        for row in group.sort_values(["distance","instance"]).itertuples():
            with open_instance(ROOT/cfg["dataset"]/row.instance) as rec:
                sample = read_columns(rec,["timestamp",sensor,"class"])
            expected_labels = {0} if c == 0 else {0,2,102}
            if sample[sensor].nunique() > 1 and set(sample["class"].dropna()) == expected_labels:
                break
        else:
            raise ValueError(f"No representative real recording for class {c}")
        elapsed = (sample.timestamp-sample.timestamp.iloc[0]).dt.total_seconds()/60
        ax = axes[idx]
        ax.plot(elapsed,sample[sensor]/1e6,color=colors[idx],linewidth=1)
        ax.set(title=f"{row.class_name} · {row.instance}",ylabel=f"{sensor} (MPa)",xlabel="Minutes from recording start")
        if c:
            labels = sample["class"].map({0:0,102:1,2:2})
            axes[2].step(elapsed,labels,where="post",color=colors[2])
            axes[2].set(yticks=[0,1,2],yticklabels=["Normal (0)","Transient (102)","Developed (2)"],
                        title="Observation labels in the fault recording above",xlabel="Minutes from recording start")
            axes[2].set_xlim(ax.get_xlim())
    fig.savefig(figures/"examples_and_stages.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    run()

