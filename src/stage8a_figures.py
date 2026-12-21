"""Stage 8A. Read development scores and tables only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .feature_engineering import FIGS, HORIZONS, TABLES
from .stage8a_data import CACHE, OPTIONS

COLORS = ["#007b83", "#b45617", "#6f4f9f", "#565e6c", "#bc3d68"]


def save(fig, suffix):
    fig.savefig(FIGS / f"stage8a_{suffix}.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def load(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def comparisons():
    sensors = load("sensor_model_comparison")
    windows = load("window_model_comparison").sort_values("history")
    features = load("feature_ablation")
    groups = [
        ("Optional sensors on S2 origins", sensors[sensors.scope == "core"], "sensors"),
        ("Matched S5 histories (s)", windows, "history"),
        ("S5 feature groups", features, "features"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    for i, (title, data, field) in enumerate(groups):
        for j, h in enumerate(HORIZONS):
            g = data[data.horizon == h]
            ax = axes[i, j]
            labels = g[field].astype(str).replace({"univariate":"uni", "missing":"flags only"})
            ax.bar(labels, g.ap/g.prevalence, color=COLORS[j])
            ax.axhline(1, color="black", ls="--", lw=1)
            ax.set_title(f"{title}  ·  {h} s ahead")
            ax.set_ylabel("AP / prevalence")
            ax.grid(axis="y", alpha=.15)
    fig.suptitle("Grouped training predictions · XGBoost · dashed line is constant ranking")
    save(fig, "ablations")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    models = load("classifier_comparison")
    for j, h in enumerate(HORIZONS):
        for i, family in enumerate(["RF", "XGB", "LGBM"]):
            g = models[(models.horizon == h) & (models.model == family)].sort_values("history")
            for k, field in enumerate(["ap", "false_per_hour"]):
                ax = axes[k, j]
                ax.bar(np.arange(3) + (i-1)*.24, g[field], width=.24, label=family, color=COLORS[i])
                ax.set_xticks(range(3), ["60 s", "120 s", "300 s"])
                ax.grid(axis="y", alpha=.2)
                if k == 0:
                    ax.set_title(f"{h} s ahead")
                    ax.set_ylabel("Average precision")
                else:
                    ax.set_ylabel("False episodes / normal hour")
                    ax.set_ylim(0, .28)
                    ax.set_xlabel("History")
        axes[0, j].plot(range(3), g.prevalence, ls="--", color="black", label="Prevalence")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.suptitle("Default classifiers · S5 compact features · all 18 trials missed all 55 events")
    save(fig, "classifiers")


def curves(cv):
    trades = load("stage8a_thresholds")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    for j, h in enumerate(HORIZONS):
        group = cv[cv.horizon.eq(h) & cv.shortlisted]
        for k, r in enumerate(group.itertuples()):
            path = CACHE / f"oof_scores_{r.trial}.parquet"
            frame = pd.read_parquet(path, columns=["target", "score"])
            p, recall, _ = precision_recall_curve(frame.target, frame.score)
            label = "flags only" if r.features == "missing" else r.model
            axes[0, j].step(recall[:-1], p[:-1], where="post", color=COLORS[k],
                            label=f"{label}  AP {r.ap:.6f}")
            part = trades[trades.trial.eq(r.trial)]
            # Trace thresholds in score order. Alarm rate may fall as episodes merge.
            axes[1, j].plot(part.false_per_hour, part.event_recall, ".-", ms=3,
                            lw=1, color=COLORS[k], alpha=.8)
            axes[1, j].scatter(r.false_per_hour, r.event_recall, color=COLORS[k], s=40,
                               edgecolors="black", linewidth=.6)
        axes[0,j].set(title=f"{h} s ahead", xlabel="Origin recall", ylabel="Precision")
        axes[0,j].set_yscale("symlog", linthresh=.0001)
        axes[0,j].legend(fontsize=8)
        axes[1,j].axvline(OPTIONS["false_episodes_per_hour"], color="black", ls="--")
        axes[1,j].set_xscale("symlog", linthresh=.05)
        axes[1,j].set_xlim(left=-.003)
        ticks = [0, .025, .1, .25, 1, 5]
        axes[1,j].set_xticks(ticks, ["0", "0.025", "0.1", "0.25", "1", "5"])
        axes[1,j].set(xlabel="False episode starts per normal hour", ylabel="Event recall")
        axes[1,j].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle("Out-of-fold trade-offs · dots with borders mark frozen training thresholds")
    save(fig, "curves")


def wells(cv):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    for i, stage in enumerate(["oof", "validation"]):
        details = load(f"stage8a_{stage}_breakdown")
        for j, h in enumerate(HORIZONS):
            candidate = cv[cv.horizon.eq(h) & cv.candidate].trial.item()
            g = details[details.trial.eq(candidate) & details.by.eq("well")].sort_values("value")
            ax = axes[i,j]
            bars = ax.bar(np.arange(len(g)), g.false_per_hour, color=COLORS[j])
            ax.set_xticks(range(len(g)), [s[-2:] for s in g.value], fontsize=8)
            ax.bar_label(bars, labels=[f"{int(a)}/{int(b)}" if b else "" for a,b in zip(g.hits,g.events)],
                         fontsize=7, padding=2)
            ax.axhline(OPTIONS["false_episodes_per_hour"], color="black", ls="--")
            ax.set_yscale("symlog", linthresh=.1)
            ax.set_ylim(0, max(.5, g.false_per_hour.max()*2))
            ax.set(title=f"{stage.upper()} · {h} s · {candidate.split('_')[5]}",
                   xlabel="Well number", ylabel="False episodes / hour")
    fig.suptitle("Selected models by well · labels show warnings / eligible events")
    save(fig, "wells")


def importance():
    table = load("stage8a_permutation")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for h, ax in zip(HORIZONS, axes):
        g = table[table.horizon.eq(h)].groupby("sensor").ap_drop.agg(["mean","min","max"]).sort_values("mean")
        ax.barh(g.index, g["mean"], color=COLORS[0])
        ax.hlines(g.index, g["min"], g["max"], color="#142334", lw=2)
        ax.axvline(0, color="black", lw=.8)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0,0))
        ax.set(title=f"{h} s ahead", xlabel="Original AP minus shifted AP")
    fig.suptitle("Validation sensitivity · mean and range across three within-recording shifts")
    save(fig, "importance")


if __name__ == "__main__":
    results = load("grouped_cv_results")
    comparisons()
    curves(results)
    wells(results)
    importance()

