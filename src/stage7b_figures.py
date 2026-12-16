"""Stage 7B training illustrations and paired comparisons."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .expanded_feature_engineering import (WINDOWS, TABLES, SENSORS, STORE, SHIFT,
                                            history, feature_block)
from .expanded_sensors import training_manifest
from .feature_engineering import FIGS

COLORS = ["#006784", "#cc6a17", "#6e4697"]


def save(fig, name):
    fig.savefig(FIGS / f"stage7b_{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def example(folder, sensors):
    """Use a typical history length among recordings with the required channels."""
    train = training_manifest()
    rows = train[train.folder_class.eq(folder)].copy()
    rows["distance"] = (rows.history_s - rows.history_s.median()).abs()
    for row in rows.sort_values(["distance", "instance"]).itertuples():
        clock, normal, values = history(row)
        ids = [SENSORS.index(sensor) for sensor in sensors]
        recent = values[-1000:, ids]
        if not normal[-1000:].all() or not np.isfinite(recent).all():
            continue
        # The dependence panels need both levels and increments to vary.
        if len(ids) > 1:
            increments = np.diff(recent, axis=0)
            if any(np.count_nonzero(column) < 100 for column in increments.T):
                continue
        if (np.ptp(recent, axis=0) > 0).all():
            return row, clock, values
    raise ValueError("No eligible training example")


def timelines():
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), layout="constrained", sharex=True)
    cases = [(2, "T-TPT", "°C", 1), (7, "P-MON-CKP", "MPa", 1e6),
             (8, "P-JUS-CKGL", "MPa", 1e6)]
    for i, (folder, sensor, unit, scale) in enumerate(cases):
        row, clock, x = example(folder, [sensor])
        times = (clock[-660:] - row.onset_time).total_seconds()
        for ax, h in zip(axes[i], [300, 60]):
            ax.plot(times, x[-660:, SENSORS.index(sensor)] / scale, color="#25384b")
            ax.axvspan(-h, 0, color="#e4aa69", alpha=.18)
            ax.axvline(-h, color="#333", ls="--")
            ax.axvline(0, color="firebrick")
            for j, w in enumerate(WINDOWS):
                ax.plot([-h-w, -h], [.06+j*.06]*2, transform=ax.get_xaxis_transform(),
                        color=COLORS[j], lw=4, label=f"{w} s input")
            ax.set_title(f"Class {folder} · {row.well} · onset {row.onset_time} · {h} s ahead", fontsize=10)
            ax.set_ylabel(f"{sensor} ({unit})")
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.set_xlim(-660, 5)
            ax.grid(alpha=.15)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds relative to first onset")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle("Inputs end at the dashed line  |  Shaded future is shown only for context")
    save(fig, "timelines")


def rolling():
    row, clock, values = example(2, ["P-TPT", "T-TPT"])
    sec = clock.to_numpy(dtype="datetime64[s]").astype("int64")
    pos = np.flatnonzero((sec % 15 == 0) & (np.arange(len(clock)) >= len(clock)-660))
    times = (clock[pos] - row.onset_time).total_seconds()
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained", sharex=True)
    ac, panels = plt.subplots(2, 2, figsize=(13, 7), layout="constrained", sharex=True)
    stat = [("T-TPT_mean", "Mean (°C)"), ("T-TPT_sd", "SD (°C)"),
            ("T-TPT_slope", "Slope (°C/min)"), ("T-TPT_ewma", "EWMA (°C)")]
    dependence = [("T-TPT_acf1", "Temperature ACF at 1 s"), ("T-TPT_acf15", "Temperature ACF at 15 s"),
                  ("P-TPT__T-TPT_corr", "Pressure and temperature levels"),
                  (f"P-TPT__T-TPT_diff_lead{SHIFT}", f"Correlation of ΔP(t − {SHIFT} s) with ΔT(t)")]
    for w, color in zip(WINDOWS, COLORS):
        data = feature_block(values, pos, w)
        for group, specs in [(axes, stat), (panels, dependence)]:
            for ax, (column, label) in zip(group.flat, specs):
                ax.plot(times, data[column], color=color, label=f"{w} s", lw=1.55)
                ax.set_title(label, fontsize=11)
    for figure, group, title in [(fig, axes, "T-TPT rolling statistics"),
                                 (ac, panels, "Within-window correlations")]:
        for ax in group.flat:
            ax.axvline(-300, color="grey", ls="--")
            ax.axvline(-60, color="grey", ls="--")
            ax.grid(alpha=.18)
            ax.ticklabel_format(axis="y", useOffset=False)
        for ax in group[-1]:
            ax.set_xlabel("Seconds relative to first onset")
        figure.legend(*group[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
        figure.suptitle(f"{title}  |  Class 2 · {row.well} · onset {row.onset_time}")
    save(fig, "rolling")
    save(ac, "dependence")


def distributions():
    pairs = pd.read_parquet(STORE / "training_contrasts.parquet")
    cases = [(2, "T-TPT_slope", "T-TPT slope (°C/min)", 1),
             (7, "P-MON-CKP_sd", "P-MON-CKP SD (kPa)", 1000),
             (8, "P-JUS-CKGL_slope", "P-JUS-CKGL slope (kPa/min)", 1000)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for j, (folder, name, label, scale) in enumerate(cases):
        for i, h in enumerate([300, 60]):
            ax = axes[i, j]
            data = pairs[(pairs.folder == folder) & (pairs.feature == name) & (pairs.horizon == h)]
            for k, w in enumerate(WINDOWS):
                subset = data[data.window == w]
                for offset, col, color in [(-.19, "normal", "#497789"), (.19, "pre", "#c4612f")]:
                    vals = subset[col] / scale
                    ax.boxplot(vals, positions=[k+offset], widths=.3, patch_artist=True, showfliers=False,
                               boxprops={"facecolor":color, "alpha":.28}, medianprops={"color":"black"})
                    ax.scatter(k+offset+np.linspace(-.08,.08,len(vals)), vals, color=color, s=11)
            ax.set_xticks(range(3), ["60 s", "120 s", "300 s"])
            ax.set_title(f"Class {folder} · {h} s ahead · {len(subset)} pairs")
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Earlier normal (blue) and pre-onset (orange)  |  Each dot represents one event")
    save(fig, "distributions")


def heatmap():
    pairs = pd.read_csv(TABLES/"feature_redundancy.csv")
    selected = ["T-TPT_"+k for k in ["latest", "mean", "ewma", "lag15", "sd", "range", "net",
                                      "slope", "max_rate", "diff_sd", "acf15"]]
    selected += ["P-TPT_slope", "P-ANULAR_slope", "P-MON-CKP_slope", "P-JUS-CKGL_slope"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    for ax, period in zip(axes, ["normal", "early_risk"]):
        matrix = pd.DataFrame(np.nan, index=selected, columns=selected)
        rows = pairs[(pairs.window == 120) & pairs.period.eq(period)]
        for r in rows.itertuples():
            if r.first in selected and r.second in selected:
                matrix.loc[r.first, r.second] = matrix.loc[r.second, r.first] = r.spearman
        plot = ax.imshow(matrix, cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#ededed"), vmin=-1, vmax=1)
        ax.set_xticks(range(len(selected)), selected, rotation=65, ha="right", fontsize=8)
        ax.set_yticks(range(len(selected)), selected, fontsize=8)
        ax.set_title("Normal grid sample" if period == "normal" else "First 300 s warning opportunity per event")
    fig.colorbar(plot, ax=axes, shrink=.7, label="Spearman correlation")
    fig.suptitle("120-second inputs  |  Grey marks diagonal or undefined pairs")
    save(fig, "correlations")


def coverage_plot():
    data = pd.read_csv(TABLES/"window_coverage_comparison.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    for i, h in enumerate([300, 60]):
        part = data[data.folder.eq("all") & data.horizon.eq(h)]
        for j, metric in enumerate(["events", "normal_hours"]):
            ax = axes[i, j]
            for k, w in enumerate(WINDOWS):
                group = part[part.window.eq(w)]
                baseline = group[group.configuration.eq("S2")]
                extra = group[group.configuration.ne("S2")]
                ordered = pd.concat([baseline, extra[extra.policy.eq("any_two")], extra[extra.policy.eq("complete")]])
                bars = ax.bar(np.arange(7)+(k-1)*.26, ordered[metric], .26, color=COLORS[k], label=f"{w} s")
                if not j:
                    ax.bar_label(bars, fontsize=8)
            ax.set_xticks(range(7), ["S2 core", "S4 ≥2", "S5 ≥2", "S6 ≥2", "S4 all", "S5 all", "S6 all"])
            ax.set_ylim(0, 63 if not j else 2400)
            ax.set_title(f"{h} s ahead  ·  " + ("Eligible events" if not j else "Eligible normal hours"))
            ax.grid(axis="y", alpha=.16)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle("Training coverage  |  All expanded sets share the S2 count when the TPT pair is required")
    save(fig, "coverage")


if __name__ == "__main__":
    timelines()
    rolling()
    distributions()
    heatmap()
    coverage_plot()

