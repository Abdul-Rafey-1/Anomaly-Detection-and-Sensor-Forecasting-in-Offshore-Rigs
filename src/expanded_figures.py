"""Training-only Stage 7A charts. Run after src.expanded_sensors."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .expanded_sensors import (SETS, HORIZONS, TABLES, training_manifest, normal_history)
from .feature_engineering import FIGS

CANDIDATES = SETS["six"]
COLORS = ["#526477", "#007f78", "#c85c25"]
CLASSES = ["2", "7", "8"]


def save(fig, name):
    fig.savefig(FIGS / f"expanded_{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def matrix(ax, data, title, percent=False):
    low, high = (0, 100) if percent else (-1, 1)
    colors = plt.get_cmap("YlGnBu" if percent else "RdBu_r").with_extremes(bad="#edf0f3")
    image = ax.imshow(data, aspect="auto", cmap=colors, vmin=low, vmax=high)
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(data)), data.index)
    ax.set_title(title, pad=12)
    for (i, j), x in np.ndenumerate(data.to_numpy()):
        if np.isfinite(x):
            dark = x > 62 if percent else abs(x) > .6
            ax.text(j, i, f"{x:.0f}" if percent else f"{x:.2f}", ha="center",
                    va="center", fontsize=8, color="white" if dark else "#14263c")
    return image


def availability_plot(summary):
    fig, axes = plt.subplots(1, 3, figsize=(12, 10), layout="constrained")
    order = summary.query("folder == 'all' and horizon == 300").sort_values("missing_pct").sensor
    normal = summary[summary.horizon.eq(300)].copy()
    normal["available"] = 100 - normal.missing_pct
    levels = normal.pivot(index="sensor", columns="folder", values="available")
    matrix(axes[0], levels.loc[order, ["0", *CLASSES]], "Owned normal seconds (%)", True)
    for h, ax in zip(HORIZONS, axes[1:]):
        subset = summary[summary.folder.isin(CLASSES) & summary.horizon.eq(h)].copy()
        subset["available"] = subset.complete_events * 100 / subset.candidates
        windows = subset.pivot(index="sensor", columns="folder", values="available")
        matrix(ax, windows.loc[order, CLASSES], f"Complete at {h} s (%)", True)
        ax.tick_params(labelleft=False)
    for ax in axes:
        ax.set_xlabel("Recording class")
    fig.suptitle("Training coverage by channel and class", fontsize=15)
    save(fig, "availability")


def correlation_plot():
    pairs = pd.read_csv(TABLES / "expanded_correlations.csv")
    selected = CANDIDATES + ["P-PDG", "T-PDG", "T-JUS-CKP", "T-MON-CKP"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, method in zip(axes, ["pearson", "spearman"]):
        data = pd.DataFrame(np.nan, index=selected, columns=selected)
        for row in pairs[pairs.folder.eq("all") & pairs.wells.ge(3)].itertuples():
            if row.a in selected and row.b in selected:
                data.loc[row.a, row.b] = data.loc[row.b, row.a] = getattr(row, method)
        matrix(ax, data, f"Median within-recording {method.title()} correlation")
    fig.suptitle("Earlier normal operation  |  Pairs observed on at least three training wells")
    save(fig, "correlations")


def traces(events):
    train = training_manifest()
    fig, axes = plt.subplots(6, 3, figsize=(14, 12), layout="constrained", sharex=True)
    for j, label in enumerate([2, 7, 8]):
        group = events[events.folder.eq(label) & events.sensor.isin(CANDIDATES)]
        available = group.groupby("instance").complete.sum()
        # Prefer broad coverage, then typical duration and filename. Ignore signal shape.
        examples = train[train.instance.isin(available.index)]
        distance = (examples.duration_s - examples.duration_s.median()).abs()
        ranked = examples.assign(distance=distance, count=examples.instance.map(available))
        record = ranked.sort_values(["count", "distance", "instance"], ascending=[False, True, True]).iloc[0]
        clock, _, x = normal_history(record, CANDIDATES)
        times = (clock[-600:] - record.onset_time).total_seconds()
        for i, sensor in enumerate(CANDIDATES):
            ax = axes[i, j]
            scale = 1e6 if sensor.startswith("P-") else 1
            unit = "MPa" if scale > 1 else ("°C" if sensor == "T-TPT" else "m³/s")
            ax.plot(times, x[-600:, i]/scale, color="#176388", lw=1.2)
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
            for h, color in zip(HORIZONS, COLORS[1:]):
                ax.axvspan(-h-60, -h, color=color, alpha=.16)
            ax.axvline(0, ls="--", color="black")
            ax.set_xlim(-600, 5)
            ax.grid(alpha=.17)
            if i == 0:
                ax.set_title(f"Class {label}  ·  {record.well}\nOnset {record.onset_time}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{sensor}\n({unit})")
            if i == 5:
                ax.set_xlabel("Seconds before onset")
    fig.suptitle("Normal readings before the first abnormal label  |  Green ends 300 s early, orange 60 s early")
    save(fig, "traces")


def distributions(events):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    examples = [(2, "T-TPT", 1, "°C"), (7, "P-MON-CKP", 1000, "kPa"),
                (8, "P-JUS-CKGL", 1000, "kPa")]
    for j, (folder, sensor, factor, unit) in enumerate(examples):
        subset = events[(events.folder == folder) & (events.sensor == sensor) &
                        events.complete & (events.controls >= 3)]
        paired = subset.pivot(index="instance", columns="horizon", values=["normal_sd", "normal_slope", "sd", "slope"]).dropna()
        for i, feature in enumerate(["slope", "sd"]):
            ax = axes[i, j]
            samples = paired[[("normal_"+feature, 300), (feature, 300), (feature, 60)]] / factor
            box = ax.boxplot(samples.to_numpy(), patch_artist=True, showfliers=False,
                             tick_labels=["Earlier", "−300 s", "−60 s"], medianprops={"color":"black"})
            for k, patch in enumerate(box["boxes"]):
                patch.set_facecolor(COLORS[k])
                patch.set_alpha(.4)
                offsets = np.linspace(-.12, .12, len(samples))
                ax.scatter(1+k+offsets, samples.iloc[:, k], color=COLORS[k], s=12)
            ax.set_ylabel(f"Slope ({unit}/min)" if i == 0 else f"SD ({unit})")
            ax.grid(axis="y", alpha=.2)
            if i == 0:
                ax.set_title(f"Class {folder}  ·  {sensor}  ·  {len(paired)} events")
    fig.suptitle("Matched normal and pre-onset windows  |  Each dot represents one recording")
    save(fig, "distributions")


def relevance(summary):
    fig, axes = plt.subplots(1, 3, figsize=(14, 7), layout="constrained")
    columns = ["well_rank_mean", "well_rank_slope", "well_rank_sd", "well_rank_max_rate"]
    ordered = CANDIDATES + ["P-PDG", "T-PDG", "T-JUS-CKP", "T-MON-CKP", "P-JUS-CKP", "ABER-CKP"]
    for ax, folder in zip(axes, CLASSES):
        part = summary[(summary.folder == folder) & (summary.paired_wells >= 3)]
        data = part.pivot(index="sensor", columns="horizon", values=columns).reindex(ordered)
        data = data.reindex(columns=pd.MultiIndex.from_product([columns, HORIZONS]))
        data.columns = [f"{name} {h}s" for name in ["Level", "Slope", "SD", "Rate"] for h in HORIZONS]
        matrix(ax, data, f"Class {folder}")
    fig.suptitle("Pre-onset vs earlier normal  |  Blue lower, red higher, grey below three paired wells")
    save(fig, "relevance")


def compare(config):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    names = ["baseline", "four", "five", "six", "four_PDG", "four_gas"]
    for i, h in enumerate(HORIZONS):
        data = config[config.folder.eq("all") & config.horizon.eq(h)]
        for j, column in enumerate(["events", "normal_hours"]):
            ax = axes[i, j]
            for k, policy in enumerate(["complete", "core_required", "any_two"]):
                series = data[data.policy.eq(policy)].set_index("configuration")[column].loc[names]
                bars = ax.bar(np.arange(len(names)) + .26*(k-1), series, .25,
                              color=COLORS[k], label=["All", "TPT pair", "Any two"][k])
                if j == 0:
                    ax.bar_label(bars, fontsize=8)
            ax.set_xticks(range(len(names)), ["Base", "Four", "Five", "Six", "PDG 4", "Gas 4"])
            ax.set_title(f"{h} s  ·  " + ("Eligible events" if j == 0 else "Normal exposure (hours)"))
            ax.set_ylim(0, 65 if j == 0 else 2500)
            ax.grid(axis="y", alpha=.17)
    axes[0, 1].legend(loc="lower right", framealpha=.95)
    fig.suptitle("Training coverage by required complete channels  |  15-second forecast grid")
    save(fig, "coverage")


def run():
    summary = pd.read_csv(TABLES / "expanded_sensor_analysis.csv")
    events = pd.read_csv(TABLES / "sensor_event_coverage.csv")
    availability_plot(summary)
    correlation_plot()
    traces(events)
    distributions(events)
    relevance(summary)
    compare(pd.read_csv(TABLES / "sensor_configuration_comparison.csv"))


if __name__ == "__main__":
    run()

