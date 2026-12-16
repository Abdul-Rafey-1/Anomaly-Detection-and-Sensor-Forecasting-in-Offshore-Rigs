"""Stage 7A. Screen raw 3W channels on owned normal training periods only."""
from itertools import combinations

import numpy as np
import pandas as pd

from .preprocessing import read, consecutive
from .feature_engineering import CFG, P, TABLES, HORIZONS, W, STRIDE, SENSORS, check_clock

CHANNELS = pd.read_csv(TABLES / "sensors.csv").sensor.tolist()
CONTINUOUS = [s for s in CHANNELS if not s.startswith("ESTADO-")]
FOUR = SENSORS + ["P-ANULAR", "P-MON-CKP"]
FIVE = FOUR + ["P-JUS-CKGL"]
SETS = {
    "baseline": SENSORS,
    "four": FOUR,
    "five": FIVE,
    "six": FIVE + ["QGL"],
    "four_PDG": SENSORS + ["P-PDG", "T-PDG"],
    "four_gas": SENSORS + ["P-ANULAR", "P-JUS-CKGL"],
}
FEATURES = ["mean", "slope", "sd", "net", "max_rate"]
CONTROL_LEADS = np.arange(600, 1800, 120)


def training_manifest():
    data = pd.read_csv(TABLES / "split_manifest.csv",
                       parse_dates=["owner_start", "onset_time", "end"])
    assert data.groupby("well").split.nunique().max() == 1
    train = data[data.split.eq("train")].copy()
    assert train.source.eq(P["source"]).all() and train.folder_class.isin(P["classes"]).all()
    assert not train.dropna(subset=["onset_time"]).duplicated(["well", "onset_time"]).any()
    for _, group in train[train.owner_start <= train.end].groupby("well"):
        ordered = group.sort_values("owner_start")
        assert (ordered.owner_start.iloc[1:] > ordered.end.shift().iloc[1:]).all()
    return train


def normal_history(record, channels):
    """Mask before any calculations. A non-normal label ends the eligible history."""
    assert record.split == "train"
    frame = read(record.instance, ["timestamp", "class", *channels])
    clock = check_clock(frame)
    labels = frame["class"].to_numpy(dtype=float, na_value=np.nan)
    abnormal = np.flatnonzero(np.isfinite(labels) & (labels != 0))
    stop = int(abnormal[0]) if abnormal.size else len(frame)
    if abnormal.size:
        assert clock[stop] == record.onset_time and clock[stop] >= record.owner_start
    else:
        assert pd.isna(record.onset_time)
    normal = (clock[:stop] >= record.owner_start) & (labels[:stop] == 0)
    values = frame.iloc[:stop][channels].to_numpy(dtype=float, copy=True)
    values[~normal] = np.nan
    values[~np.isfinite(values)] = np.nan
    return clock[:stop], normal, values


def features(x):
    """Complete-window summaries. Slope is the least-squares change per minute."""
    offset = np.arange(W) - (W - 1) / 2
    centered = x - x[0]
    return dict(mean=x.mean(), slope=60 * (centered @ offset) / (offset @ offset),
                sd=centered.std(ddof=1), net=centered[-1], max_rate=np.abs(np.diff(x)).max())


def matched_windows(values, normal, info):
    """One exact lead per event. Earlier controls must end in the same normal run."""
    history = consecutive(normal)[-1]
    controls = [len(normal) - lead for lead in CONTROL_LEADS if history >= lead + W - 1]
    for j, sensor in enumerate(CHANNELS):
        x = values[:, j]
        previous = [features(x[i-W+1:i+1]) for i in controls if np.isfinite(x[i-W+1:i+1]).all()]
        for h in HORIZONS:
            end = len(normal) - h
            window = x[end-W+1:end+1] if history >= h + W - 1 else np.array([])
            observed = int(np.isfinite(window).sum())
            row = dict(**info, sensor=sensor, horizon=h, observed=observed,
                       complete=observed == W, controls=len(previous), varying=False)
            if observed == W:
                row.update(features(window))
                row["varying"] = np.ptp(window) > 0
            if previous:
                for key in FEATURES:
                    reference = np.array([v[key] for v in previous])
                    row["normal_" + key] = np.median(reference)
                    if observed == W:
                        row["rank_" + key] = np.sign(row[key] - reference).mean()
            yield row


def quality(values, normal, info):
    for j, sensor in enumerate(CHANNELS):
        x = values[:, j]
        finite = x[np.isfinite(x)]
        continuous = sensor in CONTINUOUS
        repeated = (x[1:] == x[:-1]) & np.isfinite(x[1:])
        flat = (consecutive(repeated) >= CFG["frozen_run_seconds"]).sum() if continuous else np.nan
        yield dict(**info, sensor=sensor, seconds=normal.sum(), observed=len(finite),
                   flat_seconds=flat, varying=len(finite) > 1 and np.ptp(finite) > 0,
                   recording_sd=finite.std(ddof=1) if len(finite) > 1 else np.nan)


def availability(x, normal):
    """Support for full windows with and without a causal two-second carry."""
    valid = np.isfinite(x) & normal
    carry = valid.copy()
    carry[1:] |= valid[:-1] & normal[1:]
    carry[2:] |= valid[:-2] & normal[1:-1] & normal[2:]
    return consecutive(valid) >= W, consecutive(carry) >= W


def coverage(clock, normal, values, info):
    # Every mask is evaluated at native resolution to truncate exposure at gaps.
    support = {s: availability(values[:, CHANNELS.index(s)], normal)
               for s in dict.fromkeys(s for group in SETS.values() for s in group)}
    grid = clock.to_numpy(dtype="datetime64[s]").astype("int64") % STRIDE == 0
    remaining = consecutive(normal[::-1])[::-1]
    lead = len(clock) - np.arange(len(clock))
    core = support[SENSORS[0]][0] & support[SENSORS[1]][0]
    for name, sensors in SETS.items():
        count = np.sum([support[s][0] for s in sensors], axis=0)
        full = count == len(sensors)
        policies = {"complete": full, "carry2": np.logical_and.reduce([support[s][1] for s in sensors]),
                    "core_required": core, "any_two": count >= 2}
        for policy, valid in policies.items():
            for h in HORIZONS:
                negative = valid & (remaining > h)
                positive = valid & (lead <= h) & (remaining == lead) & pd.notna(info["onset"])
                seconds = np.minimum(STRIDE, consecutive(negative[::-1])[::-1])
                yield dict(**info, configuration=name, policy=policy, horizon=h,
                           event=(grid & positive).any(), positives=(grid & positive).sum(),
                           exact=bool(len(clock) >= h and positive[-h]),
                           negatives=(grid & negative).sum(), negative_seconds=seconds[grid].sum(),
                           partial_seconds=seconds[grid & ~full].sum(),
                           partial_event=(grid & positive).any() and not (grid & positive & full).any())


def correlations(values, normal, info):
    """Within-recording normal Pearson and rank correlations, one sample per minute."""
    end = len(normal) - 300 if pd.notna(info["onset"]) else len(normal)
    ids = np.flatnonzero(normal[:max(0, end)])[::60]
    sample = pd.DataFrame(values[ids], columns=CHANNELS)
    sample = sample.loc[:, sample.nunique() > 1]
    pearson = sample.corr(min_periods=20)
    ranks = sample.corr(method="spearman", min_periods=20)
    for a, b in combinations(sample.columns, 2):
        if np.isfinite(ranks.loc[a, b]):
            yield dict(**info, a=a, b=b, pearson=pearson.loc[a, b], spearman=ranks.loc[a, b])


def groups(frame, columns):
    for label, part in [("all", frame), *frame.groupby("folder")]:
        for keys, subset in part.groupby(columns):
            yield dict(folder=label, **dict(zip(columns, keys))), subset


def summarize_quality(records, events):
    result = []
    for keys, rows in groups(records, ["sensor"]):
        sensor = keys["sensor"]
        observed = rows.observed.sum()
        summary = dict(**keys, continuous=sensor in CONTINUOUS, seconds=rows.seconds.sum(),
                       observed=observed, missing_pct=100 * (1 - observed / rows.seconds.sum()),
                       files=len(rows), present_files=rows.observed.gt(0).sum(),
                       varying_files=rows.varying.sum(), flat_seconds=rows.flat_seconds.sum(min_count=1),
                       median_recording_sd=rows.recording_sd.dropna().median())
        for h in HORIZONS:
            e = events[events.sensor.eq(sensor) & events.horizon.eq(h)]
            if keys["folder"] != "all":
                e = e[e.folder.eq(keys["folder"])]
            paired = e[e.complete & e.controls.ge(3)]
            row = dict(**summary, horizon=h, candidates=len(e), complete_events=e.complete.sum(),
                       event_wells=e.loc[e.complete, "well"].nunique(), varying_events=e.varying.sum(),
                       paired=len(paired), paired_wells=paired.well.nunique())
            for feature in FEATURES:
                control = paired["normal_" + feature]
                diff = paired[feature] - control
                scores = paired.groupby("well")["rank_" + feature].mean()
                row["well_rank_" + feature] = scores.mean()
                row["median_delta_" + feature] = diff.median()
                for prefix, sample in [("normal_", control), ("pre_", paired[feature])]:
                    for q, value in sample.quantile([.25, .5, .75]).items():
                        row[f"{prefix}{feature}_p{int(q*100)}"] = value
            result.append(row)
    return pd.DataFrame(result)


def summarize_coverage(records):
    rows = []
    for keys, g in groups(records, ["configuration", "policy", "horizon"]):
        hits = g[g.event]
        rows.append(dict(**keys, sensors=" + ".join(SETS[keys["configuration"]]),
                         events=len(hits), event_wells=hits.well.nunique(), exact_events=g.exact.sum(),
                         partial_only_events=g.partial_event.sum(), positives=g.positives.sum(),
                         negatives=g.negatives.sum(), normal_hours=g.negative_seconds.sum()/3600,
                         partial_hours=g.partial_seconds.sum()/3600))
    return pd.DataFrame(rows)


def paired_checks(events):
    """Sensitivity to well composition and redundancy of paired changes."""
    paired = events[events.complete & events.controls.ge(3)].copy()
    stability = []
    for keys, group in groups(paired, ["sensor", "horizon"]):
        for feature in FEATURES:
            scores = group.groupby("well")["rank_" + feature].mean()
            if len(scores) < 3:
                continue
            omitted = (scores.sum() - scores) / (len(scores) - 1)
            stability.append(dict(**keys, feature=feature, wells=len(scores), events=len(group),
                                  rank=scores.mean(), omit_min=omitted.min(), omit_max=omitted.max()))
    pd.DataFrame(stability).to_csv(TABLES / "expanded_well_sensitivity.csv", index=False)

    changes = []
    for keys, group in groups(paired[paired.sensor.isin(CONTINUOUS)], ["horizon"]):
        for feature in ["mean", "slope", "sd"]:
            delta = group[feature] - group["normal_" + feature]
            wide = group.assign(delta=delta).pivot(index=["well", "instance"], columns="sensor", values="delta")
            rho = wide.corr(method="spearman", min_periods=5)
            for a, b in combinations(wide.columns, 2):
                if np.isfinite(rho.loc[a, b]):
                    common = wide[[a, b]].dropna()
                    changes.append(dict(**keys, feature=feature, a=a, b=b, events=len(common),
                                        wells=common.index.get_level_values("well").nunique(),
                                        spearman=rho.loc[a, b]))
    pd.DataFrame(changes).to_csv(TABLES / "expanded_change_correlations.csv", index=False)


def run():
    quality_rows, events, exposures, pairs = [], [], [], []
    train = training_manifest()
    for record in train.itertuples():
        clock, normal, values = normal_history(record, CHANNELS)
        info = dict(instance=record.instance, well=record.well, folder=record.folder_class,
                    onset=record.onset_time)
        quality_rows.extend(quality(values, normal, info))
        if pd.notna(record.onset_time):
            events.extend(matched_windows(values, normal, info))
        exposures.extend(coverage(clock, normal, values, info))
        pairs.extend(correlations(values, normal, info))
    events = pd.DataFrame(events)
    events.to_csv(TABLES / "sensor_event_coverage.csv", index=False)
    paired_checks(events)
    summary = summarize_quality(pd.DataFrame(quality_rows), events)
    summary.to_csv(TABLES / "expanded_sensor_analysis.csv", index=False)
    comparison = summarize_coverage(pd.DataFrame(exposures))
    comparison.to_csv(TABLES / "sensor_configuration_comparison.csv", index=False)
    correlations_by_pair = []
    for keys, g in groups(pd.DataFrame(pairs), ["a", "b"]):
        correlations_by_pair.append(dict(**keys, files=len(g), wells=g.well.nunique(),
                                         pearson=g.pearson.median(), spearman=g.spearman.median(),
                                         median_abs_spearman=g.spearman.abs().median()))
    pd.DataFrame(correlations_by_pair).to_csv(TABLES / "expanded_correlations.csv", index=False)
    print(f"Scanned {len(train)} training files from {train.well.nunique()} wells.")


if __name__ == "__main__":
    run()

