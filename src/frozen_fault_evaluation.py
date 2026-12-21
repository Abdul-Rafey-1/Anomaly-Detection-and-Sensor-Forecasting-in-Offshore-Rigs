"""Stage 8B. Apply the existing Module B artifacts to the fixed test wells."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from .expanded_feature_engineering import CONFIGS, batches, history
from .expanded_fault_forecasting import Trial
from .fault_forecasting import episodes, summarize
from .feature_engineering import CFG, ROOT, TABLES, STRIDE, HORIZONS, CACHE
from .preprocessing import consecutive

OPTIONS = CFG["stage_8b"]
PREDICTIONS = ROOT / OPTIONS["predictions"]
KEY = ["instance", "origin"]
GAUGES = CONFIGS["S5"]
SYSTEMS = ("RF", "XGB")


def test_manifest():
    manifest = pd.read_csv(TABLES/"split_manifest.csv", parse_dates=["owner_start", "onset_time"])
    assert manifest.groupby("well").split.nunique().max() == 1
    test = manifest[manifest.split.eq("test")]
    assert test.source.eq("real").all() and test.folder_class.isin([0, 2, 7, 8]).all()
    assert not test.dropna(subset=["onset_time"]).duplicated(["well", "onset_time"]).any()
    return test


def frozen_model(system, h):
    """Resolve the sole candidate for this horizon and verify its serialized schema."""
    manifest = ROOT / OPTIONS[system.lower()+"_manifest"]
    settings = json.loads(manifest.read_text())
    if system == "XGB":
        entry, = [r for r in settings if r["role"] == "candidate" and r["trial"]["horizon"] == h]
        trial = Trial(**entry["trial"])
        assert (trial.model, trial.sensors, trial.history, trial.scope) == ("XGB", "S5", 120, "broad")
        assert trial.inputs == entry["features"]
        path = manifest.parent / (trial.name+".joblib")
        bundle = joblib.load(path)
        model = bundle["model"]
        expected = {300: (64, 6, .10, 3, 1, .90), 60: (80, 3, .045, 12, 8, .65)}
        keys = ["n_estimators", "max_depth", "learning_rate", "min_child_weight",
                "reg_lambda", "colsample_bytree"]
        assert tuple(model.get_params()[k] for k in keys) == expected[h]
        assert model.get_booster().num_boosted_rounds() == model.n_estimators
    else:
        entry, = [r for r in settings if r["horizon"] == h]
        path = manifest.parent / f"rf_{h}s.joblib"
        bundle = joblib.load(path)
        model = bundle["forest"]
        assert len(model.estimators_) == 64 and model.max_depth == entry["depth"]
    assert all(bundle[key] == value for key, value in entry.items())
    assert list(model.feature_names_in_) == entry["features"]
    assert list(model.classes_) == [0, 1]
    audit = dict(system=system, horizon=h, path=path.name, threshold=entry["threshold"],
                 model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                 features="|".join(entry["features"]))
    return model, entry["features"], entry["threshold"], audit


def label_grid(record):
    """Sensor-independent reference. Even origins missed by both systems are retained."""
    clock, normal, values = history(record)
    past = consecutive(normal)
    future = consecutive(normal[::-1])[::-1]
    lead = len(clock) - np.arange(len(clock))
    event = pd.notna(record.onset_time) and record.onset_time >= record.owner_start
    grid = clock.to_numpy(dtype="datetime64[s]").astype("int64") % STRIDE == 0
    available = {w: np.column_stack([consecutive(normal & np.isfinite(x)) >= w+1
                                    for x in values[:, :5].T]) for w in [60, 120]}
    masks = {"reference": past >= 61, "RF": available[60][:, :2].all(axis=1),
             "XGB": available[120].sum(axis=1) >= 2}
    masks["shared"] = masks["RF"] & masks["XGB"]
    for h in HORIZONS:
        positive = event & (lead <= h) & (future == lead)
        negative = future > h
        pos = np.flatnonzero(grid & masks["reference"] & (positive | negative))
        data = dict(origin=clock[pos], instance=record.instance, well=record.well,
                    folder=record.folder_class, onset=record.onset_time, horizon=h,
                    target=positive[pos].astype("int8"), history120=past[pos] >= 121)
        for name, valid in masks.items():
            run = consecutive((valid & negative)[::-1])[::-1]
            data[name+"_seconds"] = np.minimum(STRIDE, run[pos])
        for w, support in available.items():
            sensors = GAUGES if w == 120 else GAUGES[:2]
            for j, s in enumerate(sensors):
                data[f"{s}_{w}"] = support[pos, j]
        for system in SYSTEMS:
            data[system+"_eligible"] = masks[system][pos]
        yield pd.DataFrame(data)


def score_inputs(system, h, features):
    if system == "RF":
        raw = pd.read_parquet(CACHE/"test.parquet")
        raw = raw[raw[f"use{h}"]]
        meta = raw[KEY + [f"y{h}", f"seconds{h}"]].rename(
            columns={f"y{h}":"target", f"seconds{h}":"negative_seconds"})
        return raw[features], meta
    inputs, info = [], []
    for x, y, meta in batches("test", 120, h, "S5", "any_two"):
        inputs.append(x[features].astype("float32"))
        info.append(meta.assign(target=y))
    return pd.concat(inputs, ignore_index=True), pd.concat(info, ignore_index=True)


def apply_model(frame, system, h):
    model, features, threshold, audit = frozen_model(system, h)
    x, meta = score_inputs(system, h, features)
    assert x.index.equals(meta.index) and list(x) == features
    eligible = frame[system+"_eligible"]
    expected = frame.loc[eligible]
    index = pd.MultiIndex.from_frame(meta[KEY])
    order = index.get_indexer(pd.MultiIndex.from_frame(expected[KEY]))
    assert index.is_unique and len(order) == len(index) and (order >= 0).all()
    np.testing.assert_array_equal(meta.target.to_numpy()[order], expected.target)
    np.testing.assert_array_equal(meta.negative_seconds.to_numpy()[order], expected[system+"_seconds"])
    scores = model.predict_proba(x)[:, 1].astype(float)[order]
    assert np.isfinite(scores).all()
    starts = episodes(expected.assign(probability=scores), threshold)
    frame[system+"_score"] = np.nan
    frame[system+"_threshold"] = threshold
    frame.loc[eligible, system+"_score"] = scores
    for suffix, values in [("alarm", scores >= threshold), ("start", starts.to_numpy())]:
        frame[system+"_"+suffix] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
        frame.loc[eligible, system+"_"+suffix] = values
    return audit


def population(frame, system, scope):
    keep = frame[system+"_eligible"]
    exposure = system
    if scope == "shared":
        keep = frame.RF_eligible & frame.XGB_eligible
        exposure = "shared"
    part = frame[keep].copy()
    # Carry starts from the actual monitored sequence. Removing other timestamps
    # must not turn an alarm already active before the risk interval into a hit.
    part["negative_seconds"] = part[exposure+"_seconds"]
    part["probability"] = part[system+"_score"]  # legacy name required by summarize
    part["alarm"] = part[system+"_alarm"].astype(bool)
    part["episode_start"] = part[system+"_start"].astype(bool)
    return part


def metrics(part, reference):
    info = dict(reference_events=reference.loc[reference.target.eq(1), "instance"].nunique(),
                reference_origins=len(reference), reference_hours=reference.reference_seconds.sum()/3600)
    if len(part):
        info.update(summarize(part))
        # An alarm may already be active when common monitoring begins.
        boundary = (part.instance.ne(part.instance.shift()) |
                    part.origin.diff().ne(pd.Timedelta(seconds=STRIDE)))
        info["carried_in"] = int((boundary & part.alarm & ~part.episode_start).sum())
        info["normal_flag_pct"] = 100*info["fp"] / (info["fp"]+info["tn"]) if info["fp"]+info["tn"] else np.nan
        info["event_wells"] = part.loc[part.target.eq(1), "well"].nunique()
    else:
        info.update(origins=0, normal_hours=0., eligible_events=0, event_wells=0)
    info["uncovered_events"] = info["reference_events"] - info["eligible_events"]
    info["uncovered_origins"] = len(reference) - len(part)
    info["uncovered_hours"] = info["reference_hours"] - info["normal_hours"]
    return info


def event_rows(part, recordings, h):
    for record in recordings.dropna(subset=["onset_time"]).itertuples():
        risk = part[part.instance.eq(record.instance) & part.target.eq(1)]
        starts = risk[risk.episode_start]
        warning = starts.origin.min()
        lead = (record.onset_time - warning).total_seconds()
        exact = risk[risk.origin.eq(record.onset_time - pd.Timedelta(seconds=h))]
        status = "uncovered" if risk.empty else ("warned" if len(starts) else "missed")
        yield dict(instance=record.instance, well=record.well, folder=record.folder_class,
                   onset=record.onset_time, onset_label=int(record.onset_label), status=status,
                   eligible_origins=len(risk), flagged_origins=risk.alarm.sum() if len(risk) else None,
                   first_warning=warning, lead_s=lead, exact_origin_available=bool(len(exact)),
                   start_at_exact_horizon=bool(exact.episode_start.any()) if len(exact) else None)


def periods(frame):
    """Run-length summaries of who could be scored, on the reference grid."""
    status = np.select([frame.RF_eligible & frame.XGB_eligible, frame.RF_eligible, frame.XGB_eligible],
                       ["both", "RF only", "XGB only"], default="neither")
    data = frame.assign(availability=status)
    boundary = (data.instance.ne(data.instance.shift()) | data.availability.ne(data.availability.shift()) |
                data.origin.diff().ne(pd.Timedelta(seconds=STRIDE)) | data.target.ne(data.target.shift()))
    return data.groupby(boundary.cumsum()).agg(
        horizon=("horizon","first"), well=("well","first"), instance=("instance","first"),
        availability=("availability","first"), target=("target","first"),
        first_origin=("origin","first"), last_origin=("origin","last"), origins=("origin","size"),
        reference_seconds=("reference_seconds","sum"), RF_seconds=("RF_seconds","sum"),
        XGB_seconds=("XGB_seconds","sum"), shared_seconds=("shared_seconds","sum"))


def run():
    assert STRIDE == 15
    manifest = test_manifest()
    grid = pd.concat([part for r in manifest.itertuples() for part in label_grid(r)], ignore_index=True)
    predictions, audit, totals, events, details, omissions, ranges, sensors = [], [], [], [], [], [], [], []
    for h in HORIZONS:
        frame = grid[grid.horizon.eq(h)].sort_values(KEY, ignore_index=True)
        assert not frame.duplicated(["well", "origin"]).any()
        for system in SYSTEMS:
            audit.append(apply_model(frame, system, h))
        predictions.append(frame)
        ranges.append(periods(frame))
        for w, channels in [(60, GAUGES[:2]), (120, GAUGES)]:
            for well, subset in [("all", frame), *frame.groupby("well")]:
                g = subset[subset.history120] if w == 120 else subset
                for s in channels:
                    valid = g[g[f"{s}_{w}"]]
                    sensors.append(dict(horizon=h, history=w, well=well, sensor=s, origins=len(g),
                        complete=len(valid), complete_pct=100*len(valid)/len(g) if len(g) else np.nan,
                        eligible_events=valid.loc[valid.target.eq(1), "instance"].nunique()))
        for scope in ["full", "shared"]:
            for system in SYSTEMS:
                part = population(frame, system, scope)
                key = dict(scope=scope, horizon=h, population=system if scope=="full" else "shared")
                meta = dict(**key, model=system)
                totals.append(dict(**meta, threshold=frame[system+"_threshold"].iat[0], **metrics(part, frame)))
                if scope=="full" or system=="RF":
                    baseline = part.assign(probability=.5, alarm=False, episode_start=False)
                    totals.append(dict(**key, model="constant", threshold=1., **metrics(baseline, frame)))
                    decision = metrics(baseline, frame)
                    decision["pr_auc_ap"] = np.nan
                    totals.append(dict(**key, model="no_alert", **decision))
                events.extend(dict(**meta, **row) for row in event_rows(part, manifest, h))
                for field in ["well", "folder"]:
                    for value in sorted(frame[field].unique()):
                        same = part[field].eq(value)
                        reference = frame[field].eq(value)
                        details.append(dict(**meta, by=field, value=value,
                                            **metrics(part[same], frame[reference])))
                        if field == "well":
                            omissions.append(dict(**meta, omitted=value, **metrics(part[~same], frame[~reference])))
    result = pd.DataFrame(totals)
    pd.concat(predictions, ignore_index=True).to_parquet(PREDICTIONS, index=False, compression="zstd")
    tables = dict(test_metrics=result[result.scope.eq("full")],
                  shared_comparison=result[result.scope.eq("shared")], event_evaluation=events,
                  well_class_breakdown=details, sensor_coverage=sensors,
                  monitoring_periods=pd.concat(ranges), well_sensitivity=omissions, model_audit=audit)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(TABLES/f"stage8b_{name}.csv", index=False)
    print(result[result.model.isin(SYSTEMS)][["scope","horizon","model","origins","pr_auc_ap",
          "eligible_events","detected_events","normal_hours","false_episodes","normal_flag_pct"]].to_string(index=False))


if __name__ == "__main__":
    run()

