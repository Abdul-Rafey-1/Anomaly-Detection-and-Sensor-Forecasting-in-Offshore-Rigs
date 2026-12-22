"""Calibrate in grouped training, then evaluate frozen native alarm states."""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .anomaly_calibration import alarm, history_age, quantile_grid
from .anomaly_evaluation import counts, event_summary, events, metrics, ranking, sum_counts, grouped_uncertainty
from .forecast_residual_detectors import OUT as D_DATA
from .refinement_09f import OUT as F_DATA
from .refinement_evaluation_09f import inventory
from .statistical_09c import CFG, CONFIG, CORE, CONTROLS, DATA, META, TABLES, digest, read_json, save, save_json, well_ids

BASELINES = ["stage9d", "stage9f", "constant", "missingness"]
METHODS = CORE + CONTROLS + BASELINES


def frames(split, columns):
    for well in well_ids(split):
        keep = list(dict.fromkeys(META + [m for m in columns if m != "stage9f"]))
        d = pq.read_table(DATA / split / f"{well}.parquet", columns=keep).to_pandas()
        if "stage9f" in columns:
            f = pq.read_table(F_DATA / split / f"{well}.parquet",
                              columns=["floor_max", "timestamp", "instance"]).to_pandas()
            assert d.timestamp.equals(f.timestamp) and d.instance.equals(f.instance)
            d["stage9f"] = f.floor_max
        yield well, d


def compliant(result):
    return (result["false_per_hour"] <= CFG["max_false_episodes_per_hour"]
            and result["normal_flag_fraction"] <= CFG["max_normal_flag_fraction"])


def operating_point(value, k, n, quantile=None):
    return dict(threshold=None if not np.isfinite(value) else float(value),
                k=int(k), n=int(n), quantile=None if pd.isna(quantile) else float(quantile))


def alarm_state(values, reset, setting):
    threshold = setting["threshold"]
    return alarm(values, np.inf if threshold is None else threshold, (setting["k"], setting["n"]), reset)


def calibration_mask(d, method):
    width = int(method.split("_")[-1]) if method.startswith("context_") else 60
    return (d.stage.to_numpy() == 0) & (d.normal_age.to_numpy() >= width+1) & np.isfinite(d[method])


def sweep(method):
    before = []
    train_inventory = inventory("train")
    normal = []
    for _, d in frames("train", [method]):
        val = d[method].to_numpy()
        valid = np.isfinite(val)
        normal.append(val[calibration_mask(d, method)])
        stage = d.stage.to_numpy()
        reset = d.reset.to_numpy()
        code, instances = pd.factorize(d.instance)
        code = code.astype(np.int32)
        abnormal = valid & np.isin(stage, [1, 2])
        event_count = int((train_inventory.loc[instances, ["transient", "developed"]].sum(axis=1)>0).sum())
        before.append((val, stage, valid, reset, history_age(valid, reset), code, abnormal, event_count))
    n_normal = sum(len(x) for x in normal)
    grid = quantile_grid(np.concatenate(normal), CFG["quantiles"])
    rules = CFG["persistence"] if method in CORE else CFG["persistence"][:1]
    out = []
    for (k, n) in rules:
        for q, threshold in [*grid.items(), (None, np.inf)]:
            parts, recalls = [], []
            hits = 0
            for val, stage, valid, reset, age, code, abnormal, event_count in before:
                active, starts = alarm(val, threshold, (k, n), reset, age)
                parts.append(counts(stage, valid, active, starts))
                n_hits = np.unique(code[abnormal & active]).size
                hits += n_hits
                if event_count:
                    recalls.append(n_hits/event_count)
            result = metrics(sum_counts(parts))
            out.append(dict(method=method, **operating_point(threshold, k, n, q),
                            normal_calibration_rows=n_normal, detected_events=hits,
                            well_macro_adjusted_recall=float(np.mean(recalls)), budget_met=bool(compliant(result)),
                            **result))
    return out


def freeze():
    rows = []
    for method in CORE + CONTROLS + ["missingness"]:
        rows.extend(sweep(method))
        save("training_threshold_grid", rows)
        print("Calibrated", method, flush=True)
    grid = pd.DataFrame(rows)
    passing = grid[grid.budget_met].sort_values(
        ["well_macro_adjusted_recall", "recall", "false_per_hour", "normal_flag_fraction", "n"],
        ascending=[False, False, True, True, True], kind="stable")
    best = passing.drop_duplicates("method")
    settings = {r.method: operating_point(r.threshold, r.k, r.n, r.quantile) for r in best.itertuples()}
    old = json.loads((D_DATA / "selected_detector.json").read_text())
    refined = json.loads((F_DATA / "frozen.json").read_text())
    settings.update(stage9d=old["settings"]["Naive_instant"], stage9f=refined["settings"][refined["primary"]],
                    constant=operating_point(np.inf, 1, 1))
    # SD and its square represent the same maximum-channel volatility criterion.
    primary = best[best.method.isin(CORE) & best.method.ne("rolling_variance")].method.iloc[0]
    save_json("frozen_detector", dict(primary=primary, settings=settings,
        references_hash=digest(TABLES / "references.json"),
        config_hash=digest(CONFIG),
        selection="Training budget first, then well-macro coverage-adjusted event recall, "
                  "abnormal observation recall and lower alarm burden."))
    print("Frozen", primary, settings[primary], flush=True)


def summarize(parts, event_rows, scores, labels):
    m = metrics(sum_counts(parts))
    ranks = ranking(np.concatenate(scores), np.concatenate(labels))
    return dict(**m, **ranks, **event_summary(event_rows), budget_met=compliant(m))


def evaluate_method(split, method, setting, shared=(), breakdown=False):
    reference = inventory(split)
    result = [[], [], [], []]
    by_well, by_class = [], {}
    for well, d in frames(split, [method, *shared]):
        values = d[method].to_numpy()
        y = d.stage.to_numpy()
        active, starts = alarm_state(values, d.reset.to_numpy(), setting)
        valid = np.isfinite(values)
        for other in shared:
            valid &= np.isfinite(d[other].to_numpy())
        count = counts(y, valid, active, starts)
        er = events(d, valid, active, starts, reference, well)
        if shared:
            er = [r for r in er if r["monitored"]]
        known = valid & (y != 3)
        for dst, items in zip(result, ([count], er, [values[known]], [y[known]!=0])):
            dst.extend(items)
        if breakdown:
            by_well.append(dict(well=well, **summarize([count], er, [values[known]], [y[known]!=0])))
            folder = d.instance.map(reference.folder).to_numpy()
            for label in np.unique(folder):
                mask = folder == label
                group = by_class.setdefault(int(label), [[], [], [], [], set()])
                group[0].append(counts(y[mask], valid[mask], active[mask], starts[mask]))
                group[1].extend(r for r in er if r["folder"] == label)
                group[2].append(values[mask & known])
                group[3].append(y[mask & known]!=0)
                if (mask & known).any():
                    group[4].add(well)
    pooled = summarize(*result)
    classes = [dict(folder=k, wells=len(v[4]), **summarize(*v[:4])) for k,v in sorted(by_class.items())]
    if breakdown:
        for metric in ["ap", "roc_auc", "precision", "recall", "f1", "event_recall", "false_per_hour"]:
            values = [r[metric] for r in by_well if np.isfinite(r[metric])]
            pooled["well_macro_"+metric] = float(np.mean(values)) if values else np.nan
    return pooled, by_well, classes, result[1]


def evaluate():
    frozen = read_json("frozen_detector")
    assert read_json("validation_receipt")["frozen_hash"] == digest(TABLES / "frozen_detector.json")
    settings = frozen["settings"]
    primary = frozen["primary"]
    full, wells, classes, event_rows, intervals, shared_rows = [], [], [], [], [], []
    for split in ("train", "validation"):
        for method in METHODS:
            row, w, c, e = evaluate_method(split, method, settings[method], breakdown=(split=="validation"))
            tag = dict(split=split, method=method)
            full.append(dict(**tag, **row))
            wells.extend(dict(**tag, **r) for r in w)
            classes.extend(dict(**tag, **r) for r in c)
            event_rows.extend(dict(**tag, **r) for r in e if split=="validation")
            if w:
                intervals.extend(dict(**tag, **r) for r in grouped_uncertainty(w))
            print(split, method, row["detected_events"], flush=True)
        save("performance", full)
    shared_sets = {
        "coverage_first": tuple(dict.fromkeys([*CORE[:7], *BASELINES])),
        "commissioning": ("fixed_local", "local_adaptive", "fixed_global", "rolling_z"),
        "sensor_controls": ("rolling_z", "s5_mean", "s5_agreement", "s2", *CONTROLS[4:9]),
    }
    if primary == "fixed_local":
        shared_sets["primary_legacy"] = (primary, *BASELINES)
    for name, methods in shared_sets.items():
        for method in methods:
            row, *_ = evaluate_method("validation", method, settings[method], shared=methods)
            shared_rows.append(dict(comparison=name, method=method, **row))
    save("well_performance", wells)
    save("class_performance", classes)
    save("event_evaluation", event_rows)
    save("cluster_intervals", intervals)
    save("shared_performance", shared_rows)
    grid = pd.read_csv(TABLES / "training_threshold_grid.csv")
    sweep_rows = []
    for method in (primary, "rolling_z", "fixed_local"):
        if any(r["method"] == method for r in sweep_rows):
            continue
        chosen = settings[method]
        entries = grid[(grid.method==method) & (grid.k==chosen["k"]) & (grid.n==chosen["n"])]
        for r in entries.itertuples():
            setting = operating_point(np.float32(r.threshold), r.k, r.n, r.quantile)
            row, *_ = evaluate_method("validation", method, setting)
            sweep_rows.append(dict(method=method, **setting, **row))
    save("validation_tradeoffs", sweep_rows)


if __name__ == "__main__":
    {"freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
