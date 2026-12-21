"""Freeze grouped development choices, then confirm independently of selection."""
from dataclasses import asdict, replace
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .expanded_fault_forecasting import (Trial, ORIGINAL, fit_model, predict, screen,
                                          run_trials, estimator)
from .stage8a_data import (CACHE, MODELS, SEED, META, SENSORS, KEY, prepare, population)
from .stage8a_metrics import (choose_threshold, detailed, measure, read_oof, shortlist, tradeoff)
from .feature_engineering import TABLES, HORIZONS


def save(name, rows):
    pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False, float_format="%.12g")


def record_predictions(frame, score, threshold, name, split):
    view = frame[META + ["target", "negative_seconds", "fold"]].copy()
    view["score"] = score
    view["alarm"] = score >= threshold
    view.to_parquet(CACHE / f"{split}_scores_{name}.parquet", compression="zstd", index=False)


def fold_inventory(m, h, scope):
    for fold, part in m.groupby("fold"):
        events = part[part.target.eq(1)].drop_duplicates("instance")
        assert set(events.folder) == {2, 7, 8}
        yield dict(horizon=h, scope=scope, fold=fold, wells=",".join(sorted(part.well.unique())),
                   events=len(events), event_wells=events.well.nunique(), positives=part.target.sum(),
                   normal_hours=part.negative_seconds.sum()/3600,
                   **{f"class_{c}": int((events.folder == c).sum()) for c in [2, 7, 8]})


def evaluate_oof(t):
    m, scores = read_oof(t)
    curve = tradeoff(m, scores)
    threshold = choose_threshold(curve)
    metrics = measure(m, scores, threshold)
    row = dict(trial=t.name, **asdict(t), n_features=len(t.inputs), **metrics)
    return row, curve.assign(trial=t.name), m, scores


def tune(h):
    """Tune only the best grouped default per family. Save the exact candidate list."""
    trials = list(screen(h))
    results = [evaluate_oof(t)[0] for t in trials if t.scope == "broad" and t.features != "missing"]
    winners = shortlist(pd.DataFrame(results)).drop_duplicates("model")
    new = []
    for name in winners.trial:
        base = next(t for t in trials if t.name == name)
        new.extend(replace(base, profile=profile) for profile in ["regularized", "deeper"])
    (CACHE / f"tuning_{h}.json").write_text(json.dumps([asdict(t) for t in new], indent=2))
    run_trials(new, resume="--resume" in sys.argv)


def evaluate_trials(trials):
    rows, curves, folds = [], [], []
    for t in trials:
        row, curve, m, scores = evaluate_oof(t)
        rows.append(row)
        curves.append(curve)
        for fold, idx in m.groupby("fold").indices.items():
            folds.append(dict(trial=t.name, fold=fold, **measure(m.iloc[idx], scores[idx], row["threshold"])))
    return rows, curves, folds


def development(h):
    trials = list(screen(h)) + [Trial(**args) for args in json.loads((CACHE/f"tuning_{h}.json").read_text())]
    rows, curves, folds = evaluate_trials(trials)
    breakdown = []
    table = pd.DataFrame(rows)
    ranked = shortlist(table).drop_duplicates("model")
    best = ranked.iloc[0].trial
    selected = list(ranked.trial) + [t.name for t in trials if t.features in ("original", "missing")]
    settings, inventory = [], []
    for t in trials:
        if t.name not in selected:
            continue
        m, scores = read_oof(t)
        threshold = float(table.loc[table.trial == t.name, "threshold"].item())
        role = "candidate" if t.name == best else "comparison"
        settings.append(dict(trial=asdict(t), threshold=threshold, role=role, features=t.inputs))
        record_predictions(m, scores, threshold, t.name, "oof")
        breakdown.extend(detailed(m, scores, threshold, t.name, "oof"))
        if role == "candidate" or t.model == "original":
            inventory.extend(fold_inventory(m, h, t.scope))
            rows.append(dict(trial=f"constant_{h}_{t.scope}", model="constant", horizon=h, scope=t.scope,
                             history=t.history, sensors=t.sensors, **measure(m, np.zeros(len(m)), 1.)))
    print("Frozen", h, best, flush=True)
    return settings, rows, curves, folds, breakdown, inventory


def freeze():
    MODELS.mkdir(parents=True, exist_ok=True)
    results = [development(h) for h in HORIZONS]
    settings, rows, curves, folds, breakdown, inventory = [
        [item for result in results for item in result[i]] for i in range(6)]
    table = pd.DataFrame(rows)
    table["shortlisted"] = table.trial.isin([Trial(**s["trial"]).name for s in settings])
    table["candidate"] = table.trial.isin([Trial(**s["trial"]).name for s in settings if s["role"] == "candidate"])
    save("grouped_cv_results", table)
    save("stage8a_fold_metrics", folds)
    save("stage8a_folds", inventory)
    save("stage8a_oof_breakdown", breakdown)
    save("stage8a_thresholds", pd.concat(curves, ignore_index=True))
    default = table[table.profile.eq("default")]
    compact = default[default.features.eq("compact") & default.balance.eq("class")]
    save("sensor_model_comparison", compact[compact.model.eq("XGB") & compact.history.eq(120) &
                                           ~compact.scope.eq("matched")])
    save("window_model_comparison", compact[compact.model.eq("XGB") & (compact.scope.eq("matched") |
                                           (compact.scope.eq("broad") & compact.history.eq(300)))])
    save("feature_ablation", default[default.scope.eq("broad") & default.history.eq(120) &
                                     default.model.eq("XGB") & default.balance.eq("class")])
    save("classifier_comparison", compact[compact.scope.eq("broad")])
    save("stage8a_imbalance", default[default.scope.eq("broad") & default.features.eq("compact") &
                                      default.history.eq(120) & default.model.eq("XGB")])
    tuned = table[table.profile.isin(["deeper", "regularized"])]
    names = set(tuned.trial.str.rsplit("_", n=1).str[0])
    hyper = table[table.trial.str.rsplit("_", n=1).str[0].isin(names)].copy()
    params = []
    for r in hyper.to_dict("records"):
        trial = Trial(**{k:r[k] for k in Trial.__dataclass_fields__})
        params.append(estimator(trial).get_params())
    for key in ["n_estimators", "max_depth", "learning_rate", "min_samples_leaf", "min_child_samples",
                "min_child_weight", "reg_lambda", "max_features", "colsample_bytree", "num_leaves"]:
        hyper[key] = [p.get(key) for p in params]
    save("hyperparameter_comparison", hyper)
    (MODELS/"selection.json").write_text(json.dumps(settings, indent=2))


def permutation(t, model, frame, score):
    """Circularly shift a channel's columns together inside each validation recording."""
    x = frame[t.inputs]
    y = frame.target
    original = average_precision_score(y, score)
    rng = np.random.default_rng(SEED)
    groups = frame.groupby("instance").indices.values()
    for sensor in SENSORS[t.sensors]:
        cols = [c for c in t.inputs if sensor+"_" in c or "__"+sensor+"_" in c]
        for repeat in range(3):
            index = np.arange(len(x))
            for ids in groups:
                if len(ids) > 1:
                    index[ids] = np.roll(ids, rng.integers(1, len(ids)))
            shuffled = x.copy()
            shuffled[cols] = x.iloc[index][cols].to_numpy()
            changed = average_precision_score(y, predict(model, shuffled))
            yield dict(horizon=t.horizon, trial=t.name, sensor=sensor, repeat=repeat,
                       original_ap=original, shifted_ap=changed, ap_drop=original-changed)


def shared_comparison(settings, split):
    """Score the same TPT-complete opportunities and time at risk for both systems."""
    rows = []
    for h in HORIZONS:
        entries = [s for s in settings if s["trial"]["horizon"] == h and
                   (s["role"] == "candidate" or s["trial"]["model"] == "original")]
        w = max(s["trial"]["history"] for s in entries)
        reference = pd.read_parquet(CACHE/f"{'train' if split == 'oof' else split}_{w}.parquet",
                                    columns=META + ["S2", f"y{h}", f"seconds_S2_{h}"])
        reference = reference[reference.S2 & reference[f"y{h}"].ge(0)].rename(
            columns={f"y{h}": "target", f"seconds_S2_{h}": "negative_seconds"})
        for entry in entries:
            trial = Trial(**entry["trial"])
            data = pd.read_parquet(CACHE/f"{split}_scores_{trial.name}.parquet",
                                   columns=KEY + ["target", "score"])
            frame = reference.merge(data, on=KEY+["target"], validate="one_to_one").sort_values(KEY)
            assert len(frame) == len(reference)
            threshold = entry["threshold"]
            if split == "validation" and trial.model == "original":
                threshold = joblib.load(ORIGINAL/f"rf_{h}s.joblib")["threshold"]
            rows.append(dict(split=split, horizon=h, trial=trial.name,
                             **measure(frame, frame.score.to_numpy(), threshold)))
    return rows


def sensitivity():
    """Delete one well from frozen predictions at a time, keeping thresholds fixed."""
    rows = []
    for item in json.loads((MODELS/"selection.json").read_text()):
        if item["role"] != "candidate":
            continue
        trial = Trial(**item["trial"])
        for split in ["oof", "validation"]:
            data = pd.read_parquet(CACHE/f"{split}_scores_{trial.name}.parquet")
            for well in data.well.unique():
                part = data[data.well != well]
                rows.append(dict(horizon=trial.horizon, split=split, omitted=well,
                                 **measure(part, part.score.to_numpy(), item["threshold"])))
    save("stage8a_well_sensitivity", rows)
    curve = pd.read_csv(TABLES/"stage8a_thresholds.csv")
    frontier = []
    for budget in [.1, .25, .5, 1.]:
        eligible = curve[(curve.false_per_hour <= budget) & (curve.normal_flag_fraction <= .01)]
        best = eligible.sort_values(["hits", "false_per_hour"], ascending=[False, True])
        frontier.append(best.drop_duplicates("trial").assign(budget=budget))
    save("stage8a_recall_at_budget", pd.concat(frontier))


def confirm():
    settings = json.loads((MODELS/"selection.json").read_text())
    rows, breakdown, importance = [], [], []
    for item in settings:
        t = Trial(**item["trial"])
        if t.model == "original":
            bundle = joblib.load(ORIGINAL / f"rf_{t.horizon}s.joblib")
            model, threshold = bundle["forest"], bundle["threshold"]
            assert t.inputs == bundle["features"]
        else:
            threshold = item["threshold"]
            train = population("train", t.history, t.horizon, t.scope)
            model = fit_model(train, t)
            del train
            joblib.dump(dict(**item, model=model), MODELS/f"{t.name}.joblib", compress=3)
        frame = population("validation", t.history, t.horizon, t.scope)
        score = predict(model, frame[t.inputs])
        record_predictions(frame, score, threshold, t.name, "validation")
        rows.append(dict(trial=t.name, role=item["role"], **asdict(t), **measure(frame, score, threshold)))
        breakdown.extend(detailed(frame, score, threshold, t.name, "validation"))
        if item["role"] == "candidate":
            importance.extend(permutation(t, model, frame, score))
        if item["role"] == "candidate" or t.model == "original":
            rows.append(dict(trial=f"constant_{t.horizon}_{t.scope}", role="reference",
                             model="constant", horizon=t.horizon, scope=t.scope, history=t.history,
                             **measure(frame, np.zeros(len(frame)), 1.)))
        print("Confirmed", t.name, flush=True)
    save("validation_model_comparison", rows)
    save("stage8a_validation_breakdown", breakdown)
    save("stage8a_permutation", importance)
    save("stage8a_shared_origins", shared_comparison(settings, "oof") + shared_comparison(settings, "validation"))


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "confirm":
        if not (MODELS/"selection.json").exists():
            raise RuntimeError("Freeze training choices first.")
        prepare("validation")
        confirm()
    elif sys.argv[1] == "sensitivity":
        sensitivity()
    else:
        tune(int(sys.argv[1]))

