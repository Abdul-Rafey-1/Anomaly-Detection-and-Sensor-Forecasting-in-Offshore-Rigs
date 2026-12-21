"""Checks on training and validation inputs only."""
import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .expanded_fault_forecasting import (Trial, fit_model, predict, native_check, training_rows)
from .stage8a_data import CACHE, MODELS, FOLDS, KEY, population
from .stage8a_metrics import read_oof, tradeoff, choose_threshold
from .feature_engineering import HORIZONS, TABLES
from .fault_forecasting import episodes, summarize
from .preprocessing import read
from .validate_stage7b import test_windows


def inputs():
    test_windows()
    native_check()
    assert len(FOLDS) == 18
    frame = population("train", 120, 300, "core")
    assert not frame.duplicated(["well", "origin"]).any()
    assert frame["P-MON-CKP_sd"].isna().any()
    for missing in [False, True]:
        sample = frame[frame["P-PDG_sd"].isna().eq(missing)].iloc[0]
        raw = read(sample.instance, ["timestamp", "class", "P-PDG"])
        x = raw.loc[raw.timestamp.between(sample.origin-pd.Timedelta(seconds=120), sample.origin)]
        assert len(x) == 121 and x["class"].eq(0).all()
        if missing:
            assert not np.isfinite(x["P-PDG"]).all()
        else:
            np.testing.assert_allclose(x["P-PDG"].std(), sample["P-PDG_sd"], atol=1e-6, rtol=1e-5)
    del frame
    for h in HORIZONS:
        broad = population("train", 120, h, "broad")
        for fold in [1, 2, 3]:
            fit, weights = training_rows(broad, Trial(h, balance="well"), fold)
            assert not set(broad.well[fit]).intersection(broad.well[broad.fold.eq(fold)])
            totals = broad.loc[fit, ["target", "well"]].assign(weight=weights).groupby(["target","well"]).weight.sum()
            for label in [0, 1]:
                np.testing.assert_allclose(totals[label].values, totals[label].mean())
        for family in ["RF", "XGB", "LGBM"]:
            trial = Trial(h, model=family)
            original, scores = read_oof(trial)
            assert broad[KEY].equals(original[KEY])
            hold = broad.fold.eq(1)
            fitted = fit_model(broad, trial, 1)
            repeated = predict(fitted, broad.loc[hold, trial.inputs])
            np.testing.assert_allclose(repeated, scores[hold], rtol=1e-7, atol=1e-9)
            print("Repeated fold 1", h, family, flush=True)
        del broad


def verify_metrics(frame, threshold, reference):
    data = frame.rename(columns={"score":"probability"})
    data["alarm"] = data.probability.ge(threshold)
    data["episode_start"] = episodes(data, threshold)
    check = summarize(data)
    for name, column in [("tp","tp"), ("fp","fp"), ("fn","fn"), ("tn","tn"),
                         ("event_recall","event_recall"), ("detected_events","hits"),
                         ("false_episodes_per_hour","false_per_hour"), ("median_lead_s","median_lead_s"),
                         ("precision","precision"), ("recall","recall"), ("f1","f1")]:
        np.testing.assert_allclose(check[name], reference[column], rtol=1e-8, equal_nan=True)
    precision, recall, _ = precision_recall_curve(data.target, data.probability)
    np.testing.assert_allclose(-np.diff(recall) @ precision[:-1], reference["ap"], rtol=1e-8)


def results():
    settings = json.loads((MODELS / "selection.json").read_text())
    cv = pd.read_csv(TABLES/"grouped_cv_results.csv").set_index("trial")
    validation = pd.read_csv(TABLES/"validation_model_comparison.csv").set_index("trial")
    for item in settings:
        t = Trial(**item["trial"])
        for split, ref in [("oof", cv), ("validation", validation)]:
            data = pd.read_parquet(CACHE/f"{split}_scores_{t.name}.parquet")
            assert data.target.isin([0, 1]).all() and not data.duplicated(["well","origin"]).any()
            assert (data.origin.lt(data.onset) | data.onset.isna()).all()
            assert (data.onset-data.origin).dt.total_seconds().between(1, t.horizon).eq(data.target).all()
            if split == "oof":
                assert data.fold.eq(data.well.map(FOLDS)).all()
                curve = tradeoff(data, data.score.to_numpy())
                assert choose_threshold(curve) == item["threshold"]
                row = curve[curve.threshold == item["threshold"]].iloc[0]
                np.testing.assert_allclose(row.false_per_hour, ref.loc[t.name, "false_per_hour"])
                assert row.hits == ref.loc[t.name, "hits"]
            else:
                assert set(data.well).isdisjoint(FOLDS)
            threshold = item["threshold"]
            if split == "validation" and t.model == "original":
                threshold = joblib.load(MODELS.parent/"module_b"/f"rf_{t.horizon}s.joblib")["threshold"]
            assert data.alarm.eq(data.score.ge(threshold)).all()
            verify_metrics(data, threshold, ref.loc[t.name])
        if item["role"] == "candidate":
            bundle = joblib.load(MODELS/f"{t.name}.joblib")
            frame = population("validation", t.history, t.horizon, t.scope)
            assert data[KEY].equals(frame[KEY])
            np.testing.assert_allclose(predict(bundle["model"], frame[bundle["features"]]), data.score)
    for h in HORIZONS:
        key = ["instance", "origin", "target", "negative_seconds"]
        longest = pd.read_parquet(CACHE/f"meta_300_{h}_broad.parquet")
        for w in [60,120]:
            assert longest[key].equals(pd.read_parquet(CACHE/f"meta_{w}_{h}_matched.parquet")[key])
    print("Verified matching, exclusions, thresholds, original episode rules, AP, metrics and candidate reloads.")


if __name__ == "__main__":
    if "inputs" in sys.argv:
        inputs()
    else:
        results()

