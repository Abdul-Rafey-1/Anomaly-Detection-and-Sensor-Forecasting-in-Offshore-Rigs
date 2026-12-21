"""Grouped well development experiments. Run training before frozen confirmation."""
import json
import sys
from dataclasses import asdict, dataclass, replace

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .feature_engineering import ROOT, STRIDE, TABLES
from .stage8a_data import (CACHE, META, MODELS, OPTIONS, SEED, columns, population)

FAMILIES = ["RF", "XGB", "LGBM"]
ORIGINAL = ROOT / "models" / "module_b"


@dataclass(frozen=True)
class Trial:
    horizon: int
    history: int = 120
    scope: str = "broad"
    sensors: str = "S5"
    features: str = "compact"
    model: str = "XGB"
    balance: str = "class"
    profile: str = "default"

    @property
    def name(self):
        return "_".join(map(str, asdict(self).values()))

    @property
    def inputs(self):
        if self.model == "original":
            settings = json.loads((ORIGINAL / "settings.json").read_text())
            return next(s["features"] for s in settings if s["horizon"] == self.horizon)
        return columns(self.sensors, self.features)


def screen(h):
    base = Trial(h)
    for w in [120, 60, 300]:
        for family in FAMILIES:
            yield replace(base, history=w, model=family)
        if w == 120:
            for group in ["basic", "univariate", "cross", "flags", "missing"]:
                yield replace(base, features=group)
            for strategy in ["sample", "well", "dense"]:
                yield replace(base, balance=strategy)
            for sensor in ["S2", "S4", "S5", "S6", "PDG"]:
                yield replace(base, sensors=sensor, scope="core")
            for sensor in ["S4", "S6"]:
                yield replace(base, sensors=sensor, scope=sensor)
        if w == 60:
            yield Trial(h, 60, "core", "S2", "original", "original", "bootstrap")
        if w != 300:  # 300 s already defines the matched population
            yield replace(base, history=w, scope="matched")


def estimator(t):
    light = t.profile == "regularized"
    deep = t.profile == "deeper"
    trees = 80 if light else 64 if deep else 48
    depth = 3 if light else 6 if deep else 4
    fraction = .65 if light else .9 if deep else .8
    if t.model == "original":
        return RandomForestClassifier(n_estimators=64, max_depth=4, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=1)
    if t.model == "RF":
        return RandomForestClassifier(n_estimators=trees, max_depth=depth,
            min_samples_leaf=20 if light else 5 if deep else 10,
            max_features=.25 if light else .5 if deep else "sqrt", n_jobs=1, random_state=SEED)
    shared = dict(n_estimators=trees, max_depth=depth, learning_rate=.045 if light else .1 if deep else .08,
                  reg_lambda=8 if light else 1 if deep else 3, colsample_bytree=fraction,
                  random_state=SEED, n_jobs=2)
    if t.model == "XGB":
        return XGBClassifier(**shared, tree_method="hist", min_child_weight=12 if light else 3 if deep else 6)
    if t.model == "LGBM":
        return LGBMClassifier(**shared, num_leaves=2**depth-1, min_child_samples=60 if light else 15 if deep else 30,
                              deterministic=True, force_col_wise=True, verbosity=-1)
    raise ValueError(t.model)


def training_rows(frame, t, fold):
    """All positives, reproducibly sampled negatives. Weight only in-fold rows."""
    eligible = frame.fold.ne(fold).to_numpy()
    positive = frame.target.to_numpy() == 1
    fraction = .20 if t.balance == "dense" else OPTIONS["negative_fraction"]
    draw = np.random.default_rng(SEED).random(len(frame))
    selected = eligible & (positive | (draw < fraction))
    fit = frame.loc[selected]
    y = fit.target.to_numpy()
    if t.balance in ["bootstrap", "sample"]:
        return selected, None
    weights = np.ones(len(fit))
    if t.balance == "well":
        # Split each positive well's mass among events, then among their windows.
        events = fit[y == 1]
        lengths = events.groupby("instance").target.transform("size")
        counts = events.groupby("well").instance.transform("nunique")
        weights[y == 1] = 1 / (lengths * counts)
        normals = fit[y == 0]
        weights[y == 0] = 1 / normals.groupby("well").target.transform("size")
    for label in [0, 1]:
        weights[y == label] *= len(fit) / (2 * weights[y == label].sum())
    return selected, weights


def fit_model(frame, t, fold=0):
    selected, weights = training_rows(frame, t, fold)
    train = frame.loc[selected, t.inputs]
    y = frame.target[selected]
    assert y.nunique() == 2 and not frame.fold[selected].eq(fold).any()
    model = estimator(t)
    model.fit(train, y, sample_weight=weights)
    return model


def predict(model, x):
    if isinstance(model, LGBMClassifier):
        return model.booster_.predict(x, num_threads=2)
    return model.predict_proba(x)[:, 1]


def native_check():
    # Include missing training and prediction values for each installed estimator.
    for name in FAMILIES:
        model = estimator(Trial(300, model=name))
        x = pd.DataFrame({"gauge": np.tile([0., 1., 2., np.nan], 50)})
        model.fit(x, np.tile([0, 0, 1, 1], 50))
        assert np.isfinite(predict(model, x)).all()


def out_of_fold(frame, trial):
    prediction = np.full(len(frame), np.nan)
    for fold in [1, 2, 3]:
        hold = frame.fold.eq(fold)
        assert set(frame.well[hold]).isdisjoint(frame.well[~hold])
        model = fit_model(frame, trial, fold)
        prediction[hold] = predict(model, frame.loc[hold, trial.inputs])
    assert np.isfinite(prediction).all()
    return prediction


def cache_name(t):
    return CACHE / f"oof_{t.name}.npy"


def run_trials(trials, resume=False):
    current = None
    frame = None
    for t in trials:
        path = cache_name(t)
        if resume and path.exists():
            continue
        key = (t.history, t.horizon, t.scope)
        if current != key:
            del frame
            frame = population("train", *key)
            current = key
            meta_path = CACHE / f"meta_{t.history}_{t.horizon}_{t.scope}.parquet"
            frame[META + ["fold", "target", "negative_seconds"]].to_parquet(meta_path, index=False)
        scores = out_of_fold(frame, t)
        with path.with_suffix(".tmp").open("wb") as handle:
            np.save(handle, scores)
        path.with_suffix(".tmp").replace(path)
        print("OOF", t.name, flush=True)


if __name__ == "__main__":
    native_check()
    run_trials(screen(int(sys.argv[1])), resume="--resume" in sys.argv)

