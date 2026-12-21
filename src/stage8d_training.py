"""Stage 8D grouped experiments. Only training and validation matrices are accessible here."""
from dataclasses import asdict,replace
import json
import sys

import numpy as np
import pandas as pd
from .expanded_fault_forecasting import Trial, FAMILIES, out_of_fold, estimator
from .stage8a_data import KEY, META, MODELS as OLD_MODELS, columns
from .stage8a_metrics import choose_threshold, measure, tradeoff, shortlist
from .stage8d_data import DATA, MANIFEST, CURRENT, TABLES, save

REPORT = META+["target","negative_seconds","fold"]


def previous(h):
    items = json.loads((OLD_MODELS/"selection.json").read_text())
    return [Trial(**s["trial"]) for s in items if s["trial"]["horizon"]==h]


def design(h):
    base = Trial(h)
    yield from previous(h)
    for family in FAMILIES:
        for group in ["compact","basic"]:
            for weighting in ["class","well"]:
                yield replace(base,model=family,features=group,balance=weighting)
    for group in ["univariate","cross"]:
        yield replace(base,features=group)
    for config in ["S2","S4","S5","S6"]:
        yield replace(base,sensors=config,scope="core")
    for config in ["S4","S6"]:
        yield replace(base,sensors=config,scope=config)
    for history in [60,300]:
        yield replace(base,history=history)
    for history in [60,120]:
        yield replace(base,history=history,scope="matched")


def population(split,t):
    if split not in ("train","validation"):
        raise ValueError("Stage 8D permits development populations only")
    mask = {"core":"S2","broad":"S5","S4":"S4","S6":"S6","matched":"S5"}[t.scope]
    sec = f"seconds_{mask}_{t.horizon}"
    target = f"y{t.horizon}"
    # Shared inputs allow one read for all trials at a fixed window and policy.
    features = list(dict.fromkeys(columns("S6","flags")+columns("S6","compact")))
    frame = pd.read_parquet(DATA/f"{split}_{t.history}.parquet",columns=META+[target,mask,sec]+features)
    frame = frame.loc[frame[mask] & frame[target].ge(0)].copy()
    if t.scope=="matched":
        ref = pd.read_parquet(DATA/f"{split}_300.parquet",columns=KEY+[target,mask,sec])
        ref = ref[ref[mask] & ref[target].ge(0)]
        frame = frame.drop(columns=sec).merge(ref[KEY+[target,sec]],on=KEY+[target],validate="one_to_one")
        assert len(frame)==len(ref)
    frame = frame.rename(columns={target:"target",sec:"negative_seconds"})
    m = pd.read_csv(MANIFEST)
    part = m[m.split.eq(split)].set_index("instance")
    frame["fold"] = frame.instance.map(part.fold)
    assert frame.well.eq(frame.instance.map(part.well)).all()
    assert frame.fold.notna().all() and frame.fold.gt(0).eq(split=="train").all()
    # Original sorted rows first, preserving the old seeded negative draw on shared keys.
    frame["added"] = ~frame.folder.isin(CURRENT)
    frame = frame.sort_values(["added",*KEY],ignore_index=True)
    assert not frame.duplicated(["well","origin"]).any()
    return frame.astype({key:"float32" for key in features})


def score_path(t):
    return DATA/f"oof_{t.name}.npy"


def load_scores(t):
    key = f"{t.horizon}_{t.history}_{t.scope}"
    return pd.read_parquet(DATA/f"meta_{key}.parquet"),np.load(score_path(t))


def run(h,resume=False):
    rows, curves, folds = [],[],[]
    cached,frame = None,None
    seen = set()

    def evaluate(trials):
        nonlocal cached,frame
        for t in trials:
            if t in seen:
                continue
            seen.add(t)
            key = f"{h}_{t.history}_{t.scope}"
            if key!=cached:
                frame = None
                frame = population("train",t)
                frame[REPORT].to_parquet(DATA/f"meta_{key}.parquet",index=False)
                cached = key
            path = score_path(t)
            if resume and path.exists():
                scores = np.load(path)
                assert len(scores)==len(frame)
            else:
                scores = out_of_fold(frame,t)
                np.save(path,scores)
            meta = frame[REPORT]
            curve = tradeoff(meta,scores)
            threshold = float(choose_threshold(curve))
            m = measure(meta,scores,threshold)
            row = dict(trial=t.name,**asdict(t),n_features=len(t.inputs),**m)
            params = estimator(t).get_params()
            for field in ["n_estimators","max_depth","max_features","min_samples_leaf","min_child_weight",
                          "min_child_samples","learning_rate","reg_lambda","colsample_bytree","num_leaves"]:
                row[field] = str(params[field]) if field=="max_features" and field in params else params.get(field)
            rows.append(row)
            curves.append(curve.assign(trial=t.name,horizon=h))
            for fold,idx in meta.groupby("fold").indices.items():
                folds.append(dict(trial=t.name,horizon=h,fold=fold,**measure(meta.iloc[idx],scores[idx],threshold)))
            print(len(rows),t.name,round(m["ap"],7),m["hits"],flush=True)
    evaluate(design(h))
    # One default broad S5 configuration per family gets the two previous joint profiles.
    default = pd.DataFrame(rows).query("profile=='default'")
    for name in shortlist(default).drop_duplicates("model").trial:
        base = next(t for t in seen if t.name==name)
        evaluate(replace(base,profile=p) for p in ["regularized","deeper"])
    for label,df in [("results",pd.DataFrame(rows)),("curves",pd.concat(curves)),("folds",pd.DataFrame(folds))]:
        df.to_parquet(DATA/f"{label}_{h}.parquet",index=False)


if __name__=="__main__":
    run(int(sys.argv[1]),"--resume" in sys.argv)

