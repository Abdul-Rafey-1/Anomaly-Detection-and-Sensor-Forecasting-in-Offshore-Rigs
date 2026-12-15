"""Module B: train two horizon-specific binary forests and evaluate frozen alarms."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score,confusion_matrix,precision_recall_curve,
                             precision_score,recall_score,f1_score)

from .feature_engineering import (B,P,ROOT,TABLES,CACHE,HORIZONS,STRIDE,SETS,build_split,
                                  temporal_features,W)

MODELS = ROOT/"models"/"module_b"


def predict_window(bundle,history):
    """Predict from one recording's 61 consecutive native samples; timestamp and sensors only."""
    if "instance" in history and history.instance.nunique(dropna=False)!=1:
        raise ValueError("A forecasting window must belong to one recording.")
    if len(history)!=W:
        raise ValueError("Provide exactly 61 one-second samples from one recording.")
    x = temporal_features(history,[W-1])
    score = bundle["forest"].predict_proba(x[bundle["features"]])[0,1]
    return float(score),bool(score>=bundle["threshold"])


def tune(train,val,h):
    train = train[train[f"use{h}"]]
    val = val[val[f"use{h}"]]
    y = val[f"y{h}"]
    best_ap = -1
    trials = []
    for group,cols in SETS.items():
        for depth in B["max_depth_candidates"]:
            forest = RandomForestClassifier(n_estimators=B["trees"],max_depth=depth,
                min_samples_leaf=B["min_samples_leaf"],class_weight="balanced_subsample",
                random_state=P["seed"],n_jobs=1)
            forest.fit(train[cols],train[f"y{h}"])
            score = forest.predict_proba(val[cols])[:,1]
            ap = average_precision_score(y,score)
            trials.append(dict(horizon=h,features=group,depth=depth,validation_ap=ap))
            if ap>best_ap:
                best_ap = ap
                bundle = dict(forest=forest,features=cols,feature_set=group,depth=depth,horizon=h)
                best_scores = score
    pr,rc,thresholds = precision_recall_curve(y,best_scores)
    f1 = 2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-15)
    idx = np.flatnonzero(f1==f1.max())[-1]
    bundle["threshold"] = float(thresholds[idx])
    return bundle,trials


def episodes(scores,threshold):
    """Input ordered by recording and origin. Each new above-threshold run issues one warning."""
    high = scores.probability.ge(threshold)
    continuous = (scores.instance.eq(scores.instance.shift()) &
                  scores.origin.diff().eq(pd.Timedelta(seconds=STRIDE)))
    return high & ~(high.shift(fill_value=False) & continuous)


def summarize(g):
    y,pred = g.target,g.alarm
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    exposure = g.negative_seconds.sum()/3600
    wrong = int((g.episode_start & y.eq(0)).sum())
    hits = g[g.episode_start & y.eq(1)].drop_duplicates("instance")
    eligible = g.loc[y.eq(1),"instance"].nunique()
    leads = (hits.onset-hits.origin).dt.total_seconds()
    return dict(origins=len(g),positives=int(y.sum()),prevalence=y.mean(),tn=tn,fp=fp,fn=fn,tp=tp,
        precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0) if y.any() else np.nan,
        f1=f1_score(y,pred,zero_division=0),pr_auc_ap=average_precision_score(y,g.probability) if y.any() else np.nan,
        eligible_events=eligible,detected_events=len(hits),event_recall=len(hits)/eligible if eligible else np.nan,
        median_lead_s=leads.median() if len(leads) else np.nan,normal_hours=exposure,
        false_episodes=wrong,false_episodes_per_hour=wrong/exposure if exposure else np.nan)


def evaluate(frame,bundle,split,manifest):
    h = bundle["horizon"]
    d = frame[frame[f"use{h}"]].sort_values(["instance","origin"])
    g = d[["instance","well","folder","origin","onset",f"y{h}",f"seconds{h}"]].rename(
        columns={f"y{h}":"target",f"seconds{h}":"negative_seconds"}).copy()
    metrics,events = [],[]
    for model in ["no_fault","RF"]:
        is_rf = model=="RF"
        g["probability"] = bundle["forest"].predict_proba(d[bundle["features"]])[:,1] if is_rf else 0.
        threshold = bundle["threshold"] if is_rf else 1.
        g["alarm"] = g.probability.ge(threshold)
        g["episode_start"] = episodes(g,threshold)
        meta = dict(split=split,horizon=h,model=model,threshold=threshold)
        metrics.append(dict(**meta,folder="all",**summarize(g)))
        for c in P["classes"]:
            sub = g[g.folder.eq(c)]
            if len(sub):
                metrics.append(dict(**meta,folder=str(c),**summarize(sub)))
            else:
                metrics.append(dict(**meta,folder=str(c),origins=0,positives=0,
                                    eligible_events=0,detected_events=0,normal_hours=0))
        eligible = set(g.loc[g.target.eq(1),"instance"])
        first = g[g.episode_start & g.target.eq(1)].drop_duplicates("instance").set_index("instance").origin
        for r in manifest[(manifest.split==split)&manifest.folder_class.ne(0)].itertuples():
            warning = first.get(r.instance,pd.NaT)
            onset = pd.Timestamp(r.onset_time)
            events.append(dict(**meta,instance=r.instance,well=r.well,folder=r.folder_class,onset=onset,
                eligible=r.instance in eligible,hit=pd.notna(warning),first_warning=warning,
                lead_s=(onset-warning).total_seconds()))
    g.assign(split=split,horizon=h,threshold=bundle["threshold"]).to_parquet(CACHE/f"scores_{split}_{h}.parquet",index=False)
    return metrics,events


def run(reuse_development=False):
    MODELS.mkdir(parents=True,exist_ok=True)
    manifest = pd.read_csv(TABLES/"split_manifest.csv")
    assert manifest.groupby("well").split.nunique().max()==1
    counts,dev = [],{}
    for split in ["train","validation"]:
        if reuse_development:
            dev[split] = pd.read_parquet(CACHE/f"{split}.parquet")
            counts.append(pd.read_csv(CACHE/f"{split}_counts.csv"))
        else:
            dev[split],c = build_split(split)
            counts.append(c)
    models,settings,importance,trials = {},[],[],[]
    for h in HORIZONS:
        bundle,grid = tune(dev["train"],dev["validation"],h)
        models[h] = bundle
        trials.extend(grid)
        settings.append({k:v for k,v in bundle.items() if k!="forest"})
        for name,weight in zip(bundle["features"],bundle["forest"].feature_importances_):
            importance.append(dict(horizon=h,feature=name,importance=weight))
        joblib.dump(bundle,MODELS/f"rf_{h}s.joblib",compress=3)
    (MODELS/"settings.json").write_text(json.dumps(settings,indent=2))
    pd.DataFrame(trials).to_csv(TABLES/"rf_validation_candidates.csv",index=False)
    print("Frozen before test:",settings,flush=True)
    del dev["train"]
    dev["test"],c = build_split("test")
    counts.append(c)
    pd.concat(counts).to_csv(TABLES/"fault_origin_inventory.csv",index=False)
    metrics,events = [],[]
    for split in ["validation","test"]:
        for h,bundle in models.items():
            m,e = evaluate(dev[split],bundle,split,manifest)
            metrics.extend(m)
            events.extend(e)
    pd.DataFrame(metrics).to_csv(TABLES/"fault_forecasting_metrics.csv",index=False)
    pd.DataFrame(events).to_csv(TABLES/"fault_event_evaluation.csv",index=False)
    pd.DataFrame(importance).to_csv(TABLES/"fault_feature_importance.csv",index=False)


if __name__=="__main__":
    run()

