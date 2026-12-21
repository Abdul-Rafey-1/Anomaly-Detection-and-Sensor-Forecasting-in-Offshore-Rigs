"""Post-selection checks. Hold recipe, folds and evaluation opportunities fixed."""
import json

import numpy as np
import pandas as pd
from .stage8d_data import DATA, MODELS, SENSORS, CURRENT, save
from .stage8d_training import population, REPORT
from .expanded_fault_forecasting import Trial, fit_model, out_of_fold, predict
from .stage8a_metrics import measure, choose_threshold, tradeoff


def control(item,train,val):
    t = Trial(**item["trial"])
    old = train[~train.added].reset_index(drop=True)
    old_oof = out_of_fold(old,t)
    old_cut = float(choose_threshold(tradeoff(old,old_oof)))
    prior_model = fit_model(old,t)
    old_val = predict(prior_model,val[t.inputs]).astype(float)
    for split,ref,scores in [("oof",old,old_oof),("validation",val,old_val)]:
        expanded = pd.read_parquet(DATA/f"{split}_scores_{t.name}.parquet")
        if split=="oof":
            expanded = expanded[expanded.folder.isin(CURRENT)]
        assert expanded[REPORT].reset_index(drop=True).equals(ref[REPORT])
        ref[REPORT].assign(score=scores).to_parquet(DATA/f"control_{split}_{t.name}.parquet",index=False)
        for population_name in (["original"] if split=="oof" else ["original","expanded"]):
            keep = ref.folder.isin(CURRENT) if population_name=="original" else np.ones(len(ref),bool)
            for fit,score,cut in [("original",scores,old_cut),
                                  ("expanded",expanded.score.to_numpy(),item["threshold"])]:
                for strategy,level in [("own_oof",cut),("fixed_expanded",item["threshold"])]:
                    yield dict(horizon=t.horizon,trial=t.name,model=t.model,split=split,trained_on=fit,
                        evaluated_on=population_name,cutoff=strategy,**measure(ref[keep],score[keep],level))


def audit_features(train):
    # Bound redundancy analysis to 20 deterministic negative observations per recording.
    sub = train[train.target.eq(0)].groupby("instance").head(20)
    from .stage8a_data import columns
    cols = sorted(set(columns("S5","cross")+columns("S5","compact")))
    corr = sub[cols].corr(method="spearman",min_periods=30)
    finite = sub[cols].notna().astype(int)
    n = finite.T @ finite
    pairs = []
    for i,a in enumerate(cols):
        for b in cols[:i]:
            pairs.append(dict(left=a,right=b,rho=corr.loc[a,b],joint=n.loc[a,b],sample=len(sub)))
    save("redundancy",pairs)
    flags = columns("S5","missing")
    signature = train[flags].to_numpy(dtype=int) @ (2**np.arange(5))
    x = train.assign(incomplete_mask=signature)
    summary = x.groupby(["well","folder","incomplete_mask"]).agg(origins=("target","size"),
        positives=("target","sum"),recordings=("instance","nunique")).reset_index()
    save("instrumentation",summary)


def run():
    settings = json.loads((MODELS/"selection.json").read_text())
    rows = []
    current = None
    for item in settings:
        if not item["finalist"]:
            continue
        t = Trial(**item["trial"])
        if current!=(t.horizon,t.history,t.scope):
            train,val = population("train",t),population("validation",t)
            current = t.horizon,t.history,t.scope
        rows.extend(control(item,train,val))
        print("Matched",t.name,flush=True)
    audit_features(population("train",Trial(300)))
    save("matched_finalists",rows)


if __name__=="__main__":
    run()

