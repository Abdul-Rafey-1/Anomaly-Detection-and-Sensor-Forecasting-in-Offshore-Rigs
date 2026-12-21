"""Stage 8D. Grouped ranking, frozen-cut validation and matched population comparisons."""
from dataclasses import asdict
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from .expanded_fault_forecasting import Trial, fit_model, predict, ORIGINAL
from .stage8a_data import CACHE as OLD, MODELS as OLD_MODELS, SEED, KEY, OPTIONS
from .stage8a_metrics import detailed, measure, previous_scores, shortlist
from .stage8a_results import permutation
from .stage8d_data import DATA, MODELS, HORIZONS, CURRENT, MANIFEST, save
from .stage8d_training import REPORT, load_scores, population, previous


def trial(row):
    return Trial(**{field:row[field] for field in Trial.__dataclass_fields__})


def permitted(m):
    return ((m.false_per_hour<=OPTIONS["false_episodes_per_hour"]) &
            (m.normal_flag_fraction<=OPTIONS["max_negative_flag_fraction"]))


def compare(t,split,frame,new,cut):
    """Compare identical held-out keys at both the old and redeveloped operating points."""
    settings = json.loads((OLD_MODELS/"selection.json").read_text())
    old = next(x for x in settings if x["trial"]==asdict(t))
    threshold = old["threshold"]
    saved = pd.read_parquet(OLD/f"{split}_scores_{t.name}.parquet")
    mask = frame.folder.isin(CURRENT).to_numpy()
    common = frame[mask]
    for k in REPORT:
        np.testing.assert_array_equal(common[k].to_numpy(),saved[k].to_numpy())
    if split=="validation":
        if t.model=="original":
            bundle = joblib.load(ORIGINAL/f"rf_{t.horizon}s.joblib")
            model,threshold = bundle["forest"],bundle["threshold"]
        else:
            model = joblib.load(OLD_MODELS/f"{t.name}.joblib")["model"]
        assert list(model.feature_names_in_)==t.inputs
        prior = predict(model,frame[t.inputs]).astype(float)
        np.testing.assert_allclose(prior[mask],saved.score,rtol=0,atol=2e-15)
    for scope in ["original","expanded"]:
        x = common if scope=="original" else frame
        s = new[mask] if scope=="original" else new
        rows = [("expanded","redeveloped",s,cut),("expanded","previous",s,threshold)]
        if scope=="original" or split=="validation":
            rows.append(("original","previous",saved.score.to_numpy() if scope=="original" else prior,threshold))
        for fit,rule,score,level in rows:
            yield dict(trial=t.name,split=split,horizon=t.horizon,trained_on=fit,evaluated_on=scope,
                       cutoff=rule,**measure(x,score,level))


def record(t,split,frame,scores,cut):
    data = frame[REPORT].copy()
    data["score"] = scores
    data["alarm"] = scores>=cut
    data["start"] = data.alarm & (previous_scores(data,scores)<cut)
    data.to_parquet(DATA/f"{split}_scores_{t.name}.parquet",compression="zstd",index=False)


def freeze(t,cut,train):
    model = fit_model(train,t)
    path = MODELS/f"{t.name}.joblib"
    settings = dict(trial=asdict(t),threshold=float(cut),features=t.inputs,seed=SEED,artifact=path.name,
                    negative_fraction=OPTIONS["negative_fraction"],stride_seconds=15,sampling_seconds=1,
                    preprocessing="Stage 7B inclusive input, float32, native NaNs, no imputation or scaling",
                    eligibility="any_two" if t.scope=="broad" else "complete",
                    parameters=model.get_params(),training_wells=sorted(train.well.unique()),
                    manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    joblib.dump(dict(**settings,model=model),path,compress=3)
    settings["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return model,settings


def evaluate(h,table):
    leaders = shortlist(table).drop_duplicates("model")
    finalists = [trial(r) for r in leaders.to_dict("records")]
    comparisons,validation,breakdown,artifacts,constants = [],[],[],[],[]
    for t in dict.fromkeys(previous(h)+finalists):
        row = table[table.trial==t.name].iloc[0]
        cut = float(row.threshold)
        oof,scores = load_scores(t)
        train = population("train",t)
        assert train[REPORT].equals(oof)
        model,settings = freeze(t,cut,train)
        del train
        val = population("validation",t)
        pred = predict(model,val[t.inputs]).astype(float)
        assert np.isfinite(pred).all()
        result = measure(val,pred,cut)
        eligible = t in finalists
        validation.append(dict(trial=t.name,**asdict(t),finalist=eligible,**result))
        artifacts.append(dict(**settings,finalist=eligible))
        for split,x,y in [("oof",oof,scores),("validation",val,pred)]:
            record(t,split,x,y,cut)
            breakdown.extend(detailed(x[REPORT],y,cut,t.name,split))
            if t in previous(h):
                comparisons.extend(compare(t,split,x,y,cut))
            base = dict(trial=f"constant_{h}_{t.history}_{t.scope}",horizon=h,history=t.history,
                        scope=t.scope,model="constant",finalist=False,**measure(x,np.full(len(x),.5),1.))
            if split=="validation":
                validation.append(base)
            else:
                constants.append(base)
        print("Confirmed",t.name,result["hits"],result["events"],flush=True)
    # Validation can veto an excessive burden. Rank admissible finalists by validation
    # hit wells and events, breaking ties by the already fixed grouped ranking.
    results = pd.DataFrame(validation).drop_duplicates("trial")
    results["within_limits"] = permitted(results)
    candidates = results[results.finalist].copy()
    candidates["grouped_rank"] = candidates.trial.map({name:i for i,name in enumerate(leaders.trial)})
    allowed = candidates[candidates.within_limits]
    if len(allowed):
        best = allowed.sort_values(["hit_wells","hits","grouped_rank"],ascending=[False,False,True]).iloc[0]
    else:
        best = candidates.sort_values("grouped_rank").iloc[0]
    for a in artifacts:
        a["role"] = "research" if Trial(**a["trial"]).name==best.trial else "comparison"
    results["research"] = results.trial.eq(best.trial)
    return artifacts,results,breakdown,comparisons,constants


def diagnostics(settings):
    importance,omissions,events = [],[],[]
    for item in settings:
        if item["role"]!="research":
            continue
        t = Trial(**item["trial"])
        model = joblib.load(MODELS/item["artifact"])["model"]
        val = population("validation",t)
        importance.extend(permutation(t,model,val,predict(model,val[t.inputs])))
        for split in ["oof","validation"]:
            d = pd.read_parquet(DATA/f"{split}_scores_{t.name}.parquet")
            for well in d.well.unique():
                sub = d[d.well!=well]
                omissions.append(dict(trial=t.name,horizon=t.horizon,split=split,omitted=well,
                    **measure(sub,sub.score.to_numpy(),item["threshold"])))
            for key,part in d[d.target==1].groupby("instance"):
                first = part[part.start].origin.min()
                r = part.iloc[0]
                events.append(dict(trial=t.name,split=split,horizon=t.horizon,instance=key,well=r.well,
                    folder=r.folder,onset=r.onset,positive_origins=len(part),start=first,
                    lead_s=(r.onset-first).total_seconds(),warned=pd.notna(first)))
    save("permutation",importance)
    save("well_sensitivity",omissions)
    save("event_evaluation",events)


def write_selection(settings):
    # XGBoost's native missing sentinel is NaN. Encode it explicitly in strict JSON.
    for item in settings:
        if pd.isna(item["parameters"].get("missing",0)):
            item["parameters"]["missing"] = "NaN"
    (MODELS/"selection.json").write_text(json.dumps(settings,indent=2,default=str,allow_nan=False))


def run():
    MODELS.mkdir(exist_ok=True,parents=True)
    def combined(name):
        return pd.concat([pd.read_parquet(DATA/f"{name}_{h}.parquet") for h in HORIZONS],ignore_index=True)
    table = combined("results")
    assert permitted(table).all()
    save("grouped_cv_results",table)
    save("thresholds",combined("curves"))
    save("fold_metrics",combined("folds"))
    settings,validation,details,comparisons,constants = [],[],[],[],[]
    for h in HORIZONS:
        a,b,c,d,e = evaluate(h,table[table.horizon==h])
        settings.extend(a)
        validation.append(b)
        details.extend(c)
        comparisons.extend(d)
        constants.extend(e)
    write_selection(settings)
    save("validation_metrics",pd.concat(validation))
    save("population_comparison",comparisons)
    comparison = pd.concat([table,pd.DataFrame(constants).drop_duplicates("trial")])
    comparison["research"] = comparison.trial.isin([Trial(**r["trial"]).name for r in settings if r["role"]=="research"])
    save("classifier_comparison",comparison)
    for field in ["folder","well"]:
        save("class_performance" if field=="folder" else "well_performance",
             [r for r in details if r["by"]==field])
    diagnostics(settings)


if __name__=="__main__":
    run()

