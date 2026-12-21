"""Stage 8D isolation, native eligibility, score replay and metric checks."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .stage8d_data import (DATA, MODELS, MANIFEST, TABLES, SPLITS, WINDOWS, HORIZONS,
    CURRENT, SENSORS, STRIDE, META, read, CONFIGS, POLICIES, feature_block)
from .stage8d_training import population, load_scores, REPORT
from .stage8a_data import FOLDS
from .expanded_fault_forecasting import Trial,fit_model,predict,training_rows
from .validate_stage7b import test_windows


def table(name):
    return pd.read_csv(TABLES/f"stage8d_{name}.csv")


def check_split(m):
    prior = pd.read_csv(TABLES/"split_manifest.csv")
    split = prior.groupby("well").split.first()
    assert m.source.eq("real").all() and m.instance.is_unique
    assert m.groupby("well").split.nunique().max()==m.groupby("well").fold.nunique().max()==1
    assert m[m.well.isin(split.index)].split.eq(m.well.map(split)[m.well.isin(split.index)]).all()
    assert m[m.well.isin(FOLDS)].fold.eq(m.well.map(FOLDS)[m.well.isin(FOLDS)]).all()
    assert set(m[m.folder_class==9].instance)==set(pd.read_csv(TABLES/"all_class_inventory.csv")
        .query("folder_class==9 and owned_history_s>0").instance)
    assert m.onset_time.notna().sum()==107 and m.folder_class.eq(0).sum()==594
    assert not m.dropna(subset=["onset_time"]).duplicated(["well","onset_time"]).any()
    assert m.fold.gt(0).equals(m.split.eq("train"))
    for name,d in m.groupby("split"):
        assert {5,9}<=set(d.folder_class)
    for _,g in m.groupby("well"):
        end = None
        for r in g.sort_values(["start","instance"]).itertuples():
            expected = r.start if end is None else max(r.start,end+pd.Timedelta(seconds=1))
            assert expected==r.owner_start
            end = max(end,r.end) if end is not None else r.end
    try:
        population("test",Trial(60))
    except ValueError:
        pass
    else:
        raise AssertionError("Test scoring access should be blocked")
    assert not any(DATA.glob("*scores*test*"))
    print("Well isolation, preserved ownership and split boundaries verified.",flush=True)


def matrices(m):
    # Verify origin ownership and direct future labels. No test score is computed.
    ref = pd.read_csv(TABLES/"all_class_event_audit.csv")
    ref = ref[ref.instance.isin(m.instance)]
    cov = table("split_coverage").query("by=='all'")
    keys = sorted({k for _,_,k in POLICIES})
    cols = META+keys+[f"y{h}" for h in HORIZONS]+[f"seconds_{k}_{h}" for k in keys for h in HORIZONS]
    params = m.set_index("instance")
    for split in SPLITS:
        for w in WINDOWS:
            x = pd.read_parquet(DATA/f"{split}_{w}.parquet",columns=cols)
            assert not x.duplicated(["well","origin"]).any()
            assert x.instance.map(params.split).eq(split).all()
            assert x.origin.dt.second.mod(STRIDE).eq(0).all()
            assert x.origin.ge(x.instance.map(params.owner_start)+pd.Timedelta(seconds=w)).all()
            assert x.folder.eq(x.instance.map(params.folder_class)).all()
            assert x.well.eq(x.instance.map(params.well)).all()
            assert x.onset.fillna(pd.Timestamp(0)).eq(x.instance.map(params.onset_time).fillna(pd.Timestamp(0))).all()
            lead = (x.onset-x.origin).dt.total_seconds()
            assert (lead.isna()|lead.gt(0)).all()
            remaining = (x.instance.map(params.end)-x.origin).dt.total_seconds()
            for h in HORIZONS:
                y = x[f"y{h}"]
                expected = np.where(lead<=h,1,np.where(remaining>=h,0,-1))
                np.testing.assert_array_equal(expected,y)
                part = cov.query("split==@split and window==@w and horizon==@h")
                native = ref[(ref.window==w)&(ref.horizon==h)&ref.instance.map(params.split).eq(split)]
                for name,policy,k in POLICIES:
                    r = part[(part.configuration==name)&(part.policy==policy)].iloc[0]
                    support = native[(native.configuration==name)&(native.policy==policy)]
                    assert r.positives==support.positives.sum() and r.events==support.events.sum()
                    sec = x[f"seconds_{k}_{h}"]
                    assert (sec.gt(0)==(x[k]&y.eq(0))).all() and sec.max()<=STRIDE
                    assert r.negatives==(x[k]&y.eq(0)).sum() and r.seconds==sec.sum()
                    assert r.positives==(x[k]&y.eq(1)).sum()
    print("All nine matrices, targets, design denominators and eligible seconds agree.",flush=True)


def check_native(m):
    # Rebuild the features from truncated 1 Hz traces for every new development event.
    from .expanded_feature_engineering import definitions
    names = definitions().feature.tolist()
    for split in ["train","validation"]:
        new = m[(m.split==split)&~m.original_file]
        for w in WINDOWS:
            data = pd.read_parquet(DATA/f"{split}_{w}.parquet",filters=[("instance","in",new.instance.tolist())])
            for r in new.itertuples():
                raw = read(r.instance,["timestamp","class",*SENSORS])
                rows = data[data.instance==r.instance]
                assert len(rows)
                for i in [0,len(rows)-1]:
                    row = rows.iloc[i]
                    end = pd.DatetimeIndex(raw.timestamp).get_loc(row.origin)+1
                    part = raw.iloc[end-1-w:end]
                    assert part["class"].eq(0).all() and part.timestamp.min()>=r.owner_start
                    a = feature_block(part[SENSORS].to_numpy(float),np.array([w]),w)
                    np.testing.assert_allclose(a[names].iloc[0].to_numpy(float),row[names].to_numpy(float),equal_nan=True)
    print("New development features agree with truncated raw inputs.",flush=True)


def check_metrics(d,r):
    y = d.target.eq(1).to_numpy()
    alarm = d.score.ge(r.threshold).to_numpy()
    at = pd.MultiIndex.from_frame(d[["instance","origin"]])
    before = pd.MultiIndex.from_arrays([d.instance,d.origin-pd.Timedelta(seconds=STRIDE)])
    start = alarm & ~before.isin(at[alarm])
    np.testing.assert_array_equal(start,d.start)
    tn,fp,fn,tp = np.bincount(2*y+alarm,minlength=4)
    assert (tn,fp,fn,tp)==(r.tn,r.fp,r.fn,r.tp)
    p,rec,_ = precision_recall_curve(y,d.score)
    hits = d[start & y].drop_duplicates("instance")
    leads = (hits.onset-hits.origin).dt.total_seconds()
    assert leads.gt(0).all() and leads.le(r.horizon).all()
    assert len(hits)==r.hits and (start & ~y).sum()==r.false_episodes
    hours = d.negative_seconds.sum()/3600
    np.testing.assert_allclose([r.ap,r.prevalence,r.precision,r.recall,r.f1,r.false_per_hour,
        r.event_recall,r.normal_flag_fraction,r.median_lead_s],
        [-np.diff(rec)@p[:-1],y.mean(),tp/max(1,tp+fp),tp/y.sum(),2*tp/max(1,2*tp+fp+fn),
         (start&~y).sum()/hours,len(hits)/d[y].instance.nunique(),fp/(tn+fp),leads.median()],equal_nan=True)


def models():
    settings = json.loads((MODELS/"selection.json").read_text())
    assert sum(a["role"]=="research" for a in settings)==2
    validation = table("validation_metrics")
    for a in settings:
        t = Trial(**a["trial"])
        path = MODELS/a["artifact"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==a["sha256"]
        assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest()==a["manifest_sha256"]
        bundle = joblib.load(path)
        model = bundle["model"]
        assert list(model.feature_names_in_)==a["features"]==t.inputs
        assert bundle["threshold"]==a["threshold"]
        for split in ["oof","validation"]:
            results = pd.read_parquet(DATA/f"results_{t.horizon}.parquet") if split=="oof" else validation
            r = results[results.trial==t.name].iloc[0].copy()
            assert np.isclose(r.threshold,a["threshold"],rtol=0,atol=2e-16)
            r["threshold"] = a["threshold"]
            d = pd.read_parquet(DATA/f"{split}_scores_{t.name}.parquet")
            check_metrics(d,r)
        if not a["finalist"]:
            continue
        val = population("validation",t)
        assert val[REPORT].equals(d[REPORT])
        np.testing.assert_array_equal(predict(model,val[t.inputs]),d.score)
        train = population("train",t)
        oof,score = load_scores(t)
        assert train[REPORT].equals(oof)
        for fold in [1,2,3]:
            mask,weights = training_rows(train,t,fold)
            hold = train.fold.eq(fold)
            assert set(train[mask].well).isdisjoint(train[hold].well)
            y = train.target[mask].to_numpy()
            assert np.allclose(weights[y==1].sum(),weights[y==0].sum())
        fitted = fit_model(train,t,1)
        sample = train.fold.eq(1)
        np.testing.assert_array_equal(predict(fitted,train.loc[sample,t.inputs]),score[sample])
        print("Replayed",t.name,flush=True)


def run():
    test_windows()
    m = pd.read_csv(MANIFEST,parse_dates=["onset_time","owner_start","start","end"])
    check_split(m)
    matrices(m)
    check_native(m)
    models()
    print("Stage 8D validation passed.")


if __name__=="__main__":
    run()

