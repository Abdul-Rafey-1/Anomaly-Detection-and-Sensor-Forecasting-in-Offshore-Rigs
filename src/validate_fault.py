"""Small independent checks of time alignment, score accounting and live inference."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from PIL import Image

from .feature_engineering import (CACHE,CHANGE,FIGS,HORIZONS,LEVEL,SENSORS,STRIDE,TABLES,W,
                                  labelled_origins,load,temporal_features)
from .fault_forecasting import MODELS,episodes,predict_window


def run():
    n = 570
    k = np.arange(n)
    x = pd.DataFrame({"timestamp":pd.date_range("2024-01-01",periods=n,freq="s"),
        SENSORS[0]:k.astype(float),SENSORS[1]:np.sin(k/20),
        "class":0., "evaluation_owner":True})
    x.loc[420:,"class"]=102
    x.loc[430:,"class"]=2
    x.loc[470:,"class"]=0
    clean = labelled_origins(x).set_index("origin")
    for h in HORIZONS:
        assert clean.loc[x.timestamp[420-h],f"y{h}"]==1
        assert clean.loc[x.timestamp[420-h-STRIDE],f"y{h}"]==0
    x.loc[100,"class"]=np.nan
    x.loc[150,"evaluation_owner"]=False
    x.loc[200,SENSORS[0]]=np.nan
    g = labelled_origins(x).set_index("origin")
    for h in HORIZONS:
        oracle = {}
        for i in range(W-1,n,STRIDE):
            if i>=420: continue
            w = x.iloc[i-W+1:i+1]
            if not (w.evaluation_owner.all() and w["class"].eq(0).all() and w[SENSORS].notna().all().all()):
                continue
            j = min(i+h,420)
            future = x.iloc[i+1:j+1]
            if (len(future)==j-i and future.evaluation_owner.all() and
                future.iloc[:(len(future)-1 if j==420 else len(future))]["class"].eq(0).all()):
                oracle[x.timestamp[i]] = int(j==420)
        assert g.loc[g[f"y{h}"]>=0,f"y{h}"].to_dict()==oracle
    no_event = x.iloc[:410].copy()
    assert (labelled_origins(no_event).query("y60==0").origin.max()<=no_event.timestamp.iloc[-1]-pd.Timedelta(seconds=60))
    origin = 315
    feats = temporal_features(x,[origin])
    assert feats[SENSORS[0]+"_mean"].iat[0]==origin-30
    assert feats[SENSORS[0]+"_net"].iat[0]==60 and feats[SENSORS[0]+"_max_rate"].iat[0]==1
    altered = x.copy()
    altered.loc[origin+1:,SENSORS]=0
    altered["class"]=9
    pd.testing.assert_frame_equal(feats,temporal_features(altered,[origin]))
    sample = pd.DataFrame({"instance":["a"]*5+["b"],"origin":x.timestamp.iloc[[60,75,90,120,135,150]].values,
                           "probability":[.8,.8,.8,.8,.1,.8],"target":[0,1,1,1,0,1]})
    assert episodes(sample,.5).tolist()==[True,False,False,True,False,True]
    assert sample[episodes(sample,.5)&sample.target.eq(1)].instance.tolist()==["a","b"]

    inv = pd.read_csv(TABLES/"fault_origin_inventory.csv")
    assert inv.groupby("well").split.nunique().max()==1
    metrics = pd.read_csv(TABLES/"fault_forecasting_metrics.csv",dtype={"folder":str})
    for split in ["validation","test"]:
        for h in HORIZONS:
            g = pd.read_parquet(CACHE/f"scores_{split}_{h}.parquet")
            assert not g.duplicated(["well","origin"]).any()
            totals = inv[(inv.split==split)&(inv.horizon==h)]
            assert totals.negatives.sum()==(g.target==0).sum() and totals.positives.sum()==g.target.sum()
            m = metrics.query("split==@split and horizon==@h and model=='RF' and folder=='all'").iloc[0]
            a,y = g.alarm,g.target.eq(1)
            counts = [(~a & ~y).sum(),(a & ~y).sum(),(~a & y).sum(),(a & y).sum()]
            np.testing.assert_array_equal(counts,[m.tn,m.fp,m.fn,m.tp])
            p,r,_ = precision_recall_curve(y,g.probability)
            np.testing.assert_allclose(-np.dot(np.diff(r),p[:-1]),m.pr_auc_ap)
            if split=="validation":
                precision,recall,thresholds = precision_recall_curve(y,g.probability)
                f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
                np.testing.assert_allclose(thresholds[np.flatnonzero(f1==f1.max())[-1]],m.threshold)
            np.testing.assert_allclose(m.normal_hours,totals.negative_seconds.sum()/3600)
            alarms = g[g.episode_start & y]
            assert alarms.instance.nunique()==m.detected_events and ((alarms.onset-alarms.origin).dt.total_seconds().between(1,h)).all()
            if m.normal_hours:
                np.testing.assert_allclose(m.false_episodes_per_hour,(g.episode_start & ~y).sum()/m.normal_hours)
            bundle = joblib.load(MODELS/f"rf_{h}s.joblib")
            assert set(bundle["features"])<=set(LEVEL+CHANGE)
            for row in pd.concat([g.head(1),g[y].head(1)]).itertuples():
                raw = load(row.instance)
                w = raw[raw.timestamp.between(row.origin-pd.Timedelta(seconds=60),row.origin)]
                assert w.evaluation_owner.all() and w["class"].eq(0).all()
                future = raw[raw.timestamp.between(row.origin+pd.Timedelta(seconds=1),row.origin+pd.Timedelta(seconds=h))]
                abnormal = future[future["class"].notna() & future["class"].ne(0)]
                assert bool(len(abnormal))==bool(row.target)
                score,alarm = predict_window(bundle,w[["timestamp",*SENSORS]])
                np.testing.assert_allclose(score,row.probability)
                assert alarm==row.alarm
    for name in ["fault_pre_onset_features","fault_confusion","fault_precision_recall","fault_warning_examples","fault_importance_leads"]:
        with Image.open(FIGS/(name+".png")) as img: img.verify()
    print("Verified causal features, inclusive horizons, unknown/gap/ownership exclusions, natural evaluation counts, "
          "episode breaks, matching, exposure, AP, confusion counts and saved-model inference.")


if __name__=="__main__":
    run()

