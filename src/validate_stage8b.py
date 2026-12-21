"""Check the frozen scores against saved artifacts, native windows and independent counts."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .expanded_feature_engineering import feature_block, history
from .feature_engineering import CACHE, HORIZONS, TABLES, load, temporal_features
from .frozen_fault_evaluation import (KEY, PREDICTIONS, SYSTEMS, frozen_model, test_manifest)
from .validate_stage7b import test_windows


def table(name):
    return pd.read_csv(TABLES/f"stage8b_{name}.csv", converters={"threshold":lambda x: float(x or "nan")})


def check_inputs(g, system, h, manifest):
    model, features, cut, audit = frozen_model(system,h)
    saved = table("model_audit").query("horizon==@h and system==@system").iloc[0]
    assert all(saved[k] == v for k,v in audit.items())
    assert g[system+"_threshold"].eq(cut).all()
    keep = g[system+"_eligible"]
    for col in ["score","alarm","start"]:
        assert g[system+"_"+col].notna().equals(keep)
    d = g[keep]
    high = d[system+"_score"].ge(cut)
    np.testing.assert_array_equal(high,d[system+"_alarm"])
    # Reconstruct starts independently as an absence of a high score one stride earlier.
    keys = pd.MultiIndex.from_frame(d[KEY])
    previous = pd.MultiIndex.from_arrays([d.instance,d.origin-pd.Timedelta(seconds=15)])
    np.testing.assert_array_equal(high & ~previous.isin(keys[high]),d[system+"_start"])
    if system=="RF":
        prior = pd.read_parquet(CACHE/f"scores_test_{h}.parquet").sort_values(KEY)
        assert pd.MultiIndex.from_frame(prior[KEY]).equals(keys)
        np.testing.assert_allclose(prior.probability,d.RF_score,rtol=0,atol=2e-15)
        np.testing.assert_array_equal(prior.episode_start,d.RF_start)
        np.testing.assert_array_equal(prior.target,d.target)
        assert prior.threshold.eq(cut).all()
    # Last eligible origin per well and target. Truncate each recording at the origin.
    sampled = d.groupby(["well","target"]).tail(1)
    rows = []
    for r in sampled.itertuples():
        record = manifest.loc[r.instance]
        assert r.origin >= record.owner_start + pd.Timedelta(seconds=60 if system=="RF" else 120)
        if system=="RF":
            raw = load(r.instance)
            raw = raw[raw.timestamp.le(r.origin)].tail(61)
            assert raw.timestamp.iloc[-1]==r.origin and raw["class"].eq(0).all()
            assert raw.evaluation_owner.all()
            x = temporal_features(raw,[60])
        else:
            clock, normal, values = history(record)
            end = clock.get_loc(r.origin)+1
            assert normal[end-121:end].all()
            x = feature_block(values[end-121:end],np.array([120]),120).astype("float32")
        rows.append(x[features])
    scores = model.predict_proba(pd.concat(rows,ignore_index=True))[:,1]
    np.testing.assert_allclose(scores,sampled[system+"_score"],rtol=0,atol=2e-15)


def check_metrics(d, row, events):
    model = row.model
    y = d.target.to_numpy(bool)
    high = d[model+"_alarm"].to_numpy(bool)
    start = d[model+"_start"].to_numpy(bool)
    tn,fp,fn,tp = np.bincount(2*y+high,minlength=4)
    assert (tn,fp,fn,tp)==(row.tn,row.fp,row.fn,row.tp)
    precision, recall, _ = precision_recall_curve(y,d[model+"_score"])
    ap = -np.dot(np.diff(recall),precision[:-1])
    hours = d[row.population+"_seconds"].sum()/3600
    false = (start & ~y).sum()
    np.testing.assert_allclose([ap,y.mean(),tp/max(tp+fp,1),tp/(tp+fn),2*tp/(2*tp+fp+fn),
        100*fp/(tn+fp),hours,false,false/hours], [row.pr_auc_ap,row.prevalence,row.precision,
        row.recall,row.f1,row.normal_flag_pct,row.normal_hours,row.false_episodes,row.false_episodes_per_hour])
    hits = 0
    for e in events.itertuples():
        risk = d[y & d.instance.eq(e.instance)]
        assert len(risk)==e.eligible_origins
        alerts = risk[risk[model+"_start"]]
        if alerts.empty:
            assert e.status==("missed" if len(risk) else "uncovered") and pd.isna(e.lead_s)
        else:
            lead = (pd.Timestamp(e.onset)-alerts.origin.min()).total_seconds()
            assert e.status=="warned" and lead==e.lead_s and 0<lead<=row.horizon
            hits += 1
        assert e.exact_origin_available == (risk.onset-risk.origin).eq(pd.Timedelta(seconds=row.horizon)).any()
    assert hits==row.detected_events and (events.status!="uncovered").sum()==row.eligible_events
    assert np.isclose(row.event_recall,hits/row.eligible_events)


def run():
    test_windows()
    manifest = test_manifest().set_index("instance",drop=False)
    grid = pd.read_parquet(PREDICTIONS)
    periods = table("monitoring_periods")
    events = table("event_evaluation")
    assert not grid.duplicated(["horizon","well","origin"]).any()
    assert grid.instance.isin(manifest.index).all()
    assert grid.origin.dt.second.mod(15).eq(0).all()
    assert grid.well.eq(grid.instance.map(manifest.well)).all()
    assert grid.folder.eq(grid.instance.map(manifest.folder_class)).all()
    lead = (grid.onset-grid.origin).dt.total_seconds()
    assert (lead.isna() | lead.gt(0)).all()
    assert grid.target.eq(lead.le(grid.horizon)).all()
    np.testing.assert_array_equal(grid.shared_seconds,np.minimum(grid.RF_seconds,grid.XGB_seconds))
    for h in HORIZONS:
        g = grid[grid.horizon.eq(h)]
        intervals = periods[periods.horizon.eq(h)]
        assert intervals.origins.sum()==len(g)
        for col in ["RF_seconds","XGB_seconds","shared_seconds","reference_seconds"]:
            assert intervals[col].sum()==g[col].sum()
        for system in SYSTEMS:
            check_inputs(g,system,h,manifest)
        for scope,name in [("full","test_metrics"),("shared","shared_comparison")]:
            rows = table(name).query("horizon==@h")
            for r in rows.itertuples():
                if r.model in SYSTEMS:
                    mask = g[r.model+"_eligible"] if scope=="full" else g.RF_eligible & g.XGB_eligible
                    subset = events[(events.model==r.model)&(events.horizon==h)&(events.scope==scope)]
                    assert len(subset)==manifest.onset_time.notna().sum()
                    check_metrics(g[mask],r,subset)
                else:
                    assert r.fp==r.tp==r.detected_events==r.false_episodes==0
                    if r.model=="constant":
                        assert np.isclose(r.pr_auc_ap,r.prevalence)
                    else:
                        assert pd.isna(r.pr_auc_ap)
    carried = events.query("scope=='full' and status=='missed' and flagged_origins>0")
    assert len(carried)>0 and carried.first_warning.isna().all()
    print("Verified frozen schemas, scores, eligibility, exposure, events and metrics.")


if __name__ == "__main__":
    run()

