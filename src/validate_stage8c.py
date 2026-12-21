"""Independent Stage 8C checks. No classifier or model artifact is loaded."""
import numpy as np
import pandas as pd

from .all_class_assessment import (CURRENT, DESIGN, HORIZONS, SENSORS, STRIDE, TABLES,
                                   WINDOWS, read, CONFIGS, flat_count)
from .validate_stage7b import test_windows


def table(name):
    return pd.read_csv(TABLES/f"{name}.csv")


def ownership(d):
    original = table("split_manifest")
    frozen = original.groupby("well").split.first()
    assert original.groupby("well").split.nunique().max()==1
    assert d.well.map(frozen).fillna("unassigned").equals(d.split)
    real = table("inventory").query("source=='real'")
    assert d.instance.is_unique and set(d.instance)==set(real.instance)
    assert d.source.eq("real").all()
    assert not d.dropna(subset=["onset_time"]).duplicated(["well","onset_time"]).any()
    assert set(d[d.folder_class.isin(CURRENT)].instance)==set(original.instance)
    pairs = set()
    for _,g in d.groupby("well"):
        dates = g.sort_values(["start","instance"])
        prior = dates.end.cummax().shift()+pd.Timedelta(seconds=1)
        expected = dates.start.where(prior.isna()|(dates.start>=prior),prior)
        assert expected.eq(dates.owner_start).all()
        for i,r in enumerate(dates.itertuples()):
            for other in dates.iloc[:i].loc[lambda t:t.end.ge(r.start),"instance"]:
                pairs.add((other,r.instance))
    overlaps = table("all_class_overlaps")
    assert set(zip(overlaps.earlier,overlaps.later))==pairs and len(overlaps)==len(pairs)
    assert (d.onset_time>=d.owner_start).equals(d.owned_onset)
    print("Verified real inputs, well isolation, overlap pairs and unique event keys.",flush=True)


def check_events(d):
    # Enumerate the last H native seconds directly, independently of rolling masks.
    ledger = table("all_class_event_audit")
    assert len(ledger)==d.folder_class.ne(0).sum()*len(WINDOWS)*len(HORIZONS)*10
    assert not ledger.duplicated(["instance",*DESIGN]).any()
    assert not ledger.loc[ledger.within_reason.ne("eligible"),"positives"].any()
    assert not ledger.loc[ledger.exact_reason.ne("eligible"),"exact_events"].any()
    assert not ledger[ledger.instance.isin(d[d.owned_history_s.fillna(0).eq(0)].instance)].events.any()
    grouped = ledger.groupby("instance")
    for r in d[d.owned_history_s.gt(0)].itertuples():
        raw = read(r.instance,["timestamp","class",*SENSORS])
        y = raw["class"].to_numpy(dtype=float,na_value=np.nan)
        t = np.flatnonzero(np.isfinite(y)&(y!=0))[0]
        assert raw.timestamp.iloc[t]==r.onset_time and y[t]==r.onset_label
        good = (y==0)&raw.timestamp.ge(r.owner_start).to_numpy()
        start = int(np.flatnonzero(~good[:t])[-1]+1) if (~good[:t]).any() else 0
        assert t-start==r.owned_history_s
        values = np.isfinite(raw[SENSORS].to_numpy(dtype=float))
        for (w,h),part in grouped.get_group(r.instance).groupby(["window","horizon"]):
            legal = np.arange(max(start+w,t-h),t)
            legal = legal[raw.timestamp.iloc[legal].dt.second.to_numpy()%STRIDE==0]
            windows = np.array([values[j-w:j+1].all(axis=0) for j in legal]).reshape(-1,len(SENSORS))
            exact = values[t-h-w:t-h+1].all(axis=0) if t-h-w>=start else np.zeros(len(SENSORS),bool)
            for a in part.itertuples():
                size = 2 if a.policy=="core" else len(CONFIGS[a.configuration])
                needed = 2 if a.policy=="any_two" else size
                ok = exact[:size].sum()>=needed
                assert ok==a.exact_events and (ok and (t-h in legal))==a.exact_grid_events
                n = (windows[:,:size].sum(axis=1)>=needed).sum()
                assert n==a.positives and bool(n)==a.events
    print("Exact, grid-aligned and within-horizon windows agree with direct slices.",flush=True)


def totals(d):
    coverage = table("all_class_forecasting_eligibility")
    current = coverage.query("split=='train' and folder in @CURRENT")
    old = table("window_coverage_comparison")
    old = old[old.folder.ne("all")].copy()
    old["folder"] = old.folder.astype(int)
    def compare(a,b,keys):
        cols = ["events","event_wells","positives","negatives","normal_hours"]
        x,y = [z.set_index(keys)[cols].sort_index() for z in [a,b]]
        assert x.index.equals(y.index)
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-5)
    compare(current,old,DESIGN+["folder"])
    scenarios = table("potential_class_expansion")
    compare(scenarios[scenarios.scenario.eq("current")],
            table("window_coverage_comparison").query("folder=='all'"),DESIGN)
    train = coverage[coverage.split=="train"]
    for name,group in scenarios.groupby("scenario"):
        classes = list(range(10)) if name=="all" else CURRENT + ([] if name=="current" else [int(name[-1])])
        sums = train[train.folder.isin(classes)].groupby(DESIGN).sum(numeric_only=True).sort_index()
        cols = ["events","positives","negatives","normal_seconds","exact_events"]
        np.testing.assert_array_equal(group.set_index(DESIGN).sort_index()[cols],sums[cols])
    keys = ["split","folder",*DESIGN]
    for _,g in table("all_class_exclusion_reasons").groupby("mode"):
        count = g.groupby(keys).recordings.sum().sort_index()
        assert count.equals(coverage[coverage.folder!=0].set_index(keys).recordings.sort_index())
    pairs = table("all_class_training_pairs")
    assert set(pairs.instance)<=set(d[(d.split=="train")&~d.folder_class.isin(CURRENT)].instance)
    assert not pairs.duplicated(["instance","feature","window","horizon"]).any()
    assert flat_count(np.ones(300))==0 and flat_count(np.ones(301))==1
    print("Stage 7B baselines, expansion scenarios, exclusions and training contrasts passed.")


def run():
    test_windows()
    inventory = pd.read_csv(TABLES/"all_class_inventory.csv",parse_dates=["start","end","owner_start","onset_time"])
    ownership(inventory)
    totals(inventory)
    check_events(inventory)


if __name__=="__main__":
    run()

