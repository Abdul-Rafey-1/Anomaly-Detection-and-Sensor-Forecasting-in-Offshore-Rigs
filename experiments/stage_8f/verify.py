"""Independent checks on eligible development times. Never open reserved sensor files."""
import numpy as np
import pandas as pd
from .inputs import (CFG,FILES,WELLS,DATA,MINUTE,SENSORS,native,bins,table,
                     path_for,digest,MANIFEST)
from .feasibility import W,H,earlier


def resampling_checks():
    clock = pd.date_range("2020-01-01 00:00:01",periods=301,freq="s")
    x = np.arange(len(clock)*5,dtype=float).reshape(-1,5)
    x[0,1] = np.nan
    x[59,2] = np.inf
    ok = np.ones(len(clock),bool)
    b = bins(clock,ok,x)
    assert len(b)==5 and b.origin.iloc[0]==clock[59]
    assert b["P-TPT"].iloc[0]==x[:60,0].mean()
    assert b["P-TPT"].iloc[1]==x[60:120,0].mean()
    for s in SENSORS[1:3]:
        assert pd.isna(b[s].iloc[0]) and b[s+"_missing_fraction"].iloc[0]==1/60
    cut = 120
    future = x.copy()
    future[cut:] = -1e8
    pd.testing.assert_frame_equal(b.iloc[:2],bins(clock,ok,future).iloc[:2])
    pd.testing.assert_frame_equal(b.iloc[:2],bins(clock[:cut],ok[:cut],x[:cut]))
    ok[80] = False
    assert clock[119] not in bins(clock,ok,x).origin.to_list()
    print("Strict bins, boundary samples, unknown gap, truncation and future perturbation passed.")


def source_checks():
    assert len(WELLS)==28 and WELLS.well.is_unique
    sealed = pd.read_csv(MANIFEST,usecols=["split","well","instance"]).query("split=='test'")
    assert sealed.well.nunique()==6 and set(WELLS.well).isdisjoint(sealed.well)
    for key in sealed.instance:
        try:
            path_for(key)
        except ValueError:
            continue
        raise AssertionError("Reserved key accepted")
    for _,group in FILES.groupby("well"):
        g = group.sort_values("owner_start")
        assert g.owner_start.iloc[1:].gt(g.end.shift().iloc[1:]).all()
    inputs = table("development_inputs")
    assert set(inputs.instance)==set(FILES.instance) and inputs.instance.is_unique
    assert len(inputs)==569 and inputs.onset.notna().sum()==58
    assert inputs.loc[inputs.folder>0,"onset_label"].gt(100).all()
    print("All reserved keys rejected before I/O. Ownership and event identities passed.")


def positives():
    audit = table("event_eligibility_audit")
    records = table("development_inputs").set_index("instance")
    minutes = pd.read_parquet(DATA/"minutes.parquet")
    assert minutes.origin.dt.second.eq(0).all() and not minutes.duplicated(["well","origin"]).any()
    assert set(minutes.instance)<=set(FILES.instance)
    for s in SENSORS:
        assert minutes[s].notna().equals(minutes[s+"_complete"])
        assert minutes[s+"_missing_fraction"].eq(0).equals(minutes[s+"_complete"])
    for r in FILES[FILES.onset_time.notna()].itertuples():
        time,normal,x = native(r.instance)
        assert digest(path_for(r.instance))==records.loc[r.instance,"sha256"]
        n = len(time)
        assert time[-1]+pd.Timedelta(seconds=1)==r.onset_time
        start = np.flatnonzero(~normal)
        length = n-(start[-1]+1 if len(start) else 0)
        assert records.loc[r.instance,"history_s"]==length
        data = minutes[minutes.instance==r.instance]
        if len(data):
            stop = time.get_loc(data.origin.iloc[len(data)//2])+1
            before = bins(time[:stop],normal[:stop],x[:stop])
            future = x.copy()
            future[stop:] = 7.5e11
            pd.testing.assert_frame_equal(before,bins(time,normal,future).iloc[:len(before)])
            pd.testing.assert_frame_equal(before,data[before.columns].iloc[:len(before)].reset_index(drop=True))
        for a in audit[audit.instance==r.instance].itertuples():
            w,h = a.window_min*60,a.horizon_min*60
            target = r.onset_time-pd.Timedelta(seconds=h)
            assert pd.Timestamp(a.exact_time)==target
            def count(t):
                return np.isfinite(x[t-w+1:t+1]).all(axis=0).sum()
            exact = length>=w+h and count(n-h)>=2
            assert exact==a.exact_native
            assert (exact and target.second==0 and target.minute%a.stride_min==0)==a.exact_grid
            ticks = np.arange(max(w,n-h),n)
            ticks = ticks[(time[ticks].second==0)&(time[ticks].minute%a.stride_min==0)]
            ticks = [t for t in ticks if normal[t-w:].all()]
            valid = [t for t in ticks if count(t)>=2]
            assert len(valid)==a.positives and bool(valid)==a.eligible
            assert sum(count(t)==5 for t in ticks)==a.all_five_positives
            if valid:
                assert time[valid[0]]==pd.Timestamp(a.first_origin)
                assert n-valid[0]==a.max_lead_s and 0<a.min_lead_s<=a.max_lead_s<=h
    print("Replayed all 58 fault files and all 232 event/design/stride rows at native resolution.")


def negative_checks():
    # Independent reconstruction from consecutive, complete cached minutes.
    minutes = pd.read_parquet(DATA/"minutes.parquet")
    d = table("development_inputs").set_index("instance")
    totals = table("stride_comparison")
    actual = pd.read_parquet(DATA/"main_eligibility.parquet")
    assert not actual.duplicated(["well","origin","stride_min"]).any()
    # This release has one contiguous owned normal run per included recording.
    end = FILES.set_index("instance").end.copy()
    event = FILES.set_index("instance").onset_time
    last = end.where(event.isna(),event-pd.Timedelta(seconds=1))
    first = last-pd.to_timedelta(d.normal_s-1,unit="s")
    key = minutes.instance
    assert minutes.origin.ge(key.map(first)+pd.Timedelta(seconds=59)).all()
    assert minutes.origin.le(key.map(last)).all()
    for r in totals.itertuples():
        w,h = r.window_min,r.horizon_min
        full = minutes[SENSORS].notna().rolling(w,min_periods=w).sum().eq(w)
        fit = full.sum(axis=1).ge(2) & key.eq(key.shift(w-1))
        fit &= minutes.origin.ge(key.map(first)+pd.Timedelta(minutes=w))
        fit &= minutes.origin.dt.minute.mod(r.stride_min).eq(0)
        delta = key.map(last)-minutes.origin
        neg = fit & delta.ge(pd.Timedelta(minutes=h))
        assert neg.sum()==r.negatives
        assert (neg & full.all(axis=1)).sum()==r.all_five_negatives
        if r.configuration=="main":
            selected = actual[actual.stride_min==r.stride_min]
            assert selected.normal_seconds.sum()<=60*r.stride_min*r.negatives
            assert np.isclose(selected.normal_seconds.sum()/3600,r.normal_hours)
            assert selected.target.sum()==r.positives
            expected = minutes.loc[neg,["instance","origin"]].sort_values(["instance","origin"])
            obs = selected[selected.target==0][["instance","origin"]].sort_values(["instance","origin"])
            pd.testing.assert_frame_equal(expected.reset_index(drop=True),obs.reset_index(drop=True))
    print("All negative denominators, complete-case counts and main origin keys passed.")


def calibration_checks():
    data = pd.read_parquet(DATA/"main_eligibility.parquet")
    minute = pd.read_parquet(DATA/"minutes.parquet")
    for (_,well),g in data.groupby(["stride_min","well"]):
        b = minute[minute.well==well]
        x = earlier(g,b)
        for r in x[x.target==1].drop_duplicates("instance").itertuples():
            end = r.origin-W
            eligible = x[(x.target==0)&(x.origin+H+pd.to_timedelta(x.normal_seconds-1,unit="s")<=end)]
            assert eligible.normal_seconds.sum()==r.calibration_seconds
            assert eligible.origin.lt(end).all()
            past = b[b.origin<=end]
            counts = past[SENSORS].notna().sum()
            support = g.loc[g.origin==r.origin,SENSORS].iloc[0]
            assert counts[support].nlargest(2).min()==r.well_minutes
    print("Earlier calibration labels and sensor histories precede each first evaluated input.")


def run():
    resampling_checks()
    source_checks()
    positives()
    negative_checks()
    calibration_checks()


if __name__=="__main__":
    run()

