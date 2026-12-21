"""Alarm starts and well-grouped development metrics, using original Module B rules."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .stage8a_data import CACHE, OPTIONS
from .feature_engineering import STRIDE


def previous_scores(frame, scores):
    contiguous = (frame.instance.eq(frame.instance.shift()) &
                  frame.origin.diff().eq(pd.Timedelta(seconds=STRIDE)))
    return np.where(contiguous, np.roll(scores, 1), -np.inf)


def tradeoff(frame, scores):
    """Scan negative-score quantiles. Count starts by the interval (previous, current]."""
    positive = frame.target.to_numpy() == 1
    previous = previous_scores(frame, scores)
    normal = np.sort(scores[~positive])
    thresholds = np.unique(np.r_[np.quantile(normal, 1-np.geomspace(.00001, .05, 55)),
                                 np.quantile(normal, np.linspace(0, .94, 32)),
                                 np.nextafter(float(scores.max()), np.inf)])
    # A falling score can never start an episode, regardless of threshold.
    rising = (~positive) & (previous < scores)
    lower = np.sort(previous[rising])
    upper = np.sort(scores[rising])
    false = np.searchsorted(lower, thresholds) - np.searchsorted(upper, thresholds)
    hours = frame.negative_seconds.sum()/3600
    fraction = 1 - np.searchsorted(normal, thresholds)/len(normal)
    positives = frame.loc[positive, ["instance", "well"]].reset_index(drop=True)
    starts = ((scores[positive, None] >= thresholds) & (previous[positive, None] < thresholds))
    by_event = pd.DataFrame(starts).groupby(positives.instance).any()
    by_well = pd.DataFrame(starts).groupby(positives.well).any()
    curve = pd.DataFrame(dict(threshold=thresholds, false_per_hour=false/hours,
                              normal_flag_fraction=fraction, hit_wells=by_well.sum().to_numpy(),
                              hits=by_event.sum().to_numpy(), event_recall=by_event.mean().to_numpy()))
    return curve


def choose_threshold(curve):
    allowed = curve[(curve.false_per_hour <= OPTIONS["false_episodes_per_hour"]) &
                    (curve.normal_flag_fraction <= OPTIONS["max_negative_flag_fraction"])]
    # If every feasible threshold misses every event, compare at the nearest
    # attainable burden under the cap instead of reporting a silent classifier.
    if allowed.hits.max() == 0:
        return allowed.sort_values(["false_per_hour", "threshold"], ascending=False).iloc[0].threshold
    return allowed.sort_values(["hit_wells", "hits", "false_per_hour", "threshold"],
                               ascending=[False, False, True, False]).iloc[0].threshold


def measure(frame, scores, threshold):
    target = frame.target.to_numpy() == 1
    high = scores >= threshold
    start = high & (previous_scores(frame, scores) < threshold)
    true = int((high & target).sum())
    false = int((high & ~target).sum())
    alarms = int((start & ~target).sum())
    hours = frame.negative_seconds.sum()/3600
    hits = frame[start & target].drop_duplicates("instance")
    events = frame[target].instance.nunique()
    leads = (hits.onset-hits.origin).dt.total_seconds()
    positive = int(target.sum())
    return dict(origins=len(frame), positives=positive, prevalence=target.mean(),
                ap=average_precision_score(target, scores) if positive else np.nan,
                threshold=threshold, precision=true/max(1,true+false),
                recall=true/positive if positive else np.nan, f1=2*true/max(1,true+false+positive),
                tp=true, fp=false, fn=positive-true, tn=len(frame)-positive-false,
                hits=len(hits), events=events, event_recall=len(hits)/events if events else np.nan,
                hit_wells=hits.well.nunique(), event_wells=frame[target].well.nunique(),
                normal_hours=hours, false_episodes=alarms, false_per_hour=alarms/hours if hours else np.nan,
                normal_flag_fraction=false/max(1,len(frame)-positive),
                median_lead_s=leads.median() if len(hits) else np.nan)


def detailed(frame, scores, threshold, trial, split):
    for field in (["fold"] if split == "oof" else []) + ["well", "folder"]:
        for value, idx in frame.groupby(field).indices.items():
            yield dict(trial=trial, split=split, by=field, value=value,
                       **measure(frame.iloc[idx], scores[idx], threshold))


def read_oof(t):
    from .expanded_fault_forecasting import cache_name
    meta = pd.read_parquet(CACHE / f"meta_{t.history}_{t.horizon}_{t.scope}.parquet")
    score = np.load(cache_name(t))
    assert len(meta) == len(score)
    return meta, score


def shortlist(table):
    """Only S5 broad signal models compete. Controlled probes stay descriptive."""
    candidates = table[table.scope.eq("broad") & table.sensors.eq("S5") &
                       ~table.features.eq("missing")]
    return candidates.sort_values(["hit_wells", "hits", "ap", "false_per_hour", "trial"],
                                  ascending=[False, False, False, True, True])

