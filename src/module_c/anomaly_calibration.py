"""Reusable causal persistence, episode starts and training-normal quantile calibration."""
import numpy as np


def history_age(valid, reset):
    i = np.arange(len(valid),dtype=np.int32)
    # At a boundary the current valid observation is the first new sample.
    previous = np.maximum.accumulate(np.where(~valid,i,np.where(reset,i-1,-1)))
    return i-previous


def alarm(score, threshold, persistence, reset, age=None):
    """An alert ends at the first unpersisted or unavailable row. No refractory delay."""
    k,n = persistence
    valid = np.isfinite(score)
    if age is None:
        age = history_age(valid,reset)
    exceed = valid & (score > threshold)
    if n==1:
        active = exceed
    else:
        total = np.cumsum(exceed,dtype=np.int32)
        total[n:] -= total[:-n].copy()
        active = (age>=n)&(total>=k)
    start = active & (reset | ~np.r_[False,active[:-1]])
    return active,start


def quantile_grid(normal_scores, quantiles):
    """Deduplicate empirical cutoffs after preserving their quantile labels."""
    v = np.asarray(normal_scores)
    v = v[np.isfinite(v)]
    if not len(v):
        raise ValueError("No eligible training-normal calibration scores")
    return dict(zip(quantiles,np.quantile(v,quantiles,method="higher").tolist()))

