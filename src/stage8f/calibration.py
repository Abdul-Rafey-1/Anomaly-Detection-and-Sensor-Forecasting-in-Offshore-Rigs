"""Deterministic most-sensitive feasible cutoff, using earlier normal monitoring only."""
import numpy as np
from scipy.stats import chi2
from .alarm_evaluation import alarms

BUDGETS=[.05,.10,.25,.50,1.]
PERSISTENCE=[(1,1),(2,3),(3,5)]
def threshold(d,score,budget,k,n):
    assert d.target.eq(0).all()
    hours=d.normal_seconds.sum()/3600
    # Below the 99th percentile cannot meet the origin limit for 1/1.
    # For persistence enumerate every unique score, with no monotonicity assumption.
    candidates=np.r_[np.unique(score),np.nextafter(np.max(score),np.inf)]
    gap=d.instance.ne(d.instance.shift()).to_numpy() | d.origin.diff().ne(__import__("pandas").Timedelta(minutes=1)).to_numpy()
    run=np.zeros(len(d),int)
    for j in range(len(d)):
        run[j]=1 if gap[j] else run[j-1]+1
    hits=score[:,None]>=candidates
    counts=np.zeros(hits.shape,int)
    for lag in range(n):
        counts[lag:]+=hits[:len(d)-lag]
    flags=(counts>=k)&(run[:,None]>=n)
    starts=flags & ~np.vstack([np.zeros(len(candidates),bool),flags[:-1]])
    starts[gap]=flags[gap]
    good=(flags.mean(0)<=.01)&(starts.sum(0)/hours<=budget)
    for ix in np.flatnonzero(good)[:1]:
            cut=candidates[ix]
            flags,starts=flags[:,ix],starts[:,ix]
            return dict(threshold=float(cut),calibration_hours=hours,calibration_origins=len(d),
                episodes=int(starts.sum()),flag_fraction=flags.mean(),
                poisson_upper95=chi2.ppf(.95,2*(starts.sum()+1))/(2*hours),
                score_min=score.min(),score_median=np.median(score),score_max=score.max())
    raise AssertionError("No feasible no-alert cutoff")

