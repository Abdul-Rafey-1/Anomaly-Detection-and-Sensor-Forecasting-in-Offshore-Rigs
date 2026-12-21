"""Duration screens only. No parameters, score cutoffs or models are estimated."""
import numpy as np
import pandas as pd
from .inputs import DATA, CFG, SENSORS, MINUTE, save, table

MAIN = CFG["configurations"]["main"]
W = pd.Timedelta(minutes=MAIN["history_min"])
H = pd.Timedelta(minutes=MAIN["horizon_min"])


def earlier(g,bins):
    """Count mature, strictly earlier observations within one well and one grid."""
    assert g.well.nunique()==bins.well.nunique()==g.stride_min.nunique()==1
    assert g.well.iloc[0]==bins.well.iloc[0]
    g = g.sort_values("origin").copy()
    bins = bins.sort_values("origin")
    # The first sample of the input is t-W+1 second, so t-W is available.
    end = g.origin-W
    complete = bins[[s+"_complete" for s in SENSORS]].to_numpy(int)
    count = np.vstack([np.zeros(len(SENSORS),int),complete.cumsum(axis=0)])
    prior = count[bins.origin.searchsorted(end,side="right")]
    prior[~g[SENSORS].to_numpy(bool)] = 0
    g["well_minutes"] = np.partition(prior,-2,axis=1)[:,-2]
    # Every credited second has its whole H-second future confirmed before
    # the evaluated input. Calibration periods can span distinct files of one well.
    neg = g[g.target.eq(0)]
    maturity = neg.origin+H+pd.to_timedelta(neg.normal_seconds-1,unit="s")
    assert maturity.is_monotonic_increasing
    n = maturity.searchsorted(end,side="right")
    g["calibration_seconds"] = np.r_[0,neg.normal_seconds.cumsum()][n]
    g["calibration_origins"] = n
    if n.max():
        yes = n>0
        assert (maturity.to_numpy()[n[yes]-1]<=end.to_numpy()[yes]).all()
    return g


def run():
    bins = pd.read_parquet(DATA/"minutes.parquet")
    raw = pd.read_parquet(DATA/"main_eligibility.parquet")
    result,availability,by_well = [],[],[]
    for stride,part in raw.groupby("stride_min"):
        d = pd.concat([earlier(g,bins[bins.well==well]) for well,g in part.groupby("well")])
        risk = d[d.target==1]
        for instance,g in risk.groupby("instance"):
            first = g.iloc[0]
            availability.append(dict(stride_min=stride,instance=instance,folder=first.folder,
                well=first.well,earliest_origin=first.origin,latest_origin=g.origin.max(),
                first_local_min=first.local_minutes,max_local_min=g.local_minutes.max(),
                first_well_min=first.well_minutes,max_well_min=g.well_minutes.max(),
                first_calibration_h=first.calibration_seconds/3600,
                max_calibration_h=g.calibration_seconds.max()/3600,
                max_calibration_origins=g.calibration_origins.max()))
        for well,g in d.groupby("well"):
            pos = g[g.target==1]
            by_well.append(dict(stride_min=stride,well=well,events=pos.instance.nunique(),
                negative_origins=g.target.eq(0).sum(),negative_hours=g.normal_seconds.sum()/3600,
                max_prior_hours=pos.calibration_seconds.max()/3600))
        screens = [("local",b,d.local_minutes>=b) for b in CFG["baseline_minutes"]]
        screens += [("well",b,d.well_minutes>=b) for b in CFG["baseline_minutes"]]
        screens += [("calibration",60*h,d.calibration_seconds>=3600*h) for h in CFG["calibration_hours"]]
        for purpose,minutes,keep in screens:
            for folder,g in [("all",d),*d.groupby("folder")]:
                x = g.loc[keep.loc[g.index]]
                positive = x[x.target==1]
                initial = g[g.target==1].sort_values("origin").drop_duplicates("instance")
                n = positive.instance.nunique()
                result.append(dict(stride_min=stride,purpose=purpose,duration_min=minutes,folder=folder,
                    original_events=len(initial),events=n,lost=len(initial)-n,
                    earliest_retained=int(keep.loc[initial.index].sum()),
                    event_wells=positive.well.nunique(),positives=len(positive),
                    negatives=x.target.eq(0).sum(),remaining_normal_hours=x.normal_seconds.sum()/3600,
                    normal_wells=x[x.target==0].well.nunique()))
    save("calibration_feasibility",result)
    save("prior_history_by_event",availability)
    save("well_exposure",by_well)
    print(table("calibration_feasibility").query("folder=='all' and stride_min==1").round(2).to_string(index=False))


if __name__=="__main__":
    run()

