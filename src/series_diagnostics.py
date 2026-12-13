"""Bounded diagnostics for native one-second series. No forecasting model is fitted."""
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.signal import detrend, find_peaks, periodogram
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

from .training_eda import training, recording, TABLES, FIGS, SENSORS, UNITS, COLORS, plt

N = 1200
HALF = N//2


def segments():
    """Three normal wells, then one transient per class. Select before running tests."""
    m = training()
    used = set()
    selected = []
    for c in [0,2,7,8]:
        g = m[m.folder_class==c].copy()
        g["distance"] = (g.rows-g.rows.median()).abs()
        target = 0 if c==0 else 100+c
        found = 0
        for r in g.sort_values(["distance","instance"]).itertuples():
            if r.well in used:
                continue
            d = recording(r.instance)
            valid = (d.evaluation_owner & d["class"].eq(target) & d.state.notna()
                     & d[SENSORS[:2]].notna().all(axis=1))
            breaks = (~valid | ~valid.shift(fill_value=False) | d.state.ne(d.state.shift())
                      | d.index.to_series().diff().ne(pd.Timedelta(seconds=1)))
            runs = d[valid].groupby(breaks.cumsum()[valid],sort=False)
            for _,block in sorted(runs,key=lambda item:-len(item[1])):
                if len(block)<N:
                    break
                i = (len(block)-N)//2
                x = block.iloc[i:i+N]
                if (x[SENSORS[:2]].nunique()>=8).all() and (x[SENSORS[:2]].diff().nunique()>=5).all():
                    selected.append((r,target,x.copy()))
                    used.add(r.well)
                    found += 1
                    break
            if found==(3 if c==0 else 1):
                break
        if found!=(3 if c==0 else 1):
            raise ValueError(f"Too few qualifying independent wells for folder {c}")
    return selected


def stationarity(x):
    a = adfuller(x,regression="c",maxlag=12,autolag="AIC",result_object=False)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always",InterpolationWarning)
        k = kpss(x,regression="c",nlags="auto",result_object=False)
    bound = ("upper bound" if k[1]<=.01 else "lower bound") if messages else "tabulated"
    return dict(adf_stat=a[0],adf_p=a[1],adf_lags=a[2],kpss_stat=k[0],kpss_p=k[1],
                kpss_lags=k[2],kpss_p_type=bound,level_supported=a[1]<.05 and k[1]>=.05)


def spectrum(x):
    freq,power = periodogram(detrend(x),fs=1,window="hann")
    band = (freq>=1/150)&(freq<=1/5)
    i = np.argmax(power[band])
    return 1/freq[band][i],power[band][i]/power[band].sum()


def seasonality(x):
    period, fraction = spectrum(x)
    halves = [spectrum(a)[0] for a in np.array_split(x,2)]
    corr = acf(detrend(x),nlags=320,fft=True)
    peaks = find_peaks(corr)[0]
    def repeats(target):
        close = peaks[np.abs(peaks-target)<=max(1,.12*target)]
        return bool(len(close) and corr[close].max()>=.25)
    consistent = all(abs(t-period)/period<=.15 for t in halves)
    return dict(period_s=period,in_band_power_share=fraction,half1_s=halves[0],half2_s=halves[1],
                acf_at_period=corr[round(period)],both_acf_peaks=repeats(period) and repeats(2*period),
                halves_agree=consistent,local_candidate=consistent and repeats(period) and repeats(2*period)
                and fraction>=.10)


def correlations(x, meta):
    rows = []
    for a,b in combinations(SENSORS,2):
        # One contiguous pairwise-complete run per pair; no shift over missing observations.
        valid = x[[a,b]].notna().all(axis=1)
        runs = x.loc[valid,[a,b]].groupby((~valid).cumsum()[valid])
        pair = max((v for _,v in runs),key=len,default=None)
        if pair is None or len(pair)<121:
            continue
        for mode,g in [("level",pair),("change",pair.diff().iloc[1:])]:
            if (g.nunique()<2).any():
                continue
            left,right = g[a].to_numpy(),g[b].to_numpy()
            def pearson(l,r):
                if np.ptp(l)==0 or np.ptp(r)==0:
                    return np.nan
                return np.corrcoef(l,r)[0,1]
            lags = np.arange(-30,31)
            values = [pearson(left[-lag:],right[:lag]) if lag<0 else
                      pearson(left[:-lag],right[lag:]) if lag>0 else pearson(left,right) for lag in lags]
            i = np.nanargmax(np.abs(values))
            rows.append(dict(**meta,sensor_a=a,sensor_b=b,form=mode,n=len(g),pearson=values[30],
                spearman=spearmanr(left,right).statistic,peak_lag_s=lags[i],peak_r=values[i]))
    return rows


def run_correlations():
    rows = []
    for r,label,frame in segments():
        meta = dict(instance=r.instance,well=r.well,folder=r.folder_class,label=label,start=frame.index[0],
                    end=frame.index[-1],state=frame.state.iloc[0])
        rows.extend(correlations(frame,meta))
    pd.DataFrame(rows).to_csv(TABLES/"segment_correlations.csv",index=False)


def run():
    tests,season,changes = [],[],[]
    picks = segments()
    for s in SENSORS[:2]:
        fig,axes = plt.subplots(len(picks),4,figsize=(15,2.1*len(picks)),layout="constrained")
        for row,(r,label,frame) in enumerate(picks):
            meta = dict(instance=r.instance,well=r.well,folder=r.folder_class,label=label,start=frame.index[0],
                        end=frame.index[-1],state=frame.state.iloc[0])
            x = frame[s].to_numpy()
            diff = np.diff(x)
            assert len(x)==N and frame.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all()
            base = stationarity(x)
            diagnostic = x if base["level_supported"] else diff
            for form,v,res in [("level",x,base)]+([] if base["level_supported"] else [("difference",diff,stationarity(diff))]):
                ac = acf(v,nlags=30,fft=True)
                pc = pacf(v,nlags=30,method="ywm")
                tests.append(dict(**meta,sensor=s,form=form,n=len(v),**res,acf1=ac[1],pacf1=pc[1],
                                  acf2=ac[2],pacf2=pc[2]))
            ss = seasonality(x)
            season.append(dict(**meta,sensor=s,**ss,linear_change_per_min=np.polyfit(np.arange(N),x,1)[0]*60,
                               level_range=np.ptp(x)))
            for h in [1,5,30,60]:
                change = np.abs(x[h:]-x[:-h])
                changes.append(dict(**meta,sensor=s,horizon_s=h,median_abs_change=np.median(change),
                                    p90_abs_change=np.quantile(change,.9)))
            ax = axes[row]
            ax[0].plot(np.arange(N)/60,x,color=COLORS[0],lw=.8)
            ax[0].set(ylabel=f"{r.well}\nlabel {label} · {UNITS[s]}",xlabel="Minutes")
            ax[1].plot(np.arange(1,N)/60,diff,color=COLORS[1],lw=.7)
            ax[1].set(xlabel="Minutes",ylabel=f"Change ({UNITS[s]})")
            for fn,color,name in [(acf,COLORS[0],"ACF"),(pacf,COLORS[1],"PACF")]:
                vals = fn(diagnostic,nlags=30,**({"fft":True} if fn==acf else {"method":"ywm"}))
                ax[2].plot(np.arange(1,31),vals[1:],".-",ms=2,color=color,label=name)
            ax[2].axhline(0,color="grey",lw=.6)
            ax[2].set(xlabel="Lag (s)",ylabel="Level" if base["level_supported"] else "Difference")
            if row==0:
                ax[2].legend(fontsize=7)
            freq,power = periodogram(detrend(x),fs=1,window="hann")
            band = (freq>=1/150)&(freq<=1/5)
            ax[3].plot(1/freq[band],power[band]/power[band].sum(),color=COLORS[2])
            ax[3].set(xlabel="Period (s)",ylabel="Power share")
        for ax,title in zip(axes[0],["Native level","First difference","Short-lag dependence","Detrended periodogram"]):
            ax.set_title(title)
        fig.suptitle(s+" · independent 20-minute training segments")
        fig.savefig(FIGS/("diagnostics_"+s+".png"),dpi=140)
        plt.close(fig)
    for name,rows in [("stationarity",tests),("seasonality",season),
                      ("sensor_horizon_changes",changes)]:
        pd.DataFrame(rows).to_csv(TABLES/(name+".csv"),index=False)


if __name__=="__main__":
    run()

