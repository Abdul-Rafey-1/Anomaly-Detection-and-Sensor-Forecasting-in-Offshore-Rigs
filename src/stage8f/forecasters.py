"""Local one-minute forecasters. No global coefficients or fault outcomes in fitting."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
from src import sensor_forecasting as module_a
from experiments.stage_8f.inputs import CFG, DATA, SENSORS, WELLS, save
from .minute_diagnostics import runs
from .normalization import MIN, W, inputs, usable

C = CFG["stage_8fc"]
F, R = C["local_fit_minutes"], C["residual_reference_minutes"]
METHODS, ORDERS = C["methods"], C["orders"]
OUT = DATA/"8fc"
assert F==R==W==30 and C["configuration"]=="main" and C["stride_min"]==1


def fit_local(prefix, method):
    """Fit once. Optimizers see only the first F complete minutes of this run."""
    assert len(prefix)==F and np.isfinite(prefix).all()
    if method=="Naive":
        return {}
    if method in ORDERS:
        return module_a.fit_arima(prefix, ORDERS[method])
    z = (prefix-prefix[0])/(np.ptp(prefix) or 1.)
    if method=="SES":
        def loss(alpha):
            return np.mean((z[1:]-module_a.ses_levels(z,alpha)[:-1])**2)
        opt = minimize_scalar(loss,bounds=(0.,1.),method="bounded")
        if not opt.success:
            raise RuntimeError(opt.message)
        return {"alpha":float(min([1.,opt.x,0.],key=loss))}
    if method=="Holt":
        fit = module_a.Holt(z,initialization_method="known",initial_level=0.,initial_trend=0.).fit(
            optimized=True,use_brute=False,method="L-BFGS-B")
        if not fit.mle_retvals.success:
            raise RuntimeError(str(fit.mle_retvals.message))
        return dict(alpha=float(fit.params["smoothing_level"]),beta=float(fit.params["smoothing_trend"]))
    raise ValueError(method)


def path(x, method, fit, steps):
    return module_a.forecast_path(x,"ARIMA" if method in ORDERS else method,fit,steps)


def sequential(x, method, fit):
    """Forecast i using state at i-1. Parameters stay fixed as state incorporates new values."""
    if method=="Naive":
        return x[F-1:-1].copy()
    if method=="SES":
        return module_a.ses_levels(x,fit["alpha"])[F-1:-1]
    if method=="Holt":
        level,trend = module_a.holt_states(x,fit["alpha"],fit["beta"])
        return (level+trend)[F-1:-1]
    # Vectorized Module A recurrence for p=1 with the same Burg fit.
    phi = fit["coeff"][0]
    last = x[F-1:-1]
    if fit["order"][1]:
        return last + phi*(last-x[F-2:-2])
    return fit["center"]+phi*(last-fit["center"])


def timeline(x, method):
    """Exactly R genuine errors establish a fixed, disjoint reference. Never backfill."""
    fit = fit_local(x[:F], method)
    pred = sequential(x,method,fit)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite forecast")
    error = x[F:]-pred
    z = np.full(len(error),np.nan)
    mu = sd = np.nan
    if len(error)>=R:
        mu,sd = error[:R].mean(),error[:R].std(ddof=1)
        # Guard tiny scales relative to the physical prefix, including quantization noise.
        if usable(x[:F].mean(),sd):
            z[R:] = (error[R:]-mu)/sd
    return fit,pred,error,z,mu,sd


def diagnose(e, method):
    lag = C["diagnostic_lag"]
    df = int(method in ORDERS)
    d = dict(bias=e.mean(),variance=e.var(ddof=1),acf1=np.nan,lb_p=np.nan,lag=lag,model_df=df,
             same_bias_sign=bool(e[:len(e)//2].mean()*e[len(e)//2:].mean()>0))
    if len(e)>=5*lag and np.ptp(e)>0:
        d.update(acf1=acf(e,nlags=1)[1],
                 lb_p=acorr_ljungbox(e,lags=[lag],model_df=df).lb_pvalue.iloc[0])
    return d


def generate():
    OUT.mkdir(exist_ok=True,parents=True)
    bins,_ = inputs()
    fitted, blocks, diagnostics = [], [], []
    for name,frame in bins.groupby("instance",sort=False):
        for sensor in SENSORS:
            for g in runs(frame,sensor):
                if len(g)<=F:
                    continue
                x = g[sensor].to_numpy()
                key = dict(instance=name,well=g.well.iloc[0],folder=int(g.folder.iloc[0]),sensor=sensor,
                           start=g.origin.iloc[0],fit_end=g.origin.iloc[F-1])
                t = g.origin.iloc[F:].to_numpy()
                series = dict(**key,origin=t-np.timedelta64(1,"m"),timestamp=t,actual=x[F:])
                scale = np.abs(np.diff(x[:F])).mean()
                results = {}
                for method in METHODS:
                    info = dict(**key,method=method,scale=scale,minutes=len(x),status="ok")
                    try:
                        with warnings.catch_warnings(record=True) as notes:
                            warnings.simplefilter("always")
                            fit,p,e,z,mu,sd = timeline(x,method)
                        info.update(parameters=json.dumps(fit),reference_mean=mu,reference_sd=sd,
                            reference_end=t[R-1] if len(t)>=R else pd.NaT,
                            warnings=" | ".join(str(a.message) for a in notes))
                        series[method],series[method+"_error"],series[method+"_z"] = p,e,z
                        results[method] = (fit,e)
                    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                        info["status"] = str(exc)
                        for suffix in ["","_error","_z"]:
                            series[method+suffix] = np.nan
                    fitted.append(info)
                blocks.append(pd.DataFrame(series))
                # Identical post-reference timestamps in normal files for every candidate.
                if key["folder"]!=0 or len(x)<F+R+50 or len(results)!=len(METHODS):
                    continue
                for method,(fit,errors) in results.items():
                    e = errors[R:]
                    static = path(x[:F+R],method,fit,15)
                    diagnostics.append(dict(**key,method=method,n=len(e),mae=abs(e).mean(),
                        rmse=np.sqrt(np.mean(e**2)),mase=abs(e).mean()/scale if scale>0 else np.nan,
                        static15_mae=abs(x[F+R:F+R+15]-static).mean(),
                        updating15_mae=abs(e[:15]).mean(),**diagnose(e,method)))
    data = pd.concat(blocks,ignore_index=True)
    data.to_parquet(OUT/"forecasts.parquet",index=False,compression="zstd")
    fits = pd.DataFrame(fitted)
    fits.to_parquet(OUT/"local_parameters.parquet",index=False,compression="zstd")
    d = pd.DataFrame(diagnostics)
    save("residual_diagnostics",d)
    print("Forecast rows",len(data),"fits",len(fits),"failures",fits.status.ne("ok").sum(),
          "warnings",fits.warnings.fillna("").ne("").sum(),flush=True)
    return d


def summarize(d):
    """One vote per well after taking median run scores. Include physical-unit pooled errors."""
    a = d.assign(abs_acf=d.acf1.abs(),lb_reject=(d.lb_p<.05).where(d.lb_p.notna()).astype(float),
                 total_abs=d.n*d.mae,total_sq=d.n*d.rmse**2)
    wells = a.groupby(["sensor","method","well"]).agg(
        runs=("n","size"),minutes=("n","sum"),absolute=("total_abs","sum"),squared=("total_sq","sum"),
        mase=("mase","median"),defined=("mase","count"),abs_acf=("abs_acf","median"),
        rejection=("lb_reject","mean"),bias=("bias","median"),same_sign=("same_bias_sign","mean"),
        static=("static15_mae","median"),updating=("updating15_mae","median")).reset_index()
    wells["mae"] = wells.absolute/wells.minutes
    wells["rmse"] = np.sqrt(wells.squared/wells.minutes)
    return wells


def select(wells, excluded):
    """Pass all outer held-out well IDs here when repeating selection for a later grouped fold."""
    train = wells[~wells.well.isin(excluded)]
    chosen = []
    for sensor in SENSORS:
        g = train[train.sensor==sensor]
        scores = g.groupby("method")[["mase","abs_acf","rejection"]].mean().reindex(METHODS)
        # Within 1% MASE prefer less absolute lag-one dependence, then the simpler method.
        short = scores[scores.mase<=scores.mase.min()*(1+C["near_tie_fraction"])]
        method = short.abs_acf.fillna(2.).round(10).idxmin() if len(short) else "Naive"
        chosen.append(dict(sensor=sensor,method=method,training_wells=" ".join(sorted(g.well.unique())),
            scoring_wells=g[g.mase.notna()].well.nunique(),train_mase=scores.loc[method,"mase"],
            train_abs_acf=scores.loc[method,"abs_acf"]))
    return pd.DataFrame(chosen)


def report(d):
    w = summarize(d)
    save("forecast_by_well",w)
    metrics = w.groupby(["sensor","method"]).agg(wells=("well","size"),runs=("runs","sum"),
        defined=("defined","sum"),minutes=("minutes","sum"),absolute=("absolute","sum"),
        squared=("squared","sum"),mase=("mase","mean"),abs_acf=("abs_acf","mean"),
        rejection=("rejection","mean"),static=("static","mean"),updating=("updating","mean")).reset_index()
    metrics["mae"] = metrics.absolute/metrics.minutes
    metrics["rmse"] = np.sqrt(metrics.squared/metrics.minutes)
    save("forecast_metrics",metrics)
    ar = metrics[metrics.method.isin(ORDERS)].copy()
    ar["order"] = ar.method.map(lambda m:str(ORDERS[m]))
    ar["best_ar_mase"] = ar.mase.eq(ar.groupby("sensor").mase.transform("min"))
    save("arima_order_selection",ar)
    choices = pd.concat([select(w,[] if well=="pooled" else [well]).assign(held_out=well)
                         for well in ["pooled",*sorted(WELLS.well)]],ignore_index=True)
    save("forecaster_selection",choices)
    scored = choices.merge(w,left_on=["held_out","sensor","method"],right_on=["well","sensor","method"])
    save("heldout_normal_metrics",scored)
    print(metrics.pivot(index="sensor",columns="method",values="mase").round(4))
    print(choices.query("held_out=='pooled'")[["sensor","method","scoring_wells"]])


if __name__=="__main__":
    report(generate())

