"""Module A: local, causal sensor forecasts on fixed whole-well splits."""
import json
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from statsmodels.regression.linear_model import burg
from statsmodels.tsa.holtwinters import Holt

from .data_loader import ROOT, settings, open_instance, read_columns

CFG = settings()
A = CFG["module_a"]
TABLES, FIGS = (ROOT / CFG[k] for k in ("tables", "figures"))
F, N = A["fit_samples"], A["segment_samples"]
H = A["horizons_seconds"]
SENSORS = A["sensors"]
UNITS = {"P-TPT":"Pa", "T-TPT":"°C"}


def load_record(instance):
    with open_instance(ROOT / CFG["phase2"]["processed"] / instance) as rec:
        return read_columns(rec, ["timestamp","class","state","evaluation_owner",*SENSORS]).set_index("timestamp")


def segments(split):
    m = pd.read_csv(TABLES/"split_manifest.csv")
    m = m[m.split.eq(split) & m.source.eq("real") & m.module_a_normal]
    old = pd.read_csv(TABLES/"stationarity.csv").query("folder == 0").drop_duplicates("instance")
    starts = dict(zip(old.instance,pd.to_datetime(old.start)))
    if split=="train":
        m = m[m.instance.isin(starts)].sort_values("well",ascending=False)
    else:
        m = m.sort_values(["well","folder_class","instance"])
    used = set()
    for r in m.itertuples():
        if r.well in used or r.complete_normal_seconds < N:
            continue
        frame = load_record(r.instance)
        valid = frame.evaluation_owner & frame["class"].eq(0) & frame.state.notna() & frame[SENSORS].notna().all(axis=1)
        breaks = (~valid | frame.state.ne(frame.state.shift()) |
                  frame.index.to_series().diff().ne(pd.Timedelta(seconds=1)))
        for _,block in frame[valid].groupby(breaks.cumsum()[valid],sort=False):
            if split=="train":
                block = block.loc[starts[r.instance]:]
                if block.empty or block.index[0]!=starts[r.instance]:
                    continue
            # Fixed non-overlapping windows. Select using fit-prefix variation only.
            for start in range(0,len(block)-N+1,N):
                win = block.iloc[start:start+N]
                if (win[SENSORS].iloc[:F].nunique()>=5).all():
                    used.add(r.well)
                    yield dict(split=split,well=r.well,instance=r.instance,start=win.index[0],end=win.index[-1]),win
                    break
                if split=="train":
                    break
            if r.well in used:
                break
        if split!="train" and len(used)==A["holdout_wells_per_split"]:
            break
    assert len(used)==(len(starts) if split=="train" else A["holdout_wells_per_split"])


def ses_levels(x, alpha):
    return lfilter([alpha],[1.,alpha-1.],x,zi=[(1-alpha)*x[0]])[0]


def order_name(order):
    if order=="drift":
        return "(0, 1, 0) + drift"
    return str(tuple(order)) if order is not None else ""


def fit_arima(history,order):
    """Estimate ARIMA(p,d,0); the explicit drift variant learns the prefix mean increment."""
    if order=="drift":
        return dict(order=[0,1,0],center=0.,coeff=[],drift=float(np.mean(np.diff(history))))
    p,d,q = order
    if q!=0 or d not in (0,1):
        raise ValueError("Module A supports d=0 or 1 and q=0.")
    x = np.asarray(history,dtype=float)
    z = np.diff(x) if d else x
    center = 0. if d else float(z.mean())
    z = z-center
    scale = np.max(np.abs(z))
    if p and scale==0:
        raise ValueError("Constant fitting series cannot identify AR coefficients.")
    coeff = burg(z/scale,order=p,demean=False)[0] if p else np.array([])
    if not np.isfinite(coeff).all():
        raise ValueError("Nonfinite Burg estimate.")
    return dict(order=list(order),center=center,coeff=coeff.tolist())


def arima_path(history,fit,steps):
    """Recursive conditional mean in original units, using at most p+1 recent levels."""
    p,d,_ = fit["order"]
    if p==0:
        if fit.get("drift",0.):
            return history[-1]+np.arange(1,steps+1)*fit["drift"]
        return np.full(steps,history[-1] if d else fit["center"])
    tail = np.asarray(history[-(p+1):])
    lag = list(np.diff(tail) if d else tail[-p:]-fit["center"])
    result = []
    level = tail[-1]
    for _ in range(steps):
        value = float(np.dot(fit["coeff"],lag[-p:][::-1]))
        lag.append(value)
        level = level+value if d else fit["center"]+value
        result.append(level)
    return np.array(result)


def one_step_residuals(series,fit,fit_samples):
    """Observed minus forecast. Pass one finite native segment and its prefix-only fit."""
    x = series.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not series.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all():
        raise ValueError("Residuals require one finite contiguous 1 Hz series.")
    if not fit["order"][0]+1 <= fit_samples < len(x):
        raise ValueError("Insufficient prefix or evaluation history.")
    return pd.Series([x[i]-arima_path(x[:i],fit,1)[0] for i in range(fit_samples,len(x))],
                     index=series.index[fit_samples:],name="residual")


def holt_states(x,alpha,beta):
    level,trend = x[0],0.
    levels,trends = np.empty(len(x)),np.empty(len(x))
    for i,value in enumerate(x):
        previous = level
        level = alpha*value+(1-alpha)*(previous+trend)
        trend = beta*(level-previous)+(1-beta)*trend
        levels[i],trends[i] = level,trend
    return levels,trends


def forecast_path(history,model,fit,steps):
    """Generate an entire path without observing any value after the common origin."""
    if model=="ARIMA":
        return arima_path(history,fit,steps)
    if model=="Holt":
        level,trend = holt_states(history,fit["alpha"],fit["beta"])
        return level[-1]+np.arange(1,steps+1)*trend[-1]
    if model=="SES":
        return np.full(steps,ses_levels(history,fit["alpha"])[-1])
    if model=="Naive":
        return np.full(steps,history[-1])
    raise ValueError(model)


def evaluate(meta,series,model,order=None):
    x = series.to_numpy(dtype=float)
    train = x[:F]
    origins = np.arange(F-1,len(x)-max(H),A["stride_seconds"])
    scale = float(np.mean(np.abs(np.diff(train))))
    tic = perf_counter()
    fit = {}
    if model=="SES":
        # Normalize only the objective to retain precision for nearly flat sensors.
        z = (train-train[0])/(np.ptp(train) or 1.)
        def loss(alpha):
            return np.mean((z[1:]-ses_levels(z,alpha)[:-1])**2)
        opt = minimize_scalar(loss,bounds=(0.,1.),method="bounded")
        if not opt.success:
            raise RuntimeError(opt.message)
        alpha = min([1.,opt.x,0.],key=loss)
        fit = dict(alpha=float(alpha))
        # Each filter output depends only on x through that timestamp.
        levels = ses_levels(x,alpha)
    elif model=="ARIMA":
        fit = fit_arima(train,order)
    elif model=="Holt":
        z = (train-train[0])/(np.ptp(train) or 1.)
        model_fit = Holt(z,initialization_method="known",initial_level=0.,initial_trend=0.).fit(
            optimized=True,use_brute=False,method="L-BFGS-B")
        if not model_fit.mle_retvals.success:
            raise RuntimeError(str(model_fit.mle_retvals.message))
        fit = dict(alpha=float(model_fit.params["smoothing_level"]),beta=float(model_fit.params["smoothing_trend"]))
        levels,trends = holt_states(x,fit["alpha"],fit["beta"])
    rows = []
    for i in origins:
        if model=="ARIMA":
            path = arima_path(x[:i+1],fit,max(H))
        elif model=="Holt":
            path = levels[i]+np.arange(1,max(H)+1)*trends[i]
        else:
            path = np.full(max(H),x[i] if model=="Naive" else levels[i])
        for h in H:
            rows.append(dict(**meta,sensor=series.name,model=model,order=order_name(order),
                horizon=h,origin=series.index[i],target=series.index[i+h],actual=x[i+h],forecast=path[h-1],
                scale=scale))
    elapsed = perf_counter()-tic
    return rows,fit,elapsed


def metrics(pred):
    keys = ["split","well","instance","start","end","sensor","model","order","horizon"]
    df = pred.copy()
    error = df.actual-df.forecast
    df["absolute"],df["squared"] = error.abs(),error**2
    df["scaled"] = df.absolute/df.scale.replace(0,np.nan)
    def group(cols):
        out = df.groupby(cols,as_index=False,dropna=False).agg(n=("absolute","size"),mae=("absolute","mean"),
            mse=("squared","mean"),mase=("scaled","mean"),mase_n=("scaled","count"))
        out["rmse"] = np.sqrt(out.pop("mse"))
        return out
    each = group(keys)
    pooled = group(["split","sensor","model","order","horizon"])
    pooled["instance"]="ALL"
    out = pd.concat([each,pooled],ignore_index=True)
    match = ["split","instance","sensor","horizon"]
    base = out[out.model.eq("Naive")][match+["mae"]].rename(columns={"mae":"naive_mae"})
    out = out.merge(base,on=match,validate="many_to_one")
    out["mae_gain_pct"] = 100*(1-out.mae/out.naive_mae.replace(0,np.nan))
    out["unit"] = out.sensor.map(UNITS)
    return out


def run(reuse_baselines=False):
    predictions, fits, residuals = [],[],{}
    frozen = {}
    if reuse_baselines:
        cached = pd.read_csv(TABLES/"sensor_forecasts.csv",keep_default_na=False,parse_dates=["target","origin","start","end"])
        cached_fits = pd.read_csv(TABLES/"sensor_forecasting_fits.csv",keep_default_na=False)
        cached = cached[cached.model.isin(["Naive","SES"])]
    for split in ["train","validation","test"]:
        for meta,frame in segments(split):
            for sensor in SENSORS:
                candidates = list(A["arima_orders"][sensor])
                if A["compare_random_walk_with_drift"]:
                    candidates.append("drift")
                orders = [frozen[sensor]] if split=="test" else candidates
                for model,order in [("Naive",None),("SES",None),("Holt",None)]+[("ARIMA",o) for o in orders]:
                    row = dict(**meta,sensor=sensor,model=model,order=order_name(order))
                    if reuse_baselines and model in ("Naive","SES"):
                        def match(df):
                            return df[(df.instance==meta["instance"]) & (df.sensor==sensor) & (df.model==model)]
                        prev = match(cached)
                        assert len(prev) and prev.start.eq(meta["start"]).all() and prev.end.eq(meta["end"]).all()
                        predictions.extend(prev.to_dict("records"))
                        fits.append(match(cached_fits).iloc[0].to_dict())
                        continue
                    with warnings.catch_warnings(record=True) as notices:
                        warnings.simplefilter("always")
                        try:
                            out,fit,elapsed = evaluate(meta,frame[sensor],model,order)
                            if not all(np.isfinite(v["forecast"]) for v in out):
                                raise ValueError("Nonfinite forecast")
                        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                            fits.append(dict(**row,status=str(exc)))
                            pd.DataFrame(fits).to_csv(TABLES/"sensor_forecasting_fits.csv",index=False)
                            raise
                        predictions.extend(out)
                        fits.append(dict(**row,status="ok",warnings=" | ".join(str(w.message) for w in notices),
                            parameters=json.dumps(fit),runtime_s=elapsed,fit_end=frame.index[F-1]))
                        if model=="ARIMA":
                            residuals[meta["instance"],sensor,order_name(order)] = one_step_residuals(frame[sensor],fit,F)
        if split=="validation":
            dev = metrics(pd.DataFrame(predictions))
            cmp = dev[dev.model.eq("ARIMA")].copy()
            ranks = cmp[cmp.instance.eq("ALL") & cmp.split.eq("validation")].groupby(["sensor","order"]).mase.mean()
            for sensor in SENSORS:
                candidates = list(A["arima_orders"][sensor])+ (["drift"] if A["compare_random_walk_with_drift"] else [])
                frozen[sensor]=min(candidates,key=lambda o:ranks[sensor,order_name(o)])
            cmp["selected"]=cmp.apply(lambda r:r.order==order_name(frozen[r.sensor]),axis=1)
            cmp.to_csv(TABLES/"arima_model_comparison.csv",index=False)
            validation_selection(dev,frozen)
            print("Frozen before test:",frozen,flush=True)
    pred = pd.DataFrame(predictions)
    pred = pred[[m!="ARIMA" or o==order_name(frozen[s]) for m,o,s in zip(pred.model,pred.order,pred.sensor)]]
    result = metrics(pred)
    result.to_csv(TABLES/"sensor_forecasting_metrics.csv",index=False)
    pd.DataFrame(fits).to_csv(TABLES/"sensor_forecasting_fits.csv",index=False)
    pred.to_csv(TABLES/"sensor_forecasts.csv",index=False)
    from .sensor_forecast_figures import diagnostics_and_figures
    diagnostics_and_figures(pred,result,residuals,frozen)
    from .forecast_paths import run as plot_paths
    plot_paths()
    return frozen


def validation_selection(scores,frozen):
    """Rank the four model families on validation only; prefer persistence for exact ties."""
    v = scores[(scores.split=="validation") & (scores.instance=="ALL")].copy()
    v = v[[m!="ARIMA" or o==order_name(frozen[s]) for s,m,o in zip(v.sensor,v.model,v.order)]]
    rank = v.groupby(["sensor","model"],as_index=False).mase.mean()
    rank["tie_priority"] = rank.model.map({"Naive":0,"SES":1,"Holt":2,"ARIMA":3})
    rank = rank.sort_values(["sensor","mase","tie_priority"])
    rank["selected"] = ~rank.sensor.duplicated()
    rank.to_csv(TABLES/"forecast_validation_selection.csv",index=False)


if __name__=="__main__":
    run()

