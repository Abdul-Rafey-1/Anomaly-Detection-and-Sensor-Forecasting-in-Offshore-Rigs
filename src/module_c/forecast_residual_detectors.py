"""Fixed-parameter forecasts and native, arrival-time residual scores."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.model_selection import GroupKFold
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, pacf

from src import sensor_forecasting as module_a
from src.series_diagnostics import stationarity, seasonality
from .eligibility import CFG, TABLES, ROOT, population, save
from .preprocessing import S5, recording, spans

C = CFG["stage_09d"]
OUT = ROOT / C["data"]
METHODS = ["Naive", "SES", "Holt", "ARIMA110", "ARIMA210"]
F = C["fit_block_seconds"]
R = C["error_block_seconds"]
WARMUP = C["warmup_seconds"]


def runs(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    return zip(edges[::2], edges[1::2])


def holt(x, alpha, beta):
    """Module A Holt recurrence evaluated as two linear filters."""
    z = x - x[0]
    level = lfilter([alpha, -alpha*(1-beta)], [1., -(2-alpha-alpha*beta), 1-alpha], z)
    trend = lfilter([beta], [1., beta-1], np.diff(level, prepend=0.))
    return level + x[0], trend


def fit_one(x, method):
    if method == "Naive":
        return {}
    if method.startswith("ARIMA"):
        return module_a.fit_arima(x, tuple(map(int, method[-3:])))
    z = (x-x[0])/(np.ptp(x) or 1)
    if method == "SES":
        from scipy.optimize import minimize_scalar
        def loss(alpha):
            return np.mean((z[1:]-module_a.ses_levels(z, alpha)[:-1])**2)
        opt = minimize_scalar(loss, bounds=(0., 1.), method="bounded")
        if not opt.success:
            raise RuntimeError(str(opt.message))
        return {"alpha": float(min([1., opt.x, 0.], key=loss))}
    def loss(pair):
        level, trend = holt(z, *pair)
        return np.mean((z[1:]-level[:-1]-trend[:-1])**2)
    opt = minimize(loss, [0.8, 0.1], bounds=[(.001, 1.), (0., 1.)], method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(str(opt.message))
    pair = min([opt.x, [1., 0.], [1., 1.]], key=loss)
    return {"alpha": float(pair[0]), "beta": float(pair[1])}


def paths(x, method, fit, horizons, at_origin=False):
    """Return target-aligned predictions; a target row never updates its own forecast."""
    if method == "Holt":
        level, trend = holt(x, **fit)
    elif method == "SES":
        level = module_a.ses_levels(x, fit["alpha"])
    else:
        level = x
    result = {}
    if method.startswith("ARIMA"):
        increment = np.diff(x, prepend=x[0])
        p = len(fit["coeff"])
        lag = [np.r_[np.zeros(k), increment[:len(x)-k]] for k in range(p)]
        gain = np.zeros(p)
        coefficients = fit["coeff"]
    for h in range(1, max(horizons)+1):
        if method.startswith("ARIMA"):
            # Add each recursively forecast difference to the overall level change.
            if h == 1:
                state = np.eye(p)
            update = np.dot(coefficients, state)
            state = np.vstack((update, state[:-1]))
            gain += update
        if h not in horizons:
            continue
        predicted = level.copy()
        if method == "Holt":
            predicted += h*trend
        if method.startswith("ARIMA"):
            for weight, values in zip(gain, lag):
                predicted += weight*values
        if at_origin:
            predicted[:WARMUP-1] = np.nan
            result[h] = predicted
            continue
        out = np.full(len(x), np.nan)
        if len(x) >= WARMUP+h:
            out[WARMUP-1+h:] = predicted[WARMUP-1:-h]
        result[h] = out
    return result


def finite_paths(x, method, fit, horizons, issued=False):
    pred = {h: np.full(len(x), np.nan) for h in horizons}
    for a, b in runs(np.isfinite(x)):
        if b-a < WARMUP+int(not issued)*min(horizons):
            continue
        for h, values in paths(x[a:b], method, fit, horizons, at_origin=issued).items():
            if issued:
                stop = min(b+h,len(x))
                if a+h<stop:
                    pred[h][a+h:stop] = values[:stop-a-h]
            else:
                pred[h][a:b] = values
    return pred


def robust(errors, floor):
    e = np.asarray(errors)
    e = e[np.isfinite(e)]
    if not len(e):
        return [0., float(floor), 0, True]
    median = np.median(e)
    scale = 1.4826*np.median(np.abs(e-median))
    return [float(median), float(max(scale, floor)), len(e), bool(scale < floor)]


def fold_map(d):
    wells = np.array(sorted(d.loc[d.split=="train", "well"].unique()))
    mapping = {}
    for f, (_, val) in enumerate(GroupKFold(C["folds"], shuffle=True, random_state=CFG["seed"]).split(wells, groups=wells)):
        mapping.update(dict.fromkeys(wells[val], str(f)))
    assert len(mapping) == 29
    return mapping


def blocks(d):
    pointers = pd.read_csv(TABLES/"forecast_reference_blocks.csv", parse_dates=["start"])
    pointers = pointers[pointers.seconds >= F+R].copy()
    pointers["folder"] = pointers.instance.str.split("/").str[0].astype(int)
    pointers = (pointers.sort_values(["folder", "start", "instance"])
                .groupby(["sensor", "well"], sort=False).head(C["normal_blocks_per_sensor_well"]))
    source = d.set_index("instance", drop=False)
    result = []
    for instance, rows in pointers.groupby("instance"):
        record = source.loc[instance]
        assert record.split == "train"
        clock, x, stage, _ = recording(record)
        for r in rows.itertuples():
            a = clock.get_loc(r.start)
            data = x[a:a+F+R, S5.index(r.sensor)]
            assert (stage[a:a+F+R]==0).all() and np.isfinite(data).all()
            assert clock[a+F+R-1]-clock[a] == pd.Timedelta(seconds=F+R-1)
            result.append((r, data))
    return result


def estimate_bank(data):
    """Fit prefixes only. Use an equal-well median of the fitted parameters."""
    fitted, failures = [], []
    for r, x in data:
        for method in METHODS:
            try:
                fit = fit_one(x[:F], method)
            except (ValueError, RuntimeError, FloatingPointError) as e:
                failures.append(dict(instance=r.instance,sensor=r.sensor,method=method,error=str(e)))
                continue
            row = dict(instance=r.instance, sensor=r.sensor, well=r.well, method=method)
            vals = fit.get("coeff", [fit[k] for k in ("alpha","beta") if k in fit])
            row.update({str(i): v for i, v in enumerate(vals)})
            fitted.append(row)
    return pd.DataFrame(fitted), failures


def pooled(fitted, sensor, method):
    q = fitted[(fitted.sensor==sensor)&(fitted.method==method)]
    if q.empty:
        raise ValueError((sensor, method))
    if method == "Naive":
        return {}
    cols = ["0","1"] if method in ["Holt","ARIMA210"] else ["0"]
    v = q.groupby("well")[cols].median().median().to_numpy()
    if method.startswith("ARIMA"):
        return dict(order=list(map(int,method[-3:])), coeff=v.tolist(),center=0.)
    return dict(zip(["alpha","beta"],v.tolist()))


def errors(x, method, fit):
    return {h:(x-p)[F:] for h,p in paths(x, method, fit,C["horizons_seconds"]).items()}


def fit_models():
    d = population()
    mapping = fold_map(d)
    data = blocks(d)
    fitted, failures = estimate_bank(data)
    OUT.mkdir(parents=True, exist_ok=True)
    models = {}
    results, residuals, diagnostics, examples, shape = [], [], [], [], []
    for fold in [*sorted(set(mapping.values())), "final"]:
        own = [w for w in mapping if mapping[w]!=fold]
        fit_rows = fitted[fitted.well.isin(own)]
        models[fold] = dict(fit_wells=own,sensors={})
        for s in S5:
            learn = [(r,x) for r,x in data if r.sensor==s and r.well in own]
            hold = [(r,x) for r,x in data if r.sensor==s and r.well not in own]
            # Pressure and temperature have different quantization and units.
            floor = max(1e-10, 1e-8*np.median([abs(np.median(x[:F])) for _,x in learn]))
            kits = {}
            for m in METHODS:
                params = pooled(fit_rows,s,m)
                scale_blocks = [errors(x,m,params) for _,x in learn]
                scale = {str(h):robust(np.concatenate([v[h] for v in scale_blocks]),floor)
                         for h in C["horizons_seconds"]}
                kits[m] = dict(params=params, reference=scale,floor=float(floor))
                for r,x in hold:
                    scale_naive = np.mean(abs(np.diff(x[:F])))
                    for h,e in errors(x,m,params).items():
                        results.append(dict(fold=fold,sensor=s,well=r.well,instance=r.instance,method=m,horizon=h,
                            n=len(e),mae=abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),
                            mase=abs(e).mean()/scale_naive if scale_naive else np.nan))
                        if h==1:
                            variable = np.ptp(e)>0
                            df = len(params.get("coeff",[]))
                            corr = acf(e,nlags=20,fft=True) if variable else np.full(21,np.nan)
                            residuals.append(dict(fold=fold,sensor=s,well=r.well,instance=r.instance,method=m,
                                mean=e.mean(),sd=e.std(ddof=1),acf1=corr[1],lag=20,model_df=df,
                                ljung_box_p=acorr_ljungbox(e,lags=[20],model_df=df).lb_pvalue.iloc[0] if variable else np.nan))
            # Compare AR orders within the current fit-well pool on disjoint second blocks.
            ar = min(["ARIMA110","ARIMA210"], key=lambda m: np.median(
                [abs(errors(x,m,kits[m]["params"])[1]).mean() for _,x in learn]))
            models[fold]["sensors"][s] = dict(arima=ar,methods=kits)
            if fold=="final":
                for r,x in [(r,x) for r,x in learn if np.unique(x).size>=10 and np.unique(np.diff(x)).size>=5][:12]:
                    if sum(z["sensor"]==s for z in examples)>=3 or any(z["sensor"]==s and z["well"]==r.well for z in examples):
                        continue
                    examples.append(dict(sensor=s,well=r.well,instance=r.instance,start=str(r.start),values=x.tolist()))
                    for form,z in [("level",x),("difference",np.diff(x))]:
                        ac = acf(z,nlags=40,fft=True)
                        pc = pacf(z,nlags=40,method="ywm")
                        diagnostics.append(dict(sensor=s,well=r.well,instance=r.instance,form=form,
                            slope=np.polyfit(np.arange(len(z)),z,1)[0],acf1=ac[1],pacf2=pc[2],
                            **stationarity(z),**seasonality(z)))
                        shape.extend(dict(sensor=s,well=r.well,form=form,lag=k,acf=float(a),pacf=float(p))
                                     for k,(a,p) in enumerate(zip(ac,pc)))
    save("forecaster_comparison",results)
    # Keep the similarly named Module A table at its existing location.
    save("residual_diagnostics",residuals)
    save("residual_stationarity",diagnostics)
    save("residual_series_correlations",shape)
    save("residual_forecaster_fit_failures",pd.DataFrame(failures,columns=["instance","sensor","method","error"]))
    save("residual_detector_folds",[dict(well=w,fold=f) for w,f in mapping.items()])
    settings = dict(seed=CFG["seed"],folds=mapping,models=models,settings=C)
    (OUT/"forecasters.json").write_text(json.dumps(settings,indent=2))
    (OUT/"normal_examples.json").write_text(json.dumps(examples))
    print("Fitted",len(data),"training-normal blocks with",len(failures),"individual fit failures",flush=True)


def roll(x, window, kind):
    s = pd.Series(x)
    r = s.rolling(window+1,min_periods=window+1)
    if kind == "mae":
        return s.abs().rolling(window+1,min_periods=window+1).mean().to_numpy()
    if kind == "rmse":
        return np.sqrt(s.pow(2).rolling(window+1,min_periods=window+1).mean().to_numpy())
    return r.mean().abs().to_numpy()


def combine(a, kind="max", minimum=2):
    good = np.isfinite(a)
    n = good.sum(1)
    if kind == "mean":
        return np.divide(np.nansum(a,axis=1),n,out=np.full(len(a),np.nan),where=n>=minimum)
    order = np.sort(np.where(good,a,-np.inf),axis=1)
    result = order[:,-1] if kind=="max" else (order[:,-1]+order[:,-2])/2
    return np.where(n>=minimum,result,np.nan)


if __name__=="__main__":
    fit_models()

