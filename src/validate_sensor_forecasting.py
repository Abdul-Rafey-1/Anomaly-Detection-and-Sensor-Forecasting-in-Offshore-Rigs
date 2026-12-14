"""Independent checks for Module A timing, scale, scores and absence of look-ahead."""
import json
import numpy as np
import pandas as pd
from PIL import Image

from .sensor_forecasting import (A,F,H,N,SENSORS,TABLES,FIGS,arima_path,evaluate,order_name,
                                 load_record,metrics,one_step_residuals)


def run():
    pred = pd.read_csv(TABLES/"sensor_forecasts.csv",parse_dates=["origin","target"])
    scores = pd.read_csv(TABLES/"sensor_forecasting_metrics.csv")
    fits = pd.read_csv(TABLES/"sensor_forecasting_fits.csv")
    diag = pd.read_csv(TABLES/"residual_diagnostics.csv")
    manifest = pd.read_csv(TABLES/"split_manifest.csv").set_index("instance")
    assert (fits.status=="ok").all() and pred.groupby("well").split.nunique().max()==1
    assert ((pred.target-pred.origin).dt.total_seconds()==pred.horizon).all()
    assert not pred.duplicated(["instance","sensor","model","origin","horizon"]).any()
    for instance,g in pred.groupby("instance"):
        r = g.iloc[0]
        assert (r.well,r.split)==tuple(manifest.loc[instance,["well","split"]])
        block = load_record(instance).loc[r.start:r.end]
        assert len(block)==N and block.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all()
        assert block.state.nunique()==1 and block.evaluation_owner.all() and block["class"].eq(0).all()
        for s in SENSORS:
            x = block[s]
            scale = np.abs(np.diff(x.iloc[:F])).mean()
            for (model,h),p in g[g.sensor.eq(s)].groupby(["model","horizon"]):
                p = p.sort_values("origin")
                assert list(p.origin)==list(x.index[F-1:N-max(H):A["stride_seconds"]])
                np.testing.assert_allclose(p.actual,x.loc[p.target],rtol=0,atol=1e-10)
                np.testing.assert_allclose(p.scale,scale)
                if model=="Naive":
                    np.testing.assert_allclose(p.forecast,x.loc[p.origin])
                err = p.actual-p.forecast
                rec = scores[(scores.instance==instance)&(scores.sensor==s)&(scores.model==model)&(scores.horizon==h)].iloc[0]
                np.testing.assert_allclose([rec.mae,rec.rmse,rec.mase],
                    [err.abs().mean(),np.sqrt((err**2).mean()),err.abs().mean()/scale],equal_nan=True)
            fit = fits[(fits.instance==instance)&(fits.sensor==s)&(fits.order==order_name(A["selected_orders"][s]))].iloc[0]
            pars = json.loads(fit.parameters)
            residual = one_step_residuals(x,pars,F)
            check = diag[(diag.sensor==s)&(diag.instance==instance)].iloc[0]
            np.testing.assert_allclose([residual.mean(),residual.std()],[check["mean"],check.sd],atol=1e-10)
    # Changing tomorrow's observations must not change forecasts already issued.
    rng = np.random.default_rng(42)
    x = pd.Series(np.cumsum(rng.normal(size=N)),index=pd.date_range("2020",periods=N,freq="s"),name=SENSORS[0])
    changed = x.copy()
    cut = F+60
    changed.iloc[cut:] += 4000
    for model,order in [("SES",None),("Holt",None),("ARIMA",[2,0,0]),("ARIMA",[2,1,0]),("ARIMA",[0,1,0]),("ARIMA","drift")]:
        before,pars,_ = evaluate({},x,model,order)
        after,_,_ = evaluate({},changed,model,order)
        np.testing.assert_allclose([r["forecast"] for r in before if r["origin"]<x.index[cut]],
                                   [r["forecast"] for r in after if r["origin"]<x.index[cut]])
        if model=="ARIMA":
            e = one_step_residuals(x,pars,F)
            np.testing.assert_allclose(e.iloc[:cut-F],one_step_residuals(changed,pars,F).iloc[:cut-F])
            np.testing.assert_allclose(e.iloc[0],x.iloc[F]-arima_path(x.iloc[:F].to_numpy(),pars,1)[0])
    flat = pred[pred.model.eq("Naive")].head(1).assign(scale=0.)
    assert metrics(flat).mase.isna().all() and metrics(flat).mase_n.eq(0).all()
    paths = pd.read_csv(TABLES/"forecast_example_paths.csv",parse_dates=["origin","target"])
    assert set(paths.regime)=={"Stable","Trending","Fluctuating"}
    for (instance,s,origin,model),g in paths.groupby(["instance","sensor","origin","model"]):
        assert model in {"Naive","SES","Holt","ARIMA"} and list(g.step)==list(range(1,31))
        assert ((g.target-origin).dt.total_seconds()==g.step).all()
        p = pred[(pred.instance==instance)&(pred.sensor==s)&(pred.origin==origin)&(pred.model==model)].sort_values("horizon")
        np.testing.assert_allclose(g[g.step.isin(H)].forecast,p.forecast,rtol=1e-12,atol=1e-8)
        np.testing.assert_allclose(g[g.step.isin(H)].actual,p.actual)
    for name in ["forecast_errors","forecast_residuals","forecast_actual_predicted","forecast_errors_over_time",
                 "forecast_paths_P-TPT","forecast_paths_T-TPT","forecast_paths_individual"]:
        with Image.open(FIGS/(name+".png")) as img:
            img.verify()
    # A noisy stationary prefix should learn a smoothing weight below the persistence boundary.
    noise = pd.Series(rng.normal(size=N),index=x.index,name=SENSORS[0])
    _,ses_fit,_ = evaluate({},noise,"SES")
    assert 0 <= ses_fit["alpha"] < 1
    for row in scores[scores.instance.eq("ALL")].itertuples():
        g = pred[(pred.split==row.split)&(pred.sensor==row.sensor)&(pred.model==row.model)&(pred.horizon==row.horizon)]
        errors = g.actual-g.forecast
        np.testing.assert_allclose([row.mae,row.rmse,row.mase],
            [errors.abs().mean(),np.sqrt((errors**2).mean()),(errors.abs()/g.scale.replace(0,np.nan)).mean()])
    picked = pd.read_csv(TABLES/"forecast_validation_selection.csv").query("selected")
    assert dict(zip(picked.sensor,picked.model))==A["selected_family"]
    print(f"Verified {len(pred):,} forecast rows, common origins, raw targets, scores, residuals, "
          "zero MASE scale, prefix invariance and plots.")


if __name__=="__main__":
    run()

