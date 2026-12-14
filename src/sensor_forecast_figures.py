"""Held-out forecasts, within-sensor errors, and local ARIMA residual diagnostics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from .sensor_forecasting import FIGS,TABLES,SENSORS,UNITS,H,order_name


def diagnostics_and_figures(pred,metrics,residuals,frozen):
    diag = []
    examples = {}
    for r in pred.drop_duplicates(["instance","sensor"]).itertuples():
        spec = frozen[r.sensor]
        order = [0,1,0] if spec=="drift" else spec
        e = residuals[r.instance,r.sensor,order_name(spec)]
        varying = np.ptp(e.to_numpy())>0
        lb = (acorr_ljungbox(e,lags=[10,20],model_df=order[0]+order[2],return_df=True)
              if varying else pd.DataFrame(np.nan,index=[10,20],columns=["lb_stat","lb_pvalue"]))
        diag.append(dict(split=r.split,instance=r.instance,well=r.well,sensor=r.sensor,order=order_name(spec),
            n=len(e),unit=UNITS[r.sensor],mean=e.mean(),sd=e.std(),acf1=acf(e,nlags=1)[1] if varying else np.nan,
            diagnostic_status="tested" if varying else "constant residuals; ACF and test undefined",
            lb10=lb.lb_stat.iloc[0],p10=lb.lb_pvalue.iloc[0],lb20=lb.lb_stat.iloc[1],
            p20=lb.lb_pvalue.iloc[1],df20=20-order[0]-order[2]))
        examples.setdefault((r.split,r.sensor),(r.well,e))
    pd.DataFrame(diag).to_csv(TABLES/"residual_diagnostics.csv",index=False)
    fig,axes = plt.subplots(3,4,figsize=(15,7.5),layout="constrained")
    for i,split in enumerate(["train","validation","test"]):
        for j,s in enumerate(SENSORS):
            well,e = examples[split,s]
            ax,bx = axes[i,2*j:2*j+2]
            ax.plot(np.arange(len(e)),e,lw=.7)
            ax.set(title=f"{split} · {well} · {s}",xlabel="Seconds after fit",ylabel=UNITS[s])
            if np.ptp(e.to_numpy())>0:
                vals = acf(e,nlags=20)
                bx.vlines(np.arange(1,21),0,vals[1:])
            else:
                bx.text(.5,.65,"Constant residuals\nACF undefined",transform=bx.transAxes,ha="center")
            bx.axhline(0,color="grey",lw=.7)
            bx.set(title="One-step residual ACF",xlabel="Lag (s)",ylim=(-1,1))
    fig.savefig(FIGS/"forecast_residuals.png",dpi=150)
    plt.close(fig)
    g = pred[pred.split.eq("test")]
    example = g[g.instance.eq(g.instance.iloc[0])]
    fig,axes = plt.subplots(2,2,figsize=(12,6),layout="constrained")
    for i,s in enumerate(SENSORS):
        for j,h in enumerate(H):
            ax = axes[i,j]
            chunk = example[example.sensor.eq(s)&example.horizon.eq(h)]
            actual = chunk[chunk.model.eq("Naive")]
            ax.plot(actual.target,actual.actual,color="black",label="Observed",lw=2.1)
            for model,v in chunk.groupby("model"):
                ax.plot(v.target,v.forecast,label=model,ls="--",lw=1)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.set(title=f"{example.well.iloc[0]} · {s} · {h} s",xlabel="Target time",ylabel=UNITS[s])
    axes[0,0].legend(fontsize=8)
    fig.savefig(FIGS/"forecast_actual_predicted.png",dpi=150)
    plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for row,s in zip(axes,SENSORS):
        g = metrics[metrics.split.eq("test") & metrics.instance.eq("ALL") & metrics.sensor.eq(s)]
        for ax,metric in zip(row,["mae","rmse","mase"]):
            g.pivot(index="horizon",columns="model",values=metric).plot.bar(ax=ax,rot=0)
            ax.set(title=f"{s} · {metric.upper()}",xlabel="Forecast horizon (s)",ylabel="Scaled error" if metric=="mase" else UNITS[s])
            ax.grid(axis="y",alpha=.22)
    fig.savefig(FIGS/"forecast_errors.png",dpi=190)
    plt.close(fig)

