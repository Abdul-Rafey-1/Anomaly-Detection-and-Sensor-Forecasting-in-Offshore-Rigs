"""Plot paths issued at a single origin, distinct from walk-forward endpoint plots."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .sensor_forecasting import F,H,SENSORS,UNITS,FIGS,TABLES,load_record,forecast_path

STYLE = {"Naive":("#757575","-"), "SES":("#00866b","--"),
         "Holt":("#d55e00","-."), "ARIMA":("#8a4299",":")}
REGIMES = ["Stable","Trending","Fluctuating"]


def classify(history,prefix_range):
    recent = history[-61:]
    span = np.ptp(recent)
    travel = np.abs(np.diff(recent)).sum()
    if span <= .05*prefix_range or travel==0:
        return "Stable"
    if abs(recent[-1]-recent[0])/travel >= .8:
        return "Trending"
    return "Fluctuating"


def plot_path(ax,series,origin,paths,h,models):
    # Shorter context for the 5-second view keeps individual forecast steps legible.
    future = pd.date_range(origin,periods=h+1,freq="s")
    past = series.loc[origin-pd.Timedelta(seconds=2*h):origin]
    ax.plot(past.index,past,color="#1769aa",lw=2,label="History")
    ax.axvline(origin,color="0.45",ls="--",lw=.9)
    for model in models:
        color,ls = STYLE[model]
        ax.plot(future,np.r_[past.iloc[-1],paths[model][:h]],color=color,ls=ls,lw=1.8,label=model)
    ax.plot(future,series.loc[future],color="black",ls=":",lw=1.5,marker=".",ms=2,label="Actual future")
    ax.grid(alpha=.22)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.tick_params(axis="x",labelsize=7)
    ax.ticklabel_format(axis="y",useOffset=False)
    ax.set_ylabel(UNITS[series.name])


def run():
    pred = pd.read_csv(TABLES/"sensor_forecasts.csv",parse_dates=["origin","target"])
    fits = pd.read_csv(TABLES/"sensor_forecasting_fits.csv",keep_default_na=False)
    pred["regime"] = ""
    series_by_case = {}
    for (instance,sensor),idx in pred.groupby(["instance","sensor"]).groups.items():
        g = pred.loc[idx]
        row = g.iloc[0]
        series = load_record(instance).loc[row.start:row.end,sensor]
        series_by_case[instance,sensor] = series
        prefix_range = np.ptp(series.iloc[:F].to_numpy())
        groups = {o:classify(series.loc[:o].to_numpy(),prefix_range) for o in g.origin.unique()}
        pred.loc[idx,"regime"] = g.origin.map(groups)
    pred["absolute_error"] = (pred.actual-pred.forecast).abs()
    by = ["split","sensor","horizon","regime","model"]
    stats = pred.groupby(by).absolute_error.agg(["size","mean"]).reset_index()
    stats.rename(columns={"size":"origins","mean":"mae"}).to_csv(TABLES/"forecast_regime_comparison.csv",index=False)

    individual,ia = plt.subplots(2,4,figsize=(16,6.5),layout="constrained")
    points = []
    for j,sensor in enumerate(SENSORS):
        fig,axes = plt.subplots(3,2,figsize=(13,9),layout="constrained")
        for i,regime in enumerate(REGIMES):
            g = pred[(pred.split=="train") & (pred.sensor==sensor) & (pred.regime==regime)]
            if g.empty:
                g = pred[(pred.split=="validation") & (pred.sensor==sensor) & (pred.regime==regime)]
            # Deterministic illustrative origin, independent of future errors.
            cases = g.drop_duplicates(["instance","origin"]).sort_values(["instance","origin"])
            if cases.empty:
                for ax in axes[i]:
                    ax.set_axis_off()
                    ax.text(.1,.5,f"No {regime.lower()} development origin")
                continue
            row = cases.iloc[len(cases)//2]
            series = series_by_case[row.instance,sensor]
            prefix = series.loc[:row.origin].to_numpy()
            paths = {}
            for model in STYLE:
                endpoints = g[(g.model==model)&(g.instance==row.instance)&(g.origin==row.origin)].sort_values("horizon")
                pars = fits[(fits.instance==row.instance)&(fits.sensor==sensor)&(fits.model==model)]
                if model=="ARIMA":
                    pars = pars[pars.order==endpoints.order.iloc[0]]
                params = json.loads(pars.iloc[0].parameters)
                paths[model] = forecast_path(prefix,model,params,max(H))
                np.testing.assert_allclose(paths[model][np.array(H)-1],endpoints.forecast,rtol=1e-12,atol=1e-8)
                for k,value in enumerate(paths[model],1):
                    target = row.origin+pd.Timedelta(seconds=k)
                    points.append(dict(instance=row.instance,split=row.split,well=row.well,sensor=sensor,regime=regime,
                        origin=row.origin,step=k,target=target,model=model,forecast=value,actual=series.loc[target]))
            for ax,h in zip(axes[i],H):
                plot_path(ax,series,row.origin,paths,h,STYLE)
                ax.set_title(f"{regime} · {row.split} · {row.well} · {row.origin:%Y-%m-%d %H:%M:%S} · {h} s",fontsize=10)
            if regime=="Trending":
                for ax,model in zip(ia[j],STYLE):
                    plot_path(ax,series,row.origin,paths,max(H),[model])
                    ax.set_title(f"{sensor} · {model}\n{row.well} · {row.origin:%Y-%m-%d %H:%M:%S}",fontsize=9)
        handles,labels = next(ax for ax in axes.flat if ax.lines).get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncols=6)
        fig.suptitle(f"{sensor} · observed history and forecasts issued at the dashed line")
        fig.savefig(FIGS/f"forecast_paths_{sensor}.png",dpi=200)
        plt.close(fig)
    individual.suptitle("Individual 30-second paths from the same trending origin within each row")
    individual.legend(handles,labels,loc="outside lower center",ncols=6)
    individual.savefig(FIGS/"forecast_paths_individual.png",dpi=200)
    plt.close(individual)
    pd.DataFrame(points).to_csv(TABLES/"forecast_example_paths.csv",index=False)

    test = pred[pred.split=="test"]
    fig,axes = plt.subplots(4,2,figsize=(13,9),layout="constrained")
    for axs,((well,sensor),g) in zip(axes,test.groupby(["well","sensor"])):
        for ax,h in zip(axs,H):
            for model,(color,ls) in STYLE.items():
                v = g[(g.model==model)&(g.horizon==h)].sort_values("target")
                ax.plot(v.target,v.actual-v.forecast,ls=ls,color=color,label=model)
            ax.axhline(0,color="black",lw=.6)
            ax.set(title=f"{well} · {sensor} · {h} s",ylabel=UNITS[sensor],xlabel=f"Target time · {v.target.iloc[0]:%Y-%m-%d}")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.grid(alpha=.22)
    axes[0,0].legend(ncols=4,fontsize=8)
    fig.suptitle("Signed forecast error · observed minus predicted")
    fig.savefig(FIGS/"forecast_errors_over_time.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    run()

