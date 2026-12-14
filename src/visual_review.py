"""Add the missing Phase 3–4 plots using previously selected training examples."""
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from .training_eda import COLORS, FIGS, SENSORS, TABLES, UNITS, plt, recording, training


def long_views(rows):
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 7.5), layout="constrained")
    for (ax_pair, r) in zip(axes, rows.itertuples()):
        d = recording(r.instance)
        valid = (d.evaluation_owner & d["class"].eq(0) & d.state.eq(r.state)
                 & d[SENSORS[:2]].notna().all(axis=1))
        breaks = ~valid | d.index.to_series().diff().ne(pd.Timedelta(seconds=1))
        group = breaks.cumsum()
        start = pd.Timestamp(r.start)
        block = d.loc[valid & group.eq(group.loc[start])]
        assert block.index[0] <= start and block.index[-1] >= pd.Timestamp(r.end)
        for ax, sensor in zip(ax_pair, SENSORS):
            x = block[sensor]
            ax.plot(x.index, x, color=COLORS[0], lw=.7, label="Native · 1 s")
            ax.plot(x.index, x.rolling(901).median(), color=COLORS[1], lw=1.5,
                    label="Trailing 15-min median")
            ax.axvspan(start, pd.Timestamp(r.end), color="grey", alpha=.16, label="Diagnostic segment")
            ax.set(title=f"{r.well} · {sensor}", ylabel=UNITS[sensor],
                   xlabel=f"Recording time · {x.index[0]:%Y-%m-%d} to {x.index[-1]:%Y-%m-%d}")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        print(r.well,block.index[0],block.index[-1])
    axes[0,0].legend(fontsize=8)
    fig.savefig(FIGS/"eda_long_normal_trends.png", dpi=150)
    plt.close(fig)


def temperature_windows(rows):
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 7), layout="constrained")
    for ax, r in zip(axes, rows.itertuples()):
        end = pd.Timestamp(r.onset)
        w = recording(r.instance).loc[end-pd.Timedelta(seconds=600):end-pd.Timedelta(seconds=1)]
        x = w["T-TPT"]
        assert len(x)==600 and x.notna().all() and w.evaluation_owner.all() and w["class"].eq(0).all()
        minutes = (x.index-end).total_seconds()/60
        ax[0].plot(minutes,x,color="grey",lw=1,label="Native")
        ax[0].plot(minutes,x.rolling(61).mean(),color=COLORS[0],label="Trailing mean")
        ax[1].plot(minutes,x.rolling(61).std(),color=COLORS[1])
        for panel, title in zip(ax,["Temperature and mean","Rolling SD"]):
            panel.set(title=f"Class {r.folder} · {title}", xlabel="Minutes before labelled onset", ylabel="°C")
            panel.ticklabel_format(axis="y",useOffset=False)
        print(r.folder,"pre-onset temperature range",x.max()-x.min(),"max rolling SD",x.rolling(61).std().max())
    axes[0,0].legend(fontsize=8)
    fig.savefig(FIGS/"eda_temperature_rolling.png",dpi=150)
    plt.close(fig)


def lag_views(summary):
    fig, axes = plt.subplots(1,2,figsize=(11,4.3),sharey=True,layout="constrained")
    lags = np.arange(-30,31)
    for instance,rows in summary.groupby("instance"):
        r = rows.iloc[0]
        frame = recording(instance).loc[r.start:r.end]
        assert len(frame)==1200 and frame[SENSORS[:2]].notna().all().all() and frame.evaluation_owner.all()
        for ax,mode in zip(axes,["level","change"]):
            g = frame[SENSORS[:2]] if mode=="level" else frame[SENSORS[:2]].diff().iloc[1:]
            values = [g["P-TPT"].corr(g["T-TPT"].shift(-int(k))) for k in lags]
            saved = rows[rows.form.eq(mode)].iloc[0]
            peak = np.argmax(np.abs(values))
            assert np.isclose(values[30],saved.pearson) and np.isclose(values[peak],saved.peak_r)
            assert lags[peak]==saved.peak_lag_s
            ax.plot(lags, values, label=f"{r.well} · label {int(r.label)}")
    for ax,title in zip(axes,["Sensor levels","One-second changes"]):
        ax.axvline(0,color="grey",lw=.7)
        ax.axhline(0,color="grey",lw=.7)
        ax.set(title=title,xlabel="Lag (s) · positive means pressure leads",ylim=(-1.03,1.03))
    axes[0].set_ylabel("Pearson correlation")
    axes[1].legend(fontsize=7,loc="lower right")
    fig.savefig(FIGS/"eda_pressure_temperature_lags.png",dpi=150)
    plt.close(fig)


def run():
    allowed = set(training().instance)
    corr = pd.read_csv(TABLES/"segment_correlations.csv")
    corr = corr[corr.sensor_a.eq("P-TPT") & corr.sensor_b.eq("T-TPT")]
    examples = pd.read_csv(TABLES/"eda_examples.csv")
    assert set(corr.instance) | set(examples.instance) <= allowed
    long_views(corr[corr.label.eq(0)].drop_duplicates("instance"))
    temperature_windows(examples)
    lag_views(corr)


def selected_correlograms():
    """Plot the exact native levels used in the six Phase 4 diagnostic segments."""
    from statsmodels.tsa.stattools import acf
    from .data_loader import ROOT, open_instance, read_columns
    from .training_eda import PHASE

    results = pd.read_csv(TABLES/"stationarity.csv")
    allowed = training().set_index("instance")
    sensors = PHASE["primary_candidates"]
    rows = results[results.form.eq("level") & results.sensor.isin(sensors)]
    for sensor in sensors:
        selected = rows[rows.sensor.eq(sensor)].sort_values(["folder","well"])
        assert set(selected.folder)==set(PHASE["classes"]) and selected.instance.is_unique
        fig, axes = plt.subplots(len(selected),2,figsize=(12,2.45*len(selected)),layout="constrained")
        for ax,r in zip(axes,selected.itertuples()):
            assert allowed.loc[r.instance,"folder_class"]==r.folder
            with open_instance(ROOT/PHASE["processed"]/r.instance) as file:
                d = read_columns(file,["timestamp","class","state","evaluation_owner",sensor])
            w = d.set_index("timestamp").loc[r.start:r.end]
            assert len(w)==r.n and w.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all()
            assert w.evaluation_owner.all() and w["class"].eq(r.label).all() and w.state.eq(r.state).all()
            x = w[sensor] / (1e6 if UNITS[sensor]=="MPa" else 1)
            assert np.isfinite(x).all() and x.nunique()>1
            values = acf(x,nlags=180,fft=True)
            np.testing.assert_allclose(values[1:3],[r.acf1,r.acf2],atol=1e-9)
            stage = "normal" if r.label==0 else f"transient {r.label}"
            ax[0].plot(x.index,x,color=COLORS[0],lw=1)
            ax[0].set(title=f"{r.well} | class {r.folder} | {stage}",ylabel=UNITS[sensor],
                      xlabel=f"Recording time on {x.index[0]:%Y-%m-%d}")
            ax[0].ticklabel_format(axis="y",useOffset=False)
            ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax[1].vlines(np.arange(len(values)),0,values,color=COLORS[0],lw=.8)
            ax[1].axhline(0,color="grey",lw=.7)
            ax[1].set(title="Autocorrelation of the displayed levels",ylabel="ACF",
                      xlabel="Lag (seconds)",xlim=(-1,181),ylim=(-1.02,1.02))
        fig.suptitle(f"{sensor} | one-second readings and correlograms")
        fig.savefig(FIGS/f"selected_acf_{sensor}.png",dpi=145)
        plt.close(fig)


if __name__=="__main__":
    run()

