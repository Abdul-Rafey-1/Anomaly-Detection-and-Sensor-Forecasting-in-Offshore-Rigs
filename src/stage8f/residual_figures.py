"""Fixed example rules and genuine paths issued before the comparison interval."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf
from .minute_diagnostics import finish,UNITS
from .forecasters import path,inputs,MIN
from .residual_features import read_fc,table,read,save,METHODS,SENSORS,cusum

COLORS = ["#bb521a","#05796c","#973874","#b29113","#5647ae"]
LABELS = ["Naive","SES","Holt","ARIMA(1,0,0)","ARIMA(1,1,0)"]
STYLES = ["-","--","-.",(0,(1,2)),(0,(5,2))]
BLUE = "#205790"


def examples():
    bins,_ = inputs()
    d = read_fc("forecasts")
    fits = read_fc("local_parameters")
    fits = fits[fits.status.eq("ok")].set_index(["instance","sensor","start","method"])
    choices = table("forecaster_selection").set_index(["held_out","sensor"]).method
    ok = d[[m+"_z" for m in METHODS]].notna().all(axis=1)
    normal = d[ok&d.folder.eq(0)].groupby(["sensor","instance","start"],sort=True)
    picked=[]
    for s in SENSORS:
        for (sensor,name,start),g in normal:
            if sensor==s and len(g)>=60:
                picked.append((name,s,start,g.timestamp.iloc[59]))
                break
    paired = table("residual_matched_pairs")
    for c in [6,7,8,9]:
        q = paired[paired.folder.eq(c)].copy()
        q["priority"] = q.sensor.map(SENSORS.index)
        q = q.groupby(["instance","priority","sensor","origin"]).method.nunique()
        name,_,s,t = q[q==len(METHODS)].index[0]
        end = pd.Timestamp(t)
        start = d.loc[(d.instance==name)&(d.sensor==s)&(d.timestamp==end),"start"].iloc[0]
        picked.append((name,s,start,end))
    series=[]
    for name,s,start,end in picked:
        g = d[(d.instance==name)&(d.sensor==s)&(d.start==start)&(d.timestamp<=end)].copy()
        well = g.well.iloc[0]
        g["method"] = choices[well,s]
        issue = end-15*MIN
        f = bins[(bins.instance==name)&(bins.origin>=start)&(bins.origin<=issue)]
        x = f[s].to_numpy()
        assert len(x)>=60 and len(g[g.timestamp>issue])==15
        for m in METHODS:
            fit = json.loads(fits.loc[(name,s,start,m),"parameters"])
            g.loc[g.timestamp>issue,m+"_path"] = path(x,m,fit,15)
        g["issue"] = issue
        g["onset"] = f.onset.iloc[0]
        series.append(g.tail(60).copy())
    save("forecast_examples",pd.concat(series))
    return series


def times(a):
    a.xaxis.set_major_formatter(dates.DateFormatter("%H:%M"))
    a.grid(alpha=.18)
    a.ticklabel_format(axis="y",useOffset=False)


def label(g):
    r = g.iloc[-1]
    title = f"{r.well}    /    {r.sensor}    /    {r.timestamp:%Y-%m-%d}"
    return title+(f"    /    class {r.folder} onset {r.onset:%H:%M:%S}" if r.folder else "    /    normal")


def paths(series,prefix):
    fig,ax = plt.subplots(len(series),1,figsize=(12,2.65*len(series)),layout="constrained")
    for a,g in zip(ax,series):
        issue=g.issue.iloc[0]
        future=g[g.timestamp>=issue]
        history=g[g.timestamp<=issue].tail(31)
        a.plot(history.timestamp,history.actual,color=BLUE,label="History")
        for j,m in enumerate(METHODS):
            v = future[m+"_path"].to_numpy(copy=True)
            v[0]=future.actual.iloc[0]
            a.plot(future.timestamp,v,color=COLORS[j],ls=STYLES[j],lw=2,label=LABELS[j])
        a.axvline(issue,ls="--",c="#59606b",lw=1)
        a.plot(future.timestamp,future.actual,c="black",ls=":",lw=2,label="Observed future")
        times(a)
        a.set_title(label(g),loc="left",fontsize=10)
        a.set_ylabel(UNITS[g.sensor.iloc[0]])
    ax[-1].legend(ncol=7,loc="upper center",bbox_to_anchor=(.5,-.18),fontsize=9)
    finish(fig,prefix+"_paths","Single-origin 15-minute paths    |    Dashed vertical line marks issuance")


def residuals(series):
    fig,ax=plt.subplots(5,2,figsize=(12,11),layout="constrained")
    for j,m in enumerate(METHODS):
        g = series[0]
        a,b = ax[j]
        error=g[m+"_error"].to_numpy()
        a.plot(g.timestamp,error,color=COLORS[j])
        a.set_ylabel(LABELS[j]+" (Pa)")
        a.axhline(0,color="gray",lw=.7)
        times(a)
        if np.ptp(error)>0:
            b.bar(np.arange(1,16),acf(error,nlags=15)[1:],color=COLORS[j])
            b.axhspan(-1.96/np.sqrt(len(g)),1.96/np.sqrt(len(g)),alpha=.12,color="gray")
            b.set_ylim(-1,1)
        else:
            b.text(.2,.5,"Flat residuals")
    ax[-1,1].set_xlabel("Lag (minutes)")
    finish(fig,"errors","P-TPT one-step errors and ACF    |    "+label(series[0]))
    fig,ax=plt.subplots(5,2,figsize=(12,11),layout="constrained")
    for (a,b),g in zip(ax,[series[0],*series[5:]]):
        m = g.method.iloc[0]
        g = g.tail(30)
        a.plot(g.timestamp,g.actual,c=BLUE,label="Observed")
        a.plot(g.timestamp,g[m],c=COLORS[METHODS.index(m)],ls="--",label=m)
        times(a)
        a.set_ylabel(UNITS[g.sensor.iloc[0]])
        a.set_title(label(g),loc="left",fontsize=9)
        a.legend(fontsize=8,ncols=2)
        up,down=cusum(g[m+"_z"].to_numpy()[None,:])
        b.plot(g.timestamp,up[0],color="#007d68",label="Positive")
        b.plot(g.timestamp,-down[0],color="#b54d18",label="Negative")
        b.axhline(0,c="gray",lw=.6)
        b.set_ylabel("Signed CUSUM")
        times(b)
    ax[0,1].legend(ncols=2,fontsize=8)
    finish(fig,"cusum","Observed versus rolling one-minute forecasts    |    Directional residual sums")


def summaries():
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    metrics=table("forecast_metrics").pivot(index="sensor",columns="method",values="mase").loc[SENSORS,METHODS]
    a,b=ax
    im=a.imshow(np.log(metrics),cmap="YlOrRd",vmin=-.3,vmax=2)
    for i,j in np.ndindex(metrics.shape):
        m=metrics.iloc[i,j]
        a.text(j,i,f"{m:.2f}",color="white" if m>3 else "black",ha="center",va="center")
    a.set_xticks(range(5),METHODS)
    a.set_yticks(range(5),SENSORS)
    a.set_title("Normal one-minute MASE (lower is better)")
    c=table("forecaster_coverage")
    c=c[c.folder.eq("all")].set_index("view").loc[["raw","trailing","initialized","fitted","selected"]]
    bars=b.barh(range(5),c.events,color=BLUE)
    b.set_xlim(0,75)
    b.bar_label(bars,labels=[f"{i} / {j}" for i,j in zip(c.events,c.event_wells)],padding=4)
    b.set_yticks(range(5),["Raw","8F-B trailing","90 complete bins","Fit available","Scaled errors"])
    b.invert_yaxis()
    b.set_title("Remaining events / event-bearing wells")
    finish(fig,"coverage","Normal forecast comparison and eligibility")
    pairs=table("residual_matched_pairs").query("selected")
    fig,ax=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for a,k in zip(ax.flat,["bias","sd","positive","negative"]):
        for j,stage in enumerate(["before","pre"]):
            well=pairs.groupby(["folder","well"])[stage+"_"+k].median()
            for i,c in enumerate([6,7,8,9]):
                vals=well.loc[c].to_numpy()
                pos=i+(j-.5)*.28
                a.scatter(pos+np.linspace(-.05,.05,len(vals)),vals,c=[BLUE,"#bd4e14"][j],s=24,alpha=.8,
                          label=["Earlier normal","Pre-onset"][j] if i==0 else None)
                a.hlines(np.median(vals),pos-.1,pos+.1,color="black")
        a.set_xticks(range(4),["6","7","8","9"])
        a.set_title({"bias":"Mean standardized error","sd":"Residual SD","positive":"Upward peak","negative":"Downward peak"}[k])
        a.grid(alpha=.15)
    ax[0,0].legend(fontsize=8)
    finish(fig,"pairs","Matched residual distributions by class    |    Each point is a well median")
    scores=table("residual_class_scores")
    fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    for a,method in zip(ax,["Naive","Holt","AR110"]):
        q=scores[scores.method==method][["bias","sd","slope","positive","negative"]].to_numpy()
        a.imshow(q,cmap="RdBu_r",vmin=-1,vmax=1)
        a.set_xticks(range(5),["Bias","SD","Slope","Up","Down"])
        a.set_yticks(range(4),["Class 6","Class 7","Class 8","Class 9"])
        a.set_title(method)
        for i,j in np.ndindex(q.shape):
            a.text(j,i,f"{q[i,j]:+.2f}",ha="center",va="center",color="white" if abs(q[i,j])>.6 else "black")
    finish(fig,"classes","Direction of change from earlier controls    |    −1 decrease to +1 increase")


if __name__=="__main__":
    groups=examples()
    paths(groups[:5],"normal")
    paths(groups[5:],"prefault")
    residuals(groups)
    summaries()

