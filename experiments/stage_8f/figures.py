"""Stage 8F-A figures from the development eligibility audit."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .inputs import CFG, FIGS, DATA, SENSORS, native, table

BLUE, GREEN, GOLD, ROSE, GREY = "#215588","#047b6c","#d0841f","#ac3552","#8b9dae"
CL = [6,7,8,9]


def save(fig,name,title):
    fig.suptitle(title,weight="bold",color="#153954",fontsize=15)
    FIGS.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIGS/f"{name}.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


def bars(ax,labels,values,title,fmt="%.0f"):
    width = .82/len(values)
    for j,(name,v,color) in enumerate(values):
        x = np.arange(len(labels))+(j-(len(values)-1)/2)*width
        ax.bar_label(ax.bar(x,v,width*.96,label=name,color=color),fontsize=9,fmt=fmt,padding=2)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(0,ax.get_ylim()[1]*1.25)
    ax.set_title(title)
    ax.legend(loc="upper center",frameon=False,fontsize=9,ncol=len(values))
    ax.grid(axis="y",alpha=.15)


def history():
    d = table("development_inputs")
    fig,ax = plt.subplots(figsize=(11,4.2),layout="constrained")
    rng = np.random.default_rng(CFG["seed"])
    for i,c in enumerate(CL):
        v = d[d.folder==c].history_s/60
        ax.scatter(v,i+rng.uniform(-.14,.14,len(v)),color=BLUE,s=27,alpha=.68)
        ax.plot(v.median(),i,marker="|",color=ROSE,markersize=26,mew=3)
    for bound,color in [(45,GOLD),(90,GREEN)]:
        ax.axvline(bound,color=color,ls="--",label=f"{bound} min")
    ax.set_xscale("log")
    ticks = [10,20,45,90,180,360,720,1440,2880,4320]
    ax.set_xticks(ticks,ticks)
    ax.set(yticks=range(4),yticklabels=[f"Class {c}" for c in CL],ylim=(3.5,-.55),
           xlabel="Minutes before first transient (log scale)")
    ax.grid(axis="x",alpha=.15)
    ax.legend(frameon=False,ncol=2,loc="upper right")
    save(fig,"history","Owned normal history  |  Each dot is an onset, red marks the class median")


def coverage():
    q = table("eligibility_by_class")
    q = q[q.folder.isin(list(map(str,CL))) & q.stride_min.eq(1)]
    fig,axes = plt.subplots(1,2,figsize=(13,4.6),layout="constrained")
    for ax,(key,g) in zip(axes,q.groupby("configuration")):
        r = g.iloc[0]
        bars(ax,CL,[("Previous",g.previous,GREY),("Exact lead",g.exact_native,BLUE),
                    ("Within",g.events,GREEN),("All five",g.all_five_events,GOLD)],
             f"{key.title()} · {r.window_min} min history, {r.horizon_min} min horizon")
        ax.set(xlabel="Fault class",ylabel="Events")
    save(fig,"coverage","Development opportunities  |  Exact native lead and scheduled warnings every minute")


def sensors():
    q = table("sensor_completeness").query("configuration=='main' and stride_min==1")
    fig,axes = plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    for ax,(field,title) in zip(axes,[("complete_fraction","Complete input windows (%)"),
                  ("missing_fraction","Nonfinite readings (%)"),("event_complete","Events with a complete input")]):
        pct = field!="event_complete"
        x = q.pivot(index="folder",columns="sensor",values=field)[SENSORS]
        if pct:
            x = x*100
        else:
            x = x.loc[CL]
        top = 100 if pct else 28
        ax.imshow(x,aspect="auto",vmin=0,vmax=top,cmap="OrRd" if field=="missing_fraction" else "BuGn")
        for (i,j),v in np.ndenumerate(x.to_numpy()):
            label = f"{v:.1f}" if pct else str(int(v))
            if pct and 0<v<.05:
                label = "<0.1"
            ax.text(j,i,label,ha="center",va="center",fontsize=9,color="white" if v>top*.62 else "#172637")
        ax.set_xticks(range(5),SENSORS,rotation=27,ha="right")
        ax.set_yticks(range(len(x)),x.index)
        ax.set(title=title,ylabel="Class")
    save(fig,"sensors","S5 sensor support  |  30-minute input, 15-minute horizon, one-minute stride")


def strides():
    q = table("stride_comparison")
    fig,axes = plt.subplots(2,2,figsize=(11,6.6),layout="constrained")
    for ax,(field,title,scale,fmt) in zip(axes.flat,[
            ("origins","Eligible prediction origins",1,"%.0f"),
            ("events","Events with at least one scheduled warning opportunity",1,"%.0f"),
            ("median_max_lead_s","Median earliest opportunity (minutes before onset)",1/60,"%.2f"),
            ("shared_input_pct","Adjacent historical inputs shared (%)",1,"%.1f")]):
        bars(ax,["Main","Secondary"],[(f"{s} min stride",q[q.stride_min==s][field]*scale,color)
                                       for s,color in [(1,BLUE),(5,GREEN)]],title,fmt)
    save(fig,"stride","Scheduling trade-off  |  Coverage, warning time and repeated inputs")


def exclusions():
    d = table("event_eligibility_audit")
    fig,axes = plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    for ax,(key,q) in zip(axes,d[d.stride_min==1].groupby("configuration")):
        bars(ax,CL,[("Too short for exact lead",q.groupby("folder").full_duration.apply(lambda x:(~x).sum()),GOLD),
                    ("No scheduled opportunity",q.groupby("folder").eligible.apply(lambda x:(~x).sum()),ROSE)],
             key.title()+" · one-minute stride")
        ax.set(xlabel="Fault class",ylabel="Events excluded")
    save(fig,"exclusions","Duration losses  |  Short histories can still support later warnings")


def calibration():
    d = table("calibration_feasibility").query("stride_min==1 and folder=='all'")
    fig,(a,b) = plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    bars(a,CFG["baseline_minutes"],[(label,d[d.purpose==key].events,color)
         for label,key,color in [("Same recording","local",BLUE),("Same well","well",GREEN)]],
         "Sensor history · events retained")
    a.set_xlabel("Earlier complete minutes")
    q = d[d.purpose=="calibration"]
    bars(b,CFG["calibration_hours"],[("Events",q.events,BLUE),("Event wells",q.event_wells,GOLD)],
         "Threshold history · coverage retained")
    b.set_xlabel("Earlier eligible normal monitoring hours")
    save(fig,"calibration","Main design  |  Earlier history must end before the input starts")


def examples():
    bins = pd.read_parquet(DATA/"minutes.parquet")
    audit = table("event_eligibility_audit")
    g = audit.query("configuration=='main' and stride_min==1 and eligible")
    fig,axes = plt.subplots(2,2,figsize=(13,6.5),layout="constrained",sharex=True)
    for ax,c in zip(axes.flat,CL):
        for r in g[g.folder==c].sort_values("instance").itertuples():
            d = bins[bins.instance==r.instance].tail(30)
            sensor = next((s for s in SENSORS if len(d)==30 and d[s].notna().all() and d[s].nunique()>1),None)
            if sensor:
                break
        time,_,x = native(r.instance)
        scale = 1e6 if sensor.startswith("P-") else 1
        unit = "MPa" if scale>1 else "°C"
        ax.plot(np.arange(-1800,0)/60,x[-1800:,SENSORS.index(sensor)]/scale,color=BLUE,lw=1,
                label="Native 1 s")
        offsets = (d.origin-pd.Timestamp(r.onset)).dt.total_seconds()/60
        ax.plot(offsets,d[sensor]/scale,"o-",lw=1.25,ms=3,color=GOLD,label="Trailing 60 s mean")
        ax.axvline(-15,ls="--",color=GREEN,lw=1)
        ax.axvline(0,ls=":",color=ROSE,lw=2)
        ax.set(title=f"Class {c} · {r.well} · onset {r.onset}",ylabel=f"{sensor} ({unit})",xlim=(-30,.25))
        ax.ticklabel_format(axis="y",useOffset=False,style="plain")
        ax.grid(alpha=.18)
        ax.margins(y=.12)
    for ax in axes[-1]:
        ax.set_xlabel("Minutes relative to first transient")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",frameon=False,ncol=2)
    save(fig,"readings","Development readings  |  Minute means appear at the end of each bin")


def run():
    for plot in (history,coverage,sensors,strides,exclusions,calibration,examples):
        plot()


if __name__=="__main__":
    run()

