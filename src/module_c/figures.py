"""Raw native examples and descriptive figures from training data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from .eligibility import *
from .summaries import table

COLORS=["#b9ddcb","#f7d391","#f3aeae","#c9cdd3"]
CHANNELS=CFG["configs"]["S6"]
UNITS={s:("°C" if s.startswith("T-") else "m³/s" if s=="QGL" else "Pa") for s in CHANNELS}
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})

def finish(fig,name):
    FIGS.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIGS/(name+".png"),dpi=155,bbox_inches="tight")
    plt.close(fig)

def spans(ax,t,y):
    starts=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1]
    for a,b in zip(starts,np.r_[starts[1:],len(y)]):
        ax.axvspan(t[a],t[b-1]+pd.Timedelta(seconds=1),color=COLORS[y[a]],alpha=.46,lw=0)

def examples():
    d=population()
    index=d.set_index("instance",drop=False)
    inv=table("anomaly_dataset_inventory")
    cv=table("sensor_instance_coverage")
    contrasts=table("paired_sensor_statistics")
    raw_examples=[]
    for c in range(1,10):
        scores=cv[(cv.folder==c)&cv.sensor.isin(CHANNELS)].copy()
        scores["finite_abnormal"]=scores.transient_finite+scores.developed_finite
        viable=scores[(scores.finite_abnormal>0)&~scores.constant]
        candidates=viable.groupby("instance").agg(channels=("sensor","size"),coverage=("finite_abnormal","sum"))
        if candidates.empty:continue
        unknown=inv.set_index("instance").unknown
        candidates["unknown"]=candidates.index.map(unknown)>0
        best=candidates.sort_index().sort_values(["channels","unknown"],ascending=False,kind="stable").index[0]
        # The difficult example minimizes measured median shift relative to normal SD.
        p=contrasts[(contrasts.folder==c)&contrasts.sensor.isin(CHANNELS)&contrasts.contrast.eq("normal_to_developed")]
        if not p.empty:
            baseline=cv.set_index(["instance","sensor"]).normal_sd
            p=p.join(baseline,on=["instance","sensor"])
            p=p[p.normal_sd>0]
            delta=p.assign(relative=p.absolute_change/p.normal_sd).groupby("instance").relative.median().dropna()
        else:delta=pd.Series(dtype=float)
        alt=delta.drop(best,errors="ignore").sort_index().sort_values(kind="stable")
        if len(alt):other=alt.index[0];criterion="smallest paired median shift / normal SD"
        else:
            other=candidates.drop(best).coverage.idxmin() if len(candidates)>1 else None
            criterion="lowest available abnormal sensor coverage among alternative varying recordings"
        choices=[(best,"highest count of varying available channels")]
        if other is not None:choices.append((other,criterion))
        fig,axes=plt.subplots(len(choices),3,figsize=(14,3.2*len(choices)),layout="constrained",squeeze=False)
        for row,(name,rule) in enumerate(choices):
            r=index.loc[name]
            usable=cv[(cv.instance==name)&cv.sensor.isin(CHANNELS)].copy()
            usable["usable"]=(usable.transient_finite+usable.developed_finite>0)&~usable.constant
            pick=usable.sort_values("usable",ascending=False,kind="stable").sensor.tolist()[:3]
            raw=load(r,pick)
            clock=pd.DatetimeIndex(raw.timestamp);stage=labels(raw,c)
            i,status,_=onset(stage)
            if i is None:continue
            developed=np.flatnonzero(stage==2)
            first_dev=developed[0] if len(developed) else None
            # At most two short blocks at native resolution, with no line across the omitted interval.
            lo=max(0,i-300);hi=min(len(raw),i+601)
            idx=np.arange(lo,hi)
            if first_dev is not None and first_dev>=hi:
                lo2=max(hi,first_dev-100);hi2=min(len(raw),first_dev+301)
                idx=np.r_[idx,np.arange(lo2,hi2)]
            split=np.split(idx,np.flatnonzero(np.diff(idx)!=1)+1)
            for col,s in enumerate(pick):
                ax=axes[row,col]
                for k in split:
                    t=clock[k];y=stage[k];x=raw[s].iloc[k].to_numpy(dtype=float,na_value=np.nan)
                    spans(ax,t,y);ax.plot(t,x,c="#233f70",lw=.8)
                    # Missing interval flag is plotted in axis coordinates.
                    miss=~np.isfinite(x)
                    if miss.any():ax.fill_between(t,0,.08,where=miss,transform=ax.get_xaxis_transform(),color="#616778",alpha=.7)
                ax.axvline(clock[i],color="black",ls="--",lw=1)
                if first_dev is not None:ax.axvline(clock[first_dev],color="#942b2b",ls=":",lw=1)
                ax.set_title(f"{r.well} · {s} [{UNITS[s]}]")
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
                ax.tick_params(axis="x",labelrotation=24)
            raw_examples.append(dict(folder=c,instance=name,criterion=rule,onset_status=status))
        fig.suptitle(f"Class {c} · {NAMES[c]} · original one-second readings",weight="bold")
        fig.legend(handles=[Patch(color=color,label=label) for color,label in zip(COLORS,STAGES)]+
                   [Patch(color="#616778",label="Missing strip")],loc="outside lower center",ncol=5,
                   title="Dashed black: first abnormal · Dotted red: first developed · Top: coverage · Bottom: difficult comparator")
        finish(fig,f"raw_class_{c}")
    save("raw_examples",raw_examples)
    return raw_examples

def summaries():
    a=table("anomaly_class_distribution")
    a=a[a.split.ne("test")].groupby("folder").sum(numeric_only=True)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    a[[f"owned_{s}_lower" for s in STAGES]].rename(columns={f"owned_{s}_lower":s for s in STAGES}).plot.bar(stacked=True,ax=axes[0],color=COLORS)
    a[["observable","left_censored","interval_censored"]].plot.bar(stacked=True,ax=axes[1])
    axes[1].set_ylabel("Owned labelled fault recordings")
    table("anomaly_well_distribution").drop_duplicates(["split","well"]).groupby("split").size().plot.bar(ax=axes[2])
    axes[0].set_ylabel("Owned development seconds");axes[2].set_ylabel("Wells");finish(fig,"population")
    s=table("anomaly_sensor_coverage")
    fig,axes=plt.subplots(1,2,figsize=(15,9),layout="constrained")
    for ax,key in zip(axes,["normal_availability","developed_availability"]):
        h=s.pivot(index="sensor",columns="folder",values=key)
        im=ax.imshow(h,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set_xticks(range(len(h.columns)),h.columns);ax.set_yticks(range(len(h)),h.index);ax.set_title(key.replace("_"," "))
        fig.colorbar(im,ax=ax,label="Finite fraction")
    finish(fig,"availability")
    fig,ax=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    c=table("sensor_configuration_comparison").query("policy!='single'")
    c.assign(design=c.configuration+" "+c.policy).pivot(index="folder",columns="design",values="events").loc[1:].plot.bar(ax=ax[0])
    ax[0].set_ylabel("Pointwise eligible training events")
    r=table("resolution_comparison").query("configuration=='S5' and policy=='any_two'")
    for w,g in r.groupby("window_s"):
        q=g.groupby("step_s").sum(numeric_only=True)
        ax[1].plot(q.index,q.abnormal_hours,"o-",label=str(w)+" s context")
    ax[1].set(xlabel="Bin size (s)",ylabel="Supported abnormal hours");ax[1].legend()
    i=table("detector_initialization_feasibility").query("configuration=='S5' and policy=='any_two'")
    for f,g in i[i.folder.ne(0)].groupby("folder"):
        ax[2].plot(g.reference_s,g.events,"o-",label=str(f))
    ax[2].set(xscale="log",xlabel="Required normal reference (s)",ylabel="Delay-eligible training events");ax[2].legend(ncol=3)
    finish(fig,"design_coverage")
    v=table("stage_sensor_statistics");q=table("paired_sensor_statistics")
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for ax,field in zip(axes,["median","rolling_sd_median","rolling_mean_shift_median"]):
        u=v[v.sensor.eq("T-TPT")].groupby(["well","stage"])[field].median().reset_index()
        ax.boxplot([u.loc[u.stage.eq(k),field].dropna() for k in STAGES[:3]],tick_labels=STAGES[:3])
        ax.set_title(field.replace("_"," "));ax.set_ylabel("T-TPT (°C)")
    finish(fig,"stage_distributions")
    fig,ax=plt.subplots(1,2,figsize=(13,4),layout="constrained")
    u=q[q.sensor.eq("T-TPT")].groupby(["folder","well","contrast"]).histogram_overlap.median().reset_index()
    for k,g in u.groupby("contrast"):
        ax[0].scatter(g.folder,g.histogram_overlap,s=12,alpha=.6,label=k)
    ax[0].set(xlabel="Fault class",ylabel="Paired histogram overlap");ax[0].legend(fontsize=7)
    p=table("cross_sensor_correlations").query("sensor_a=='P-TPT' and sensor_b=='T-TPT'")
    p=p.groupby(["folder","well","stage"]).pearson.median().reset_index()
    for k,g in p.groupby("stage"):
        ax[1].scatter(g.folder,g.pearson,s=13,alpha=.6,label=k)
    ax[1].set(xlabel="Fault class",ylabel="P-TPT / T-TPT Pearson r");ax[1].legend()
    finish(fig,"overlap_relationships")

def resolution():
    d=population().set_index("instance",drop=False)
    samples=table("raw_examples").drop_duplicates("folder")
    fig,axes=plt.subplots(3,3,figsize=(14,9),layout="constrained")
    attenuation=[]
    for ax,e in zip(axes.flat,samples.itertuples()):
        r=d.loc[e.instance];raw=load(r,CHANNELS);t=pd.DatetimeIndex(raw.timestamp);y=labels(raw,e.folder)
        i,_,_=onset(y);ix=slice(max(0,i-180),min(len(raw),i+241))
        x=raw[CHANNELS].to_numpy(dtype=float,na_value=np.nan,copy=True);x[~np.isfinite(x)]=np.nan
        n=np.sum(np.isfinite(x[ix]),axis=0);j=int(n.argmax());s=CHANNELS[j]
        for step in CFG["resolutions_seconds"]:
            clock,stage,a=aggregate(t[ix],y[ix],x[ix],step)
            v=a[:,j];valid=np.isfinite(v)
            ax.plot(clock,v,label=f"{step} s",lw=1.1,marker="." if step>1 else None)
            attenuation.append(dict(folder=e.folder,instance=e.instance,sensor=s,step_s=step,
                finite_bins=int(valid.sum()),mixed_labels=int((stage==4).sum()),range=np.ptp(v[valid]) if valid.any() else np.nan))
        ax.axvline(t[i],color="black",ls="--",lw=.8);ax.set_title(f"Class {e.folder} · {s} [{UNITS[s]}]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"));ax.tick_params(axis="x",labelrotation=23)
    axes[0,0].legend(ncol=2);finish(fig,"resolution_traces");save("resolution_example_ranges",attenuation)

def stage_overlay():
    """Align original finite stage snippets for a descriptive pressure comparison."""
    d=population().set_index("instance",drop=False)
    cases=table("raw_examples").drop_duplicates("folder")
    fig,axes=plt.subplots(3,3,figsize=(13,9),layout="constrained")
    for ax,e in zip(axes.flat,cases.itertuples()):
        r=d.loc[e.instance]
        raw=load(r,["P-TPT"]);y=labels(raw,e.folder)
        v=raw["P-TPT"].to_numpy(dtype=float,na_value=np.nan)/1000
        for j,name in enumerate(STAGES[:3]):
            ids=np.flatnonzero((y==j)&np.isfinite(v))
            if not len(ids):continue
            k=ids[0]
            block=v[k:k+120].copy()
            block[y[k:k+120]!=j]=np.nan
            ax.plot(np.arange(len(block)),block,label=name,color=["#15816b","#be7a13","#a7333e"][j])
        ax.set(title=f"Class {e.folder} · {r.well}",xlabel="Native seconds from first finite stage reading",ylabel="P-TPT (kPa)")
        if ax.lines:ax.legend(fontsize=7)
        ax.grid(alpha=.15)
    fig.suptitle("Stage overlays on a relative clock · first available finite snippet per stage")
    finish(fig,"stage_overlays")

if __name__=="__main__":
    examples();summaries();resolution();stage_overlay()

