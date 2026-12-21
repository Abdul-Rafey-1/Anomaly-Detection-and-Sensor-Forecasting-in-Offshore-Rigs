"""Stage 9D figures and descriptive sensor and adaptation summaries."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import precision_recall_curve, roc_curve
from statsmodels.tsa.stattools import acf

from .eligibility import FIGS,TABLES,save
from .forecast_residual_detectors import OUT,METHODS,S5,paths,module_a
from .anomaly_evaluation import CORE, configured_alarm, well_frames

DEST=FIGS/"9d"
TIMELINE_COLORS={0:"#dcefe3",1:"#ffe2af",2:"#ffc8c7",3:"#e7e7e7"}
COLORS=["#24578b","#d08325","#227765","#985782","#4b5967","#b24842"]


def table(name):
    return pd.read_csv(TABLES/(name+".csv"))


def finish(fig,name):
    DEST.mkdir(parents=True,exist_ok=True)
    fig.savefig(DEST/(name+".png"),dpi=170,bbox_inches="tight")
    plt.close(fig)


def units(sensor):
    return "°C" if sensor=="T-TPT" else "Pa"


def diagnostics():
    examples=json.loads((OUT/"normal_examples.json").read_text())
    shapes=table("residual_series_correlations")
    station=table("residual_stationarity")
    fig,ax=plt.subplots(5,5,figsize=(18,15),layout="constrained")
    for i,s in enumerate(S5):
        r=next(x for x in examples if x["sensor"]==s)
        x=np.asarray(r["values"])
        t=pd.date_range(r["start"],periods=len(x),freq="s")
        ax[i,0].plot(t,x,lw=.9,color=COLORS[0])
        ax[i,0].set_title(s+" | "+r["well"])
        ax[i,0].set_ylabel(units(s))
        ax[i,1].plot(t[1:],np.diff(x),lw=.8,color=COLORS[1])
        ax[i,1].set_title("First difference")
        ax[i,1].set_ylabel(units(s)+" per step")
        rows=shapes[(shapes.sensor==s)&(shapes.well==r["well"])]
        for form,c in zip(["level","difference"],COLORS):
            v=rows[rows.form==form]
            for j,k in [(2,"acf"),(3,"pacf")]:
                ax[i,j].plot(v.lag,v[k],label=form,color=c)
                ax[i,j].set_title(k.upper())
                ax[i,j].set_xlabel("Lag (s)")
        v=station[(station.sensor==s)&(station.well==r["well"])]
        ax[i,4].axis("off")
        summary=[f"{row.form.capitalize()}\nADF p = {row.adf_p:.3g}   KPSS p = {row.kpss_p:.3g}"
                 for row in v.itertuples()]
        ax[i,4].text(.04,.5,"\n\n".join(summary),va="center",transform=ax[i,4].transAxes)
        for a in ax[i,:2]:
            a.tick_params(axis="x",rotation=20)
        ax[i,3].legend(fontsize=8)
    fig.suptitle("Native normal-operation stationarity and dependence",fontsize=18)
    finish(fig,"native_diagnostics")


def forecasts():
    bank=json.loads((OUT/"forecasters.json").read_text())
    records=json.loads((OUT/"normal_examples.json").read_text())
    fig,axes=plt.subplots(5,4,figsize=(19,16),layout="constrained")
    for i,s in enumerate(S5):
        r=next(x for x in records if x["sensor"]==s)
        x=np.asarray(r["values"])
        t=pd.date_range(r["start"],periods=len(x),freq="s")
        m=bank["models"][bank["folds"][r["well"]]]["sensors"][s]
        ax=axes[i]
        origin=800
        a,b=origin-60,origin+31
        ax[0].plot(t[a:origin+1],x[a:origin+1],color=COLORS[0],label="History")
        ax[0].plot(t[origin:b],x[origin:b],"k:",label="Actual")
        ax[0].axvline(t[origin],color="#555",ls="--",lw=.8)
        ax[1].plot(t[700:1000],x[700:1000],"k:",label="Actual")
        for label,c,ls in zip(["Naive","SES","Holt",m["arima"]],COLORS,["--","-.",":","-"]):
            params=m["methods"][label]["params"]
            route=module_a.forecast_path(x[:origin+1],"ARIMA" if label.startswith("ARIMA") else label,params,30)
            ax[0].plot(t[origin:b],np.r_[x[origin],route],label=label,c=c,ls=ls)
            p=paths(x,label,params,[1])[1]
            ax[1].plot(t[700:1000],p[700:1000],label=label,c=c,alpha=.78,lw=.9,ls=ls)
            residual=x[700:1000]-p[700:1000]
            ax[2].plot(t[700:1000],residual,c=c,lw=.8,alpha=.76,ls=ls)
            if np.ptp(residual)>0:
                ax[3].plot(np.arange(1,21),acf(residual,nlags=20,fft=True)[1:],c=c,ls=ls)
        for a,title in zip(ax,["Forecast trajectory","One-step predictions","One-step residuals","Residual ACF"]):
            a.set_title(s+" | "+title)
        for a in ax[:3]:
            a.tick_params(axis="x",rotation=20)
            a.set_ylabel(units(s))
        ax[3].set_xlabel("Lag (s)")
        if i==0:
            ax[0].legend(fontsize=7,ncols=2)
    finish(fig,"forecast_paths_and_errors")


def evaluation_figures(primary):
    m=table("forecast_residual_metrics").query("split=='validation'").set_index("method")
    show=[*CORE,"missingness","constant","no_alert","Naive_local","ARIMA_local"]
    p=m.loc[show]
    fig,ax=plt.subplots(2,2,figsize=(14,9),layout="constrained")
    x=np.arange(len(p))
    for a,col,label in [(ax[0,0],"ap","Average precision"),(ax[0,1],"coverage_adjusted_recall","Detected / all events"),
                        (ax[1,0],"false_per_hour","False episodes / normal hour"),(ax[1,1],"normal_flag_fraction","Fraction of normal seconds flagged")]:
        a.bar(x,p[col],color=[COLORS[2] if k==primary else COLORS[0] for k in p.index])
        a.set_xticks(x,p.index,rotation=60,ha="right",fontsize=8)
        a.set_ylabel(label)
        a.grid(axis="y",alpha=.2)
    ax[0,0].plot(x,p.prevalence,"k.",label="Prevalence")
    ax[0,0].legend()
    ax[1,0].axhline(.25,c="k",ls="--")
    ax[1,1].axhline(.01,c="k",ls="--")
    fig.suptitle("Frozen methods on validation wells")
    finish(fig,"validation_comparison")

    names=list(dict.fromkeys([primary,"Naive_rmse","SES_rmse","Holt_rmse","ARIMA_rmse","missingness"]))
    curves=list(well_frames("validation",["stage",*names]))
    q=pd.concat([d for _,d in curves],ignore_index=True)
    fig,ax=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    for name,c in zip(names,COLORS):
        mask=q[name].notna()&q.stage.ne(3)
        y=q.loc[mask,"stage"].ne(0)
        z=q.loc[mask,name]
        precision,recall,_=precision_recall_curve(y,z)
        fp,tp,_=roc_curve(y,z)
        stride=max(1,len(precision)//4000)
        ax[0].plot(recall[::stride],precision[::stride],label=name,color=c)
        stride=max(1,len(tp)//4000)
        ax[1].plot(fp[::stride],tp[::stride],label=name,color=c)
    ax[0].axhline(m.loc[primary,"prevalence"],c="k",ls=":",label="Primary prevalence")
    ax[0].set(xlabel="Recall",ylabel="Precision",title="Precision–recall")
    ax[1].plot([0,1],[0,1],"k:")
    ax[1].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC")
    ax[0].legend(fontsize=8)
    r=m.loc[primary]
    matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
    ax[2].imshow(np.log10(matrix+1),cmap="Blues",vmin=0)
    for (i,j),n in np.ndenumerate(matrix):
        ax[2].text(j,i,f"{n:,}",ha="center",va="center",
                   color="white" if n>matrix.max()/40 else "#101010")
    ax[2].set(xticks=[0,1],yticks=[0,1],xticklabels=["Normal","Alert"],
              yticklabels=["Normal","Abnormal"],xlabel="Prediction",ylabel="Actual",
              title=primary+" confusion matrix")
    finish(fig,"ranking_and_confusion")

    cls=table("residual_detector_class_performance").query("split=='validation' and method==@primary and folder>0")
    well=table("residual_detector_well_performance").query("split=='validation' and method==@primary")
    sweep=table("residual_detector_budget_sweep")
    events=table("residual_detector_event_evaluation").query("method==@primary")
    fig,ax=plt.subplots(2,3,figsize=(16,8),layout="constrained")
    ax[0,0].bar(cls.folder,cls.coverage_adjusted_recall,color=COLORS[0])
    ax[0,0].set(xlabel="Fault class",ylabel="Detected / all",title="Validation detection by class")
    ax[0,1].bar(well.well.str[-5:],well.false_per_hour,color=COLORS[1])
    ax[0,1].axhline(.25,c="k",ls="--",lw=.8)
    ax[0,1].set(xlabel="Well suffix",ylabel="False episodes / hour",title="Validation false alarms by well")
    eligible=p.loc[[primary,"Naive_local","ARIMA_local"],"monitored_events"]
    ax[0,2].bar(eligible.index,eligible,color=COLORS[2])
    ax[0,2].set(ylabel="Monitored events",title="Global and local reference coverage")
    ax[0,2].tick_params(axis="x",rotation=35)
    for split,c in zip(["train","validation"],COLORS):
        delay=events.loc[events.split==split,"delay_seconds"].dropna()
        if len(delay):
            ax[1,0].hist(np.log10(delay+1),bins=12,alpha=.58,color=c,label=split)
    ax[1,0].set(xlabel="log10(delay in seconds + 1)",ylabel="Events",title="Observable onset delays")
    if ax[1,0].has_data():
        ax[1,0].legend()
    for name,c in zip(list(dict.fromkeys([primary,"Naive_rmse","Holt_rmse","ARIMA_rmse"])),COLORS):
        z=sweep.query("split=='validation' and method==@name").sort_values("false_per_hour")
        ax[1,1].plot(z.false_per_hour,z.event_recall,"o-",label=name,c=c,ms=4)
        ax[1,2].plot(z.false_per_hour,z.normal_flag_fraction,"o-",label=name,c=c,ms=4)
    ax[1,1].set(xlabel="Achieved false episodes / hour",ylabel="Detected / monitored",title="Frozen quantile trade-off")
    ax[1,2].set(xlabel="Achieved false episodes / hour",ylabel="Fraction of normal seconds flagged",title="Alert burden")
    ax[1,2].axhline(.01,c="k",ls="--")
    ax[1,1].legend(fontsize=7)
    finish(fig,"coverage_delay_and_tradeoffs")


def intervals(ax,frame):
    y=frame.stage.to_numpy()
    start=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1]
    for a,b in zip(start,np.r_[start[1:],len(y)]):
        ax.axvspan(frame.timestamp.iloc[a],frame.timestamp.iloc[b-1]+pd.Timedelta(seconds=1),
                   color=TIMELINE_COLORS[y[a]],alpha=.65,lw=0)


def timelines(primary,setting):
    selected=[]
    events=table("residual_detector_event_evaluation").query("split=='validation' and method==@primary")
    for name,flag in [("Detected abnormality",True),("Missed abnormality",False)]:
        rows=events[events.monitored&events.detected.eq(flag)].sort_values(["folder","instance"])
        if len(rows):
            r=rows.iloc[0]
            selected.append((name,r.well,r.instance,r.onset,r.onset_status))
    for file in sorted((OUT/"validation").glob("*_primary_predictions.parquet")):
        frame=pd.read_parquet(file)
        false=frame[frame.alarm_start&frame.stage.eq(0)]
        if len(false):
            row=false.iloc[0]
            selected.append(("False alarm",file.name.split("_")[0],row.instance,row.timestamp,"normal"))
            break
    if not selected:
        return
    fig,axes=plt.subplots(len(selected),3,figsize=(17,3.7*len(selected)),squeeze=False,layout="constrained")
    for ax,(title,well,instance,onset,status) in zip(axes,selected):
        f=OUT/"validation"/(well+"_primary_predictions.parquet")
        z=pd.read_parquet(f,filters=[("instance","==",instance)])
        hit=z.active&(z.stage!=0) if title.startswith("Detected") else z.alarm_start&z.stage.eq(0)
        center=z.timestamp[hit].iloc[0] if hit.any() else pd.Timestamp(onset)
        if pd.isna(center):
            center=z.timestamp[z.eligible&z.stage.isin([1,2])].iloc[0]
        z=z[z.timestamp.between(center-pd.Timedelta(seconds=300),center+pd.Timedelta(seconds=420))]
        raw=pd.read_parquet(OUT/"validation"/(well+"_forecasts.parquet"),
                            filters=[("instance","==",instance),("timestamp",">=",z.timestamp.iloc[0]),
                                     ("timestamp","<=",z.timestamp.iloc[-1])],
                            columns=["timestamp",*["actual_"+s for s in S5]])
        sensor=next((s for s in S5 if raw["actual_"+s].notna().any()),S5[0])
        ax[0].plot(raw.timestamp,raw["actual_"+sensor],color=COLORS[0])
        ax[0].set_ylabel(units(sensor))
        ax[0].set_title(f"{title} | {well} | {sensor}")
        ax[1].plot(z.timestamp,z.score,color=COLORS[0])
        if setting["threshold"] is not None:
            ax[1].axhline(setting["threshold"],color=COLORS[4],ls="--",label="Frozen threshold")
            ax[1].legend(fontsize=8)
        ax[1].set_title(primary+" score")
        ax[2].step(z.timestamp,z.active.astype(int),where="post",color=COLORS[2],label="Active")
        ax[2].scatter(z.timestamp[z.alarm_start],np.ones(z.alarm_start.sum()),marker="v",
                      color=COLORS[5],label="Episode start")
        ax[2].set(yticks=[0,1],title="Persisted alarm state")
        ax[2].legend(fontsize=8)
        for a in ax:
            intervals(a,z)
            if status=="observable" and z.timestamp.min()<=pd.Timestamp(onset)<=z.timestamp.max():
                a.axvline(pd.Timestamp(onset),color="black",ls=":",lw=1.2)
            a.tick_params(axis="x",rotation=20)
    fig.suptitle("Validation timelines | normal green, transient amber, developed rose, unknown gray")
    finish(fig,"anomaly_timelines")


def residual_stage_summary():
    """Equal-recording summaries of consecutive labelled stages and sensor support."""
    rows=[]
    columns=["instance","stage","reset","Naive_rmse","Holt_rmse","ARIMA_rmse",
             "Naive_rmse_sensor","Holt_rmse_sensor","ARIMA_rmse_sensor"]
    settings=json.loads((OUT/"selected_detector.json").read_text())["settings"]
    for split in ["train","validation"]:
        for well,frame in well_frames(split,columns):
            for method in ["Naive","Holt","ARIMA"]:
                key=method+"_rmse"
                frame[key+"_alarm"]=configured_alarm(frame,key,settings[key])[0]
            for instance,g in frame.groupby("instance",observed=True,sort=False):
                folder=int(instance.split("/")[0])
                initial=g.stage.iloc[:60]
                initial_stage="normal" if initial.eq(0).all() else "abnormal" if initial.isin([1,2]).all() else "mixed"
                for stage,h in g[g.stage.ne(3)].groupby("stage"):
                    for method in ["Naive","Holt","ARIMA"]:
                        key=method+"_rmse"
                        q=h[h[key].notna()]
                        if not len(q):
                            continue
                        # Use strictly separated first and last blocks when duration permits.
                        first=q[key].iloc[:300].median() if len(q)>=600 else np.nan
                        last=q[key].iloc[-300:].median() if len(q)>=600 else np.nan
                        winner=key+"_sensor"
                        support=q[winner].value_counts().to_dict()
                        alerted=q.loc[q[key+"_alarm"],winner].value_counts().to_dict()
                        rows.append(dict(split=split,well=well,instance=instance,folder=folder,stage=stage,
                            warmup_label_stage=initial_stage,method=method,n=len(q),median=q[key].median(),
                            first_300_median=first,last_300_median=last,
                            **{"alert_"+s:int(alerted.get(j,0)) for j,s in enumerate(S5)},
                            **{s:int(support.get(j,0)) for j,s in enumerate(S5)}))
    save("residual_stage_sensor_summary",rows)
    frame=pd.DataFrame(rows)
    fig,ax=plt.subplots(1,3,figsize=(13,4.5),layout="constrained",sharey=True)
    for a,method in zip(ax,["Naive","Holt","ARIMA"]):
        z=frame.query("method==@method and split=='validation'")
        a.boxplot([np.log10(1+z.loc[z.stage.eq(k),"median"].dropna()) for k in [0,1,2]],tick_labels=["Normal","Transient","Developed"],
                  showfliers=False)
        a.set_title(method+" | validation")
        a.tick_params(axis="x",rotation=20)
        a.grid(axis="y",alpha=.2)
    ax[0].set_ylabel("log10(median standardized residual RMSE + 1)")
    finish(fig,"stage_residual_distributions")


def run():
    settings=json.loads((OUT/"selected_detector.json").read_text())
    method=settings["primary"]
    diagnostics()
    forecasts()
    evaluation_figures(method)
    timelines(method,settings["settings"][method])
    residual_stage_summary()
    print("Wrote",len(list(DEST.glob("*.png"))),"Stage 9D figures",flush=True)


if __name__=="__main__":
    run()

