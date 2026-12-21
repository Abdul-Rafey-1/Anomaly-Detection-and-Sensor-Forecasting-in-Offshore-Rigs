"""Descriptive checks on the first varying 180-minute class-0 run per original training well."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf
from src.series_diagnostics import stationarity, seasonality
from experiments.stage_8f.inputs import FIGS, SENSORS, save
from .normalization import inputs, MIN

UNITS = {s:("°C" if s=="T-TPT" else "Pa") for s in SENSORS}


def runs(frame, sensor):
    """Split one file at every missing sensor bin or missing minute."""
    assert frame.instance.nunique()==1
    keep = frame[sensor].notna()
    cut = frame.origin.diff().ne(MIN) | ~keep
    for _,g in frame[keep].groupby(cut.cumsum()[keep],sort=False):
        yield g


def finish(fig, name, title):
    fig.suptitle(title,weight="bold",fontsize=15,color="#203857")
    fig.savefig(FIGS/("fc_"+name+".png"),dpi=160,bbox_inches="tight")
    plt.close(fig)


def run():
    bins,_ = inputs()
    normal = bins[bins.folder.eq(0)&bins.original_split.eq("train")]
    rows, examples = [], {}
    for s in SENSORS:
        used = set()
        for name,f in normal.groupby("instance",sort=False):
            well = f.well.iloc[0]
            if well in used:
                continue
            for g in runs(f,s):
                x = g[s].to_numpy()[:180]
                if len(x)<180 or np.unique(x).size<10 or np.unique(np.diff(x)).size<5:
                    continue
                used.add(well)
                examples.setdefault(s,(well,g.origin.iloc[0],x))
                seasonal = seasonality(x)
                for d,z in enumerate([x,np.diff(x)]):
                    a = acf(z,nlags=20)
                    p = pacf(z,nlags=20,method="ywm")
                    result = stationarity(z)
                    state = ("stationary support" if result["level_supported"] else
                             "nonstationary support" if result["adf_p"]>=.05 and result["kpss_p"]<.05
                             else "inconclusive")
                    rows.append(dict(sensor=s,well=well,instance=name,start=g.origin.iloc[0],
                        difference=d,n=len(z),slope_per_min=np.polyfit(np.arange(len(z)),z,1)[0],
                        acf1=a[1],acf2=a[2],pacf1=p[1],pacf2=p[2],**result,interpretation=state,
                        level_peak_min=seasonal["period_s"],level_repeat=seasonal["local_candidate"]))
                break
    result = pd.DataFrame(rows)
    save("stationarity_diagnostics",result)
    print(result.groupby(["sensor","difference"]).agg(n=("well","size"),support=("level_supported","sum"),
        acf1=("acf1","median"),pacf2=("pacf2","median"),seasonal=("level_repeat","sum")).round(3))
    print(result.groupby(["difference","interpretation"]).size())
    for mode in ["levels","dependence"]:
        fig,ax=plt.subplots(5,2,figsize=(12,11),layout="constrained")
        for i,(s,(well,start,x)) in enumerate(examples.items()):
            for j,z in enumerate([x,np.diff(x)]):
                a = ax[i,j]
                if mode=="levels":
                    a.plot(np.arange(j,180),z,color=["#235989","#b54d18"][j])
                    a.set_ylabel(s+" ("+UNITS[s]+")")
                    a.set_title(f"{well}   {start:%Y-%m-%d %H:%M}",fontsize=9)
                    if i==4:
                        a.set_xlabel("Elapsed minutes")
                else:
                    lag=np.arange(1,21)
                    a.bar(lag-.19,acf(z,nlags=20)[1:],.38,label="ACF",color="#235989")
                    a.bar(lag+.19,pacf(z,nlags=20,method="ywm")[1:],.38,label="PACF",color="#b54d18")
                    a.axhspan(-1.96/np.sqrt(len(z)),1.96/np.sqrt(len(z)),color="gray",alpha=.15)
                    a.set_ylabel(s)
                    a.set_ylim(-1.05,1.05)
                    if i==0:
                        a.legend(ncols=2)
                    if i==4:
                        a.set_xlabel("Lag (minutes)")
                a.grid(alpha=.15)
        finish(fig,mode,("Class 0 minute means" if mode=="levels" else "Normal dependence")+
               "    |    Original (left) and first differences (right)")


if __name__=="__main__":
    run()

