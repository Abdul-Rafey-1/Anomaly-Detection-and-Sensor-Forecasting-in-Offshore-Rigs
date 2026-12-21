"""Independent checks for calibration, episodes, causality and prior preservation."""
import json
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import HERE,ROOT,digest,MANIFEST,table
from .statistical_baselines import OUT,phase,summary
from .calibration import threshold
from .alarm_evaluation import alarms,metrics
from .normalization import inputs
def verify():
    b,g=inputs()
    f=b[b.instance==b.instance.iloc[0]].iloc[:170]
    gg=g[g.instance==f.instance.iloc[0]].iloc[:70]
    if len(gg):
        a=phase(f,gg,[])
        end=gg.origin.iloc[35]
        changed=f.copy();changed.loc[changed.origin>end,["P-TPT","T-TPT"]]*=7
        for other in [changed,f[f.origin<=end]]:
            x=phase(other,gg[gg.origin<=end],[])
            np.testing.assert_allclose(a.loc[x.index],x,equal_nan=True)
    d=pd.DataFrame(dict(instance=["a"]*8,well=["w"]*8,folder=[7]*8,
        origin=pd.date_range("2020",periods=8,freq="min"),target=[0,0,0,1,1,1,1,1],
        normal_seconds=[60,60,60,0,0,0,0,0],onset=pd.Timestamp("2020-01-01 00:08")))
    score=np.array([2,2,2,2,2,0,2,2.])
    flag,start=alarms(d,score,1,1,1)
    assert start.tolist()==[True,False,False,False,False,False,True,False]
    result,e=metrics(d,score,flag,start,1)
    assert e[0]["lead_s"]==120 and result["false_episodes"]==1
    f,s=alarms(d,score,1,2,3)
    assert not f[:2].any()
    for k,n in [(1,1),(2,3),(3,5)]:
        for values in [score,np.where(np.arange(8)==3,np.nan,score)]:
            actual=alarms(d,values,1,k,n)
            history=[];flags=[];starts=[];active=False
            for value in values:
                if not np.isfinite(value):history=[];active=False
                history=(history+[np.isfinite(value) and value>=1])[-n:]
                alert=len(history)==n and sum(history)>=k and np.isfinite(value)
                starts.append(alert and not active);flags.append(alert);active=alert
                if not np.isfinite(value):history=[]
            np.testing.assert_equal(actual[0],flags)
            np.testing.assert_equal(actual[1],starts)
    cal=d.iloc[:3].copy()
    t=threshold(cal,score[:3],.25,1,1)
    assert t["threshold"]>2 and t["episodes"]==0
    p=pd.read_parquet(OUT/"predictions.parquet")
    periods=table("calibration_periods").query("status=='ok'").set_index("well")
    for well,q in p.groupby("well"):
        start=pd.Timestamp(periods.loc[well,"restart"])
        assert (q.origin>=start+pd.Timedelta(minutes=90)).all()
    roster=pd.read_csv(MANIFEST)
    assert set(p.well).isdisjoint(roster.query("split=='test'").well)
    assert not p.duplicated(["well","instance","origin","method","budget"]).any()
    cuts=table("per_well_thresholds")
    assert (cuts.flag_fraction<=.0100000001).all()
    assert (cuts.episodes/cuts.calibration_hours<=cuts.budget+1e-10).all()
    for method,q in p[p.budget.eq(.25)].groupby("method"):
        r,_=metrics(q,q.score.to_numpy(),q.flag.to_numpy(),q.start.to_numpy(),58)
        old=table("statistical_baseline_metrics").set_index("method").loc[method]
        for key in ["hits","events","false_per_hour","ap","normal_hours"]:
            np.testing.assert_allclose(r[key],old[key],rtol=1e-9,equal_nan=True)
    archive=HERE/"archive_8fc"
    doc=json.loads((archive/"reproducibility_manifest.json").read_text())
    for name,h in doc["sha256"].items():
        f=ROOT/name
        if f in [HERE/"config.yaml",ROOT/"docs/PROJECT_STATUS.md"]:f=archive/f.name
        assert digest(f)==h,name
    print("Passed replay, calibration separation, episode matching, metric recomputation, reserved exclusion and prior C hashes")
if __name__=="__main__":verify()

