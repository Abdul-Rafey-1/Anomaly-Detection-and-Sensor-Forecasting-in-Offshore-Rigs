"""Small derived coverage summaries without changing any scores."""
import shutil
import pandas as pd
from experiments.stage_8f.inputs import DATA
from .eligibility import T,OUT
from .features import assemble
def run():
    original=pd.read_csv(T/"calibration_coverage.csv")
    if "method" in original:
        shutil.copyfile(T/"calibration_coverage.csv",T/"calibration_metric_coverage.csv")
    cal=pd.read_csv(T/"calibration_periods.csv")
    meta=pd.read_parquet(OUT/"detector_scores.parquet",columns=["well","phase","instance","target"])
    extra=meta[meta.phase=="evaluation"].groupby("well").agg(
        evaluation_origins=("instance","size"),evaluated_recordings=("instance","nunique"))
    cal.merge(extra,on="well",how="left").to_csv(T/"calibration_coverage.csv",index=False)
    d=pd.read_parquet(OUT/"training_features.parquet")
    rows=[]
    for well,g in d.groupby("well"):
        for method in ["RF-A","RF-B"]:
            _,valid,_=assemble(g,[well],method)
            rows.append(g.loc[valid,["instance","well","folder","target","normal_seconds"]].assign(method=method))
    a=pd.concat(rows)
    s=a.groupby(["method","folder"]).agg(origins=("target","size"),positive_origins=("target","sum"),
        wells=("well","nunique"),normal_seconds=("normal_seconds","sum"))
    s["events"]=a[a.target==1].groupby(["method","folder"]).instance.nunique()
    s["events"]=s.events.fillna(0)
    s.reset_index().to_csv(T/"initialization_coverage.csv",index=False)
if __name__=="__main__":run()

