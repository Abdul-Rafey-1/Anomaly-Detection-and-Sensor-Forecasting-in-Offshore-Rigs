"""Independent frozen-data, native time arithmetic and weighted-bootstrap checks."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from experiments.stage_8f.inputs import ROOT,HERE,DATA,TABLES,MANIFEST,FILES,digest
from .final_evaluation import read_predictions,assess,common,OUT
from .cluster_bootstrap import draws,evaluate,METRICS

def verify():
    p=read_predictions()
    roster=pd.read_csv(TABLES/"stage8f_outer_folds.csv");wells=roster.well.tolist()
    reserved=pd.read_csv(MANIFEST).query("split=='test'").well
    assert len(wells)==28 and len(set(wells))==28 and set(p.well)<=set(wells)
    assert set(p.well).isdisjoint(reserved)
    assert not p.duplicated(["method","well","origin"]).any()
    assert p.normal_seconds.between(0,60).all()
    assert p.loc[p.target==1,"normal_seconds"].eq(0).all()
    native=FILES.set_index("instance").onset_time
    mask=p.onset.notna()
    assert (p.loc[mask,"onset"].to_numpy()==native.reindex(p.loc[mask,"instance"]).to_numpy()).all()
    lead=(p.onset-p.origin).dt.total_seconds()
    assert (p.loc[mask,"origin"]<p.loc[mask,"onset"]).all()
    assert np.array_equal(lead.le(900),p.target.eq(1))
    # Exact shared targets and exposure; restricting never changes original episode starts.
    shared=common(p)
    q=p.set_index(["instance","origin"]).loc[shared].reset_index()
    assert q.groupby(["instance","origin"]).target.nunique().eq(1).all()
    assert q.groupby(["instance","origin"]).normal_seconds.nunique().eq(1).all()
    refs=pd.concat([pd.read_csv(TABLES/"statistical_baseline_metrics.csv"),
                    pd.read_csv(TABLES/"random_forest_metrics.csv")]).set_index("method")
    for method,g in p.groupby("method"):
        r,e=assess(g)
        for key in ["ap","prevalence","event_recall","false_per_hour","normal_flag_fraction","median_lead_s"]:
            np.testing.assert_allclose(r[key],refs.loc[method,key],rtol=1e-9,equal_nan=True)
        hits=e[e.hit]
        for row in hits.itertuples():
            t=g[(g.instance==row.instance)&g.start&g.target.eq(1)].origin.min()
            expected=(native[row.instance]-t).total_seconds()
            assert expected==row.lead_s and 0<expected<=900
    c=np.load(OUT/"well_multiplicities.npy")
    np.testing.assert_equal(c,draws(wells))
    assert c.shape==(2000,28) and (c.sum(1)==28).all()
    population=FILES[FILES.onset_time.notna()]
    eligible=population.groupby("well").size().reindex(wells,fill_value=0).to_numpy()
    for method in ["RF-B","Zup","Constant"]:
        f=q[q.method==method].copy();point,e=assess(f)
        identity=evaluate(f,e,wells,eligible,np.ones((1,28),int))
        for metric in METRICS:np.testing.assert_allclose(identity[metric][0],point[metric],rtol=1e-10,equal_nan=True)
        stored=pd.read_parquet(OUT/f"shared_{method}_bootstrap.parquet")
        lookup={w:i for i,w in enumerate(wells)}
        ids=f.well.map(lookup).to_numpy()
        for replicate in [0,1,2]:
            weight=c[replicate,ids]
            ap=average_precision_score(f.target,f.score,sample_weight=weight) if (f.target*weight).sum()>0 else np.nan
            np.testing.assert_allclose(ap,stored.ap[replicate],rtol=1e-10,equal_nan=True)
    pairs=pd.read_csv(TABLES/"paired_model_comparisons.csv")
    for row in pairs.itertuples():
        a=pd.read_parquet(OUT/f"shared_{row.method_a}_bootstrap.parquet")[row.metric]
        b=pd.read_parquet(OUT/f"shared_{row.method_b}_bootstrap.parquet")[row.metric]
        delta=(a-b).dropna()
        assert row.defined_replicates==len(delta)
        if len(delta):np.testing.assert_allclose([row.lower95,row.upper95],delta.quantile([.025,.975]),rtol=1e-9,atol=1e-12)
    cal=pd.read_csv(TABLES/"calibration_periods.csv",parse_dates=["restart"]).set_index("well")
    for w,g in p.groupby("well"):assert (g.origin>=cal.loc[w,"restart"]+pd.Timedelta(minutes=90)).all()
    old=json.loads((HERE/"archive_8fe/reproducibility_manifest.json").read_text())
    for name,h in old["sha256"].items():
        path=ROOT/name
        if path==ROOT/"docs/PROJECT_STATUS.md":path=HERE/"archive_8fe"/path.name
        assert digest(path)==h,name
    print("Verified frozen metrics, exact leads, shared exposure, 2000 whole-well draws, paired alignment, calibration separation, reserved exclusion and prior hashes")
if __name__=="__main__":verify()

