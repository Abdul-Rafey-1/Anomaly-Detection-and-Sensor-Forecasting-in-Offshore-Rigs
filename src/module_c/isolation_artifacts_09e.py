"""Stage 9E verification, figures and executed notebook."""
import importlib.metadata
import shutil
import joblib

import matplotlib.pyplot as plt
import nbformat as nb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .eligibility import population
from .isolation_forest_09e import (ROOT, PHASE9, DATA, TABLES, FIGURES, DESIGNS, SEED, S5, FEATURES, digest,
                                    balanced_positions, design_inputs, model_path, read_json, registry,
                                    table, train_model, transform, write_json)
from .isolation_evaluation_09e import load_ledger, threshold, well_ids
from .refinement_09f import bank, records
from .verify_09b import synthetic
from .anomaly_evaluation import counts, metrics, ranking


def verify():
    synthetic()
    frozen = read_json("frozen")
    assert read_json("validation_receipt")["frozen_sha256"] == digest(TABLES/"frozen.json")
    fold = bank()["folds"]
    for row in pd.read_csv(TABLES/"fit_cost.csv").itertuples():
        fitted = set(row.fit_wells.split("|"))
        assert fitted <= set(well_ids("train"))
        assert not any(fold[w] == row.fold for w in fitted)
    for method, fingerprint in frozen["models"].items():
        assert digest(model_path(method, "final")) == fingerprint
    reserved = set(population().query("split=='test'").well)
    assert len(reserved) == 6 and not (DATA/"test").exists()
    for split, count in [("train",20_097_648),("validation",3_701_349)]:
        files = list((DATA/split).glob("*_60.parquet"))
        assert {p.name.removesuffix("_60.parquet") for p in files} == set(well_ids(split))
        assert set(well_ids(split)).isdisjoint(reserved)
        assert sum(pq.ParquetFile(p).metadata.num_rows for p in files) == count
    for method, setting in frozen["settings"].items():
        if setting["quantile"] is not None:
            normal = []
            for well in well_ids("train"):
                d = load_ledger("train", well, [method])
                normal.append(d.loc[d.normal_fit & d[method].notna(), method].to_numpy())
            assert setting["threshold"] == np.quantile(np.concatenate(normal),setting["quantile"],method="higher")
    name=frozen["primary"]
    archived=joblib.load(model_path(name,"final"))
    design=DESIGNS[name]
    sample=pq.read_table(FEATURES/f"normal_candidates_{design[0]}s.parquet").to_pandas()
    sample=sample[sample.well.isin(archived["fit_wells"])]
    assert sample.normal_fit.all() and sample.target.eq(0).all()
    x,eligible,columns=design_inputs(sample,design,registry())
    assert columns==archived["columns"]
    repeated,m,s=train_model(x[balanced_positions(sample,eligible)],design)
    probe=x[eligible][:1000]
    np.testing.assert_array_equal(m,archived["median"])
    np.testing.assert_array_equal(s,archived["scale"])
    np.testing.assert_array_equal(repeated.score_samples(transform(probe,m,s)),archived["model"].score_samples(transform(probe,m,s)))
    y=np.array([0,0,1,2,0,1,3])
    z=np.array([0.,.8,.5,.9,.1,.8,1.])
    active,starts=threshold(z,dict(threshold=.6,k=1,n=1),np.r_[True,np.zeros(6,bool)])
    point=metrics(counts(y,np.ones(len(y),bool),active,starts))
    assert (point["tn"],point["fp"],point["fn"],point["tp"],point["false_episodes"])==(2,1,1,2,1)
    result=ranking(z[:-1],y[:-1]!=0)
    np.testing.assert_allclose([result["ap"],result["roc_auc"]],
                              [average_precision_score(y[:-1]!=0,z[:-1]),roc_auc_score(y[:-1]!=0,z[:-1])])
    for _,g in pd.read_csv(TABLES/"shared_performance.csv").groupby("comparator"):
        assert g[["normal_hours","abnormal_hours","monitored_events"]].nunique().eq(1).all()
    ev = pd.read_csv(TABLES/"event_evaluation.csv")
    assert not ev.duplicated(["method","instance"]).any()
    assert ev.loc[ev.onset_status.ne("observable"),"delay_seconds"].isna().all()
    assert (ev.groupby("method").size() == 95).all()
    validation=pd.read_csv(TABLES/"performance.csv").query("split=='validation'").set_index("method")
    fields=["ap","roc_auc","tp","fp","tn","fn","detected_events","false_episodes"]
    for label,path,method in [("9D","forecast_residual_metrics.csv","Naive_instant"),("9F","9f/metrics.csv","floor_max")]:
        old=pd.read_csv(PHASE9/path).query("split=='validation' and method==@method").iloc[0]
        np.testing.assert_allclose(validation.loc[label,fields].to_numpy(dtype=float),old[fields].to_numpy(dtype=float))
    c_performance=PHASE9/"9c/performance.csv"
    if c_performance.exists():
        old_c=pd.read_csv(c_performance).query("split=='validation'").set_index("method")
        for label in validation.index[validation.index.str.startswith("9C_")]:
            np.testing.assert_allclose(validation.loc[label,fields].to_numpy(dtype=float),old_c.loc[label[3:],fields].to_numpy(dtype=float))
    table("verification", [dict(status="PASS", check=c) for c in [
        "Feature timing, future perturbation and truncated replay","Training-only preprocessing and held-out wells",
        "Frozen threshold reconstruction","Native owned exposure and matched populations","Event counts, censored delay and metric calculations",
        "Seeded model reproducibility","Reproduced frozen 9D and 9F metrics","Six reserved wells sealed"]])


def save(fig, name):
    FIGURES.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIGURES/(name+".png"),dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plots():
    plt.style.use("seaborn-v0_8-whitegrid")
    frozen = read_json("frozen")
    primary = frozen["primary"]
    val = pd.read_csv(TABLES/"performance.csv").query("split=='validation'").set_index("method")
    fig,ax = plt.subplots(1,3,figsize=(13,5),layout="constrained")
    ax[0].barh(val.index,val.ap,color="#20698d")
    ax[0].scatter(val.prevalence,val.index,color="#c95d37",label="Prevalence")
    ax[0].legend()
    ax[0].set_xlabel("Average precision")
    ax[1].barh(val.index,val.coverage_adjusted_recall,color="#377e71")
    ax[1].set_xlabel("Detected / all events")
    ax[2].barh(val.index,val.false_per_hour,color="#b75841")
    ax[2].axvline(.25,color="black",ls="--")
    ax[2].set(xlabel="False episodes per normal hour",xscale="symlog")
    for axis in ax[1:]: axis.tick_params(labelleft=False)
    save(fig,"frozen_comparison")

    fig,ax = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    archived_charts=[n for n in ["9C_robust_z","9C_rolling_sd"] if n in val.index]
    for name in dict.fromkeys([primary,"base","9D","9F",*archived_charts]):
        scores, target = [], []
        for well in well_ids("validation"):
            d = load_ledger("validation",well,list(dict.fromkeys(["base",name])))
            eligible = d.target.ge(0) & d[name].notna()
            scores.append(d.loc[eligible,name].to_numpy())
            target.append(d.loc[eligible,"target"].to_numpy())
        x,y = np.concatenate(scores),np.concatenate(target)
        p,r,_ = precision_recall_curve(y,x)
        show = np.linspace(0,len(p)-1,min(1200,len(p)),dtype=int)
        line, = ax[0].plot(r[show],p[show],label=name)
        if name == primary: ax[0].axhline(y.mean(),color=line.get_color(),ls=":",label="Forest prevalence")
        f,t,_ = roc_curve(y,x)
        ax[1].plot(f,t,label=name)
    ax[0].legend(fontsize=8)
    ax[0].set(xlabel="Recall",ylabel="Precision")
    ax[1].set(xlabel="Normal false-positive rate",ylabel="Recall")
    ax[1].plot([0,1],[0,1],color="gray",ls=":")
    save(fig,"precision_recall_roc")

    grid = pd.read_csv(TABLES/"validation_tradeoff.csv")
    fig,ax = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for axis,key in zip(ax,["coverage_adjusted_recall","recall"]):
        axis.scatter(grid.false_per_hour,grid[key],color="#226a8b")
        axis.axvline(.25,color="black",ls="--")
        axis.set(xlabel="False episodes per normal hour",ylabel=key.replace("_"," "),xscale="symlog")
    save(fig,"alarm_tradeoff")
    screen = pd.read_csv(TABLES/"screen.csv").sort_values("well_macro_ap_minus_prevalence")
    fig,ax = plt.subplots(figsize=(8,5),layout="constrained")
    ax.barh(screen.method,screen.well_macro_ap_minus_prevalence,color="#347e70")
    ax.set_xlabel("Training well-macro AP minus prevalence")
    save(fig,"feature_configuration_screen")
    for kind,key in [("class","folder"),("well","well")]:
        d=pd.read_csv(TABLES/f"{kind}_performance.csv").query("method==@primary and eligible_events>0")
        positions=np.arange(len(d))
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        ax.bar(positions,d.eligible_events,color="#b7d3e0",label="All events")
        ax.bar(positions,d.detected_events,color="#206687",label="Detected")
        ax.set(xticks=positions,xticklabels=d[key].astype(str),ylabel="Events")
        ax.legend()
        save(fig,kind+"_performance")
    r=val.loc[primary]
    matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
    color=matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1)
    fig,ax=plt.subplots(figsize=(4,4),layout="constrained")
    ax.imshow(color,vmin=0,vmax=1,cmap="Blues")
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,f"{matrix[i,j]:,}",va="center",ha="center",color="white" if color[i,j]>.5 else "black")
    ax.set(xticks=[0,1],xticklabels=["Normal","Alarm"],yticks=[0,1],yticklabels=["Normal","Abnormal"],
           xlabel="Predicted state",ylabel="Labelled state")
    save(fig,"confusion_matrix")
    examples(primary,frozen["settings"][primary])


def examples(method,setting):
    ev=pd.read_csv(TABLES/"event_evaluation.csv").query("method==@method and monitored")
    for detected in [True,False]:
        rows=ev[ev.detected.eq(detected)].sort_values(["delay_eligible","well","instance"],ascending=[False,True,True])
        if rows.empty: continue
        event=rows.iloc[0]
        d=load_ledger("validation",event.well,[method])
        d["alarm"]=threshold(d[method].to_numpy(),setting,d.reset.to_numpy())[0]
        scores=d[d.instance.eq(event.instance)].set_index("timestamp")
        for raw in records("validation",event.well,[]):
            if raw.instance.iloc[0]!=event.instance: continue
            local=scores.reindex(raw.timestamp)
            active=local.alarm.fillna(False).to_numpy(dtype=bool)
            abnormal=raw.stage.isin([1,2]).to_numpy()
            available=np.flatnonzero(abnormal&active if detected else abnormal)
            if not len(available): continue
            i=available[0]
            sl=slice(max(0,i-300),i+900)
            fig,axes=plt.subplots(3,1,figsize=(11,6),sharex=True,layout="constrained")
            clock=raw.timestamp.iloc[sl]
            raw_short=raw.iloc[sl]
            pressure=max([s for s in S5 if s!="T-TPT"],key=lambda s:raw_short["actual_"+s].notna().sum())
            for ax,s in zip(axes[:2],[pressure,"T-TPT"]):
                ax.plot(clock,raw_short["actual_"+s],color="#22668a")
                ax.set_ylabel(s+(" (°C)" if s=="T-TPT" else " (Pa)"))
            axes[-1].plot(clock,local[method].iloc[sl],color="#22668a",label="Forest score")
            if setting["threshold"] is not None: axes[-1].axhline(setting["threshold"],ls="--",color="#753a28",label="Frozen cutoff")
            for ax in axes:
                ax.fill_between(clock,0,1,where=abnormal[sl],transform=ax.get_xaxis_transform(),color="#d96040",alpha=.16)
            axes[-1].fill_between(clock,0,1,where=active[sl],transform=axes[-1].get_xaxis_transform(),color="#22668a",alpha=.22,label="Alarm")
            axes[-1].legend(fontsize=8)
            name="detected" if detected else "missed"
            fig.suptitle(f"{event.well} · Class {event.folder} · {name.capitalize()}   |   Orange shading marks the fault")
            save(fig,name+"_example")
            break


def document():
    frozen=read_json("frozen")
    primary=frozen["primary"]
    performance=pd.read_csv(TABLES/"performance.csv")
    val=performance.query("split=='validation'").set_index("method")
    r=val.loc[primary]
    lines=["## Results","",f"Grouped training selected **{primary}** with {frozen['settings'][primary]}.","",
           "| Grouped training detector | AP / prevalence | Detected / monitored / all | False episodes/h | Normal flagged |",
           "|---|---:|---:|---:|---:|"]
    for v in performance.query("split=='train'").itertuples():
        lines.append(f"| {v.method} | {v.ap:.3f} / {v.prevalence:.3f} | {v.detected_events}/{v.monitored_events}/{v.eligible_events} | "
                     f"{v.false_per_hour:.4g} | {v.normal_flag_fraction:.3%} |")
    lines.extend(["", "### Supplementary validation", "",
           "| Method | AP / prevalence | ROC-AUC | Precision | Recall | F1 | Detected / monitored / all | False episodes/h | Normal flagged |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name,v in val.iterrows():
        lines.append(f"| {name} | {v.ap:.3f} / {v.prevalence:.3f} | {v.roc_auc:.3f} | {v.precision:.3f} | "
                     f"{v.recall:.3%} | {v.f1:.3f} | {v.detected_events:.0f}/{v.monitored_events:.0f}/{v.eligible_events:.0f} | "
                     f"{v.false_per_hour:.4g} | {v.normal_flag_fraction:.3%} |")
    lines.extend(["",f"The forest {'met' if r.budget_met else 'failed'} the joint validation alarm budget. "
                  f"Well-macro event recall was {r.well_macro_event_recall:.1%}. Transient and developed observation recalls "
                  f"were {r.transient_observation_recall:.2%} and {r.developed_observation_recall:.2%}. Median physical delay "
                  f"was {r.median_delay:.4g} seconds, with {r.new_detections_with_delay:.0f} measured alarms among "
                  f"{r.delay_eligible_events:.0f} eligible onsets. An undefined delay is shown as nan.","",
                  "Class 4 contributes 83 validation events from one well. Classes 3 and 6 have no validation events.","",
                  "| Shared comparator | Method | AP / prevalence | Normal hours | Detected / monitored | False episodes/h | Normal flagged |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    shared=pd.read_csv(TABLES/"shared_performance.csv")
    for v in shared.itertuples():
        lines.append(f"| {v.comparator} | {v.method} | {v.ap:.3f} / {v.prevalence:.3f} | {v.normal_hours:.2f} | {v.detected_events}/{v.monitored_events} | {v.false_per_hour:.4g} | {v.normal_flag_fraction:.3%} |")
    if not read_json("comparators")["stage9c_available"]:
        lines.extend(["","Stage 9C had no complete frozen validation ledger when this comparison ran."])
    stats=pd.read_csv(TABLES/"well_performance.csv").query("method==@primary")
    lead=stats.sort_values("detected_events",ascending=False).iloc[0]
    lines.extend(["",f"{lead.well} accounts for {lead.detected_events:.0f} of the forest's {r.detected_events:.0f} detections. "
                  f"The missingness-only control has AP {val.loc['missingness','ap']:.3f} against "
                  f"prevalence {val.loc['missingness','prevalence']:.3f}. Consult the shared-origin rows before attributing gains to the sensor features."])
    screen=pd.read_csv(TABLES/"screen.csv").set_index("method")
    lines.extend(["",f"On the same sampled training origins, adding channel availability indicators changed AP from "
                  f"{screen.loc['base','ap']:.3f} to {screen.loc['indicators','ap']:.3f}. Even without these indicators, "
                  "median-imputed feature patterns can retain information about instrumentation."])
    paired=[]
    for comparator,g in shared.groupby("comparator"):
        if comparator in {"missingness","base","local"} or primary not in set(g.method): continue
        forest=g[g.method.eq(primary)].iloc[0]
        control=g[g.method.eq(comparator)].iloc[0]
        if forest.budget_met and forest.detected_events>control.detected_events and forest.recall>control.recall:
            paired.append(comparator)
    ci=pd.read_csv(TABLES/"cluster_intervals.csv").query("method==@primary").set_index("metric")
    if paired:
        lines.extend(["",f"On identical observations the primary improved event and observation recall within budget against {', '.join(paired)}."])
    comparable_improvement="9C_rolling_sd" in paired and r.budget_met and r.monitored_events==r.eligible_events
    lines.extend(["",f"The conditional 95% whole-well interval for event recall is {ci.loc['event_recall','lower']:.1%} "
                  f"to {ci.loc['event_recall','upper']:.1%}. Fit and native replay times are saved in the cost tables.","",
                  ("The forest warrants further research against the strongest archived statistical comparator. "
                   if comparable_improvement else "Keep Isolation Forest as an experimental comparator. The results did not establish a meaningful within-budget improvement across the validation population. ")+
                  "Supplementary validation on five wells cannot establish reliable anomaly detection."])
    report=ROOT/"docs/PHASE_09E_REPORT.md"
    report.write_text(report.read_text(encoding="utf-8").split("\n## Results",1)[0].rstrip()+"\n\n"+"\n".join(lines)+"\n",encoding="utf-8")
    archive=ROOT/"config/archive_09e"
    archive.mkdir(exist_ok=True)
    for name,paragraph in [
        ("PROJECT_PLAN.md","Stage 9E compares grouped-training Isolation Forest with the frozen Module C detectors. Stage 9H requires approval. [Stage 9E report](PHASE_09E_REPORT.md)"),
        ("PROJECT_STATUS.md",f"**Stage 9E complete.** The frozen {primary} model detected {r.detected_events:.0f}/{r.eligible_events:.0f} validation events at "
         f"{r.false_per_hour:.4g} false episodes per normal hour and {r.normal_flag_fraction:.3%} normal flagging. Validation is supplementary. "
         "All six reserved wells remain sealed. Stage 9H awaits approval. [Stage 9E report](PHASE_09E_REPORT.md)")]:
        file=ROOT/"docs"/name
        if not (archive/name).exists(): shutil.copyfile(file,archive/name)
        contents=file.read_text(encoding="utf-8")
        contents=contents.replace(" Stage 9E requires separate approval.","").replace(" Stage 9E awaits separate approval.","").replace(" Stage 9E awaits approval.","")
        if paragraph not in contents:
            first,rest=contents.split("\n",1)
            file.write_text(first+"\n\n"+paragraph+"\n"+rest,encoding="utf-8")


def notebook():
    md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    book=nb.v4.new_notebook(cells=[
        md("# Stage 9E | Isolation Forest\n\nOnly normal windows from fitting wells train the forest. "
           "Sampled grouped training ranking screens configurations. Native out-of-fold scores calibrate alarms."),
        code("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\n"
             "root=Path.cwd()\nif root.name=='notebooks': root=root.parent\n"
             "tables=root/'outputs/tables/phase_09/9e'\ndisplay(pd.read_csv(tables/'screen.csv').round(4))"),
        md("The five validation wells were previously examined. Inspect false episode rates, normal flagging and coverage together."),
        code("if (tables/'performance.csv').exists():\n"
             "    p=pd.read_csv(tables/'performance.csv')\n"
             "    display(p.query(\"split=='validation'\")[['method','ap','prevalence','recall','event_recall',"
             "'false_per_hour','normal_flag_fraction','budget_met']].round(4))\n"
             "else: print('Native calibration and validation are pending.')\n"
             "if (tables/'verification.csv').exists(): display(pd.read_csv(tables/'verification.csv'))"),
        code("for path in sorted((root/'outputs/figures/phase_09/9e').glob('*.png')):\n"
             "    display(Image(filename=str(path),width=850))")])
    book.metadata.kernelspec=dict(display_name="Python 3",language="python",name="python3")
    shell=InteractiveShell.instance()
    for count,cell in enumerate((c for c in book.cells if c.cell_type=="code"),1):
        with capture_output() as captured:
            executed=shell.run_cell(cell.source,store_history=True)
        executed.raise_error()
        cell.execution_count=count
        if captured.stdout:
            cell.outputs.append(nb.v4.new_output("stream",name="stdout",text=captured.stdout))
        for output in captured.outputs:
            cell.outputs.append(nb.v4.new_output("display_data",data=output.data,metadata=output.metadata))
    nb.validate(book)
    nb.write(book,ROOT/"notebooks/09E_isolation_forest.ipynb")


def manifest():
    paths=[*TABLES.glob("*.csv"),*FIGURES.glob("*.png"),*ROOT.glob("src/module_c/isolation_*09e.py"),
           TABLES/"frozen.json",TABLES/"screen_selection.json",TABLES/"validation_receipt.json",
           ROOT/"notebooks/09E_isolation_forest.ipynb",ROOT/"docs/PHASE_09E_REPORT.md",
           *[ROOT/"data/interim/phase_09/9b"/f"normal_candidates_{w}s.parquet" for w in (60,120,300)],
           ROOT/"data/interim/phase_09/9d/forecasters.json",ROOT/"data/interim/phase_09/9d/selected_detector.json",
           ROOT/"data/interim/phase_09/9f/frozen.json",ROOT/"outputs/tables/phase_09/normal_reference_instances.csv"]
    c=ROOT/"outputs/tables/phase_09/9c/frozen_detector.json"
    if c.exists(): paths.append(c)
    write_json("reproducibility_manifest",dict(seed=SEED,designs=DESIGNS,models=read_json("frozen")["models"],
        packages={p:importlib.metadata.version(p) for p in ["numpy","pandas","pyarrow","scikit-learn"]},
        sha256={p.relative_to(ROOT).as_posix():digest(p) for p in paths}))


if __name__=="__main__":
    verify()
    plots()
    notebook()
    document()
    manifest()
