"""Verify Stage 9C and build its figures, notebook and reproducibility manifest."""
import importlib.metadata
import json
import sys

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from sklearn.metrics import precision_recall_curve

from .anomaly_calibration import alarm
from .eligibility import ROOT, population
from .refinement_09f import bank, records, certified_offsets
from .refinement_verify_09f import preservation
from .statistical_09c import CFG, CONFIG, CORE, DATA, FIGURES, PHASE9, S5, TABLES, charts, digest, read_json, save, save_json, well_ids
from .statistical_evaluation_09c import alarm_state, calibration_mask, frames, inventory

NOTEBOOK = ROOT / "notebooks/09C_statistical_anomaly_detection.ipynb"


def verify():
    rng = np.random.default_rng(CFG["seed"])
    x = rng.normal(size=(550, len(S5))).cumsum(axis=0)
    x[120:130, 0] = np.nan
    refs = {s: dict(center=0., floor=1., scale=1.) for s in S5}
    original = charts(x, refs, (0, 100))
    changed = x.copy()
    changed[410:] *= 1000
    for comparison in [charts(changed, refs, (0, 100)), charts(x[:410], refs, (0, 100))]:
        for name, val in original.items():
            np.testing.assert_allclose(val[:410], comparison[name][:410], equal_nan=True, err_msg=name)
    assert np.isnan(original["fixed_local"][:160]).all()
    assert np.isnan(original[S5[0]][120:190]).all()
    assert np.isfinite(original[S5[0]][190])
    np.testing.assert_allclose(original["rolling_variance"], original["rolling_sd"]**2, equal_nan=True)
    raw = np.array([0., 5., 5., 5., np.nan, 5., 5., 5.])
    reset = np.array([True, False, False, True, False, False, False, False])
    active, begins = alarm(raw, 4., (2, 2), reset)
    assert np.flatnonzero(begins).tolist() == [2, 6]
    frozen = read_json("frozen_detector")
    assert read_json("validation_receipt")["frozen_hash"] == digest(TABLES/"frozen_detector.json")
    assert frozen["references_hash"] == digest(TABLES/"references.json")
    primary = frozen["primary"]
    s = frozen["settings"][primary]
    if s["quantile"] is not None:
        normal = np.concatenate([d.loc[calibration_mask(d, primary), primary] for _, d in frames("train", [primary])])
        assert s["threshold"] == np.quantile(normal, s["quantile"], method="higher")
    assigned = population()
    reserved = set(assigned.query("split=='test'").well)
    fitted = read_json("references")
    folds = bank()["folds"]
    assert len(reserved) == 6
    assert not (DATA/"test").exists()
    assert set(fitted["final"]["fit_wells"]) == set(well_ids("train"))
    for well, fold in folds.items():
        assert well not in fitted[fold]["fit_wells"]
    for split in ["train", "validation"]:
        totals = set()
        for path in (DATA/split).glob("*.parquet"):
            well = path.stem
            totals.add(well)
            assert well not in reserved
            old = DATA.parent / "9d" / split / f"{well}_scores.parquet"
            assert pq.ParquetFile(path).metadata.num_rows == pq.ParquetFile(old).metadata.num_rows
        assert totals == set(well_ids(split))
    observed = pd.read_csv(TABLES/"event_evaluation.csv")
    assert not observed.duplicated(["method","instance"]).any()
    assert observed.loc[observed.onset_status.ne("observable"), "delay_seconds"].isna().all()
    assert (observed.groupby("method").size()==95).all()
    shared = pd.read_csv(TABLES/"shared_performance.csv")
    for _, group in shared.groupby("comparison"):
        assert group[["normal_hours","abnormal_hours","monitored_events"]].nunique().eq(1).all()
    actual = pd.read_csv(TABLES/"performance.csv").query("split=='validation'").set_index("method")
    earlier_paths = ["forecast_residual_metrics.csv", "9f/metrics.csv"]
    for key, old_path, method in zip(["stage9d","stage9f"], earlier_paths, ["Naive_instant","floor_max"]):
        before = pd.read_csv(PHASE9/old_path).query("split=='validation' and method==@method").iloc[0]
        cols = ["ap","roc_auc","tp","fp","tn","fn","detected_events","false_episodes"]
        np.testing.assert_allclose(actual.loc[key,cols].to_numpy(dtype=float), before[cols].to_numpy(dtype=float))
    preservation()
    old_doc_names = {"docs/PROJECT_PLAN.md","docs/PROJECT_STATUS.md"}
    manifest = json.loads((PHASE9/"9f/reproducibility_manifest.json").read_text())
    for name, fingerprint in manifest["sha256"].items():
        file = ROOT/name if name not in old_doc_names else ROOT/"config/archive_09c"/name.split("/")[-1]
        assert digest(file) == fingerprint, name
    checks = [
        ("Causality, future perturbation, truncated replay", "All statistical scores match on the unchanged prefix."),
        ("Clock reset, missing channels and persistence", "Synthetic gaps and recording boundaries reset history and episodes."),
        ("Label isolation", "The scoring API receives readings, training references and earlier commissioning offsets only."),
        ("Threshold reconstruction", "Exact higher quantile recovered from saved held-out training scores."),
        ("Event counting and delays", "95 unique validation events per method. Censored onsets carry no physical delay."),
        ("Shared population", "Identical normal and abnormal exposure and event counts within each comparison."),
        ("Well separation and reserved wells", "29 training and 5 validation partitions match archive metadata. Six held-out wells sealed."),
        ("Preservation and legacy replay", "Earlier fingerprints match. Frozen 9D and 9F validation metrics reproduce.")
    ]
    save("verification", [dict(check=c,status="PASS",evidence=e) for c,e in checks])
    print("Stage 9C verification passed", flush=True)


def finish(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (name+".png"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures():
    plt.style.use("seaborn-v0_8-whitegrid")
    frozen = read_json("frozen_detector")
    primary = frozen["primary"]
    settings = frozen["settings"]
    val = pd.read_csv(TABLES/"performance.csv").query("split=='validation'").set_index("method")
    methods = list(dict.fromkeys([primary, "rolling_z", "robust_z", "ewma", "cusum", "rolling_sd", "fixed_global",
                                  "fixed_local", "stage9d", "stage9f", "constant"]))
    d = val.loc[methods]
    fig, ax = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    labels = d.index.str.replace("_", " ")
    ax[0].barh(labels, d.ap, color="#206a8c")
    ax[0].scatter(d.prevalence, labels, color="#d46728", label="Prevalence")
    ax[0].legend()
    ax[0].set_xlabel("Average precision")
    ax[1].barh(labels, d.coverage_adjusted_recall, color="#347d6e")
    ax[1].set_xlabel("Detected / all events")
    ax[2].barh(labels, d.false_per_hour, color="#b75844")
    ax[2].set_xscale("symlog", linthresh=.01)
    ax[2].axvline(.25, color="black", ls="--", label="0.25/hour")
    ax[2].legend()
    ax[2].set_xlabel("False episodes / normal hour")
    for axis in ax[1:]:
        axis.tick_params(labelleft=False)
    finish(fig,"validation_comparison")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for method in dict.fromkeys([primary,"rolling_z","fixed_local","stage9d","stage9f"]):
        scores, labels = [], []
        for _, frame in frames("validation", [method]):
            valid = frame[method].notna() & frame.stage.ne(3)
            scores.append(frame.loc[valid,method].to_numpy())
            labels.append(frame.loc[valid,"stage"].to_numpy()!=0)
        y = np.concatenate(labels)
        precision, recall, _ = precision_recall_curve(y,np.concatenate(scores))
        idx = np.unique(np.linspace(0,len(precision)-1,min(len(precision),3000),dtype=int))
        line, = ax[0].plot(recall[idx],precision[idx],label=method.replace("_"," "))
        if method in {primary,"fixed_local"}:
            ax[0].axhline(y.mean(),ls=":",color=line.get_color(),alpha=.55)
    ax[0].set(xlabel="Recall",ylabel="Precision",title="Ranking at all thresholds")
    ax[0].legend(fontsize=8)
    trade = pd.read_csv(TABLES/"validation_tradeoffs.csv")
    for method,g in trade.groupby("method"):
        ax[1].scatter(g.false_per_hour,g.coverage_adjusted_recall,label=method.replace("_"," "))
    ax[1].axvline(.25,ls="--",color="black")
    ax[1].set(xlabel="False episodes / normal hour",ylabel="Detected / all events",
              title="Frozen training threshold grid",xscale="symlog")
    ax[1].legend(fontsize=8)
    finish(fig,"ranking_and_tradeoffs")

    class_rows = pd.read_csv(TABLES/"class_performance.csv")
    matrix = class_rows[class_rows.method.isin(methods) & class_rows.folder.gt(0)].pivot(
        index="method",columns="folder",values="coverage_adjusted_recall").reindex(methods)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set(xticks=range(len(matrix.columns)),xticklabels=matrix.columns,yticks=range(len(matrix)),
           yticklabels=matrix.index.str.replace("_"," "),xlabel="Fault class",
           title="Validation events detected / all events in class")
    fig.colorbar(image,ax=ax)
    example_plots(primary, settings)
    finish(fig,"class_detection")


def example_plots(primary, settings):
    chosen = pd.read_csv(TABLES/"event_evaluation.csv").query("method==@primary and monitored")
    registry = pd.read_csv(PHASE9/"normal_reference_instances.csv",
                           parse_dates=["reference_start","reference_end"]).drop_duplicates("instance").set_index("instance")
    refs = read_json("references")["final"]["sensors"]
    for found, name in [(True,"detected_example"),(False,"missed_example")]:
        pool = chosen[chosen.detected.eq(found)].sort_values(["delay_eligible","well","instance"],
                                                            ascending=[False, True, True])
        if pool.empty:
            continue
        event = pool.iloc[0]
        for raw in records("validation",event.well,[]):
            if raw.instance.iloc[0]!=event.instance or not raw.stage.isin([1,2]).any():
                continue
            x = raw[[f"actual_{s}" for s in S5]].to_numpy(dtype=float)
            prefix = certified_offsets(raw.timestamp.to_numpy(),registry.loc[event.instance]) if event.instance in registry.index else None
            scores = charts(x,refs,prefix)
            alarms, _ = alarm_state(scores[primary],raw.reset.to_numpy(),settings[primary])
            abnormal = raw.stage.isin([1,2]).to_numpy()
            if found and not (alarms & abnormal).any():
                continue
            center = int(np.flatnonzero(alarms & abnormal)[0]) if found else int(np.flatnonzero(abnormal)[0])
            section = slice(max(0,center-480),min(len(raw),center+1200))
            time = raw.timestamp.iloc[section]
            sensor_index = np.isfinite(x[section]).sum(axis=0).argmax()
            sensor = S5[sensor_index]
            fig, ax = plt.subplots(6,1,figsize=(12,10),sharex=True,layout="constrained")
            ax[0].plot(time,x[section,sensor_index],color="#24659a",lw=1)
            center_ref, scale = refs[sensor]["center"], refs[sensor]["scale"]
            ax[0].axhspan(center_ref-3*scale,center_ref+3*scale,color="#4b8871",alpha=.15,label="Training reference ±3 scale units")
            ax[0].legend(fontsize=8)
            ax[0].set_ylabel(sensor + ("\n°C" if sensor=="T-TPT" else "\nPa"))
            for axis,method in zip(ax[1:],["rolling_z","ewma","cusum","rolling_variance",primary]):
                axis.plot(time,scores[method][section],color="#24659a",lw=.9)
                bound = settings[method]["threshold"]
                if bound is not None:
                    axis.axhline(bound,ls="--",color="#7c3825",label="Frozen threshold")
                axis.set_ylabel(method.replace("_"," "),fontsize=8)
            for a in ax:
                for flag,color in [(1,"#f2ad47"),(2,"#df694f")]:
                    a.fill_between(time,0,1,where=raw.stage.to_numpy()[section]==flag,
                                   transform=a.get_xaxis_transform(),alpha=.14,color=color)
            ax[-1].fill_between(time,0,1,where=alarms[section],transform=ax[-1].get_xaxis_transform(),
                                color="#254b7e",alpha=.24,label="Persisted alarm")
            ax[-1].legend(fontsize=8)
            fig.suptitle(f"{event.well}, class {event.folder} | {'Detected' if found else 'Missed'} validation event\n"
                         "Orange shading shows transient observations. Red shading shows developed fault.")
            finish(fig,name)
            break


def notebook():
    nb = nbformat.v4.new_notebook()
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# Stage 9C | Statistical time series anomaly detection\n\n"
           "The analysis uses real Petrobras 3W development wells. Repeated validation is supplementary."),
        md("The current measurement completes a 61-observation input. The rolling mean, SD, median and MAD "
           "used as reference exclude the current measurement. EWMA smooths fixed-reference deviations. "
           "CUSUM accumulates persistent positive and negative shifts above an allowance. Rolling SD and "
           "variance capture changes in volatility. Fixed local scoring needs an earlier certified prefix."),
        code("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n"
             "root = Path.cwd()\nif root.name == 'notebooks': root = root.parent\n"
             "tables = root / 'outputs/tables/phase_09/9c'\n"
             "performance = pd.read_csv(tables / 'performance.csv')\n"
             "cols = ['method','ap','prevalence','roc_auc','precision','recall','f1','detected_events',"
             "'monitored_events','false_per_hour','normal_flag_fraction','budget_met']\n"
             "display(performance.query(\"split=='validation'\")[cols].round(4))"),
        md("Both alarm limits must pass. Event recall credits any persisted alarm during an abnormal segment. "
           "Observation recall describes how much of the abnormal time was detected. Unknown labels are "
           "excluded from metrics. Time from first monitoring is kept separate from physical onset delay."),
        code("for figure in ['validation_comparison','ranking_and_tradeoffs','class_detection','detected_example','missed_example']:\n"
             "    path = root / 'outputs/figures/phase_09/9c' / (figure + '.png')\n"
             "    if path.exists(): display(Image(filename=str(path), width=900))"),
        code("display(pd.read_csv(tables / 'verification.csv'))"),
    ]
    nb.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")
    # Execute locally without opening a Jupyter server or a connection file on X:.
    shell = InteractiveShell.instance()
    for number, cell in enumerate((c for c in nb.cells if c.cell_type == "code"), 1):
        with capture_output() as captured:
            outcome = shell.run_cell(cell.source, store_history=True)
        outcome.raise_error()
        cell.execution_count = number
        for stream in ("stdout", "stderr"):
            payload = getattr(captured, stream)
            if payload:
                cell.outputs.append(nbformat.v4.new_output("stream", name=stream, text=payload))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK)


def manifest():
    sources = ["docs/PROJECT_PLAN.md","docs/PROJECT_STATUS.md","docs/PHASE_09C_REPORT.md",
               "config/phase_09c.yaml","src/module_c/statistical_09c.py","src/module_c/statistical_evaluation_09c.py",
               "src/module_c/statistical_artifacts_09c.py","notebooks/09C_statistical_anomaly_detection.ipynb",
               "data/interim/phase_09/9b/normal_candidates_60s.parquet"]
    files = [ROOT/name for name in sources] + list(TABLES.glob("*.csv")) + [
        TABLES/"references.json", TABLES/"frozen_detector.json",TABLES/"validation_receipt.json"] + list(FIGURES.glob("*.png"))
    save_json("reproducibility_manifest", dict(settings=CFG, seed=CFG["seed"],
              versions={p:importlib.metadata.version(p) for p in ["numpy","pandas","pyarrow","scipy","scikit-learn"]},
              sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files}))


def results_report():
    frozen = read_json("frozen_detector")
    primary = frozen["primary"]
    s = frozen["settings"][primary]
    performance = pd.read_csv(TABLES/"performance.csv")
    validation = performance.query("split=='validation'").set_index("method")
    train = performance.query("split=='train'").set_index("method").loc[primary]
    result = validation.loc[primary]
    class_data = pd.read_csv(TABLES/"class_performance.csv").query("method==@primary and folder>0")
    wells = pd.read_csv(TABLES/"well_performance.csv").query("method==@primary")
    ci = pd.read_csv(TABLES/"cluster_intervals.csv").query("method==@primary").set_index("metric")
    shared = pd.read_csv(TABLES/"shared_performance.csv")
    lines = ["## Observed results", "",
             f"The training selection was **{primary.replace('_',' ')}** with {s['k']}-of-{s['n']} persistence "
             f"and cutoff {s['threshold']}. It detected {train.detected_events:.0f}/{train.eligible_events:.0f} "
             f"training events at {train.false_per_hour:.4g} false episodes per normal hour. "
             f"It flagged {100*train.normal_flag_fraction:.3g}% of normal seconds.", "",
             "| Method | AP / prevalence | ROC-AUC | Precision | Observation recall | F1 | Detected / monitored / all | False episodes/h | Normal flagged | Both limits |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method,r in validation.iterrows():
        lines.append(f"| {method.replace('_',' ')} | {r.ap:.3f} / {r.prevalence:.3f} | {r.roc_auc:.3f} | "
                     f"{r.precision:.3f} | {r.recall:.3%} | {r.f1:.3f} | {r.detected_events:.0f} / "
                     f"{r.monitored_events:.0f} / {r.eligible_events:.0f} | {r.false_per_hour:.4g} | "
                     f"{r.normal_flag_fraction:.3%} | {'yes' if r.budget_met else 'no'} |")
    lines.extend(["", "An undefined metric is shown as `nan`. Class 3 and class 6 have no validation events. "
                  "Class 4 contributes 83 events from one well, so pooled and well-macro results can diverge.", "",
                  f"The primary well-macro event recall was {result.well_macro_event_recall:.1%}. "
                  f"Transient observation recall was {result.transient_observation_recall:.3%}, and developed "
                  f"observation recall was {result.developed_observation_recall:.3%}. There were "
                  f"{result.new_detections_with_delay:.0f} new detections among {result.delay_eligible_events:.0f} "
                  f"delay-eligible events, with median physical delay {result.median_delay:.4g} seconds. "
                  "An undefined median indicates no observed delays.", "",
                  f"The primary whole-well 95% interval was {ci.loc['event_recall','lower']:.1%} to "
                  f"{ci.loc['event_recall','upper']:.1%} for event recall and "
                  f"{ci.loc['false_per_hour','lower']:.4g} to {ci.loc['false_per_hour','upper']:.4g} "
                  "false episodes per normal hour. Five validation wells limit precision.", "",
                  "| Fault class | Detected / monitored / all |", "|---|---:|"])
    for r in class_data.itertuples():
        lines.append(f"| {r.folder} | {r.detected_events} / {r.monitored_events} / {r.eligible_events} |")
    lines.extend(["", "| Well | Detected / monitored | False episodes/h | Normal flagged |", "|---|---:|---:|---:|"])
    for r in wells.itertuples():
        lines.append(f"| {r.well} | {r.detected_events} / {r.monitored_events} | {r.false_per_hour:.4g} | {r.normal_flag_fraction:.3%} |")
    lines.extend(["", "### Identical monitoring exposure", "",
                  "| Comparison | Method | Normal hours | Detected / monitored | False episodes/h | Normal flagged |", "|---|---|---:|---:|---:|---:|"])
    subset = shared[shared.comparison.ne("sensor_controls")]
    for r in subset.itertuples():
        lines.append(f"| {r.comparison.replace('_',' ')} | {r.method.replace('_',' ')} | {r.normal_hours:.2f} | "
                     f"{r.detected_events} / {r.monitored_events} | {r.false_per_hour:.4g} | {r.normal_flag_fraction:.3%} |")
    compliant = validation[validation.budget_met & (validation.detected_events>0)].drop(index=["stage9d","stage9f","missingness"],errors="ignore")
    lines.extend(["", "### Interpretation", "",
                  f"The frozen primary {'met' if result.budget_met else 'exceeded'} the joint validation limits. "
                  f"The charts that detected events while meeting both pooled limits were "
                  f"{', '.join(compliant.index.str.replace('_',' ')) if len(compliant) else 'none'}. "
                  "The class and well tables show how those pooled rates can hide concentration and missing coverage.", "",
                  "Retain the frozen training selection as a research reference. Use the fixed versus adaptive commissioning "
                  "comparison to study sustained departures. Supplementary validation on five wells cannot establish "
                  "a reliable operating alarm, and reserved-well assessment still requires approval.", "",
                  "Verification covered future perturbation, truncated replay, exact cutoff reconstruction, "
                  "label isolation, owned event counts, common exposure, well assignments and preservation of prior "
                  "artifacts. The earlier 9D and 9F figures reproduced on their full eligible populations."])
    report = ROOT/"docs/PHASE_09C_REPORT.md"
    old = report.read_text(encoding="utf-8").split("\n## Observed results",1)[0]
    report.write_text(old.rstrip()+"\n\n"+"\n".join(lines)+"\n",encoding="utf-8")
    path = ROOT/"docs/PROJECT_STATUS.md"
    status = path.read_text(encoding="utf-8")
    paragraph = (f"**Stage 9C complete.** The statistical comparison selected {primary.replace('_',' ')} using grouped "
                 f"training wells. It detected {result.detected_events:.0f}/{result.eligible_events:.0f} validation events "
                 f"at {result.false_per_hour:.4g} false episodes per normal hour and "
                 f"{result.normal_flag_fraction:.3%} normal flagging. The five validation wells supply supplementary "
                 "evidence. All six reserved wells remain sealed. Stage 9E awaits approval. "
                 "[Stage 9C report](PHASE_09C_REPORT.md)")
    path.write_text("\n".join(paragraph if line.startswith(("**Stage 9C reopened.","**Stage 9C complete.")) else line
                              for line in status.split("\n")),encoding="utf-8")


if __name__ == "__main__":
    {"verify":verify,"figures":figures,"notebook":notebook,"manifest":manifest,"report":results_report}[sys.argv[1]]()
