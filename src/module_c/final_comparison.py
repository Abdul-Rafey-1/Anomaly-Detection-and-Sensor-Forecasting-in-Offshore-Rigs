"""Summarize saved frozen Module C validation results without rescoring."""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .eligibility import ROOT
from .refinement_09f import well_ids

BASE = ROOT / "outputs/tables/phase_09"
OUT = ROOT / "outputs/final_module_c_comparison"
PICKS = ["9C_robust_z", "9D", "local", "9F", "missingness", "constant"]


def main():
    old = pd.read_csv(BASE / "9e/performance.csv").query("split=='validation'").set_index("method")
    shared = pd.read_csv(BASE / "9e/shared_performance.csv")
    wells = pd.read_csv(BASE / "9e/well_performance.csv")
    classes = pd.read_csv(BASE / "9e/class_performance.csv")
    events = pd.read_csv(BASE / "9e/event_evaluation.csv")
    frozen = json.loads((BASE / "9e/frozen.json").read_text())
    assert frozen["primary"] == "local" and len(well_ids("validation")) == 5
    assert not (ROOT / "data/interim/phase_09/9e/test").exists()
    for cohort, group in shared.groupby("comparator"):
        assert group[["normal_hours", "abnormal_hours", "monitored_events"]].nunique().eq(1).all(), cohort
    assert not events.duplicated(["method", "instance"]).any()
    assert (events.groupby("method").size() == 95).all()
    assert events.loc[events.onset_status.ne("observable"), "delay_seconds"].isna().all()
    # Check row keys across the saved ledgers without generating scores or alarms.
    for well in well_ids("validation"):
        paths = [ROOT / f"data/interim/phase_09/{stage}/validation/{well}{suffix}.parquet"
                 for stage, suffix in [("9c", ""), ("9e", "_60")]]
        a, b = [pq.read_table(path, columns=["instance", "timestamp"]).to_pandas() for path in paths]
        assert len(a) == len(b) and (a.instance.astype(str).to_numpy() == b.instance.astype(str).to_numpy()).all()
        assert a.timestamp.equals(b.timestamp) and not a.duplicated().any(), well
    assert set(PICKS[:-1]).issubset(old.index)
    old.loc["constant"] = old.loc["missingness"]
    old.loc["constant", ["ap", "detected_events", "recall", "false_per_hour", "normal_flag_fraction", "median_delay"]] = [
        old.loc["constant", "prevalence"], 0, 0, 0, 0, np.nan]
    def format_rows(frame, methods, n_wells):
        result = []
        for method in methods:
            r = frame.loc[method]
            delay = "—" if pd.isna(r.median_delay) else f"{r.median_delay:.0f} s"
            okay = r.false_per_hour <= .25 and r.normal_flag_fraction <= .01
            result.append(f"| {method} | {int(r.monitored_events)} / {n_wells[method]} | {int(r.detected_events)} | "
                          f"{r.ap:.3f} / {r.prevalence:.3f} | {100*r.recall:.3f}% | {r.false_per_hour:.3f} | "
                          f"{100*r.normal_flag_fraction:.3f}% | {delay} | {'yes' if okay else 'no'} |")
        return "\n".join(result)
    full_wells = {m: int((wells.query("method==@m").normal_hours + wells.query("method==@m").abnormal_hours > 0).sum()) for m in PICKS[:-1]}
    full_wells["constant"] = full_wells["missingness"]
    matched = shared[shared.comparator.eq("9D")].set_index("method")
    # All frozen methods were compared to local on the same 12-event commissioning cohort.
    for m in PICKS[:-1]:
        if m not in matched.index:
            matched.loc[m] = shared[(shared.comparator == m) & (shared.method == m)].iloc[0]
    assert set(PICKS[:-1]).issubset(matched.index)
    assert matched.loc[PICKS[:-1], ["normal_hours", "abnormal_hours", "monitored_events"]].nunique().eq(1).all()
    matched.loc["constant"] = matched.loc["missingness"]
    matched.loc["constant", ["ap", "detected_events", "recall", "false_per_hour", "normal_flag_fraction", "median_delay"]] = [
        matched.loc["constant", "prevalence"], 0, 0, 0, 0, np.nan]
    heading = "| Detector | Events / wells | Detected | AP / prevalence | Abnormal recall | False episodes/h | Normal flagged | Median onset delay | Both limits |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ww = wells[wells.method.isin(["9C_robust_z", "9C_rolling_sd", "local"])].copy()
    well_table = "\n".join(f"| {r.method} | {r.well} | {int(r.detected_events)} / {int(r.monitored_events)} | {r.false_per_hour:.3f} |" for r in ww.itertuples())
    cc = classes[classes.method.isin(["9C_robust_z", "9C_rolling_sd", "local"]) & classes.folder.gt(0)]
    class_table = "\n".join(f"| {r.method} | {int(r.folder)} | {int(r.detected_events)} / {int(r.monitored_events)} |" for r in cc.itertuples())
    censor = events[events.method.isin(["9C_robust_z", "9C_rolling_sd", "local"])].groupby(["method", "onset_status"]).agg(
        detected=("detected", "sum"), count=("instance", "size")).reset_index()
    censor_table = "\n".join(f"| {r.method} | {r.onset_status} | {int(r.detected)} / {int(r.count)} |" for r in censor.itertuples())
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    names = ["9C_robust_z", "9C_rolling_sd", "9D", "local", "9F", "missingness", "constant"]
    y = np.arange(len(names))
    ax.barh(y, [old.loc[m, "detected_events"] / 95 for m in names], color=["#287c98" if m == "9C_rolling_sd" else "#abc5d1" for m in names])
    ax.set(yticks=y, yticklabels=[m.replace("_", " ") for m in names], xlabel="Detected events / all 95 validation events",
           title="Frozen Module C detectors on previously examined wells")
    ax.invert_yaxis()
    for i, m in enumerate(names):
        r = old.loc[m]
        ax.text(min(r.detected_events/95 + .015, .94), i, f"{int(r.detected_events)}/95   {r.false_per_hour:.3g}/h", va="center")
    fig.savefig(OUT / "module_c_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    full = format_rows(old, PICKS, full_wells)
    fair = format_rows(matched, PICKS, {m:5 for m in PICKS})
    report = f"""# Final Module C anomaly detection comparison

These are frozen validation results. The five validation wells have been examined repeatedly. Six reserved test wells were not evaluated. Event detection can occur after fault onset.

## Full eligible population

{heading}
{full}

## Identical eligible observations and events

All six methods share {matched.monitored_events.iloc[0]:.0f} monitored events, {matched.normal_hours.iloc[0]:.2f} normal hours and {matched.abnormal_hours.iloc[0]:.2f} abnormal hours after restricting the saved chronological alarms. The full 95-event Stage 9E matched comparison reports rolling SD at 89 detections and the global forest at three.

{heading}
{fair}

## Well, class and onset checks

| Detector | Well | Detected / monitored | False episodes/h |
|---|---|---:|---:|
{well_table}

| Detector | Fault class | Detected / monitored |
|---|---:|---:|
{class_table}

| Detector | Onset status | Detected / events |
|---|---|---:|
{censor_table}

## Conclusion

Rolling standard deviation is the best research detector among these frozen choices. It detected 89/95 events while meeting both pooled alarm limits at 0.080 false episodes per normal hour and 0.361% normal seconds flagged. Eight of twelve observable-onset events generated new detections, with median delay 171.5 seconds. Its performance is concentrated in class 4, with 81 detections on one well. The locally initialized Isolation Forest monitored 12 events and detected two, with median delay 59,198 seconds. Stage 9F detected 88 events but exceeded both alarm limits. Independent reliability remains unestablished.

Verification checked exact timestamp and instance alignment, equal exposure within every saved matched comparison, 95 unique event records per detector, and omission of physical delay for left-censored events. No new thresholds, detector fits, or CSV files were created.
"""
    (ROOT / "docs/FINAL_MODULE_C_COMPARISON.md").write_text(report, encoding="utf-8")
    status = ROOT / "docs/PROJECT_STATUS.md"
    original = status.read_text(encoding="utf-8")
    line = "**Module C complete.** [Final frozen comparison](FINAL_MODULE_C_COMPARISON.md) recommends rolling standard deviation for research. Stages 9G and 9H are replaced by this comparison. Validation is supplementary and the six reserved test wells remain sealed."
    if line not in original:
        status.write_text(original.replace("# Project status\n", "# Project status\n\n" + line + "\n", 1), encoding="utf-8")
    print("PASS saved-ledger alignment, matched exposure, event and delay checks")


if __name__ == "__main__":
    main()
