"""Presentation of frozen Petrobras 3W project artifacts."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TABLES = ROOT / "outputs/tables"
FIGURES = ROOT / "outputs/figures"
SPLITS = {"train": "Grouped training", "oof": "Grouped training",
          "validation": "Validation", "test": "Test (supplementary)"}


@st.cache_data(show_spinner=False)
def read_table(path):
    return pd.read_csv(path)


def figure(path, caption, root=FIGURES):
    image = root / path
    if image.is_file():
        st.image(str(image), caption=caption, width="stretch")
    else:
        st.warning(f"Saved figure unavailable · {path}")


def report_table(filename, heading, end="\n\n"):
    source = (DOCS / filename).read_text(encoding="utf-8")
    return source.split(heading, 1)[1].lstrip().split(end, 1)[0]


def metrics(file, columns, *, filters=(), note=None, fixed=None):
    path = TABLES / f"{file}.csv"
    if not path.is_file():
        st.warning(f"Saved result table unavailable · {path.name}")
        return
    frame = read_table(path)
    for field, value in (fixed or {}).items():
        frame = frame[frame[field].eq(value)]
    for field, label in filters:
        choices = frame[field].dropna().unique().tolist()
        if choices:
            value = st.selectbox(label, choices, format_func=lambda x: SPLITS.get(x, str(x)))
            frame = frame[frame[field].eq(value)]
    st.caption(note or "Each row uses its own eligible population. Use the matched views for direct comparisons.")
    labels = {"hits": "Events warned", "detected_events": "Events detected",
              "events": "Monitored events", "monitored_events": "Events monitored",
              "ap": "AP", "pr_auc_ap": "AP", "prevalence": "Prevalence",
              "false_per_hour": "False episodes/h", "false_episodes_per_hour": "False episodes/h",
              "recall": "Abnormal recall", "median_delay": "Median delay (s)",
              "median_lead_s": "Median warning lead (s)", "budget_met": "Both limits met",
              "normal_flag_fraction": "Normal fraction flagged", "normal_hours": "Normal hours"}
    st.dataframe(frame[[c for c in columns if c in frame]], column_config=labels,
                 hide_index=True, width="stretch")
    st.caption(f"Saved source · {path.relative_to(ROOT).as_posix()}")


def overview():
    st.title("Early warning and anomaly detection")
    st.markdown("**Petrobras 3W · Offshore oil wells**")
    cols = st.columns(3)
    for col, label, value in zip(cols, ["Real recordings", "Real wells", "Fault classes"],
                                 ["1,119", "40", "9"]):
        col.metric(label, value)
    st.markdown("""
### Three questions, three evaluation designs

| Module | Question | Main finding |
|---|---|---|
| A · Sensor forecasting | What will pressure and temperature read in 5 or 30 seconds? | Validation MASE selected ARIMA for pressure and persistence for temperature. |
| B · Fault forecasting | Can an alarm start before the first abnormal label? | Repeated experiments did not establish reliable advance warning. |
| C · Anomaly detection | Can an alarm detect abnormal operation after it begins? | Rolling standard deviation detected 89/95 validation events, with 81 detections from one fault class on one well. |

The experiments use real recordings, chronological inputs, well-based splits and ownership rules for overlapping recordings. Module C used 29 training wells, five repeatedly examined validation wells and six reserved test wells that remain unevaluated.
""")
    figure("classes.png", "Dataset context · Class distribution for the local archive, including sources outside the real-only modelling population.")


def a_methods():
    st.title("A · Sensor forecasting methods")
    st.markdown("""
| Method | How it forecasts |
|---|---|
| Naive persistence | Repeats the most recent reading at every lead. |
| Simple exponential smoothing (SES) | Estimates a smoothed level. Fitted alpha reached 1, so forecasts matched Naive. |
| Holt’s linear | Updates a level and slope, then extrapolates the slope. |
| ARIMA | Models lag dependence, with differencing where useful. Pressure candidates included (1,0,0), (2,0,0), (0,1,0), and (1,1,0). Temperature included (0,1,0), (1,1,0), and (2,1,0). Both checked (0,1,0) with drift. Without drift, (0,1,0) matches Naive. |

Training diagnostics used ADF and KPSS, ACF/PACF, differencing and periodograms. Evidence did not support short-period seasonality, so seasonal models were not evaluated. The walk-forward experiment used common origins and past-only local fitting. Validation MASE selected the models, with ties favoring simplicity.
""")
    figure("forecast_residuals.png", "Saved residual diagnostics · Refer to figure panel labels for recording and split.")


def a_results():
    st.title("A · Sensor forecasting results")
    sensor = st.segmented_control("Sensor", ["P-TPT", "T-TPT"], default="P-TPT")
    if sensor is None:
        return
    horizon = st.radio("Forecast horizon", [5, 30], format_func=lambda n: f"{n} seconds", horizontal=True)
    selection = "ARIMA(1,1,0)" if sensor == "P-TPT" else "Naive persistence"
    st.success(f"Selected by validation MASE · {selection} at both horizons")
    pooled, candidates, detail = st.tabs(["Forecast paths and pooled scores", "Validation ARIMA candidates",
                                          "Per-recording metrics"])
    with pooled:
        rows = report_table("MODULE_A_SUMMARY.md", "| Sensor |", end="\n\n")
        lines = rows.splitlines()
        st.markdown("| Sensor |" + lines[0] + "\n" + lines[1] + "\n" + "\n".join(
            line for line in lines[2:] if sensor in line and f"| {horizon} s |" in line))
        paths = read_table(TABLES / "forecast_example_paths.csv")
        paths = paths[(paths.sensor == sensor) & (paths.step <= horizon)]
        regime = st.selectbox("Saved forecast example", paths.regime.unique())
        paths = paths[paths.regime.eq(regime)].copy()
        assert paths.origin.nunique() == 1 and paths.model.nunique() == 4
        assert (pd.to_datetime(paths.target) - pd.to_datetime(paths.origin)).dt.total_seconds().eq(paths.step).all()
        paths = paths.rename(columns={"forecast": "Reading", "model": "Series"})
        actual = paths.drop_duplicates("target").assign(Reading=lambda f: f.actual, Series="Actual")
        units = "Pressure (Pa)" if sensor == "P-TPT" else "Temperature (°C)"
        chart = alt.Chart(pd.concat([paths, actual])).mark_line(point=True).encode(
            x=alt.X("step:Q", title="Seconds after forecast origin"),
            y=alt.Y("Reading:Q", title=units, scale=alt.Scale(zero=False)),
            color="Series:N", strokeDash="Series:N",
            tooltip=["Series", "step", "Reading", "target"]).interactive()
        split = {"train": "Training example", "validation": "Validation example"}[paths.split.iloc[0]]
        st.caption(f"{split} · {paths.well.iloc[0]} · Origin {paths.origin.iloc[0]}. Coincident paths can overlap.")
        st.altair_chart(chart, width="stretch")
        figure(f"forecast_paths_{sensor}.png", "Saved forecast examples with the observed history and both forecast horizons.")
        st.info("Test results cover one normal segment on each of two wells and were previously examined. Holt had the lowest test MAE at 5 seconds for both sensors.")
    with candidates:
        heading = "**P-TPT pressure**" if sensor == "P-TPT" else "**T-TPT temperature**"
        st.markdown(report_table("PHASE_06_REPORT.md", heading))
        st.caption("Saved Phase 6 validation comparison · 78 forecasts per sensor, horizon and model.")
    with detail:
        for name, label in [("sensor_forecasting_metrics", "Four forecast families"),
                            ("arima_model_comparison", "All saved ARIMA orders")]:
            st.subheader(label)
            frame = read_table(TABLES / f"{name}.csv")
            frame = frame[frame.sensor.eq(sensor) & frame.horizon.eq(horizon)].copy()
            frame["split"] = frame.split.replace({"train": "Training", "validation": "Validation", "test": "Test (supplementary)"})
            st.dataframe(frame[["split", "well", "model", "order", "n", "mae", "rmse", "mase", "unit"]],
                         hide_index=True)


def b_methods():
    st.title("B · Fault forecasting methods")
    st.markdown("""
| Method | What it uses |
|---|---|
| Random Forest | An ensemble of trees using historical levels and changes. The original baseline used P-TPT and T-TPT. Expanded trials used more sensors and temporal features. |
| XGBoost | Sequential boosted trees with regularization and native missing-value handling. Two S5 candidates were frozen for the supplementary Stage 8B test. |
| LightGBM | A histogram-based boosted tree model evaluated in grouped training and development validation. |
| Constant score and no-alert | Constant ranking gives AP equal to positive prevalence. No-alert issues zero warnings. The original no-fault baseline combines both. |
| Missingness-only | Uses availability or incomplete-history indicators to test whether instrumentation patterns can explain apparent skill. |
| RF-A, RF-B, RF-C | Long-context forest ablations. A uses normalized temporal features, B adds forecast-residual features, and C adds explicit missingness indicators. |
| Z-score, EWMA, CUSUM | Long-context early-warning baselines score absolute/upward/downward deviations, smoothed deviations, or accumulated changes. |
| Forecast-residual alarms | Long-context baselines use deviations from causal Naive, Holt, ARIMA or the training-selected forecaster. |

**Early warning rule.** The input must precede the first transient or developed fault. A new episode must begin inside the warning interval. The short-context experiments use 60- and 300-second warning horizons. Later gradual-fault experiments used 30-minute histories with a 15-minute horizon, then 60-minute histories with a 30-minute horizon.

Well-grouped evaluation, sensor coverage, feature and weighting ablations, and chronological threshold calibration are recorded in the saved development results. The original 60/300-second standalone ARIMA threshold warning was discussed only. The later long-context forecast-residual alarms were evaluated.
""")
    figure("stage7b_timelines.png", "Training examples · Historical windows and pre-onset origins.")


B_COLS = """split configuration trial model method horizon history scope folder sensors features balance profile role
trained_on evaluated_on cutoff hits detected_events events eligible_events monitored_events event_wells
wells ap pr_auc_ap prevalence normal_hours false_per_hour false_episodes_per_hour
normal_flag_fraction normal_flag_pct median_lead_s origins positives""".split()


def b_results():
    st.title("B · Fault forecasting results")
    st.info("Advance warnings were sparse or accompanied by high alarm burden. The expanded and long-context candidates lack independent test confirmation.")
    stage = st.selectbox("Experiment", ["Original two-sensor baseline", "8A · Grouped classifier screen",
        "8B · Frozen supplementary test", "8D · Expanded fault classes",
        "8F · Long context, 15-minute horizon", "8F-G · Long context, 30-minute horizon"])
    datasets = {
        "Original two-sensor baseline": {
            "Saved overall results": ("fault_forecasting_metrics", (("split", "Split"), ("horizon", "Warning horizon (s)"), ("folder", "Population")))},
        "8A · Grouped classifier screen": {
            "Grouped training trials": ("grouped_cv_results", (("horizon", "Warning horizon (s)"),)),
            "Validation trials": ("validation_model_comparison", (("horizon", "Warning horizon (s)"),)),
            "Matched origins": ("stage8a_shared_origins", (("split", "Split"), ("horizon", "Warning horizon (s)")))},
        "8B · Frozen supplementary test": {
            "Shared events and origins": ("stage8b_shared_comparison", (("horizon", "Warning horizon (s)"),)),
            "Full method populations": ("stage8b_test_metrics", (("horizon", "Warning horizon (s)"),))},
        "8D · Expanded fault classes": {
            "Grouped training trials": ("stage8d_grouped_cv_results", (("horizon", "Warning horizon (s)"),)),
            "Validation trials": ("stage8d_validation_metrics", (("horizon", "Warning horizon (s)"),)),
            "Matched training-population experiment": ("stage8d_matched_finalists", (("split", "Split"), ("horizon", "Warning horizon (s)"), ("evaluated_on", "Evaluation population")))},
        "8F · Long context, 15-minute horizon": {
            "Shared development population": ("stage_8f/shared_population_comparison", ()),
            "Full development populations": ("stage_8f/full_population_comparison", ())},
        "8F-G · Long context, 30-minute horizon": {
            "Shared development population": ("stage_8f/secondary/model_baseline_comparison", ()),
            "Full development populations": ("stage_8f/secondary/model_baseline_comparison", ()),
            "Matched main versus secondary": ("stage_8f/secondary/matched_configuration_comparison", (("configuration", "Forecast configuration"),))},
    }
    views = datasets[stage]
    view = st.selectbox("Saved result view", list(views))
    file, filters = views[view]
    note = None
    if "Shared" in view or view == "Matched origins":
        note = "Saved common-population results. Compare within the selected split and horizon."
    if view == "Matched main versus secondary":
        note = "Matched development opportunities. The two forecast horizons define different targets, so AP and recall are not directly comparable across designs."
    fixed = None
    if file == "stage_8f/secondary/model_baseline_comparison":
        fixed = {"scope": "shared_methods" if view.startswith("Shared") else "full"}
    metrics(file, B_COLS, filters=filters, note=note, fixed=fixed)
    chart, caption = {
        "Original two-sensor baseline": ("fault_warning_examples.png", "Saved warning timelines · Split and episode details are labelled in each panel."),
        "8A · Grouped classifier screen": ("stage8a_classifiers.png", "Grouped training classifier screen · Interpret differences within the plotted experiment."),
        "8B · Frozen supplementary test": ("stage8b_events.png", "Previously examined test wells · Warnings and coverage."),
        "8D · Expanded fault classes": ("stage8d_classifiers.png", "Grouped training and separate validation comparisons · Test wells were not scored."),
        "8F · Long context, 15-minute horizon": ("stage_8f/ff_overall.png", "Grouped development · Fifteen-minute warning horizon."),
        "8F-G · Long context, 30-minute horizon": ("stage_8f/secondary/baselines.png", "Grouped development · Thirty-minute warning horizon."),
    }[stage]
    figure(chart, caption)


def c_methods():
    st.title("C · Anomaly detection methods")
    st.markdown("""
**Target.** Transient and developed faults are abnormal. Unknown labels are excluded from evaluation. A left-censored event can be detected, but a physical onset delay cannot be assigned.

#### Statistical detectors · 9C

| Method | Anomaly signal |
|---|---|
| Rolling Z-score | Current deviation from the preceding mean and SD. |
| Robust rolling Z-score | Current deviation from preceding median and MAD. |
| EWMA | A smoothed fixed-reference deviation. |
| Two-sided CUSUM | Positive or negative deviations that accumulate over time. |
| Rolling SD and variance | Rising volatility. Variance is the squared SD, yielding equivalent alarms under the evaluated maximum aggregation. |
| Fixed global, fixed local, local adaptive | Deviations from training-well levels, certified commissioning levels, or a rolling local median, respectively. |

Tests include S2, individual S5 channels, S5 maximum, mean and two-channel agreement, and 60/120/300-second contexts.

#### Forecast-residual detectors · 9D and 9F

Naive, SES, Holt and ARIMA issue causal forecasts. Scores use the error after the observation arrives. Evaluated variants include instant magnitude, raw pressure error, rolling MAE/RMSE, persistent bias, 5/30-second forecast leads, 120/300-second contexts, and mean or top-two sensor aggregation. S2 and single sensors test coverage. Stage 9F compares MAD, IQR, and a training-derived sensor-specific MAD floor. Local controls compare a fixed commissioning forecast with updating Naive, SES, Holt and ARIMA.

#### Isolation Forest and controls · 9E

Isolation Forest learns from confirmed-normal training windows. Shorter paths through random trees imply greater anomaly scores. The screen varied context, S2/S5 sensors, levels versus dynamics, explicit missingness, tree count, sample size, and global versus fixed commissioning normalization. Only the global base and local finalist reached full-resolution alarm evaluation.

Constant-score and no-alert controls establish ranking and alarm baselines. The missingness-only control checks whether sensor availability can rank abnormalities without physical readings. Alarm thresholds and persistence were set using training evidence. Scoring a recording with a certified local reference can exclude early or left-censored faults.
""")


C_COLS = """method eligible_events monitored_events detected_events uncovered_events wells ap prevalence
recall roc_auc false_per_hour normal_flag_fraction median_delay delay_eligible_events
new_detections_with_delay normal_hours abnormal_hours transient_observation_recall
developed_observation_recall budget_met""".split()


def c_results():
    st.title("C · Anomaly detection results")
    st.info("Validation has been examined repeatedly. All six reserved Module C test wells remain unevaluated.")
    stage = st.selectbox("Experiment", ["Final frozen comparison", "9C · Statistical detectors",
         "9D · Forecast residuals", "9F · Residual refinement", "9E · Isolation Forest"])
    if stage == "Final frozen comparison":
        view = st.radio("Comparison population", ["Full eligible populations", "Shared 12 events", "95-event matched forest comparison"], horizontal=True)
        if view == "95-event matched forest comparison":
            metrics("phase_09/9e/shared_performance", C_COLS,
                    filters=(("comparator", "Saved pair"),),
                    fixed={"monitored_events": 95},
                    note="Each saved pair shares identical observations and all 95 monitored events.")
        else:
            heading = "## Full eligible population" if view.startswith("Full") else "## Identical eligible observations and events"
            source = (DOCS / "FINAL_MODULE_C_COMPARISON.md").read_text(encoding="utf-8")
            st.markdown(source.split(heading, 1)[1].split("\n## ", 1)[0])
        figure("module_c_comparison.png", "Frozen supplementary validation · Interpret full-population bars alongside their monitoring coverage.",
               ROOT / "outputs/final_module_c_comparison")
        st.markdown("**Research recommendation · Rolling standard deviation.** It detected 89/95 validation events, with 0.07988 false episodes per normal hour and 0.361% of normal seconds flagged. Median delay was 171.5 s for the eight newly detected observable-onset events. Class 4 supplied 81 detections on one well, and two wells individually exceeded the episode-rate limit.")
        with st.expander("Per-well, per-class and onset breakdown"):
            text = (DOCS / "FINAL_MODULE_C_COMPARISON.md").read_text(encoding="utf-8")
            st.markdown(text.split("## Well, class and onset checks", 1)[1].split("## Conclusion", 1)[0])
        return
    full, shared, group, chart = {
        "9C · Statistical detectors": ("9c/performance", "9c/shared_performance", "comparison", "9c/validation_comparison.png"),
        "9D · Forecast residuals": ("forecast_residual_metrics", "residual_detector_shared_comparison", "population", "9d/validation_comparison.png"),
        "9F · Residual refinement": ("9f/metrics", "9f/matched_comparison", "comparison", "9f/validation_comparison.png"),
        "9E · Isolation Forest": ("9e/performance", "9e/shared_performance", "comparator", "9e/frozen_comparison.png"),
    }[stage]
    options = ["Full method populations", "Matched populations"]
    if stage.startswith("9E"):
        options.append("Grouped training configuration screen")
    view = st.radio("Saved result view", options, horizontal=True)
    if view == "Grouped training configuration screen":
        metrics("phase_09/9e/screen", ["method", "width", "rows", "event_recordings", "ap", "prevalence",
                "roc_auc", "well_macro_ap_minus_prevalence", "inference_seconds"],
                note="Grouped training ranking screen on sampled origins. These settings did not all advance to alarm evaluation.")
    elif view == "Matched populations":
        filters = (("split", "Split"),) if stage.startswith(("9D", "9F")) else ()
        metrics(f"phase_09/{shared}", C_COLS, filters=(*filters, (group, "Matched population")),
                note="Saved matched results. Median delay is in seconds and uses observable onsets only.")
    else:
        metrics(f"phase_09/{full}", C_COLS, filters=(("split", "Split"),),
                note="Compare coverage before interpreting performance. Recall is abnormal-observation recall. Median delay is in seconds. Flag fractions are on the 0–1 scale. Blank delay means unavailable.")
    figure(f"phase_09/{chart}", "Saved supplementary validation figure · Check the plotted populations before comparing bars.")


st.set_page_config(page_title="Petrobras 3W · Project dashboard", page_icon="📈", layout="wide")
st.sidebar.markdown("**Petrobras 3W**\n\nOffshore oil-well time series")
st.navigation({
    "Project": [st.Page(overview, title="Overview", default=True)],
    "A · Sensor forecasting": [st.Page(a_methods, title="Methods", url_path="a-methods"),
                                st.Page(a_results, title="Results", url_path="a-results")],
    "B · Fault forecasting": [st.Page(b_methods, title="Methods", url_path="b-methods"),
                               st.Page(b_results, title="Results", url_path="b-results")],
    "C · Anomaly detection": [st.Page(c_methods, title="Methods", url_path="c-methods"),
                               st.Page(c_results, title="Results", url_path="c-results")],
}).run()
