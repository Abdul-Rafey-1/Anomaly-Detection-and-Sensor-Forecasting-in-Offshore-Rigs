# Final Project Report

**Air University · Department of Creative Technologies · FCAI, Islamabad**  
**DS-473 Time Series Analysis · Group No. 7**  
**Cover title:** Early Warning and Anomaly Detection for Offshore Oil and Gas Assets  
**Members:** Abdul Rafey Arfan (242851), M. Abdur Rahman Khan (242855), Muhammad Ahmed Junaid (242843), Muhammad Imran Anwari (249548)

The [Word report](FINAL_PROJECT_REPORT.docx) and [PDF report](FINAL_PROJECT_REPORT.pdf) reproduce the original proposal's Air University cover layout and logo. Its assignment line is updated to **Final Project Report**. The body documents only completed Petrobras 3W work.

## Abstract

This study compares short-horizon sensor forecasting, advance fault warning, and anomaly detection on real Petrobras 3W oil-well recordings. The archive includes 1,119 real recordings from 40 wells. Chronological histories, well-based evaluation, and explicit treatment of overlapping recordings preserve the timing of each task. Validation favored a first-order autoregressive model on differenced pressure and persistence for temperature at 5 and 30 seconds. For advance warning, experiments expanded the sensor set, fault classes, history lengths, classifier families, and use of forecast residuals. Across these comparisons, scarce confirmed-normal lead-in and inconsistent pre-fault signals limited reliable warning at acceptable false-alarm rates. Anomaly detection provided stronger event-level evidence: a rolling variability detector identified 89 of 95 eligible validation events while meeting both pooled alarm limits. Event-level results are interpreted alongside detection delay, observation-level recall, and performance by well. The study identifies which sensor behaviors support short-term prediction and abnormal-operation detection, and where earlier warning requires stronger pre-onset evidence.

**Index Terms—**Anomaly detection, early warning, oil wells, Petrobras 3W, time-series forecasting.

## I. Introduction

Pressure and temperature streams can answer three different monitoring questions. Module A predicts what a sensor will read in the next few seconds. Module B estimates whether a first abnormal observation will arrive within a future warning horizon while the well is still confirmed normal. Module C determines whether current operation is abnormal. The Petrobras 3W archive supplies labelled multivariate well recordings for comparing these tasks [1], [2]. Distinguishing the observation time from the prediction target is central to the study: sensor prediction error is available when the target reading arrives, whereas a successful advance warning must start before the first labelled fault observation.

Advance warning was the most demanding part of the project. The investigation progressed from a two-sensor baseline to expanded tree models, class and sensor eligibility studies, and longer histories with causal residual features. Each change addresses a different question: whether the input contains a precursor, whether a model can rank that precursor, and whether a threshold can turn the ranking into useful warnings.

## II. Data and Experimental Design

### A. Recordings and annotations

The local archive contains 2,228 Parquet recordings and 76,587,318 observations. It contains 1,119 real recordings with 32,872,250 observations from 40 wells, 1,089 simulated recordings, and 20 hand-drawn recordings. Model comparisons use real recordings. Folder categories identify normal recordings and nine fault classes; observation labels distinguish confirmed normal (0), developed faults (1–9), transient stages (100 plus class where available), and unknown intervals. The initial 3,600 rows of real recordings have unknown class and state. File timestamps use a one-second grid, while individual instruments can repeat values or be unavailable [2].

### B. Causal preprocessing and well assignment

The original Module B split assigned 18, 4, and 4 wells to training, validation, and test, respectively, for folders 0, 2, 7, and 8. Expansion preserved those assignments and used 23, 5, and 6 wells. Module C used 29 training wells, five validation wells, and six reserved wells; six additional training wells contributed normal reference history. Each recording remained separate. Earliest-start ownership resolved overlapping intervals; among 25,109,164 rows in the original selected population, 23,199,754 distinct well-seconds counted toward exposure. Instance, timestamp, source, well, and label remained traceable and were excluded from the predictor columns [2].

Histories end at the prediction origin. Nonfinite values are treated as missing, with no backward filling or interpolation. A diagnostic flag marks a sensor after 300 elapsed seconds of identical consecutive finite values; a change or missing reading resets it. The flag leaves readings intact. A five-second trailing aggregation trial placed 47 of 55 training onsets between bin endpoints and smoothed short changes, supporting native sampling as the main design. The original sensor pair (S2) uses P-TPT pressure and T-TPT temperature. The extended set (S5) adds P-ANULAR, P-MON-CKP, and P-JUS-CKGL. The main missing-aware rule requires complete histories from any two S5 channels [2].

## III. Time-Series Analysis and Sensor Forecasting

### A. Exploratory and statistical analysis

Training analysis compared normal, transient, and developed segments using time plots, rolling means and standard deviations, rates of change, and Pearson, Spearman, and cross-lag correlations. For example, class 2 showed a median normal-to-developed pressure decrease of 7.98 MPa in seven supported recordings. This describes the labelled transition and motivates analyzing the earlier history separately. Cross-sensor dependence varied across segments, so a universal pressure-to-temperature lag was not adopted [2].

The augmented Dickey–Fuller and Kwiatkowski–Phillips–Schmidt–Shin tests provided complementary checks for level stationarity. Five of 12 native sensor series supported level stationarity under both tests; one more did so after first differencing. Autocorrelation and partial autocorrelation showed strong short-lag dependence, with a lag-one pressure autocorrelation of 0.986 in the example in Fig. 1. A detrended periodogram and repeated autocorrelation peaks screened periods of 5–150 seconds. No series satisfied the full recurrence criterion, supporting nonseasonal candidates for the evaluated segments (Fig. 2) [2].

![Short-lag autocorrelation of normal training pressure.](../outputs/figures/final_report/04_pressure_acf.png)

![Detrended pressure periodogram used to screen short cycles.](../outputs/figures/final_report/06_pressure_periodogram.png)

### B. Forecast construction and results

Seven contiguous normal segments of 1,200 seconds supplied pressure and temperature examples. The first 600 readings fit or initialized each model. Forecasts were issued at 39 common origins per model, sensor, and recording, spaced 15 seconds apart. Naive persistence held the most recent value. Simple exponential smoothing (SES) fitted a level update by minimizing one-step squared error. Holt fitted a level and additive slope. Autoregressive integrated moving average (ARIMA) candidates used small orders, with autoregressive coefficients fitted using Burg estimation. The drift variant used the mean historical increment. Multistep paths used observations through issuance and returned to the original sensor units (Fig. 3) [2], [3].

![Pressure forecasts from a common origin and their observed target path.](../outputs/figures/final_report/09_pressure_forecast.png)

Mean absolute error (MAE) retains sensor units and root mean square error gives more weight to large misses. Mean absolute scaled error (MASE) divides absolute forecast error by the fitting prefix’s mean absolute one-step change. Validation MASE selected the family and order, with simpler models winning ties. Table I reports the selections and supplementary test MAE. SES matched persistence because its fitted level weight was one. Holt’s slope improved five-second test MAE for both sensors, illustrating when continuation of a trend is useful. Stable, trending, and fluctuating histories helped interpret errors. Residual autocorrelation and Ljung–Box tests checked remaining dependence; local fitting on past readings was part of the evaluation [2].

**Table I. Sensor forecasting results**

| Sensor / h | Selected model | Val. MASE | Test MAE |
|---|---|---|---|
| P-TPT / 5 s | ARIMA(1,1,0) | 3.562 | 1,549.50 Pa |
| P-TPT / 30 s | ARIMA(1,1,0) | 33.505 | 2,434.03 Pa |
| T-TPT / 5 s | Persistence | 1.331 | 0.004650 °C |
| T-TPT / 30 s | Persistence | 7.312 | 0.011424 °C |

## IV. Advance Fault Forecasting

### A. Targets, baseline, and model development

The original binary task used a 60-second S2 history (61 timestamps) on a 15-second origin grid. Each positive input was confirmed normal and had an owned first transient or developed onset strictly after the origin and at or before the 60- or 300-second horizon endpoint. Every negative had an observed, owned, confirmed-normal future through the horizon. Censoring, unknown labels, and ownership gaps excluded ambiguous examples. The five predictors per gauge were the last value, mean, standard deviation, net change, and greatest absolute one-second change. Multiple positive windows could correspond to one physical event [2].

The original Random Forest (RF) [4] compared level and change features, using 64 trees, maximum depths 4 or 8, and balanced bootstrap weights. Training retained all positives and a seeded 5% sample of negatives; evaluation kept all eligible origins. Validation average precision (AP) selected the original models, and the best validation origin F1 selected each threshold before supplementary test evaluation. The later studies compared RF, XGBoost [5], and LightGBM [6] in three well-grouped folds. They screened longer histories of 120 and 300 seconds, additional sensors, feature blocks, class and well balancing, and a missingness-only control. Features added slopes, first-difference variability, lag dependence, and cross-sensor contrasts. Weighted, subsampled model outputs were ranking scores rather than calibrated probabilities [2].

Stage 8D extended eligibility to fault classes 1, 5, 6, and 9 alongside 2, 7, and 8. Classes 3 and 4 lacked usable confirmed-normal lead-in for this task. The expanded experiment yielded 79 training, 12 validation, and 16 reserved-test events. Candidate alarm thresholds came from out-of-fold scores and had to satisfy 0.25 false episodes per normal hour and 1% of normal origins flagged. A new contiguous above-threshold episode had to start within the pre-onset warning window to count. The earliest such start determined lead time. Normal exposure was credited up to one origin stride and truncated at monitoring boundaries. An episode already active before the window did not earn warning credit. These rules separate a useful alert from a score that stays elevated for long periods [2].

### B. Longer histories and forecast residuals

For gradual classes 6–9, Stage 8F used right-aligned one-minute means, a 30-minute input, and a 15-minute horizon. It compared raw, fixed local, and trailing normalization. The trailing mean and sample scale came from the preceding 30 minutes, disjoint from the input, and were applied to the entire input. Features captured baseline-relative levels, variability, slopes, and pressure relationships. One-step forecasts from past data supplied residual mean, variability, and directional cumulative-sum features. RF-A used temporal features, RF-B added residuals, and RF-C added instrumentation indicators. Z-score, exponentially weighted moving average (EWMA), and cumulative sum (CUSUM) supplied statistical alarm comparisons [2].

Each well’s earliest qualifying normal period supported a separate four-hour calibration block. Evaluation began after data for the final calibration target had matured and a fresh reference and input history had accumulated. Thresholds and persistence rules used development evidence with whole-well exclusions. The 60-minute-input, 30-minute-horizon secondary comparison tested whether extending context and lead improved warning. Shared-population comparisons used common monitoring opportunities, while full-population metrics retained each method’s coverage. The paired whole-well bootstrap used 2,000 resamples of saved predictions, preserving dependence among events and windows from the same well [2].

### C. Warning performance and interpretation

Table II shows representative alarm results. The original one-minute forest did issue short warnings: the three successful leads were 28–31 seconds. The expanded five-minute forest ranked validation positives above their prevalence (0.01785 AP versus 0.00164), yet its frozen rule supplied no warnings on the 12 eligible validation events. The XGBoost and LightGBM finalists also missed those events (Fig. 4). This makes the ranking-versus-alarm distinction concrete: a score can separate some origins without placing a new alert at the right time under the adopted burden constraints [2].

**Table II. Representative advance-warning results**

| Experiment | Warned / eligible | False episodes/h |
|---|---|---|
| Original RF, 60 s test | 3 / 11 | 1.403 |
| Expanded RF, 300 s validation | 0 / 12 | 0.000 |
| Long-context upward Z-score | 8 / 32 | 0.436 |
| Long-context RF-A / RF-B / RF-C | 3 / 2 / 4 of 32 | 0.283 / 0.841 / 0.844 |
| Secondary RF-B, 30-min horizon | 5 / 23 | 0.368 |

![Grouped classifier comparison for the expanded warning experiment.](../outputs/figures/stage8d_classifiers.png)

The main long-context comparison retained 32 events on shared calibrated monitoring. RF-B’s AP difference versus RF-A was +0.00047 (95% whole-well interval −0.00180 to +0.00407), so the residual block did not show a clear incremental gain. The secondary setup produced five successful warnings, all within the last 15 minutes before onset. Limited confirmed-normal history, rare eligible onsets, unavailable channels, and varying pre-fault behavior across wells constrained the usable signal. In several training examples, the larger sensor shifts appeared after the first abnormal label, as illustrated in Fig. 5. The team also reports exploratory work with long short-term memory (LSTM) models. The project archive contains the settings and results for the tree-based and statistical comparisons reported here [2].

![Pressure around an observed class-2 transition in a training recording.](../outputs/figures/final_report/07_class2_pressure_onset.png)

## V. Anomaly Detection

### A. Causal inputs and detectors

Module C treats transient and developed observations as abnormal, confirmed normal as normal, and unknown observations as unlabelled for scoring. A trailing 60-second history (61 timestamps) stays inside one contiguous native recording and can include abnormal observations. The feature set uses current level, sample standard deviation, ordinary least-squares slope, recent-minus-full-window mean, and maximum absolute one-second rate for each S5 sensor, plus one pressure contrast and two correlations (28 features). A global reference uses confirmed-normal training histories. A local option uses an earlier 300-second contiguous confirmed-normal commissioning block; archived labels serve as a proxy for an independently certified normal period. The main any-two-channel rule retained 319 training and 95 validation events, compared with 75 and 12 under fixed local commissioning [2].

Statistical candidates included rolling and robust Z-scores, EWMA, two-sided CUSUM, rolling variability, and fixed or adaptive references. The Stage 9C training selection was robust rolling Z-score, based on the preceding median and median absolute deviation (MAD). The rolling standard deviation comparator divides each channel’s current 61-reading standard deviation by a training-derived volatility floor and uses the largest eligible channel score. Its frozen cutoff was 100.765 (99.9th percentile of out-of-fold normal scores) with a single exceedance sufficient to alert [2].

The residual branch fitted Naive, SES, Holt, and low-order ARIMA on confirmed-normal blocks with disjoint error-reference blocks. It scored an observed reading minus its previously issued forecast, centered and scaled against normal residuals, using either the instantaneous magnitude or a rolling residual error. The refinement compared scale floors, sensor aggregation, and fixed versus updating reference behavior. Its selected instantaneous S5 maximum used a sensor-specific MAD floor and cutoff 394.871. Isolation Forest [7] learned normal feature structure from training windows, using fold-fitted median imputation and robust scaling. Continuous anomaly scores were calibrated with the project’s normal-only thresholds rather than the library’s default binary rule. Missingness-only and constant-score baselines checked instrumentation effects and AP against prevalence [2].

### B. Alarm rules and validation findings

Threshold grids used out-of-fold normal score quantiles with instantaneous and persistent rules such as three exceedances in five consecutive seconds. Selection checked both pooled training limits: 0.25 false episodes per normal hour and 1% of normal seconds flagged. The full chronological alarm sequence was computed before applying shared-monitoring masks. A new episode starting during eligible normal operation counted as a false episode, and any continuing flagged normal second counted toward normal time flagged. An event hit required an active alert during its labelled abnormal interval; physical delay required an observable onset with score support and a new alert during abnormality. Events already abnormal at first eligible monitoring could count for event detection but received no physical onset delay. Whole-well bootstrap intervals conditioned on the frozen scores and settings [2].

**Table III. Frozen anomaly detection on validation**

| Detector | Hits / monitored | False episodes/h | Normal flagged |
|---|---|---|---|
| Rolling SD | 89 / 95 | 0.07988 | 0.361% |
| Robust rolling Z | 5 / 95 | 0.099 | 0.034% |
| Naive residual | 1 / 95 | 0.001 | <0.001% |
| Local Isolation Forest | 2 / 12 | 0.001 | 0.001% |
| Refined residual | 88 / 95 | 31.056 | 5.457% |

Rolling standard deviation gave the strongest pooled research result under the two limits (Table III and Fig. 6). It detected eight of the 12 observable-onset events, with a median delay of 171.5 seconds among detections. Observation recall was 3.896%, which shows that the detector often flagged only a small part of an event. Class 4 contributed 81 detections from the same well, and two wells exceeded the episode-rate limit individually. The local Isolation Forest result is reported against its 12 monitored events, keeping the commissioning requirement visible. The refined residual score recovered many events but at a much greater alarm burden. These are supplementary validation comparisons. The six reserved Module C test wells remain unevaluated [2].

![Frozen statistical detector comparison on Module C validation.](../outputs/figures/phase_09/9c/validation_comparison.png)

## VI. Discussion and Conclusion

The experiments distinguish three kinds of evidence. Near-term sensor continuity supported ARIMA for pressure and persistence for temperature. Larger changes around labelled faults supported anomaly detection, particularly the rolling variability score. Advance warning required those changes to be visible before onset while keeping alerts manageable. Expanding sensors, classes, and history, and comparing RF, XGBoost, LightGBM, statistical alarms, and residual features tested several plausible ways to recover that earlier signal. Across the evaluated populations, the gains in ranking or coverage did not translate to dependable early alerts.

The project’s contribution is a reproducible comparison of sensor prediction, pre-onset warning, and detection under causal timing and well-level evaluation. The practical next evidence would come from more independently monitored wells with confirmed pre-onset history and a frozen prospective alarm rule. The repository contains the notebooks, configuration, stage methods, and saved tables used in the report [2].

## References

[1] R. E. V. Vargas et al., “A realistic and public dataset with rare undesirable real events in oil wells,” J. Pet. Sci. Eng., vol. 181, Art. no. 106223, 2019, doi: 10.1016/j.petrol.2019.106223.

[2] Group 7, “Fault Forecasting and Anomaly Detection in Offshore Oil Wells,” Air University, Islamabad, Pakistan, software, notebooks, and stage reports, 2026. [Online]. Available: https://github.com/Abdul-Rafey-1/Fault-Forecasting-in-Offshore-Rigs

[3] R. J. Hyndman and G. Athanasopoulos, Forecasting: Principles and Practice, 3rd ed. Melbourne, Australia: OTexts, 2021. [Online]. Available: https://otexts.com/fpp3/

[4] L. Breiman, “Random forests,” Mach. Learn., vol. 45, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

[5] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[6] G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in Advances in Neural Information Processing Systems, vol. 30, 2017.

[7] F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation forest,” in Proc. IEEE Int. Conf. Data Mining, 2008, pp. 413–422, doi: 10.1109/ICDM.2008.17.
