# Final Project Report

**Air University · Department of Creative Technologies · FCAI, Islamabad**  
**DS-473 Time Series Analysis · Group No. 7**  
**Cover title:** Early Warning and Anomaly Detection for Offshore Oil and Gas Assets  
**Members:** Abdul Rafey Arfan (242851), M. Abdur Rahman Khan (242855), Muhammad Ahmed Junaid (242843), Muhammad Imran Anwari (249548)

The [Word report](FINAL_PROJECT_REPORT.docx) and [PDF report](FINAL_PROJECT_REPORT.pdf) reproduce the original proposal's Air University cover layout and logo. Its assignment line is updated to **Final Project Report**. The body documents only completed Petrobras 3W work.

## Abstract

This project studied three distinct tasks on real Petrobras 3W oil-well recordings: short-horizon sensor forecasting (Module A), advance warning before the first labelled fault observation (Module B), and anomaly detection after abnormal operation begins (Module C). The local archive contains 1,119 real recordings from 40 distinct real wells. Evaluation groups were whole wells; ownership flags avoided double-counting overlapping recordings. Training-only exploratory analysis found strong serial dependence but no convincing common short seasonal period. Validation selected ARIMA(1,1,0) for pressure and Naive persistence for temperature at both 5- and 30-second sensor horizons. Expanded sensors, temporal features, longer histories and several classifiers did not establish reliable advance fault forecasting. For anomaly detection, rolling standard deviation detected 89/95 validation event recordings under pooled limits of 0.25 false alarm episodes per normal hour and 1% normal seconds flagged. However, 81 detections were class 4 on one well, and two validation wells individually exceeded the episode-rate limit. Validation was examined repeatedly, and the six reserved Module C test wells were not scored. These are research findings, not an operational alarm claim.

**Keywords—** Petrobras 3W, well-based evaluation, ARIMA, Random Forest, anomaly detection, false alarms.

## I. Introduction

Oil-well sensors can support three distinct tasks: predict their next readings, warn before a labelled fault begins, or detect abnormal operation after it starts. These tasks use different targets and timing. An alarm after a fault starts is not an advance warning. This report evaluates all three on Petrobras 3W [1], using the saved reports and fixed well ownership rules [2]–[5]. The original proposal also mentioned other datasets, change-point methods, neural networks and a dashboard; they are not completed experiments in this report.

## II. Data and experimental design

The local archive contains 2,228 Parquet recordings and 76,587,318 observations. Of these, 1,119 recordings and 32,872,250 observations are real, from 40 distinct real well IDs; 1,089 recordings are simulated and 20 hand-drawn [2]. Only real recordings enter the fitted comparisons. Folder 0 contains normal recordings and folders 1–9 identify nine fault types. A folder is a recording-level category: a fault-folder recording can contain normal observations. Observation labels separately distinguish class 0 confirmed normal, developed faults 1–9, transient codes 100 plus fault class where supplied, and unknown intervals. The initial 3,600 rows of each real recording have unknown class and state and were never treated as confirmed normal. Exported timestamps are exactly one second apart within each file; a regular historian grid does not prove every instrument updated each second [2].

The initial Module B baseline assigned 18/4/4 wells to train/validation/test for classes 0, 2, 7, and 8 [3]. Expansion preserved these assignments and allocated additional wells, yielding 23/5/6 wells for that experiment; its eligible fault events were 79/12/16 [4]. Module C used 29 training, five validation, and six reserved test wells after six additional wells were admitted for training-side normal-reference use [5]. Each recording remained a separate time series. Ownership flags prevent overlapping files from contributing duplicated well-seconds. Only real recordings were modelled.

Across the original selected recordings, 25,109,164 rows covered 23,199,754 distinct well-seconds. The ownership rule therefore removed 1,909,410 repeated seconds from exposure accounting without deleting source rows [3]. Every model window stayed within one recording, known timestamps and its ownership interval; labels and well identifiers were metadata, not sensor predictors. Positive fault-forecasting targets required a wholly confirmed-normal input and a first abnormal onset inside a future horizon. Negative targets required a known, confirmed-normal future. By contrast, anomaly-detection windows could contain normal or abnormal history; only normal-reference fitting windows had to be wholly confirmed normal.

P-TPT is transducer pressure in Pa and T-TPT is temperature in °C. The original Module B pair was selected on training completeness and variation. The later S5 set added P-ANULAR, P-MON-CKP and P-JUS-CKGL, with at least two complete sensor histories required. Missing optional channels remained missing; genuine spikes and potentially frozen readings were not automatically removed. No backward filling or future interpolation was used. A complete S2 control retained only the original two gauges [3], [6].

## III. Methods

Training-only exploratory analysis used native sensor lines, confirmed-normal, transient and developed stages, missingness, rolling means and standard deviations, rates of change, Pearson and Spearman correlations, and pressure–temperature cross-correlation [6]. The median paired within-recording normal-to-developed change for class 2 was −7.98 MPa in P-TPT and −105.26 °C in T-TPT across seven supported recordings. For class 8, pressure rose 3.06 MPa across eight and temperature fell 34.74 °C across seven. These are post-onset descriptions, not demonstrated five-minute predictors; class 7 had only three complete stage pairs [6].

ADF tests a unit-root null and KPSS tests the contrasting level-stationarity null. On six independent training-well segments, five of 12 native sensor series met both criteria for level stationarity at 5%. Of seven rechecked after first differencing, only one then met both criteria; conflicting ADF/KPSS evidence remained inconclusive. On normal WELL-00005, P-TPT level ACF at lag one was 0.986 and PACF at lag two was −0.833. Such short-lag dependence motivated small ARIMA candidates but did not identify a unique order. Pressure–temperature level Pearson correlation ranged from −0.17 to +0.98 across selected segments. Four of six strongest level cross-correlation peaks fell on the ±30-second search boundary, so no universal pressure-to-temperature delay was adopted [6].

The detrended periodogram and repeated ACF peaks were screened for periods of 5–150 seconds. None of 12 diagnostic series passed the full recurrence criterion. A 20-minute segment cannot rule out long operating cycles, but the observed evidence did not justify STL, MSTL or SARIMA fits [6]. The standalone raw lines, differences, ACFs and periodogram in Figs. 1–6 preserve the visible evidence for these choices.

**Module A method.** Seven normal, contiguous 1,200-second segments from seven real wells supplied P-TPT and T-TPT examples. Each model used the first 600 readings for local fitting or initialization. Origins then advanced every 15 seconds, giving 39 identical origins per model, sensor and recording for 5- and 30-second forecasts. A multi-step path never used intervening future readings. Naive held the most recent level. SES fitted its smoothing weight on historical one-step error; Holt fitted a level and slope. Deliberately small ARIMA candidates included pressure (1,0,0), (2,0,0), (0,1,0) and (1,1,0), and temperature (0,1,0), (1,1,0) and (2,1,0), with a limited drift check. Differencing stayed inside the fitted recurrence and predictions returned to original units. Seasonal models were not fitted. The family/order choice used validation MASE, with exact ties favouring simpler models. Held-out wells still allowed local fitting from past readings before each origin; this was not a zero-history global transfer test [7].

MAE measures average absolute error in Pa or °C; RMSE weights larger misses; MASE scales by each recording's mean absolute naive one-second change in its fitting prefix. A quiet well can therefore receive more relative weight under MASE than under pooled MAE. Causal one-step residuals were actual readings minus forecasts issued before those readings. Residual ACF and Ljung–Box tests checked remaining dependence. The standalone pressure and temperature paths in Figs. 9 and 10 show all four models from one origin on one time axis [7].

**Module B method.** The first binary Random Forest used P-TPT and T-TPT with a trailing 60-second input containing 61 timestamps. Per sensor, causal features were latest value, rolling mean, standard deviation, net change and maximum absolute one-second change. Positive origins were wholly confirmed normal and had first transient or developed onset strictly inside the next 60 or 300 seconds. A negative needed a fully known normal future. Censored, unknown, post-onset and duplicated origins were excluded; prediction origins advanced every 15 seconds. Adjacent positive windows remained one event, not many independent faults [9].

Later training-only sensor work compared S2, S4, S5 and S6, histories of 60, 120 and 300 seconds, and basic, expanded univariate, cross-sensor and missingness feature groups. Slope, first-difference variability, autocorrelation, pressure contrasts and historical cross-correlations were calculated causally. Missingness-only controls tested instrumentation bias. Random Forest, XGBoost and LightGBM were compared using grouped training-well folds, with shortlisting on development wells rather than random window-level splitting [11], [12]. The Stage 8D expansion added eligible classes 1, 5, 6 and 9 to the original classes 2, 7 and 8; classes 3 and 4 lacked confirmed-normal lead-in for advance forecasting. The expanded design retained 79 training, 12 validation and 16 reserved-test events without scoring its reserved test wells [4].

The separate Stage 8F gradual-fault research used classes 6–9, S5 with any two complete channels, right-aligned one-minute means, a 30-minute history and a 15-minute future horizon. Its compact block measured baseline-relative mean shifts, variability, slopes, recent-versus-long means and selected pressure relationships. A second block used genuine one-step forecast residual means, variability and directional CUSUM. RF-A used temporal features, RF-B added residual features, and RF-C added explicit missingness. Separate statistical Z-score, EWMA and CUSUM alarms supplied simple baselines. Each well's earlier certified normal period initialized normalization, forecasters and a nonoverlapping four-hour threshold-calibration block. The nominal constraints were at most 0.25 false episodes per normal hour and 1% normal origins flagged. Outer folds excluded entire wells. A new alarm episode had to start inside the warning horizon to earn event credit; an alarm already active earlier did not [8].

**Module C method.** Detection targets were normal=0 and transient/developed abnormal=1; unknown rows were excluded. Unlike Module B, detection input history could itself be abnormal. Classes 3 and 4 could contribute to pointwise detection even if no normal pre-fault lead-in existed. Native one-second sampling and a primary trailing 60-second, 61-timestamp context preserved rapid transitions; 120- and 300-second histories were limited sensitivity checks. The 28 Stage 9B causal features described level, mean, variation, slope, recent movement, extreme rate and cross-sensor relationships, with missingness held in a separate diagnostic group. Training-normal references used confirmed-normal training wells only. A fixed local alternative required earlier independently certified normal commissioning, which restricted coverage [5], [15].

Stage 9C compared rolling and robust Z-scores, EWMA control charts, two-sided CUSUM, rolling SD and variance, fixed reference deviations, single sensors, complete S2 and missing-aware S5. Training-derived scale floors protected near-zero MAD and SD. Stage 9D generated genuine Naive, SES, Holt and low-order ARIMA forecast residual scores after observing each target; Stage 9F compared standardization and fixed-versus-updating references. Stage 9E fitted Isolation Forest exclusively to sampled confirmed-normal training windows, with fold-fitted imputation and robust scaling; its continuous scores were calibrated separately rather than using the library's default contamination decision. Well-grouped out-of-fold training selected configurations and thresholds before repeatedly inspected validation scoring [16]–[19].

Evaluation included pointwise precision, recall, F1, ROC-AUC and average precision (AP) against positive prevalence; event recall; new false alarm episodes per eligible normal hour; normal seconds flagged; and physical delay only when an onset was actually observed. Left-censored events could contribute to pointwise and event detection but never received an invented onset-delay timestamp. A low episode count alone was insufficient if an alert stayed active across many normal seconds [5], [16].

## IV. Results

**Table I—Module A validation selections and supplementary test MAE.**

| Sensor | Horizon | Validation-selected model | Validation MASE | Test MAE |
|---|---:|---|---:|---:|
| P-TPT | 5 s | ARIMA(1,1,0) | 3.562 | 1,549.50 Pa |
| P-TPT | 30 s | ARIMA(1,1,0) | 33.505 | 2,434.03 Pa |
| T-TPT | 5 s | Naive | 1.331 | 0.004650 °C |
| T-TPT | 30 s | Naive | 7.312 | 0.011424 °C |

SES estimated a smoothing weight of one on every Module A fit and matched Naive; temperature's drift-free ARIMA(0,1,0) tied them. Holt reduced pooled five-second **test** MAE to 1,412.78 Pa and 0.003357 °C, but its validation MASE was higher than the selected models at that horizon. The test evidence consists of one normal segment from each of two wells and did not change selection [7].

At 30 seconds, pressure ARIMA had validation MAE 8,840.32 Pa versus 8,724.49 Pa for Naive but lower validation MASE (33.505 versus 36.789); per-recording scaling weighted the quieter validation well differently. On test WELL-00003, selected pressure residuals had mean −0.004 Pa, SD 21.14 Pa and lag-20 Ljung–Box p = 0.996. Pressure on WELL-00022 and temperature on both test wells retained significant residual dependence. These checks support a narrow comparison of short normal segments, not a universal sensor model [7].

Module B did **not** demonstrate reliable early fault forecasting. In the expanded Stage 8D experiment, the five-minute S5 Random Forest warned on 10/79 grouped training events but 0/12 validation events; the one-minute forest warned on 3/79 grouped events and 0/12 validation events [4]. In the original supplementary test comparison, the two-sensor Random Forest warned on 3/11 eligible events at one minute while flagging 53.08% of normal origins on its full population. The frozen expanded XGBoost warned on 0/12 test events [9]. The later long-context comparison warned on only 2/32 shared events with residual-augmented Random Forest and exceeded the evaluation alarm limits; adding forecast-residual features did not establish a benefit [8]. The six expanded reserved test wells were not scored in Stage 8D or Stage 8F.

The expanded five-minute Random Forest's validation AP of 0.017848 exceeded its 0.001639 positive prevalence, yet its frozen threshold produced no warning for any of the 12 validation events. Its one-minute AP was 0.000320 versus 0.000328 prevalence. XGBoost and LightGBM finalists also missed all 12 validation events at the investigated horizons. Thus ranking above a constant score was insufficient to establish a useful alert policy. The two-sensor original test comparison used different eligible populations: one-minute Random Forest covered 11 events and XGBoost 12, so coverage and event recall must not be silently pooled [4], [9].

In Stage 8F, 58 gradual-class development events entered eligibility assessment. The main 30-minute/15-minute design retained 55 events on 20 wells before local references, 53 after trailing normalization and 47 after forecaster initialization; only 32 reached the final shared calibrated alarm comparison. On those 32, upward Z-score warned on eight at 0.436 false episodes per normal hour and 7.86% normal flags. RF-A/B/C warned on 3/2/4 at 0.283/0.841/0.844 per hour and 2.14%/9.67%/8.20% normal flags. No physical alerting method met both primary evaluation constraints. RF-B minus RF-A AP was +0.00047 with a whole-well bootstrap 95% interval of −0.00180 to +0.00407, so residual features did not show a defensible gain. The 60-minute/30-minute secondary RF-B monitored 23 events and warned on five at 0.368 episodes per hour and 7.39% normal flags; its successful warnings were all within 15 minutes, giving no demonstrated extra lead from the longer horizon [8], [13].

**Table II—Selected Module C validation findings, full eligible populations.**

| Detector | Events detected / monitored | AP / prevalence | False episodes/h | Normal seconds flagged |
|---|---:|---:|---:|---:|
| Rolling standard deviation | 89/95 | 0.676 / 0.310 | 0.07988 | 0.361% |
| Robust rolling Z-score | 5/95 | 0.418 / 0.310 | 0.099 | 0.034% |
| Naive forecast residual | 1/95 | 0.379 / 0.310 | 0.001 | 0.000% (rounded) |
| Local Isolation Forest | 2/12 | 0.632 / 0.177 | 0.001 | 0.001% |
| Refined updating residual detector | 88/95 | 0.566 / 0.310 | 31.056 | 5.457% |

Rolling standard deviation is the strongest **research detector** under the pooled 0.25 false episodes/h and 1% normal-flag constraints [5], [16]. It detected 81/83 class-4 events, all from one validation well, and eight of 12 observable-onset events; median delay for those detections was 171.5 s. Two validation wells individually exceeded 0.25 false episodes/h. Event detection can happen long after onset, and 83 class-4 events were left-censored. Thus 89/95 event recall alone overstates general detection quality. **Fig. 12** shows the saved validation comparison. Module C did **not** evaluate the six reserved test wells.

The Stage 9B S5 any-two rule supported 319 training and 95 validation event recordings at the native 60-second context; fixed local commissioning reduced coverage to 75 and 12. Rolling SD detected 89/95, but recalled only 3.896% of all abnormal validation observations. Its AP was 0.676 versus 0.310 prevalence. The primary Stage 9D Naive residual method found just 1/95, with one physical onset delay of 22,249 seconds. Stage 9F's refined updating residual method found 88/95 but produced 31.056 false episodes per normal hour and flagged 5.457% of normal seconds, violating both limits. Local Isolation Forest detected 2/12 monitored events with a median onset delay of 59,198 seconds; its smaller population cannot be compared with 95-event methods by AP alone. The missingness-only control detected none of 95 events despite an AP of 0.573, showing why score ranking and alarm decisions must be distinguished [5], [15]–[19].

Among rolling SD's 89 detections, 81/83 class-4 recordings were already abnormal at the first eligible observation and all belonged to one well. Of the 12 observable-onset events, eight generated a new detected alarm, with median delay 171.5 seconds. The per-well rates reached 0.287 and 2.103 false episodes per normal hour on two validation wells even though the pooled rate was only 0.07988. A method can meet a pooled operating point and still be burdensome for individual wells. The five validation wells had already been inspected repeatedly; these are supplementary findings, and the six reserved test wells remain unscored [5], [16].

## V. Discussion and limitations

Sensor forecasting accuracy did not translate into dependable advance fault warning. Class imbalance, few independent fault wells, missing or frozen channels, instrumentation patterns, and weak or inconsistent pre-fault changes all constrain Module B. Module A's overlapping forecast origins and two local test fits limit transfer claims. Module C's high pooled rolling-variability event count is dominated by one left-censored class on one well, while false-alarm limits fail on two wells. Repeated validation inspection makes Module C findings supplementary. The study therefore supports method comparison and further independent evaluation, not field deployment.

## VI. Conclusion

ARIMA(1,1,0) for pressure and Naive for temperature were the validation-selected short-horizon sensor forecasters. Expanded sensors, histories, classifiers, and residual features did not establish reliable advance fault forecasting. Rolling standard deviation was the best saved Module C research detector under pooled validation limits, with major concentration and transfer limitations. The six reserved Module C test wells remain unevaluated.

## VII. Separate figures and brief interpretations

Each time-series image is a separate, single graph drawn from a saved training example or frozen forecast path. These illustrative traces do not add new model evaluations.

![Fig. 1. Normal P-TPT on training WELL-00005.](../outputs/figures/final_report/01_normal_pressure.png)

**Fig. 1 —** Pressure stays within a narrow local range during this 20-minute normal segment; its level is well-specific.

![Fig. 2. Normal T-TPT on training WELL-00005.](../outputs/figures/final_report/02_normal_temperature.png)

**Fig. 2 —** Temperature moves even under a normal label, motivating a historical rather than fixed global comparison.

![Fig. 3. First differences of normal P-TPT.](../outputs/figures/final_report/03_pressure_difference.png)

**Fig. 3 —** One-second changes expose short movements hidden by the pressure level but do not prove stationarity.

![Fig. 4. P-TPT level autocorrelation on WELL-00005.](../outputs/figures/final_report/04_pressure_acf.png)

**Fig. 4 —** Strong short-lag dependence motivates low-order AR candidates and shows why adjacent windows are correlated.

![Fig. 5. T-TPT first-difference autocorrelation on WELL-00005.](../outputs/figures/final_report/05_temperature_difference_acf.png)

**Fig. 5 —** Temperature increments retain short-lag correlation after differencing, so one transformation does not remove all structure.

![Fig. 6. Detrended pressure periodogram on WELL-00005.](../outputs/figures/final_report/06_pressure_periodogram.png)

**Fig. 6 —** A largest spectral peak is only a candidate cycle; no tested segment passed the full recurrence screen.

![Fig. 7. Class-2 pressure near observed onset on training WELL-00009.](../outputs/figures/final_report/07_class2_pressure_onset.png)

**Fig. 7 —** Pressure declines after the first abnormal label, illustrating detection evidence rather than a pre-onset warning.

![Fig. 8. Class-8 temperature near observed onset on training WELL-00019.](../outputs/figures/final_report/08_class8_temperature_onset.png)

**Fig. 8 —** Temperature cools during this hydrate transient, but a single event cannot establish a general precursor.

![Fig. 9. Pressure history and saved 30-second forecasts at one origin.](../outputs/figures/final_report/09_pressure_forecast.png)

**Fig. 9 —** Holt extrapolates a recent rise while Naive and SES remain flat, with all paths issued at the same causal origin.

![Fig. 10. Temperature history and saved five-second forecasts at one origin.](../outputs/figures/final_report/10_temperature_forecast.png)

**Fig. 10 —** Holt follows a short rise while Naive, SES and drift-free ARIMA overlap at the latest value.

![Fig. 11. Expanded Module B classifier comparison.](../outputs/figures/stage8d_classifiers.png)

**Fig. 11 —** Grouped training rank differences did not yield a warning on any of the 12 expanded validation events.

![Fig. 12. Stage 9C validation detector comparison.](../outputs/figures/phase_09/9c/validation_comparison.png)

**Fig. 12 —** Rolling variability detects many events at a low pooled alarm rate, but class and well concentration require separate counts.

## References

[1] Petrobras, “3W Dataset,” GitHub repository. https://github.com/petrobras/3W

[2] Project team, “Phase 1 findings,” [local report](PHASE_01_REPORT.md).

[3] Project team, “Phase 2: preprocessing and well-based splitting,” [local report](PHASE_02_REPORT.md).

[4] Project team, “Stage 8D: expanded fault forecasting,” [local report](PHASE_08D_REPORT.md).

[5] Project team, “Final Module C anomaly detection comparison,” [local report](FINAL_MODULE_C_COMPARISON.md).

[6] Project team, “Phases 3–4: exploratory and statistical time-series analysis,” [local report](PHASE_03_04_REPORT.md).

[7] Project team, “Module A: sensor forecasting summary,” [local report](MODULE_A_SUMMARY.md).

[8] Project team, “Consolidated Stage 8F academic report,” [local report](PHASE_08F_REPORT.md).

[9] Project team, “Stage 8B: frozen Module B test evaluation,” [local report](PHASE_08B_REPORT.md).

[10] Project team, [Original Module B Random Forest report](PHASE_07_08_REPORT.md).

[11] Project team, [Stage 8A classifier comparison](PHASE_08A_REPORT.md).

[12] Project team, [Stage 8C all-class eligibility assessment](PHASE_08C_REPORT.md).

[13] Project team, [Stage 8F-G secondary configuration](PHASE_08FG_REPORT.md).

[14] Project team, [Stage 9A anomaly dataset assessment](PHASE_09A_REPORT.md).

[15] Project team, [Stage 9B anomaly preprocessing and features](PHASE_09B_REPORT.md).

[16] Project team, [Stage 9C statistical anomaly detectors](PHASE_09C_REPORT.md).

[17] Project team, [Stage 9D forecast-residual anomaly detection](PHASE_09D_REPORT.md).

[18] Project team, [Stage 9F residual detector refinement](PHASE_09F_REPORT.md).

[19] Project team, [Stage 9E Isolation Forest](PHASE_09E_REPORT.md).
