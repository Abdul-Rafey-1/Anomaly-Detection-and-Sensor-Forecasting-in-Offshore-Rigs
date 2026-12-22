# Stage 9C | Statistical time series anomaly detection

[Notebook](../notebooks/09C_statistical_anomaly_detection.ipynb) · [Configuration](../config/phase_09c.yaml) · [Tables](../outputs/tables/phase_09/9c/) · [Figures](../outputs/figures/phase_09/9c/)

## Data and experiment design

The comparison uses real Petrobras 3W recordings, native one-second measurements, and the Stage 9A ownership and Stage 9B preprocessing rules. Development contains 29 training wells and five validation wells. All six reserved test wells remain sealed. The training population includes all nine fault classes. Validation reuses wells already examined in Stages 9D and 9F and provides supplementary evidence. Labels identify normal, transient, developed and unknown stages. Unknown seconds contribute neither to labelled metrics nor to reference fitting.

The Stage 9B training-normal sample and commissioning registry provide reference inputs. The archived Stage 9D native ledgers provide exact owned timestamps and measured S5 values. The score at a given second uses the current observation and the preceding 60 seconds. A channel needs all 61 values. No sensor interpolation or forward fill is used. A recording or clock break ends all state. A missing value ends that channel's history. S5 includes P-TPT, T-TPT, P-ANULAR, P-MON-CKP and P-JUS-CKGL. It needs any two complete histories. Complete S2 requires both P-TPT and T-TPT. Maximum, mean and second largest standardized score compare sensor pooling rules. The last rule requires agreement between at least two channels at a common cutoff.

## Charts and reference choices

| Chart | Purpose and calculation | Limitation |
|---|---|---|
| Rolling Z-score | Absolute current deviation from the mean of the previous 60 readings, divided by their SD subject to a floor. | A lasting level shift can become the new local mean. |
| Robust rolling Z-score | Replace mean and SD with the exact median and 1.4826 times MAD over the same previous readings. | Robustness to a few extreme readings does not prevent adaptation to a persistent shift. |
| EWMA | Smooth signed fixed-global standardized deviations with alpha 0.05. Score the absolute smoothed level. | Smoothing can delay alerts on short excursions. Unseen normal operating offsets can persist in the chart. |
| Two-sided CUSUM | Accumulate positive and negative fixed-global deviations beyond 0.5 scale units per second, resetting each side to zero when it falls below zero. | Small persistent offsets can accumulate into large scores. These data do not support independent Gaussian chart limits. |
| Rolling SD and variance | Divide SD over the current 61 readings by the channel volatility floor. Variance is its square. | These are monotone equivalents under maximum aggregation and characterize volatility rather than stable departures. |
| Fixed global deviation | Compare each current measurement with the median of fitting-well median levels. | Cross-well operating differences can resemble faults. |
| Fixed local deviation | Compare with the median of 300 contiguous certified normal readings in the first native run. The entire evaluated window follows the reference. | This requires independent commissioning and leaves many initially abnormal recordings unmonitored. |
| Local adaptive control | Replace the commissioned median with the median of the previous 60 arrivals and retain the commissioned scale and coverage. | It can absorb sustained abnormal operating levels. |

The floor takes the largest of the fitting-well median normal SD 75th percentiles, the fitting-well median first-difference absolute 75th percentiles, and a small numerical guard. Fixed global references also use the median fitting-well within-well robust spread. Fixed local references keep the larger of commissioning MAD and the fold's floor. All held-out training wells use their original Stage 9D fold with no contribution to its fitted statistics. The 120- and 300-second cases vary the rolling Z context only.

## Calibration and evaluation

Use the 99th, 99.9th, 99.99th and 99.999th higher empirical normal quantiles, the normal maximum and a no-alert fallback. Only out-of-fold confirmed-normal runs with enough historical label support estimate those thresholds. The core charts compare instantaneous and three-of-five alarms. Select among points satisfying both pooled training limits of 0.25 false episodes per normal hour and 1% normal seconds flagged. Rank by well-macro coverage-adjusted event recall, then abnormal observation recall and lower alarm burden. The fitted references, settings and exact cutoffs are frozen before validation replay. Labels never feed the running chart state.

An alarm starts when its persistence condition first holds. It ends at the first nonpersistent second or gap, with no refractory period. A false episode starts on an eligible normal second. All flagged normal seconds, including continuing alerts, contribute to the normal flag fraction. Full coverage is reported separately from matched coverage. Alarm state is computed before restricting a comparison to shared seconds. Physical detection delay requires eligible monitoring at an observable onset and a new alarm start during abnormality. Left-censored events can contribute to recall and elapsed monitoring time, with no physical delay.

Average precision uses the step-weighted precision-recall convention and constant score gives prevalence. The missingness control counts incomplete channel histories. Frozen Stage 9D and Stage 9F alarm rules and cutoffs are replayed as saved. Well-clustered intervals use 2,000 draws of whole validation wells and describe uncertainty conditional on the frozen scores and these wells.

## Reproduction

From the repository root, run these commands in order using the repository Python environment.

```text
python -m src.module_c.statistical_09c fit
python -m src.module_c.statistical_09c train
python -m src.module_c.statistical_evaluation_09c freeze
python -m src.module_c.statistical_09c validation
python -m src.module_c.statistical_evaluation_09c evaluate
python -m src.module_c.statistical_artifacts_09c verify
python -m src.module_c.statistical_artifacts_09c figures
python -m src.module_c.statistical_artifacts_09c notebook
python -m src.module_c.statistical_artifacts_09c manifest
```

## Observed results

The training selection was **robust z** with 1-of-1 persistence and cutoff 48.352970123291016. It detected 58/319 training events at 0.03867 false episodes per normal hour. It flagged 0.00985% of normal seconds.

| Method | AP / prevalence | ROC-AUC | Precision | Observation recall | F1 | Detected / monitored / all | False episodes/h | Normal flagged | Both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rolling z | 0.387 / 0.310 | 0.551 | 0.818 | 0.006% | 0.000 | 5 / 95 / 95 | 0.01598 | 0.001% | yes |
| robust z | 0.418 / 0.310 | 0.583 | 0.726 | 0.201% | 0.004 | 5 / 95 / 95 | 0.09876 | 0.034% | yes |
| ewma | 0.400 / 0.310 | 0.406 | nan | 0.000% | 0.000 | 0 / 95 / 95 | 0 | 0.000% | yes |
| cusum | 0.554 / 0.310 | 0.458 | 1.000 | 3.633% | 0.070 | 1 / 95 / 95 | 0 | 0.000% | yes |
| rolling sd | 0.676 / 0.310 | 0.760 | 0.829 | 3.896% | 0.074 | 89 / 95 / 95 | 0.07988 | 0.361% | yes |
| rolling variance | 0.676 / 0.310 | 0.760 | 0.829 | 3.896% | 0.074 | 89 / 95 / 95 | 0.07988 | 0.361% | yes |
| fixed global | 0.400 / 0.310 | 0.406 | nan | 0.000% | 0.000 | 0 / 95 / 95 | 0 | 0.000% | yes |
| fixed local | 0.931 / 0.177 | 0.978 | 0.999 | 47.640% | 0.645 | 4 / 12 / 95 | 0.00148 | 0.009% | yes |
| local adaptive | 0.270 / 0.177 | 0.555 | 0.900 | 2.202% | 0.043 | 5 / 12 / 95 | 0.01776 | 0.053% | yes |
| s5 mean | 0.556 / 0.310 | 0.703 | 0.894 | 0.008% | 0.000 | 14 / 95 / 95 | 0.01452 | 0.000% | yes |
| s5 agreement | 0.370 / 0.310 | 0.612 | 0.971 | 0.057% | 0.001 | 2 / 95 / 95 | 0.01017 | 0.001% | yes |
| s2 | 0.194 / 0.187 | 0.456 | 0.826 | 0.007% | 0.000 | 3 / 11 / 95 | 0.01271 | 0.000% | yes |
| P-TPT | 0.199 / 0.187 | 0.536 | 0.768 | 0.060% | 0.001 | 5 / 11 / 95 | 0.1065 | 0.004% | yes |
| T-TPT | 0.317 / 0.310 | 0.507 | 1.000 | 0.001% | 0.000 | 1 / 95 / 95 | 0 | 0.000% | yes |
| P-ANULAR | 0.172 / 0.160 | 0.519 | 0.909 | 0.002% | 0.000 | 1 / 10 / 95 | 0.001615 | 0.000% | yes |
| P-MON-CKP | 0.743 / 0.310 | 0.840 | 0.922 | 0.019% | 0.000 | 51 / 95 / 95 | 0.007262 | 0.001% | yes |
| P-JUS-CKGL | 0.574 / 0.310 | 0.789 | 0.773 | 0.015% | 0.000 | 5 / 95 / 95 | 0.01452 | 0.002% | yes |
| context 120 | 0.352 / 0.310 | 0.525 | 0.702 | 0.029% | 0.001 | 8 / 95 / 95 | 0.09163 | 0.006% | yes |
| context 300 | 0.330 / 0.308 | 0.529 | 0.555 | 0.018% | 0.000 | 7 / 95 / 95 | 0.07469 | 0.006% | yes |
| stage9d | 0.379 / 0.310 | 0.607 | 0.994 | 0.015% | 0.000 | 1 / 95 / 95 | 0.001452 | 0.000% | yes |
| stage9f | 0.566 / 0.310 | 0.732 | 0.705 | 28.938% | 0.410 | 88 / 95 / 95 | 31.06 | 5.457% | no |
| constant | 0.310 / 0.310 | 0.500 | nan | 0.000% | 0.000 | 0 / 95 / 95 | 0 | 0.000% | yes |
| missingness | 0.573 / 0.310 | 0.759 | nan | 0.000% | 0.000 | 0 / 95 / 95 | 0 | 0.000% | yes |

An undefined metric is shown as `nan`. Class 3 and class 6 have no validation events. Class 4 contributes 83 events from one well, so pooled and well-macro results can diverge.

The primary well-macro event recall was 49.2%. Transient observation recall was 0.412%, and developed observation recall was 0.048%. There were 5 new detections among 12 delay-eligible events, with median physical delay 1191 seconds. An undefined median indicates no observed delays.

The primary whole-well 95% interval was 1.9% to 62.5% for event recall and 0.004391 to 2.383 false episodes per normal hour. Five validation wells limit precision.

| Fault class | Detected / monitored / all |
|---|---:|
| 1 | 0 / 2 / 2 |
| 2 | 1 / 1 / 1 |
| 4 | 0 / 83 / 83 |
| 5 | 1 / 4 / 4 |
| 7 | 1 / 2 / 2 |
| 8 | 2 / 2 / 2 |
| 9 | 0 / 1 / 1 |

| Well | Detected / monitored | False episodes/h | Normal flagged |
|---|---:|---:|---:|
| WELL-00006 | 1 / 4 | 0.005051 | 0.002% |
| WELL-00010 | 1 / 84 | 0 | 0.000% |
| WELL-00016 | 1 / 5 | 0.0601 | 0.025% |
| WELL-00030 | 1 / 1 | 7.353 | 2.486% |
| WELL-00032 | 1 / 1 | 0 | 0.000% |

### Identical monitoring exposure

| Comparison | Method | Normal hours | Detected / monitored | False episodes/h | Normal flagged |
|---|---|---:|---:|---:|---:|
| coverage first | rolling z | 688.52 | 5 / 95 | 0.01598 | 0.001% |
| coverage first | robust z | 688.52 | 5 / 95 | 0.09876 | 0.034% |
| coverage first | ewma | 688.52 | 0 / 95 | 0 | 0.000% |
| coverage first | cusum | 688.52 | 1 / 95 | 0 | 0.000% |
| coverage first | rolling sd | 688.52 | 89 / 95 | 0.07988 | 0.361% |
| coverage first | rolling variance | 688.52 | 89 / 95 | 0.07988 | 0.361% |
| coverage first | fixed global | 688.52 | 0 / 95 | 0 | 0.000% |
| coverage first | stage9d | 688.52 | 1 / 95 | 0.001452 | 0.000% |
| coverage first | stage9f | 688.52 | 88 / 95 | 31.06 | 5.457% |
| coverage first | constant | 688.52 | 0 / 95 | 0 | 0.000% |
| coverage first | missingness | 688.52 | 0 / 95 | 0 | 0.000% |
| commissioning | fixed local | 675.50 | 4 / 12 | 0.00148 | 0.009% |
| commissioning | local adaptive | 675.50 | 5 / 12 | 0.01776 | 0.053% |
| commissioning | fixed global | 675.50 | 0 / 12 | 0 | 0.000% |
| commissioning | rolling z | 675.50 | 5 / 12 | 0.01628 | 0.001% |

### Interpretation

The frozen primary met the joint validation limits. The charts that detected events while meeting both pooled limits were rolling z, robust z, cusum, rolling sd, rolling variance, fixed local, local adaptive, s5 mean, s5 agreement, s2, P-TPT, T-TPT, P-ANULAR, P-MON-CKP, P-JUS-CKGL, context 120, context 300. The class and well tables show how those pooled rates can hide concentration and missing coverage.

Retain the frozen training selection as a research reference. Use the fixed versus adaptive commissioning comparison to study sustained departures. Supplementary validation on five wells cannot establish a reliable operating alarm, and reserved-well assessment still requires approval.

Verification covered future perturbation, truncated replay, exact cutoff reconstruction, label isolation, owned event counts, common exposure, well assignments and preservation of prior artifacts. The earlier 9D and 9F figures reproduced on their full eligible populations.
