# Stage 9F | Classical anomaly detector refinement

Stage 9F revisits the detection experiment after the Stage 9D validation results were already known. The same five validation wells provide supplementary evidence. The 29 training wells, three well-grouped folds, native one-second clock, recording ownership, class labels and six reserved wells carry forward. Stage 9F is separate from [eligibility](PHASE_09A_REPORT.md), [causal preprocessing](PHASE_09B_REPORT.md) and [the original residual experiment](PHASE_09D_REPORT.md).

[Notebook](../notebooks/09F_anomaly_detection_refinement.ipynb) · [Settings](../config/phase_09f.yaml) · [Tables](../outputs/tables/phase_09/9f/) · [Figures](../outputs/figures/phase_09/9f/)

## Why the original threshold was so large

The Stage 9D threshold 168,114.359375 was the 99.99th percentile of pooled out-of-fold normal S5 maximum scores. Each channel score divided its centered forecast error by its own residual scale. P-TPT had zero Naive MAD and IQR in all three fitting folds. Between 50.3% and 59.1% of those reference residuals were exactly zero. Final-training P-TPT Naive residuals were 55.6% zero, but their 99th absolute percentile was 2,290 Pa. The numerical guard of 0.116 Pa addressed division by zero. It had no reason to represent typical operating variation. A few large normalized scores dominated the multichannel maximum even when the absolute error was within a credible scale of variation for another well. T-TPT also had zero MAD in one fold. That fold retained a nonzero IQR, illustrating that IQR can help when a minority of errors vary.

| Stage 9D Naive reference, final training pool | Zero residual fraction | Numerical guard | IQR / 1.349 | Broader training-normal minimum |
|---|---:|---:|---:|---:|
| P-TPT | 55.6% | 0.116 Pa | 0 Pa | 75 Pa |
| T-TPT | 39.6% | 0.000000710 °C | 0.000175 °C | 0.00030 °C |
| P-ANULAR | 33.5% | 0.181 Pa | 59.30 Pa | 95 Pa |
| P-MON-CKP | 3.4% | 0.0214 Pa | 1,427.72 Pa | 1,393.88 Pa |
| P-JUS-CKGL | 23.7% | 0.166 Pa | 103.78 Pa | 240 Pa |

The Stage 9D numerical guard was the larger of 1e-10 and 1e-8 times the median absolute sensor level of its fitting prefixes. The broader floor column is also a minimum, so P-MON-CKP retains its larger effective MAD of 1,456.65 Pa. All estimates, zero rates, raw error percentiles, maxima, and winning channels at the original threshold are saved in the audit tables. A high standardized cutoff is an empirical consequence of reference choice and aggregation. Its value alone does not measure false alarm probability when the detector transfers to other wells.

Of the 998 out-of-fold confirmed-normal seconds above the frozen 9D threshold, 993 were driven by P-TPT and five by T-TPT. WELL-00019 and WELL-00025 alone contributed 988 of the P-TPT exceedances. The largest normal P-TPT absolute error was 109,084 Pa and the largest standardized normal score was 836,989. The sampled within-well 99th absolute-error percentiles of P-TPT were 2,918 Pa and 20,410 Pa on those two wells. Across the 26 training wells with normal P-TPT support, the within-well 75th absolute-error percentile ranged from 0 to 4,268 Pa. This spread supports using a well-balanced floor while preserving caution about differences in normal operating regimes.

## Changes tested

- **Causal forecasts.** Use the previously issued, native one-step Naive, SES, Holt and ARIMA forecasts from Stage 9D. For development, each ledger contains forecasts from parameters fitted without that well. The validation ledger uses the Stage 9D final training fits. Forecast state had incorporated only readings available by the issuance timestamp. The residual becomes available at the target observation. Finite contiguous histories and native resets remain required. Stage 9F changes score construction and calibration.
- **Scale.** Reconstruct Stage 9D median-centered MAD on the same disjoint 600-second normal error blocks following each 600-second fit. Compare median-centered IQR divided by 1.349 and MAD with the broader sensor-specific floor. The broader floor is the median across fitting wells of each well's 75th percentile absolute one-second Naive error. For this estimate, visit every 15th eligible normal second and cap each recording at 256 evenly spaced entries. The floor reflects typical active variation and equal well contribution, and is fitted without the held-out training well. It is a conservative standardizer, not an error distribution guarantee. The original numerical guard remains a lower bound. No validation values set the scale.
- **Temporal evidence and sensors.** Compare instantaneous absolute residuals and 61-arrival trailing residual RMSE. S5 allows any two channels with the required support and compares maximum and mean aggregation. Complete S2 and all five individual sensors are controls. The prespecified P-JUS-CKGL control stays a secondary comparison because its Stage 9D validation results were already observed. SES, Holt and ARIMA adaptive comparisons retain their original update rules and use the broader floor.
- **Fixed commissioning.** A Stage 9B certified normal block of 300 contiguous seconds must exist within the first native clock run. Each scored channel must be finite throughout it. The first 150 seconds set a constant forecast at the channel median. The next 150 seconds establish the fixed local error median and MAD, subject to the fold-specific training floor. Local updated Naive, SES, Holt and ARIMA use the same clock boundaries, error-reference lengths, sensor requirements and scale policy. The fixed residual center can adjust the initial level to the second half of commissioning. Neither reference subsequently adapts its error center or scale. The updated predictors still update forecast state and the fixed level never updates. The first residual origin evaluated follows commissioning and the 61-error score must then warm up. A timestamp gap ends the certified run. A sensor gap causes the channel history to warm up again. Certification is an offline proxy for an independently known earlier normal period. Labelled stages do not drive inference updates or resets.
- **Calibration.** Empirical higher quantiles .99, .999, .9999, .99999 and the maximum of held-out training-normal scores form the bounded grid. An inactive fallback is recorded if needed. The primary candidates compare 1-of-1 and 3-of-5 persistence. Controls use 1-of-1. Candidates must meet both pooled training limits of 0.25 false episodes per normal hour and 1% normal seconds flagged. Rank them by well-macro coverage-adjusted event recall, then observation recall, then lower alarm burden. The chosen core configuration and all comparator thresholds are frozen before supplementary validation. The Stage 9D primary and P-JUS-CKGL comparators retain their original full-precision cutoffs and persistence.
- **Evaluation.** An episode begins on the first persisted alert and ends when that state ceases. A genuine start on a known normal second counts as a false episode. Every flagged normal second contributes to the normal flag rate. Common-population comparisons compute alarm state before masking to shared observations. A physical delay is assigned only for a new alarm during labelled abnormality in a recording with an observable onset and score support at that onset. Left-censored recordings can count for event recall and time from first eligible monitoring, with no artificial physical delay. The report uses 2,000 bootstrap draws of whole wells for event recall, coverage-adjusted recall and alarm burden. Ranking metrics are descriptive.

## Frozen training selection

The recommended research configuration is the instantaneous maximum absolute standardized Naive residual over missing-aware S5, with median centering, a training-derived MAD floor and 1-of-1 persistence. Its frozen cutoff is **394.8714294433594**, the 99.99th percentile of out-of-fold normal scores. The core comparison prespecifies S5 for selection, while the single-channel, S2 and local configurations are controls. The selected detector had 38/319 events and 42.86% well-macro coverage-adjusted recall. ARIMA RMSE detected 51/319 but had slightly lower well-macro adjusted recall (42.85%) and higher false alarm burden (0.190/hour versus 0.0337/hour). The primary ranking margin is small. The training figures describe the same out-of-fold predictions used to select the operating point.

At the same 99.99th percentile, retaining 3-of-5 persistence lowered the alarm rate to 0.0294/hour and detected 30/319 events. The 99.9th percentile exceeded the 0.25/hour limit with either persistence rule. IQR scaling retained a cutoff of 167,959 because P-TPT's original reference IQR was also zero. The original MAD comparison reproduced the 168,114 cutoff.

## Supplementary validation

The matched Stage 9D and 9F primary populations are identical. Each includes 95 events, 688.52 normal hours and 309.62 abnormal hours. Full-population coverage is listed for the other controls. AP should be read against the row's anomaly prevalence. Precision is undefined if no seconds are flagged.

| Detector | AP / prevalence | ROC-AUC | Precision | Observation recall | F1 | Detected / monitored | Detected / all | False episodes/hour | Normal seconds flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 9D primary | .379 / .310 | .607 | 99.40% | 0.0148% | .00030 | 1/95 | 1/95 | .00145 | .000040% |
| **Stage 9F Naive MAD floor, S5 maximum** | .566 / .310 | .732 | 70.45% | 28.94% | .41026 | 88/95 | 88/95 | 31.056 | 5.457% |
| IQR, S5 maximum | .370 / .310 | .598 | 99.40% | 0.0148% | .00030 | 1/95 | 1/95 | .00145 | .000040% |
| Naive MAD floor, S5 mean | .570 / .310 | .736 | 71.12% | 31.15% | .43327 | 86/95 | 86/95 | 29.877 | 5.688% |
| Naive or SES MAD floor, S5 RMSE | .541 / .310 | .743 | 73.21% | 53.83% | .62040 | 91/95 | 91/95 | .05963 | 8.838% |
| Holt MAD floor, S5 RMSE | .534 / .310 | .720 | 73.53% | 53.28% | .61786 | 86/95 | 86/95 | 0 | 8.607% |
| ARIMA MAD floor, S5 RMSE | .538 / .310 | .729 | 73.52% | 53.28% | .61789 | 86/95 | 86/95 | .00291 | 8.610% |
| Complete S2 RMSE | .301 / .187 | .541 | 46.90% | .841% | .01652 | 5/11 | 5/95 | .04297 | .219% |
| P-TPT RMSE | .305 / .187 | .582 | 96.21% | .220% | .00438 | 1/11 | 1/95 | .00159 | .00199% |
| T-TPT RMSE | .519 / .310 | .704 | 72.96% | 54.11% | .62136 | 89/95 | 89/95 | .04800 | 9.004% |
| P-ANULAR RMSE | .167 / .161 | .516 | 73.96% | .679% | .01346 | 1/10 | 1/95 | .02264 | .0457% |
| P-MON-CKP RMSE | .769 / .310 | .853 | Undefined | 0 | 0 | 0/95 | 0/95 | 0 | 0 |
| P-JUS-CKGL RMSE | .701 / .310 | .828 | 92.86% | .539% | .01072 | 4/95 | 4/95 | .00727 | .0186% |
| Stage 9D P-JUS-CKGL RMSE | .701 / .310 | .828 | 79.09% | 1.420% | .02789 | 13/95 | 13/95 | .05963 | .1684% |
| Fixed local normal level RMSE | .857 / .177 | .951 | 98.10% | 54.83% | .70343 | 3/12 | 3/95 | .01777 | .229% |
| Updating local Naive or SES RMSE | .344 / .177 | .574 | 94.75% | 3.04% | .05895 | 7/12 | 7/95 | .01925 | .0364% |
| Updating local Holt RMSE | .277 / .177 | .489 | 68.04% | .281% | .00561 | 2/12 | 2/95 | .01925 | .0285% |
| Updating local ARIMA RMSE | .240 / .177 | .494 | 100% | .199% | .00398 | 2/12 | 2/95 | 0 | 0 |

The Stage 9F primary improved AP on the shared population and detected many more events, but **failed both alarm limits**. Its 21,383 false episodes include 21,371 on WELL-00010. That well contributed 84 detections, including every one of its 83 left-censored class-4 events, and flagged 63.26% of its normal seconds. WELL-00016 also exceeded the episode limit (0.601/hour). Omitting WELL-00010 descriptively leaves 4/11 detections, 0.0191 false episodes/hour and 0.0218% normal flagging. The effect depends strongly on the deployment well. Well-macro event recall was 68.0%, class-macro event recall 50.0%, and pooled and coverage-adjusted recall were both 92.63%.

| Validation subgroup | Primary detected / monitored |
|---|---|
| Classes 1, 2, 4, 5, 7, 8 and 9 | 0/2, 1/1, 83/83, 2/4, 0/2, 2/2, 0/1 |
| Classes 3 and 6 | Absent |
| WELL-00006, 00010, 00016, 00030 and 00032 | 0/4, 84/84, 2/5, 1/1, 1/1 |

Five of twelve delay-eligible events produced new scored alarms, with a median delay of 2,155 seconds and quartiles of 871 and 6,978 seconds. One of twelve was detected within five minutes. One event already had an active alarm at onset. Each of the 83 left-censored detections is reported separately, with median time from first eligible monitoring of five seconds. This is an elapsed monitoring measure, and the physical onset is unknown. Transient observation recall was 0.37% and developed observation recall was 49.67%. The latter is strongly influenced by class 4. That class has no normal observations in its validation recordings, so its within-class AP of one is mechanically uninformative.

With five validation wells, the primary 95% well-clustered event-recall interval is 16.7–100%. Its false-episode interval is .003–313.994 per normal hour. The paired Stage 9F minus 9D event-recall difference on common coverage is +91.6 percentage points, with an interval from +9.5 to +99.4 points. That gain came with an increased false-episode rate, whose paired interval is +.002 to +313.994/hour. These intervals condition on the saved wells, forecasts and thresholds.

## What the controls establish

- **Sustained anomalies and commissioning.** All five local methods monitored the same 12 validation events, with 675.46 normal and 145.56 abnormal hours. The fixed reference held alerts through substantially more abnormal time than updating Naive (54.83% versus 3.04%), and both met the pooled alarm budget. Fixed detected three events in classes 7 and 8. Updating Naive detected seven, including four class-5 events, and had a shorter median delay of 136 versus 785 seconds. The paired fixed-minus-updating event-recall interval is −70.6 to 0 percentage points. Fixed-level forecasts helped with sustained departures in some events, while updating forecasts caught more distinct events. Local commissioning and sensor history left 240/319 training events and 83/95 validation events uncovered. Within each policy, local error centering and dispersion also differ, so the comparison describes whole detector policies.
- **Sensor coverage and aggregation.** Complete S2 met the budget and detected five events, but monitored eleven of 95. P-MON-CKP alone ranked well and triggered no alarms. The prespecified updated P-JUS-CKGL control met both limits and detected four events across classes 5, 7 and 8. Its original Stage 9D setting detected 13 and retained the better supplementary event point. These settings were selected separately and their observed validation outcomes do not replace the primary. The S5 mean remained above both limits. Three global rolling RMSE families had few episode starts but flagged over 8.6% of the normal exposure, demonstrating why both limits matter.
- **Threshold trade-off.** The frozen training-maximum cutoff of 1,685.3684 detected 44/95 validation events at 0.00871 false episodes/hour and about 0.00032% of normal seconds flagged. It flagged just 0.081% of abnormal seconds and its median physical detection delay was 56,485 seconds. This point is a supplementary sensitivity result and is not selected. At moderate quantiles alarms could last longer and generate fewer separate episode starts while flagging more normal time.

Keep the training-selected **Naive instantaneous S5 maximum with the learned MAD floor** as a research configuration. The diagnostics establish that quiet reference periods inflated the Stage 9D scale. The refined scores are more useful for ranking some abnormal readings, but the frozen operating point failed to transfer across validation wells. The local fixed comparator provides evidence for sustained recognition on a restricted population. The available experiments do not establish dependable coverage-first detection, a transferable alert budget or independent performance.

## Reproduction and verification

Reuse Stage 9D's archived native forecasts, forecaster bank and owned-event inventories. Run `python -m src.module_c.refinement_09f scales`, then the same module with `train`. Run `python -m src.module_c.refinement_evaluation_09f freeze` before building `validation` with the scoring module. Run `python -m src.module_c.refinement_evaluation_09f evaluate`, `python -m src.module_c.refinement_figures_09f` and `python -m src.module_c.refinement_verify_09f verify`. After executing the notebook, run the verifier with `manifest`. The frozen configuration is in `data/interim/phase_09/9f/frozen.json`. The validation receipt fingerprints it.

Verification includes future perturbation and truncated-history replay, commissioning boundary checks, missing-channel support, threshold reconstruction, native row counts and alignment, matched exposure, exact reproduction of the frozen Stage 9D metrics and reserved-well read guards. Historical plan and status versions are archived for checksum verification. Monitoring policy and thresholds used for validation were frozen before the Stage 9F replay began. Independent evaluation remains pending with all six reserved wells sealed.
