# Stage 9E | Isolation Forest anomaly detection

[Notebook](../notebooks/09E_isolation_forest.ipynb) · [Tables](../outputs/tables/phase_09/9e/) · [Figures](../outputs/figures/phase_09/9e/)

## Experimental design

This study reuses the real Petrobras 3W feature matrices, ownership, native timestamps and labels established in Stage 9B. The 29 training wells and five validation wells retain their existing assignments. Both transient and developed operation count as abnormal. Unknown labels are excluded from labelled metrics. The six reserved test wells remain sealed. The five validation wells have been examined before, so their results are supplementary.

Isolation Forest uses randomly chosen feature splits to isolate unusual combinations. Shorter average paths produce a greater anomaly score. The continuous score is the negative of scikit-learn's score_samples output. The built-in binary decision and contamination cutoff are not used.

The baseline uses the 28 causal features, native one-second sampling, a 60-second trailing context with 61 observations, and S5 with at least two complete sensor histories. The staged screen changes tree count (100, 200 or 300), subsample size (256, 512 or 1024), context (60, 120 or 300 seconds), sensor set (S2 or S5), or feature block one variable at a time. Level-only and dynamic blocks separate operating levels from volatility, slope, recent movement and extreme changes. Cross-sensor contrasts and correlations remain part of applicable blocks. A missingness indicator variant and an incomplete-channel-count ranking control test instrumentation bias.

Training uses only Stage 9B samples whose entire window is confirmed normal. Each fitting well contributes up to 480 chronologically distributed windows from the already recording-capped Stage 9B sample. Each fold fits its own median and IQR, imputing missing features to the fitted median. Undefined or zero IQR uses one as a finite scale. A common positive affine rescaling generally preserves the relative axis splits of a tree. The fixed local alternative changes the representation by recording. It uses a certified commissioning interval and a strictly later input, normalizing levels by the commissioning mean and scale and dynamic quantities by the scale. The commissioning reference expires after the original clock run. It is an offline proxy for external certification.

Stage 9D's three well folds assign each training well to an out-of-fold model. All screening settings are compared at every 61st owned origin, with eligibility masks and natural labels. This screen compares ranking, not operational alarm episodes. The full-feature 60-second baseline and the highest-ranked other setting qualify for one-second calibration. Screen rank is mean within-well AP minus prevalence over wells containing both labels. The alternative may use a different eligible population, and the screen records that coverage.

## Calibration and evaluation

Threshold candidates are the 99th, 99.9th, 99.99th and 99.999th higher empirical percentiles and the maximum of eligible, out-of-fold, entirely normal training windows. A no-alert fallback records when useful compliant activity is absent. Compare instantaneous and three-of-five persistence. Both pooled limits apply: 0.25 false episodes per normal hour and 1% normal flags. Selection prioritizes well-macro coverage-adjusted event recall, abnormal observation recall, physical detection delay and alarm burden. Freeze all settings before scoring validation.

Scores point to the current observed native second. The shared Phase 9 event definitions credit active alarms on labelled anomalies, count false episode starts on normal seconds, and exclude censored physical delays. An event hit can occur late or very briefly, so also inspect observation and transient/developed recall. Shared comparisons apply identical valid origins after computing full chronological alarm state. They include the Stage 9C primary and additional frozen statistical controls. Rolling SD is included because its previously observed validation operating point was strong. These comparator outcomes do not feed forest selection. Ranking AP uses the step-weighted convention against observed prevalence. Whole-well 95% intervals use 2,000 resamples of five wells and condition on the fitted detectors and saved predictions.

## Reproduction

Run the modules from the repository root with the project Python environment.

```text
python -m src.module_c.isolation_forest_09e fit
python -m src.module_c.isolation_forest_09e screen
python -m src.module_c.isolation_forest_09e train
python -m src.module_c.isolation_evaluation_09e freeze
python -m src.module_c.isolation_forest_09e validation
python -m src.module_c.isolation_evaluation_09e evaluate
python -m src.module_c.isolation_artifacts_09e
```

## Results

Grouped training selected **local** with {'threshold': 0.6923617124557495, 'quantile': 0.999, 'k': 3, 'n': 5}.

| Grouped training detector | AP / prevalence | Detected / monitored / all | False episodes/h | Normal flagged |
|---|---:|---:|---:|---:|
| local | 0.546 / 0.442 | 23/75/319 | 0.05572 | 0.100% |
| base | 0.661 / 0.484 | 17/319/319 | 0.2474 | 0.100% |
| missingness | 0.484 / 0.484 | 0/319/319 | 0 | 0.000% |

### Supplementary validation

| Method | AP / prevalence | ROC-AUC | Precision | Recall | F1 | Detected / monitored / all | False episodes/h | Normal flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| local | 0.632 / 0.177 | 0.860 | 0.999 | 3.018% | 0.059 | 2/12/95 | 0.00148 | 0.001% |
| base | 0.647 / 0.310 | 0.771 | 0.594 | 0.230% | 0.005 | 3/95/95 | 0.07698 | 0.071% |
| missingness | 0.573 / 0.310 | 0.759 | nan | 0.000% | 0.000 | 0/95/95 | 0 | 0.000% |
| 9D | 0.379 / 0.310 | 0.607 | 0.994 | 0.015% | 0.000 | 1/95/95 | 0.001452 | 0.000% |
| 9F | 0.566 / 0.310 | 0.732 | 0.705 | 28.938% | 0.410 | 88/95/95 | 31.06 | 5.457% |
| 9C_robust_z | 0.418 / 0.310 | 0.583 | 0.726 | 0.201% | 0.004 | 5/95/95 | 0.09876 | 0.034% |
| 9C_rolling_z | 0.387 / 0.310 | 0.551 | 0.818 | 0.006% | 0.000 | 5/95/95 | 0.01598 | 0.001% |
| 9C_rolling_sd | 0.676 / 0.310 | 0.760 | 0.829 | 3.896% | 0.074 | 89/95/95 | 0.07988 | 0.361% |
| 9C_fixed_local | 0.931 / 0.177 | 0.978 | 0.999 | 47.640% | 0.645 | 4/12/95 | 0.00148 | 0.009% |
| 9C_P-MON-CKP | 0.743 / 0.310 | 0.840 | 0.922 | 0.019% | 0.000 | 51/95/95 | 0.007262 | 0.001% |

The forest met the joint validation alarm budget. Well-macro event recall was 40.0%. Transient and developed observation recalls were 3.34% and 0.30%. Median physical delay was 5.92e+04 seconds, with 2 measured alarms among 12 eligible onsets. An undefined delay is shown as nan.

Class 4 contributes 83 validation events from one well. Classes 3 and 6 have no validation events.

| Shared comparator | Method | Normal hours | Detected / monitored | False episodes/h | Normal flagged |
|---|---|---:|---:|---:|---:|
| 9D | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| 9D | 9D | 675.50 | 1/12 | 0.00148 | 0.000% |
| 9F | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| 9F | 9F | 675.50 | 5/12 | 31.35 | 5.503% |
| 9C_robust_z | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| 9C_robust_z | 9C_robust_z | 675.50 | 5/12 | 0.1007 | 0.035% |
| 9C_rolling_z | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| 9C_rolling_z | 9C_rolling_z | 675.50 | 5/12 | 0.01628 | 0.001% |
| 9C_rolling_sd | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| 9C_rolling_sd | 9C_rolling_sd | 675.50 | 8/12 | 0.07994 | 0.346% |
| 9C_fixed_local | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| 9C_fixed_local | 9C_fixed_local | 675.50 | 4/12 | 0.00148 | 0.009% |
| 9C_P-MON-CKP | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| 9C_P-MON-CKP | 9C_P-MON-CKP | 675.50 | 3/12 | 0.007402 | 0.001% |
| missingness | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| missingness | missingness | 675.50 | 0/12 | 0 | 0.000% |
| base | local | 675.50 | 2/12 | 0.00148 | 0.001% |
| base | base | 675.50 | 3/12 | 0.07846 | 0.072% |
| base_vs_9C_rolling_sd | base | 688.52 | 3/95 | 0.07698 | 0.071% |
| base_vs_9C_rolling_sd | 9C_rolling_sd | 688.52 | 89/95 | 0.07988 | 0.361% |
| base_vs_9D | base | 688.52 | 3/95 | 0.07698 | 0.071% |
| base_vs_9D | 9D | 688.52 | 1/95 | 0.001452 | 0.000% |
| base_vs_9F | base | 688.52 | 3/95 | 0.07698 | 0.071% |
| base_vs_9F | 9F | 688.52 | 88/95 | 31.06 | 5.457% |

WELL-00032 accounts for 1 of the forest's 2 detections. The missingness-only control has AP 0.573 against prevalence 0.310. Consult the shared-origin rows before attributing gains to the sensor features.

On the same sampled training origins, adding channel availability indicators changed AP from 0.661 to 0.664. Even without these indicators, median-imputed feature patterns can retain information about instrumentation.

On identical observations the primary improved event and observation recall within budget against 9D.

The conditional 95% whole-well interval for event recall is 0.0% to 80.0%. Fit and native replay times are saved in the cost tables.

Keep Isolation Forest as an experimental comparator. The results did not establish a meaningful within-budget improvement across the validation population. Supplementary validation on five wells cannot establish reliable anomaly detection.
