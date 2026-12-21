# Stage 8B | Final Module B evaluation

**Expanding sensor coverage recovered one more fault event, but the frozen XGBoost candidates never issued an alert.** On the 11 shared events, the original Random Forest warned on three within one minute and none within five minutes. Its one-minute alerts covered 52.98% of shared normal origins. Keep the original experiment as the research baseline. Neither system demonstrated reliable early warning.

The original test wells had already been examined. **This is a supplementary comparison.** Stage 8B loaded the four existing classifiers without fitting, calibration, threshold changes or model selection. All scores are uncalibrated. [Executed notebook](../notebooks/08B_final_fault_evaluation.ipynb) · [Performance panels](../outputs/figures/stage8b_comparison.png)

## Same forecasting opportunities

Both models saw identical eligible origin keys and event opportunities for each horizon. Hours count eligible negative exposure. AP is average precision, the sum of precision weighted by recall increments. Constant-score AP equals positive prevalence. All AP and classification metrics below are fractions.

| Horizon | Model | Origins | AP / prevalence | Precision | Recall | F1 | Warned | False starts / hours | Per hour | Normal flagged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 s | RF | 59,890 | .000566 / .000735 | .000441 | .3182 | .000881 | 3/11 | 306 / 249.23 | 1.228 | 52.98% |
| 60 s | XGB | 59,890 | .000496 / .000735 | 0 | 0 | 0 | 0/11 | 0 / 249.23 | 0 | 0% |
| 300 s | RF | 59,474 | .002603 / .003699 | 0 | 0 | 0 | 0/11 | 1,136 / 246.76 | 4.604 | 4.01% |
| 300 s | XGB | 59,474 | .002567 / .003699 | 0 | 0 | 0 | 0/11 | 0 / 246.76 | 0 | 0% |

Neither classifier reached constant-score AP on either horizon. At 60 seconds the forest flagged 14 of 44 positive origins. Eight of the 14 belonged to two events with alarms already active before the final minute. Only three events earned new warnings, for event recall of 27.27%. The three leads were 28, 31 and 31 seconds, with median 31 seconds. No other model and horizon combination had a matched lead.

[Shared metrics](../outputs/tables/stage8b_shared_comparison.csv) · [Precision–recall curves](../outputs/figures/stage8b_precision_recall.png) · [Confusion matrices](../outputs/figures/stage8b_confusion.png)

## Each system's full coverage

| Horizon | Model | Origins | AP / prevalence | Precision | Recall | F1 | Warned | False starts / hours | Per hour | Normal flagged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 s | RF | 60,113 | .000563 / .000732 | .000439 | .3182 | .000877 | 3/11 | 351 / 250.16 | 1.403 | 53.08% |
| 60 s | XGB | 62,808 | .000523 / .000764 | 0 | 0 | 0 | 0/12 | 0 / 261.38 | 0 | 0% |
| 300 s | RF | 59,697 | .002591 / .003685 | 0 | 0 | 0 | 0/11 | 1,145 / 247.69 | 4.623 | 4.02% |
| 300 s | XGB | 62,392 | .002682 / .003847 | 0 | 0 | 0 | 0/12 | 0 / 258.85 | 0 | 0% |

The apparent five-minute XGB advantage in full-population AP reverses on shared origins. Its full population has higher positive prevalence. XGB scores peaked at .715137 for 60 seconds and .979035 for 300 seconds, both below the frozen cutoffs. Its decisions were identical to silence, so zero false starts came with zero warnings.

Each population includes a constant score of 0.5 with a cutoff of 1, and a separate no-alert reference with no ranking or AP. Both produce zero false positives and true positives. All negatives become true negatives and all positives become false negatives. The tables use zero for precision and F1 when no alerts occur. Where there is no exposure, performance is left undefined. [Full metrics and confusion counts](../outputs/tables/stage8b_test_metrics.csv)

### Unmonitored periods

The reference grid uses at least 60 elapsed seconds of owned, confirmed-normal history and a known target, regardless of sensor availability. It is a measure of potentially scorable time under the shorter history requirement. It excludes censored periods, unknown labels, unowned overlaps, initial history and post-onset data. Unavailable scores and alarms remain missing.

| Horizon | Reference origins / normal h | Both origins | RF only | XGB only | Neither | RF uncovered h | XGB uncovered h | Shared uncovered h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 s | 130,059 / 541.52 | 59,890 | 223 | 2,918 | 67,028 | 291.36 | 280.14 | 292.29 |
| 300 s | 128,731 / 535.19 | 59,474 | 223 | 2,918 | 66,116 | 287.50 | 276.34 | 288.43 |

- At both horizons 148 of the 223 RF-only origins lacked enough confirmed history for the longer window. The other 75 lacked two complete 120-second channels. The 2,918 XGB-only origins included every class-8 positive. The net gain was 2,695 origins per horizon.
- WELL-00028 had pressure and three other S5 channels, with no complete T-TPT history. RF could not cover its sole class-8 event. XGB covered it and missed it. On WELL-00008 only P-JUS-CKGL ever provided a complete 120-second history among the five. Neither system monitored its 57 normal recordings, equivalent to 278.00 and 274.20 reference hours at 60 and 300 seconds.
- The [period ledger](../outputs/tables/stage8b_monitoring_periods.csv) gives the first and last grid origin, availability, target and exposure seconds for each run. The [local prediction table](../outputs/tables/stage8b_predictions.parquet) records every reference origin, sensor completeness, cutoffs, scores, flags and episode starts. [Per-sensor coverage](../outputs/tables/stage8b_sensor_coverage.csv) · [Coverage figure](../outputs/figures/stage8b_coverage.png)

## Timing, matching and uncertainty

We used all 95 real test recordings from four wells and the original ownership boundaries. Native sampling is one second. Every 15 seconds an owned, fully normal input can predict the first subsequent abnormal label. All 12 observed onsets were transients (102, 107 or 108). A positive needs uninterrupted normal labels up to an owned onset with lead greater than zero and at most the horizon. A negative requires a completely confirmed normal future. Future labels define targets only.

An episode begins at the first score at or above threshold following a lower score, a recording boundary or a monitoring gap exceeding 15 seconds. A negative start counts once as false even when it persists into the positive interval. The first start inside the interval earns event credit. Event recall divides credited events by events with at least one eligible positive origin. For the shared comparison, only starts at shared origins count. We retain each model's original state. Resetting RF when XGB monitoring begins would manufacture 45 extra one-minute starts, all on negatives. Each negative origin contributes up to 15 consecutive eligible seconds, truncated at gaps and target boundaries. Shared exposure ends when either system loses eligibility.

**Within five minutes** allows any new warning in the final 300 seconds before onset. **Exactly five minutes** requires an eligible timestamp at onset minus 300 seconds. Only one event lined up with the 15-second grid for that exact opportunity, and neither model warned there. The same grid limitation applies at exactly 60 seconds. The five-minute model missed every event throughout the entire interval. [Event ledger](../outputs/tables/stage8b_event_evaluation.csv) · [Sensor traces and scores](../outputs/figures/stage8b_examples.png)

| Well | Fault class | RF 60 s | RF 300 s | XGB 60 s | XGB 300 s |
|---|---|---:|---:|---:|---:|
| WELL-00003 | 2 | 1/3 | 0/3 | 0/3 | 0/3 |
| WELL-00022 | 7 | 2/8 | 0/8 | 0/8 | 0/8 |
| WELL-00028 | 8 | Uncovered | Uncovered | 0/1 | 0/1 |

WELL-00008 contributed no events. Class 0 contributes negative exposure only. Folder classes group recordings, including their normal periods. They never enter the predictors. Full results by well and class appear in the [breakdown](../outputs/tables/stage8b_well_class_breakdown.csv) and [event and lead plot](../outputs/figures/stage8b_events.png).

A single event changes recall by 9.1 percentage points for RF and 8.3 for XGB. Each fault class occurs on just one test well. The overlapping windows and repeated events are dependent, so origin-level confidence intervals would be misleading. Dropping one well at a time from the full predictions without refitting gives the following sensitivity.

- Without WELL-00003 the 60-second RF warned on 2/8 events, flagged 1.76% of normal origins and issued 2.55 false starts per hour. Without WELL-00022 it warned on 1/3, flagged 99.72% and issued only 0.36 false starts per hour. Persistent alerts explain how near-continuous flagging can produce relatively few starts.
- All 1,145 five-minute RF false starts came from WELL-00003. The rate ranged from zero to 8.87 per hour across omissions. Both XGB models remained silent under every omission. The [omission table](../outputs/tables/stage8b_well_sensitivity.csv) describes these particular wells. There are too few independent wells to estimate transfer precisely.

## What changed during Module B

1. The [original Random Forest](PHASE_07_08_REPORT.md) used P-TPT and T-TPT and 61 consecutive samples. Validation AP selected changes at 300 seconds and combined levels and changes at 60 seconds. Validation origin F1 determined thresholds. Training kept all positives and sampled 5% of negatives. Testing retains natural prevalence.
2. [Stage 7A](PHASE_07A_REPORT.md) screened 27 channels on training wells. Requiring complete TPT histories supported 47/55 training events. Allowing any two complete channels in S4 supported 54. S5 and S6 both supported 55. Requiring all five S5 channels reduced support to 23. The missing-aware rule improved coverage.
3. [Stage 7B](PHASE_07B_REPORT.md) compared 60, 120 and 300 seconds of history. S5 retained all training events at each length. Some temperature slopes preceded class-2 onsets, but their direction depended on history length and well. Temperature level and EWMA had Spearman correlation .99991 on sampled 120-second normal windows. SD and range correlated .98856. Many expanded features repeated the same information.
4. [Stage 8A](PHASE_08A_REPORT.md) used three grouped training folds and 33 trials per horizon. On matched histories, five-minute compact XGB AP was .001128, .001347 and .001142 respectively. All were below prevalence. On broader 120-second S5 inputs, basic AP was .003975 and adding univariate, cross-sensor or missingness groups reduced it to about .00125. All 18 default compact RF, XGB and LightGBM trials missed all events under the development alarm limits. Well weighting improved compact grouped AP, but ranking gains did not consistently transfer to warnings.
5. Limited joint changes to depth, tree count, regularization, support, learning rate and feature fraction led to the two XGB research candidates. The deeper five-minute candidate warned once out of 55 training events out of fold, with 68 seconds of lead. Removing WELL-00011 lowered its AP from .004027 to .001193, below the remaining prevalence of .001612. The regularized one-minute candidate warned on 0/55. Both missed all five validation events. Missingness flags alone gave just one score per recording across all 118 validation recordings. Native missing-value branches can also exploit instrumentation patterns.
6. Frozen evaluation recovered the original RF results and one additional event opportunity for XGB. Extreme imbalance, weak and inconsistent pre-onset changes, repeated features and well-specific sensor availability limit generalization. These comparisons cannot isolate a single cause because the final systems differ in sensors, history, training and threshold objectives. The evidence supports a coverage gain only.

## Frozen artifacts and reproduction

| System | History and features | Fixed settings | Full-precision cutoff |
|---|---|---|---:|
| RF 60 s | 60 s, 10 combined | 64 trees, depth 4, leaf 4 | 0.413529848089452 |
| RF 300 s | 60 s, 6 changes | 64 trees, depth 4, leaf 4 | 0.7714724469783703 |
| XGB 60 s | 120 s, 25 compact | 80 trees, depth 3, rate .045, child 12, L2 8, column .65 | 0.8338968753814697 |
| XGB 300 s | 120 s, 25 basic | 64 trees, depth 6, rate .10, child 3, L2 1, column .90 | 0.9923911690711975 |

S5 adds P-ANULAR, P-MON-CKP and P-JUS-CKGL to the two TPT gauges. Both XGB models used native NaNs for incomplete channel features, with no explicit missingness flags or learned imputation. Basic features are latest, mean, SD, net change and maximum absolute one-second change. Compact features are SD, maximum absolute change, slope, first-difference SD and lag-15 autocorrelation. No identifiers or labels are predictors.

Use the project environment with the original recordings, baseline cache, Stage 7B matrices and saved joblib bundles. The [model audit](../outputs/tables/stage8b_model_audit.csv) records feature order and SHA-256 hashes of models and manifests. The prediction Parquet follows the project's existing local-only Git policy.

```powershell
.\.venv\Scripts\python.exe -m src.frozen_fault_evaluation
.\.venv\Scripts\python.exe -m src.stage8b_figures
.\.venv\Scripts\python.exe -m src.validate_stage8b
```

Checks matched all original RF predictions, labels and starts. They compared saved feature order, thresholds and model settings, reconstructed eligible keys and exposure from native data, perturbed future values, replayed sampled truncated histories, and independently recovered AP, confusion counts, episode starts and leads. The notebook executed with six embedded figures. The split manifest and four models retained their original hashes.

