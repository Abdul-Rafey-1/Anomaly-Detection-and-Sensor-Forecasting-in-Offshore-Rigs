# Phases 7–8 | Pre-onset fault forecasting

The five-minute Random Forest missed all 11 eligible held-out events. The one-minute forest warned on three, at 28, 31 and 31 seconds before onset, and produced 351 false alarm episodes in 250.16 eligible normal hours. Both forests ranked test origins below the constant-score baseline by average precision. These results do not support operational use.

## Forecast construction

We retained the Phase 2 manifest, real recordings from folders 0, 2, 7 and 8, interval ownership and one-second sampling. Each origin falls on a common 15-second grid. Its 61 consecutive timestamps span the preceding 60 elapsed seconds, inclusive of the current reading. P-TPT (Pa) and T-TPT (°C) must both be finite throughout. For each gauge the level predictors are the latest value and mean. The change predictors are sample standard deviation, last minus first and maximum absolute one-second rate. No class, state, time, site or recording identifier enters either forest.

Only owned, confirmed-normal inputs before the first abnormal observation qualify. A positive requires that the first transient or developed onset is owned and falls strictly after the origin, up to and including the horizon, with continuously observed owned normal labels in between. A negative requires the entire horizon to remain owned, observed and confirmed normal. Missing future sensor readings do not invalidate a known label. Unknown labels, censoring and ownership gaps cannot supply negative examples. Evaluation does not score post-onset anomalies.

| Split | Files / wells | Eligible events / event wells | 300 s positives / negatives | 60 s positives / negatives |
|---|---:|---:|---:|---:|
| Training | 453 / 18 | 47 / 12 | 940 / 484,839 | 188 / 491,959 |
| Validation | 118 / 4 | 4 / 3 | 80 / 137,761 | 16 / 139,633 |
| Test | 95 / 4 | 11 / 2 | 220 / 59,477 | 44 / 60,069 |

Of 72 fault-folder recordings, 62 provided at least one eligible positive origin at each horizon. The training sample retained every positive and a seeded 5% draw of negatives (24,247 and 24,577 respectively). Validation and test retained all eligible origins. Adjacent windows share history and an event can produce multiple positives. Origin counts therefore exceed the number of independent events.

## Model and alarm selection

Each horizon compared three predictor sets and two maximum depths (4 and 8). Forests used 64 trees, a minimum leaf size of four, balanced subsample class weights and seed 42. Validation average precision (AP, step-integrated PR-AUC) selected each forest. The highest threshold maximizing validation origin F1 was frozen before test evaluation. Class weighting and negative subsampling make the positive-class score unsuitable as a calibrated probability.

| Horizon | Best validation AP, levels | Changes | Combined | Selected forest | Threshold |
|---|---:|---:|---:|---|---:|
| 300 s | .000791 | .002225 | .001772 | Changes, depth 4 | .771472 |
| 60 s | .000991 | .000221 | .001009 | Combined, depth 4 | .413530 |

An alarm episode starts when a score reaches threshold after a low score, a gap or a recording boundary. Consecutive eligible above-threshold origins 15 seconds apart form one episode. Only an episode starting within the horizon before the first onset earns event credit. The earliest qualifying start determines lead time. A start on a negative origin counts once as a false episode even if the alarm stays active into the warning window. For the denominator each negative grid origin contributes up to 15 seconds of subsequent contiguous eligible negative-origin exposure including its own second. Contributions stop at eligibility boundaries and never overlap. The denominator represents time monitored under this rule.

## Frozen results

| Split | Horizon | Precision | Recall | F1 | AP / baseline AP | Events warned | False starts / normal hours | False starts/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 300 s | .015152 | .0500 | .023256 | .002225 / .000580 | 1/4 | 133 / 573.68 | .232 |
| Validation | 60 s | .002127 | .5000 | .004235 | .001009 / .000115 | 0/4 | 112 / 581.48 | .193 |
| Test | 300 s | 0 | 0 | 0 | .002591 / .003685 | 0/11 | 1,145 / 247.69 | 4.623 |
| Test | 60 s | .000439 | .3182 | .000877 | .000563 / .000732 | 3/11 | 351 / 250.16 | 1.403 |

The no-fault baseline issues zero warnings, has zero recall and F1, and receives zero precision by convention. Its constant-score AP equals prevalence. For 300 seconds the test confusion counts were TN 57,088, FP 2,389, FN 220, TP 0. For 60 seconds they were TN 28,183, FP 31,886, FN 30, TP 14. Extended alarms account for the large number of false-positive origins relative to episode starts. Validation at 60 seconds illustrates the difference between matching individual origins and warning on an event: half the positive origins were flagged, but every such episode had already started too early.

**Fault classes.** The five-minute forest warned on one validation class-8 event 97 seconds early. Validation had two eligible class-7 and two class-8 events and none from class 2. At five minutes, all three class-2 and eight class-7 test events were missed. At one minute, the forest warned on one of three class-2 events (31 seconds) and two of eight class-7 events (28 and 31 seconds). All class-2 test events came from WELL-00003 and all class-7 test events from WELL-00022. There were no eligible test class-8 events. The small event counts and class/well overlap limit conclusions about class-specific performance. The metrics CSV includes origin metrics, event counts and exposure by folder.

**Feature interpretation.** The largest five-minute impurity importances were T-TPT maximum rate (.312), P-TPT standard deviation (.218) and T-TPT standard deviation (.212). At one minute, T-TPT latest (.321), T-TPT mean (.235) and P-TPT mean (.179) led. These are associations within fitted trees. Correlated features share importance, and absolute levels can vary across wells. Validation provided only four events for selecting the threshold.

**ARIMA threshold warnings.** Module A tested normal sensor forecasts at 5 and 30 seconds. A defensible warning at 60 or 300 seconds would require evidence of forecast accuracy at those horizons, a justified sensor threshold and evaluation against first onsets under the same episode rules. The existing analysis establishes none of those three. A residual crossing after onset addresses anomaly detection. No matched-horizon ARIMA experiment was run.

## Reproduction and checks

From the project root, run `python -m src.fault_forecasting`, then `python -m src.fault_figures` and `python -m src.validate_fault` in the project environment. The first command rebuilds the features per recording, fits the forests, saves each frozen bundle and scores the held-out split. The notebooks reuse those outputs. Load a trusted local bundle from `models/module_b/rf_300s.joblib` or `rf_60s.joblib` and pass it with 61 consecutive sensor samples to `src.fault_forecasting.predict_window`.

Checks covered historical feature arithmetic and future perturbation, inclusive target boundaries, transient onset, gaps and unknown labels, split isolation, duplicate origins, episode matching, exposure, AP, confusion counts and predictions reproduced from saved models.

- [Feature notebook](../notebooks/07_feature_engineering.ipynb) and [forecast notebook](../notebooks/08_fault_forecasting.ipynb)
- [Origin inventory](../outputs/tables/fault_origin_inventory.csv), [validation candidates](../outputs/tables/rf_validation_candidates.csv), [metrics](../outputs/tables/fault_forecasting_metrics.csv), [events](../outputs/tables/fault_event_evaluation.csv) and [feature importance](../outputs/tables/fault_feature_importance.csv)
- [Sensor and feature timeline](../outputs/figures/fault_pre_onset_features.png), [warning examples](../outputs/figures/fault_warning_examples.png), [confusion matrices](../outputs/figures/fault_confusion.png), [precision–recall curves](../outputs/figures/fault_precision_recall.png) and [importance and warning leads](../outputs/figures/fault_importance_leads.png)

