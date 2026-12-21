# Stage 8A | Grouped classifier comparison for early warning

**Neither expanded candidate warned on any of the five validation events.** On the four validation events with complete TPT histories, the original Random Forest warned once at five minutes and both expanded candidates missed every event. Retain the original experiment as the reference. The frozen configurations below are research candidates. The evidence does not support replacing the original forest or deploying an alert.

We compared 33 grouped trials per horizon, plus constant-score references. All selection used training predictions. The final comparison reused four existing validation wells, which have already contributed to earlier development. Stage 8A did not read test matrices or score test wells. [Executed notebook](../notebooks/08A_model_comparison.ipynb) · [Original Module B report](PHASE_07_08_REPORT.md)

## Frozen research candidates

Both use 120 elapsed seconds (121 observations), a 15-second stride and S5 with any two complete channels. S5 comprises P-TPT, T-TPT, P-ANULAR, P-MON-CKP and P-JUS-CKGL. Each candidate has 25 predictors, native NaN handling, no explicit missingness indicators, histogram-based XGBoost, seed 42 and a 5% training-negative sample. The additional three channels can supply information on recordings missing a TPT gauge.

| Setting | 300 seconds ahead | 60 seconds ahead |
|---|---|---|
| Per-channel features | Latest, mean, SD, net change, maximum absolute one-second change | SD, maximum absolute one-second change, slope, SD of differences, lag-15 autocorrelation |
| Weighting | Equal total class weights | Equal class weights, equal wells within each class and equal positive events within well |
| Trees / maximum depth | 64 / 6 | 80 / 3 |
| Learning rate / minimum child weight | 0.10 / 3 | 0.045 / 12 |
| L2 penalty / column fraction per tree | 1 / 0.90 | 8 / 0.65 |
| Frozen score threshold | 0.9923911691 | 0.8338968754 |

Use the full-precision threshold and saved feature order in the local bundles. The one-minute choice ranked highest among the broad S5 signal candidates when all missed every event. A controlled P-PDG experiment on a smaller population warned once. That finding alone cannot establish a transferable advantage.

## Performance and uncertainty

| Population | Horizon | AP / constant AP | Precision | Recall | F1 | Warned events | False episodes / hours | Rate per hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grouped training | 300 s | .004027 / .002101 | .033333 | .000909 | .001770 | 1/55 | 1 / 2175.88 | .00046 |
| Grouped training | 60 s | .000325 / .000415 | 0 | 0 | 0 | 0/55 | 497 / 2206.08 | .22529 |
| Validation | 300 s | .000599 / .000726 | 0 | 0 | 0 | 0/5 | 0 / 573.25 | 0 |
| Validation | 60 s | .000161 / .000143 | 0 | 0 | 0 | 0/5 | 13 / 581.12 | .02237 |

**Concentration across wells.** The only five-minute out-of-fold warning came 68 seconds before a class-2 onset on WELL-00011. Event recall was 1/18 for class 2, 0/26 for class 7 and 0/11 for class 8. Excluding WELL-00011 from frozen predictions lowered AP to .001193 against prevalence .001612. The one-minute candidate missed every class. WELL-00002 accounted for 491 of its 497 false episodes. Omitting one training well at a time moved its false-start rate between .005 and .284 per hour. These are descriptive sensitivities without refitting. [Well comparisons](../outputs/figures/stage8a_wells.png) · [Omitted wells](../outputs/tables/stage8a_well_sensitivity.csv) · [Grouped breakdown](../outputs/tables/stage8a_oof_breakdown.csv)

**Validation confirmation.** Five events comprised one class 2, two class 7 and two class 8. Neither candidate had a matched lead time. The 300-second model issued no alerts. All 13 false starts at 60 seconds occurred on WELL-00006, which provided 560.89 of 581.12 monitored hours. One event represents 20 percentage points of recall. The effective sample is even smaller when repeated events on the same well share conditions. Zero observed hits cannot establish a precise population recall. [Validation metrics](../outputs/tables/validation_model_comparison.csv) · [By well and folder](../outputs/tables/stage8a_validation_breakdown.csv)

**Shared validation origins.** At 300 seconds the saved original forest warned on 1/4 events with 97 seconds of lead and 132 false episodes in 571.73 hours. Its AP was .002235 versus .000504 for the expanded candidate. At 60 seconds neither model warned on any of four events. AP was .001011 for the original and .000157 for the expanded candidate. The original produced 112 false starts versus 13 in 579.53 hours. Its one-minute origin recall was 50% because alarms already in progress reached the positive interval. The historical forest used these validation wells for its original threshold, which gives it a selection advantage. [Shared predictions](../outputs/tables/stage8a_shared_origins.csv)

**Instrumentation diagnostic.** Validation AP from incomplete-channel flags alone reached .013695 and .002738 at 300 and 60 seconds. Both diagnostic models assigned just three score levels across the validation data and a constant score within every one of the 118 recordings. They never warned on an onset. They ranked recordings by sensor availability without locating an approaching fault. Their grouped training AP was below prevalence at both horizons. The selected models can still use missingness through native NaN branches.

**Permutation sensitivity.** Each repeat circularly shifts all features for a sensor together within each validation recording. This preserves their marginal values and disrupts time alignment and cross-channel relationships. Over three repeats P-ANULAR had the largest mean AP drop, .000069 and .000042 at the two horizons. Shifting T-TPT improved AP on average. The small validation sample makes these rankings unstable. No permutation result affected selection. [Importance plot](../outputs/figures/stage8a_importance.png) · [Individual repeats](../outputs/tables/stage8a_permutation.csv)

## Controlled findings

- On the same 47 training events, compact S2 had the highest AP among the sensor configurations at both horizons (.002255 and .000697). Substituting P-PDG for P-MON-CKP raised compact S5 AP from .001363 to .001404 at five minutes and from .000223 to .000243 at one minute. PDG warned on 1/47 at each horizon. S4 reached 54 events and S5 and S6 reached 55 under broader eligibility. Neither added coverage nor PDG established a consistent improvement. [Sensor comparison](../outputs/tables/sensor_model_comparison.csv)
- On matched S5 origins, 60-, 120- and 300-second histories yielded five-minute compact XGBoost AP of .001128, .001347 and .001142. At one minute all three were between .000227 and .000239. All fell below prevalence. With the broader 120-second inputs, basic features gave five-minute AP .003975. Additional univariate, cross-sensor and missingness groups gave .001241, .001256 and .001254. [Matched windows](../outputs/tables/window_model_comparison.csv) · [Feature ablation](../outputs/tables/feature_ablation.csv) · [Comparison panels](../outputs/figures/stage8a_ablations.png)
- All 18 default compact classifier trials missed every event under the alarm constraints. Well balancing increased compact XGBoost AP from .001161 to .002516 at five minutes and from .000236 to .000300 at one minute. Increasing the retained negative fraction to 20% gave .001201 and .000230. [Classifier results](../outputs/tables/classifier_comparison.csv) · [Weighting results](../outputs/tables/stage8a_imbalance.csv) · [Classifier plot](../outputs/figures/stage8a_classifiers.png)
- At false-start budgets of .10, .25, .50 and 1.00 per hour, retaining the 1% normal-flag guard, the five-minute candidate's best observed grouped recall on the threshold grid stayed at 1/55. The original recipe reached 0, 0, 1 and 2 hits out of 47. The one-minute candidate and original recipe achieved zero throughout. Lowering thresholds can merge episodes and reduce false starts despite more flagged origins. Curves include settings beyond the selection limits. [Precision–recall and alarm curves](../outputs/figures/stage8a_curves.png) · [Threshold grid](../outputs/tables/stage8a_thresholds.csv) · [Recall by budget](../outputs/tables/stage8a_recall_at_budget.csv)

## Design and selection rules

The Stage 7B reader supplied only development matrices. Inputs end at the forecast origin, with a 15-second stride and all samples labelled normal and owned. Positive targets require the first developed or transient onset strictly after the origin and within the horizon. Negatives require the whole future horizon to be confirmed normal. We retain every eligible prediction for evaluation. The original experiments and their well assignments are preserved. Earlier test results were already examined, so subsequent reuse of those wells is supplementary.

### Three training folds

Each training well belongs to exactly one held-out fold. With complete TPT inputs, only three wells contribute class 7. Three folds allow each to cover all three classes. The assignments separate the 19-event class-7 well and the 13-event class-2 well. Counts give events in classes 2 / 7 / 8. Hours refer to the 300-second horizon.

| Fold | Held-out well numbers | S5 any two, 120 s | S5 hours | S2, 60 s | S2 hours |
|---|---|---|---:|---|---:|
| 1 | 04, 05, 07, 09, 24, 25 | 1 / 19 / 1 | 401.1 | 1 / 19 / 1 | 403.1 |
| 2 | 01, 11, 13, 26, 27, 31 | 14 / 1 / 5 | 599.2 | 14 / 1 / 1 | 487.1 |
| 3 | 02, 12, 19, 21, 23, 29 | 3 / 6 / 5 | 1175.6 | 3 / 2 / 5 | 1128.7 |

For each trial, three models predicted the held-out wells in turn. Threshold development pooled the resulting out-of-fold scores. Fold metrics describe that common threshold. The configuration search and threshold selection use the same out-of-fold labels, so these are development estimates. Stage 7A and 7B also explored the training wells. Fixed feature groups were specified from that earlier work. No learned ranking, imputer or scaler was fit globally. All three installed classifiers passed a missing-input fit and prediction check. We retained NaNs and calculated weights only inside each fit.

### Controlled experiments

- **Sensors.** XGBoost with compact features and 120 seconds of history used identical S2-complete training and evaluation origins. S4 adds P-ANULAR and P-MON-CKP. S5 adds P-JUS-CKGL, S6 also includes QGL. The PDG ablation replaces only P-MON-CKP in S5. P-PDG came from the original training files at the same 121 timestamps, with incomplete windows left missing. Broader runs require any two channels complete and use each set's own eligible exposure.
- **History.** Matched S5 runs train and predict on the 300-second history's eligible keys at 60, 120 and 300 seconds of history. The 300-second mask also defines exposure. The default classifier comparison separately uses all eligible rows at each length.
- **Features.** The 120-second S5 sequence starts with latest, mean, sample SD, net change and maximum absolute one-second change. Next come slope, first-difference SD, autocorrelations at 1 and 15 seconds, and range. The cross group adds the nine Stage 7B joint features. The flags group also includes one incomplete indicator per sensor. The compact alternative uses SD, maximum rate, slope, first-difference SD and 15-second autocorrelation only. A separate diagnostic sees only the five incomplete indicators. [Stage 7B definitions](../outputs/tables/stage7b_feature_definitions.csv)
- **Imbalance.** Seed 42 retains all positive origins and a reproducible 5% of negatives in each fit. Default training assigns half the total weight to each class. Alternatives use subsampling alone, 20% negatives with class weights, or equal weight per well within each class. In the last approach, positive wells split their weight equally over events and each event splits its weight over positive origins. Normal wells split their weight equally across retained negative origins. Scores are uncalibrated. The original forest recipe uses its original feature order, 64 trees, depth 4, leaf size 4 and balanced bootstrap class weights in grouped refits. Validation uses the actual saved baseline and its historical threshold.
- **Optimization.** Compare all three families on S5 compact features at each history. The wider sensor, feature and weighting comparisons use XGBoost as a fixed probe. Only broad S5 signal models compete for nomination. Within each family, retest its leading initial configuration with a shallower regularized profile and a deeper profile. Tree count, depth, feature fraction and leaf support vary. Boosting also varies learning rate and L2 regularization. These are joint profiles, so individual parameter effects cannot be isolated. [Settings and metrics](../outputs/tables/hyperparameter_comparison.csv)

### Alarm definition

A new episode starts at the first eligible score at or above threshold after a low score, recording boundary or gap exceeding 15 seconds. A start on a negative counts once as false even if it remains active into the positive interval. An event earns credit on its first positive start. Lead is the elapsed time from that start to onset. Normal hours sum nonoverlapping monitored negative seconds capped at one stride per origin. Event recall divides warned events by eligible events. Per-class tables group by recording folder, so class 0 contributes exposure and no positive events.

We scanned thresholds at negative-score quantiles with more resolution in the upper tail. The exploratory constraints were at most **0.25 false episode starts per normal hour** and at most **1% of negative origins flagged**. The second guard limits prolonged alarms that merge into few starts. These are comparison assumptions without a field-derived cost model. We favored more event-bearing wells warned, then more events, fewer false starts and a higher threshold. When every feasible threshold missed every event, we used the feasible point closest to the false-start ceiling, breaking ties in favor of higher thresholds. After seeing that early runs had zero hits, we added this reporting fallback during training development. It prevents a silent classifier from concealing the alarm burden.

Configurations rank by distinct wells warned, events warned, pooled average precision and fewer false starts per hour. AP sums precision weighted by increases in recall at distinct score levels. The constant-score reference has AP equal to prevalence, zero alerts and zero precision by convention. Predictions from different folds can have different score scales. Validation uses the frozen numeric threshold on a fresh fit over the training wells. Thresholds and model choices were fixed before validation scoring.


## Reproduction and checks

Run from the repository root with the project environment and existing Stage 7B matrices. The code reads only training and validation partitions. The test partition remains outside the workflow. The grouped comparison uses fresh seed-42 sampling on the eligible rows, so the refitted original recipe can use a different negative sample from the historical model. The saved historical model is used directly for validation.

```powershell
python -m src.stage8a_data
python -m src.expanded_fault_forecasting 300
python -m src.expanded_fault_forecasting 60
python -m src.validate_stage8a inputs
python -m src.stage8a_results 300
python -m src.stage8a_results 60
python -m src.stage8a_results freeze
python -m src.stage8a_results confirm
python -m src.stage8a_results sensitivity
python -m src.stage8a_figures
python -m src.validate_stage8a
```

The local directory `models/stage_8a/` contains the frozen selection manifest, six family finalists and two missingness diagnostics. The two original forests remain in `models/module_b/`. Cached development predictions live under `data/interim/stage_8a/`. The notebook reads the generated files and recomputes the candidate validation metrics.

Checks covered synthetic feature arithmetic, future perturbations, target boundaries, P-PDG alignment, disjoint folds, equal well weights, missing-value handling, matching across histories and model reloads. Repeating fold 1 for all three default families and both horizons reproduced the predictions. Independent checks recovered AP from the precision–recall steps and reproduced alarm counts, lead times and false rates with the original Module B utilities. [Grouped results](../outputs/tables/grouped_cv_results.csv) · [Fold membership](../outputs/tables/stage8a_folds.csv) · [Fold metrics](../outputs/tables/stage8a_fold_metrics.csv)

