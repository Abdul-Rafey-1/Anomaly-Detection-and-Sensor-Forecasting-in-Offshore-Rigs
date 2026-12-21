# Stage 8F-E long-context Random Forest comparison

The forests did not demonstrate dependable improvement over statistical drift alarms. RF-B increased ranking AP slightly relative to temporal-only RF-A, while warning on fewer events and producing nearly three times as many false episodes per hour. Explicit missingness in RF-C recovered two warnings but retained a high alarm burden. No final operational model is recommended.

[Executed notebook](../notebooks/08FE_random_forest_evaluation.ipynb) · [Configuration](../outputs/tables/stage_8f/random_forest_configuration.json) · [Models and inference code](../src/stage8f/random_forest.py)

## Fixed design and calibration limitations

We retained the exact Stage 8F-D 28-well outer manifest, pooled development population, S5, one-minute means, 30-minute input, 15-minute horizon, one-minute prediction stride and first-abnormal/transient onset rules. Ownership, unknown labels and censored outcomes remain unchanged. All six reserved test wells stayed sealed.

The Stage 8D saved five-minute research bundle confirms 64 trees, maximum depth six, minimum leaf support five, half the features per split and seed 42. Use one worker for reproducible execution within the Windows environment. No hyperparameter search was conducted.

Stage 8F-D's scientific limitations persist. Four normal calibration hours cannot precisely establish a .25 false-episode/hour rate. Thirteen wells completed calibration, twelve supplied later evaluation, nine lacked or failed the first required normal block, six lacked eligible origins and one calibrated well had no later evaluation. Classes 6 and 9 have no calibrated evaluation opportunities under this protocol. Their training examples remain available when they belong to other wells.

Before training we reconstructed features in a separate cache. Earlier saved feature matrices cannot simply be joined to the D evaluation dates because their local reference state can originate before the calibration cutoff. All references and forecasters now restart strictly after the saved D restart timestamp. Existing matrices and baselines were preserved.

The three comparisons have fixed groups.

| Variant | Features | Count |
|---|---|---:|
| RF-A | Normalized mean, SD, slope and recent contrast per sensor, pressure contrast and correlations | 23 |
| RF-B | RF-A plus residual mean, SD and directional CUSUM peaks per sensor | 43 |
| RF-C | RF-B plus five input missing fractions, five incomplete flags and two available-channel counts | 55 |

All forests train on the same RF-B-eligible origins within each outer fold, with identical negative draws and sample weights. This controls training population when measuring incremental features. RF-A's full monitoring population is wider because it does not require residual initialization. The initial implementation used different training eligibility. That confound was corrected and all forest fits were rerun before this final evaluation.

Forecaster family selection repeats with the complete outer well excluded, using other wells' class-0 forecast performance. The selected family is applied to training and held-out sensor histories, with local chronological fitting and state updates. There is no data-driven feature subset search, global normalization fit or imputation. Native NaN support was verified with the installed implementation. Labels, well IDs, recording IDs and timestamps never enter X.

## Training weights, folds and local thresholds

Keep all in-fold positives and sample 5% of negatives with seed 42 to bound the cost of 39 repeated 64-tree fits. Equalize class weight totals. Within the positive class give each well equal total mass, divide it equally among that well's events and then their windows. Within the negative class give each well equal mass divided among sampled origins. This reproduces the earlier well/event balancing approach. Origins approximate operating exposure at the fixed minute stride, with partial endpoint credits retained separately in evaluation.

Across the fitted outer folds there were 89,124–110,359 original negative origins and 449–672 positive origins before sampling. Final fitting sizes ranged from 5,122 to 6,179. Training distributions, positive-class representation and absent classes are saved per fold. Each class has half the total training mass after weighting. Calibration and evaluation retain natural prevalence. Weighted forest scores are uncalibrated.

Persistence is predefined at 1/1 for every variant. No model-specific persistence tuning was performed, so no inner model selection or extra tuning folds are required. The refractory period is zero. Gaps, missing predictions and recording boundaries reset alarm state. Only a new start strictly before onset and within the 900-second positive interval can match an event. Earlier ongoing alerts never become new warnings.

Use the exact D calibration origins and later evaluation periods. For each outer well, fit on other development wells, score its earlier normal calibration block and select the lowest cutoff satisfying .25 false episodes/hour and 1% flagged normal origins. Freeze it before evaluation. Recalibrate separately at each predefined sensitivity budget. No earlier numerical threshold was reused. No global fallback is provided.

[Training distributions](../outputs/tables/stage_8f/random_forest_training_distribution.csv) · [Coverage and failures](../outputs/tables/stage_8f/random_forest_coverage.csv) · [Thresholds](../outputs/tables/stage_8f/random_forest_thresholds.csv)

## Results at the primary calibration budget

| Model | AP / prevalence | AP lift | Warned / monitored | Coverage-adjusted recall | False episodes/h | Normal flags | Median lead |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF-A | .006728 / .006355 | 1.059 | 4 / 33 | 4/58, 6.90% | .2936 | 2.14% | 417.5 s |
| RF-B | .007821 / .007029 | 1.113 | 2 / 32 | 2/58, 3.45% | .8409 | 9.67% | 526 s |
| RF-C | .007957 / .007029 | 1.132 | 4 / 32 | 4/58, 6.90% | .8436 | 8.20% | 454 s |

RF-A missed 29 monitored events and uncovered 25 of the original 58 development events. RF-B missed 30 and uncovered 26. RF-C missed 28 and uncovered 26. Full monitoring exposure was 1,250.21 normal hours for RF-A and 1,089.32 for RF-B/C across twelve wells. All variants exceeded both aggregate evaluation constraints despite satisfying them on calibration.

Successful lead distributions were sparse.

| Variant | Minimum | Q1 | Median | Q3 | Maximum |
|---|---:|---:|---:|---:|---:|
| RF-A | 34 | 316 | 417.5 | 498.5 | 719 |
| RF-B | 508 | 517 | 526 | 535 | 544 |
| RF-C | 374 | 393.5 | 454 | 517 | 544 |

All values are seconds before exact native onset. A warning within 15 minutes does not establish a full 15-minute lead. Interpolated quartiles from two or four successful events are highly unstable.

[Metrics](../outputs/tables/stage_8f/random_forest_metrics.csv) · [All 58 events, including uncovered](../outputs/tables/stage_8f/random_forest_event_evaluation.csv) · [By class](../outputs/tables/stage_8f/random_forest_class_performance.csv) · [By well](../outputs/tables/stage_8f/random_forest_well_performance.csv)

### Controlled comparison with frozen statistical baselines

The common intersection contains 66,013 origins and 32 events with prevalence .007029. We retain original chronological flags and episode starts during filtering. No artificial restart or newly credited warning is introduced. Statistical scores and alert decisions are frozen D artifacts.

| Method | Warned events | AP | False episodes/h |
|---|---:|---:|---:|
| Rolling Zabsolute | 2 | .00594 | .274 |
| Rolling Zup | 8 | .00722 | .436 |
| Rolling Zdown | 0 | .00638 | .404 |
| EWMA | 1 | .00549 | .266 |
| Sensor CUSUM | 0 | .00490 | .375 |
| Naive residual | 0 | .00754 | .371 |
| Holt residual | 0 | .00648 | .364 |
| ARIMA residual | 0 | .00655 | .438 |
| Selected residual | 1 | .00830 | .453 |
| RF-A | 3 | .00735 | .283 |
| RF-B | 2 | .00782 | .841 |
| RF-C | 4 | .00796 | .844 |
| Missingness-only diagnostic | 0 | .00886 | 0 |
| Constant and no-alert | 0 | .00703 | 0 |

Upward Z-score warned on more events than every forest. RF-A reduced episode burden relative to it, but still exceeded .25/hour and 1% flags. RF-B and RF-C had much greater false-alarm burden. Their slightly higher AP cannot justify selection. The missingness-only diagnostic had the highest AP in this table while warning on no events and flagging 3.42% of shared normal origins. Zero episode starts after filtering does not imply zero ongoing alert burden.

On common origins RF-A warned on three events, RF-B on two and RF-C on four. Adding residuals therefore did not improve useful warning recall here. Explicit missingness recovered two warnings relative to RF-B. This did not restore budget compliance or establish physical predictive information. Full method-specific populations and shared results are reported separately.

[Combined comparison](../outputs/tables/stage_8f/preliminary_model_baseline_comparison.csv) · [Feature ablation](../outputs/tables/stage_8f/random_forest_feature_ablation.csv)

## Generalization, calibration transfer and feature interpretation

All four full RF-A warnings came from WELL-00024 and class 7. Removing that well leaves zero warnings. RF-B warned once on WELL-00006, class 7, and once on WELL-00032, class 8. RF-C warned on those events and two class-8 events on WELL-00019. No class-6 or class-9 alarm performance can be estimated.

At the primary budget, six of twelve RF-A wells, seven RF-B wells and eight RF-C wells violated at least one local evaluation constraint. RF-A on WELL-00024 produced 1.35 false episodes/hour. RF-B's two successful wells produced 1.54 and 1.58/hour. RF-C produced 2.41/hour on WELL-00019. The modest successes thus coincide with substantial local burden.

Without refitting outer predictions, dropping one evaluation well changed pooled AP ranges to .00500–.00898 for RF-A, .00502–.00978 for RF-B and .00489–.00992 for RF-C. RF-B remaining false rates ranged .512–1.125/hour and RF-C .698–1.003/hour. This sensitivity and the small numbers of event-bearing wells preclude a robust generalization claim.

Mean impurity importance assigned RF-B 57.3% to residuals and 42.7% to temporal features. RF-C assigned 56.1% to residuals, 41.2% to temporal features and 2.7% to explicit missingness. Leading RF-B inputs included P-JUS-CKGL upward residual accumulation and P-MON-CKP directional residual sums and SD. These importances describe how forests fit training data. They do not show out-of-well predictive usefulness or causal precursors.

One bounded training-fold grouped permutation check, excluding WELL-00001, shuffled each entire feature group jointly. Temporal and residual group permutations reduced sampled training AP substantially. Explicit missingness reduced RF-C training AP by .048. The probe used 5,167 sampled training rows. Its AP values cannot be compared directly with naturally imbalanced held-out AP. It is an overfit-sensitive diagnostic with one shuffle, without inferential uncertainty. Native missing branches can still learn instrumentation even in RF-A and RF-B.

[Importance](../outputs/tables/stage_8f/random_forest_feature_importance.csv) · [Grouped permutation](../outputs/tables/stage_8f/random_forest_group_permutation.csv) · [Omission sensitivity](../outputs/tables/stage_8f/random_forest_omission_sensitivity.csv)

## Budget sensitivity and limitations

For calibration budgets .05, .10, .25, .50 and 1.00 episodes/hour, RF-A warned on four events throughout. RF-B warned on three at .05/.10 and two at the other budgets. RF-C warned on four throughout. Realized evaluation rates ranged .271–.298/hour for RF-A, .812–.935/hour for RF-B and .786–.867/hour for RF-C. Every point exceeded 1% normal flags. More sensitive thresholds can start alerts too early, reducing the number of newly matched events. Budget sweeps remain exploratory and cannot choose an evaluated threshold retrospectively.

Independent normal commissioning remains assumed. The four-hour calibration duration is too short to precisely estimate rare episodes, and operating conditions shifted later. Residual methods need longer initialization and usable error scales, reducing coverage. Slight coverage differences from standalone residual alarms reflect joint temporal/residual completeness. Classes 6 and 9 appear in training but have no independent calibrated held-out confirmation under this policy. Previous inspection of original test wells remains part of the project history, although none were opened here.

## Reproduction and verification

Separate caches in data/interim/stage_8f/8fe store training features, freshly restarted monitoring features, out-of-sample calibration/evaluation scores and budget-specific predictions. Thirty-nine local model bundles are saved in models/stage_8f/8fe, including the calibrated well with no subsequent evaluation. Bundles record forest parameters, feature order, training wells and fold-specific forecasters.

Run the following modules in order using the project environment.

```powershell
python -m src.stage8f.fe_data
python -m src.stage8f.random_forest
python -m src.stage8f.fe_figures
python -m src.stage8f.verify_fe
# Execute and save the notebook before refreshing the manifest.
python -m src.stage8f.fe_manifest
```

The executed notebook reuses computed outputs and displays nine figures with interpretations. REBUILD regenerates this stage only. Verification checks future-value perturbations, truncated histories with finite residual features, raw target-key alignment, normalization and forecast-error causality, file and gap boundaries, outer well isolation, fixed feature order, native NaNs, sample and event weights, deterministic refit, all saved thresholds, calibration/evaluation separation, full metrics, common-population integrity and original episode preservation. Prior D hashes and earlier workspace fingerprints are retained through the archived settings and status.

Stop after Stage 8F-E. These are development results. No final model, reserved test evaluation, secondary design, boosting model, Phase 9 work or automatic commit was performed.

