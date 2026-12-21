# Stage 8D | Does a larger fault population improve advance warning?

**Expansion improved some five-minute rankings and grouped warnings. It did not establish reliable warnings on validation wells.** Keeping the same forest recipe and the same 55 grouped events, the five-minute model warned on nine events after expansion versus three before. On the 12 expanded validation events both versions warned on zero. A separate two-sensor forest warned on one of its 11 eligible validation events at its grouped cutoff. Keep both S5 finalists as research models only.

The run preserves the original experiments. Neither test population was scored. Prior work examined the original test wells, so future reuse is supplementary. The newly allocated test wells have undergone eligibility and data-integrity checks only. Their first model evaluation remains pending.

[Executed notebook](../notebooks/08D_expanded_fault_forecasting.ipynb) · [Matched training comparisons](../outputs/tables/stage8d_matched_finalists.csv) · [Validation results](../outputs/tables/stage8d_validation_metrics.csv)

## 1. The expanded population

We independently reread timestamps and fault labels from all 525 original real fault files, starting from the [Phase 1 inventory](../outputs/tables/inventory.csv). We located the first known nonzero label, including transitions, and measured uninterrupted normal history immediately before it. The 107 files with at least 360 seconds of normal history, enough for a 60-second input at an exact 300-second lead, matched [Stage 8C](PHASE_08C_REPORT.md) by ID. No shorter positive histories were found in Stage 8C. We then checked the actual eligible windows separately for each design. No two retained onsets shared a well and timestamp.

The 701 files comprise 594 normal recordings and 107 fault recordings. The 35 additions comprise four class 1, eleven class 5, six class 6 and fourteen class 9. The 43 class-9 files without onsets, classes 3 and 4 without confirmed normal history, and all synthetic recordings are excluded. All known normal spans in included recordings remain eligible subject to ownership, history, sensors and target completeness. Unrelated files are never joined. The earliest start owns an overlap, with filenames breaking ties. Ownership changes relative to original files affected unknown rows only.

### Allocation before model fitting

All 26 original wells kept their assignments. We enumerated the 6,561 possible assignments of eight further wells. Of these, 1,266 put at least one event of each of classes 5 and 9 in every split. For each feasible assignment we summed squared deviations of split shares from 70/15/15 for total events, class-5 events, class-9 events, owned normal seconds and wells. We also included the corresponding shares of total events, normal seconds and wells within the new group to avoid concentrating it in one split. Each term had equal weight. A seeded random draw (42) broke ties. Exposure here uses normal labels before any sensor filtering. No sensor pattern or score influenced the split.

| Group | Added well numbers | Files | Wells / event wells | Class 1 | 2 | 5 | 6 | 7 | 8 | 9 | Events |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 20, 37, 40, 41, 42 | 477 | 23 / 21 | 2 | 18 | 6 | 6 | 26 | 11 | 10 | 79 |
| Validation | 16 | 125 | 5 / 5 | 2 | 1 | 4 | 0 | 2 | 2 | 1 | 12 |
| Reserved test | 14, 15 | 99 | 6 / 5 | 0 | 3 | 1 | 0 | 8 | 1 | 3 | 16 |

These event counts hold for any two complete S5 sensors at all tested input lengths and horizons. Class 5 is represented by only one well per split. Five validation events come from WELL-00016, while WELL-00006 supplies 580.35 of 601.06 five-minute validation hours. Class 6 has neither validation nor test recordings. Class 1 has no test recordings. Class-specific claims for them must stay within their support.

[Separate split manifest](../outputs/tables/stage8d_split_manifest.csv) · [Allocation and imbalance figure](../outputs/figures/stage8d_population.png) · [Coverage by class, well and fold](../outputs/tables/stage8d_split_coverage.csv)

## 2. Inputs, targets and coverage

We reused the nine [Stage 7B](PHASE_07B_REPORT.md) matrices in separate copies, appending feature blocks for the added recordings only. Each one-second input ends at the prediction timestamp. Histories of 60, 120 and 300 elapsed seconds contain 61, 121 and 301 readings. Origins occur every 15 seconds. A positive requires the first onset strictly after the origin and within the horizon, with continuous owned normal labels up to onset. A negative requires a complete normal future. Unknown labels, gaps, censored targets and observations after onset cannot supply supervised examples. Positive windows for one event overlap. They increase row counts without creating more independent events.

S2 uses P-TPT and T-TPT. S4 adds P-ANULAR and P-MON-CKP. S5 adds P-JUS-CKGL and S6 adds QGL. Complete requires every channel. Core requires the original pair. Any two requires two complete channels throughout the input. Incomplete channel features remain NaN. No future fill, imputation, scaling or globally learned feature selection was used. None of the labels, well identifiers, timestamps, folder classes or ownership flags is a predictor.

| Training inputs, 120 s history and 300 s horizon | Events / wells | Positive / negative origins | Eligible normal hours |
|---|---:|---:|---:|
| S2 complete or core | 71 / 18 | 1,420 / 499,403 | 2,079.56 |
| S4 complete | 44 / 12 | 880 / 225,310 | 938.23 |
| S4 any two | 78 / 21 | 1,560 / 536,818 | 2,235.44 |
| S5 complete | 38 / 9 | 760 / 213,297 | 888.24 |
| S5 any two | 79 / 21 | 1,580 / 538,886 | 2,244.06 |
| S6 complete | 38 / 9 | 760 / 150,235 | 625.67 |
| S6 any two | 79 / 21 | 1,580 / 538,887 | 2,244.06 |

At this design P-TPT, T-TPT, P-ANULAR, P-MON-CKP, P-JUS-CKGL and QGL had complete histories on 93.0%, 94.5%, 91.5%, 55.1%, 52.9% and 40.2% of eligible training S6 origins. The denominator already requires two S6 channels. The sixth sensor added one training negative origin and no event. The [sensor table](../outputs/tables/stage8d_sensor_coverage.csv) includes each history and horizon. The [training traces](../outputs/figures/stage8d_traces.png) illustrate the added classes at native exact leads. A scheduled prediction can occur later than an exact lead.

For S5 with 120 seconds of history, training negatives per positive fell from 475 to 341 at five minutes and from 2,408 to 1,729 at one minute. At one minute there were 316 positive origins and 546,518 negatives in 2,275.86 normal hours. The five-minute validation population had 237 positives and 144,336 negatives. With a 300-second input it retained all 12 events but only 216 positive opportunities due to short histories. The one-minute validation population had 48 positives and 146,333 negatives at 120 seconds of history.

## 3. Controlled development

### Grouped folds and rules

We kept the original three Stage 8A training folds and allocated the new training wells to minimize squared deviations from equal fold shares for events, classes 5 and 9, normal exposure and well counts. Fold 1 added 37 and 41, fold 2 added 42, and fold 3 added 20 and 40. All validation and reserved wells have fold zero and remain outside every fit.

| Held-out fold | Events | Class 1 | 2 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27 | 0 | 1 | 0 | 3 | 19 | 1 | 3 |
| 2 | 26 | 1 | 14 | 0 | 0 | 1 | 5 | 5 |
| 3 | 26 | 1 | 3 | 6 | 3 | 6 | 5 | 2 |

All six training class-5 events come from WELL-00020. Fold 3 therefore tests that mechanism with no same-class training example in the other folds. Three of the six class-6 onsets arose on WELL-00004 within 76 minutes. Their event keys are distinct but physical independence is uncertain.

Every fit retained all in-fold positives and a seeded 5% negative sample. Original rows come first in their original sorted order to preserve their random draw. Evaluation uses every eligible origin. Class weights equalize class totals. Well balancing also equalizes wells within each class and positive events within each positive well. Training weights are recalculated in each fold. The original RF recipe uses balanced bootstrap weighting. All models use native missing values. Class weighting and subsampling make outputs uncalibrated scores.

We reproduced the earlier two-sensor RF and the shortlisted [Stage 8A](PHASE_08A_REPORT.md) recipes on expanded training data first. Each horizon then compared all three families, basic versus compact features and class versus well weighting at 120 seconds. Additional controlled XGBoost runs compared sensors, matched histories, expanded univariate features, cross features and incomplete-channel flags alone. Each family's leading default broad S5 recipe received the previous regularized and deeper profiles. There were 35 trials per horizon. No exhaustive parameter search was used.

### Cutoffs and shortlisting

An episode starts on a score at or above threshold following a lower score, recording boundary or monitoring gap exceeding 15 seconds. An episode starting early remains a false start even if it extends into the positive interval. The first new positive start earns one event match. Lead measures time until onset. Normal hours sum nonoverlapping eligible negative seconds, capped at one stride per origin and truncated at boundaries.

We reused the Stage 8A threshold grid and pooled out-of-fold limits of 0.25 false episodes per normal hour and 1% of normal origins flagged. Feasible cutoffs prioritize hit wells, then event hits, lower false-start rate and higher threshold. With no hits the earlier tie rule uses the highest feasible false-start rate and then the higher cutoff. Within each family, broad S5 signal recipes rank by hit wells, hits, average precision (AP), then lower false rate. The missingness diagnostic and controlled probes are separate.

Each finalist was fitted on training wells only. Validation disqualified finalists exceeding either alarm limit. Among the remaining models, validation hit wells and events took precedence with ties settled by grouped rank. Validation never adjusted a cutoff. All finalists missed all validation events. The two remaining research selections are saved for reproducible comparison only. The threshold scans, model rankings and checks reuse development labels. They are optimistic estimates of generalization.

[All grouped trials](../outputs/tables/stage8d_grouped_cv_results.csv) · [Fold metrics](../outputs/tables/stage8d_fold_metrics.csv) · [Threshold grid](../outputs/tables/stage8d_thresholds.csv) · [PR and alarm curves](../outputs/figures/stage8d_curves.png)

## 4. Results

AP uses precision weighted by recall increments. A constant 0.5 score with cutoff 1 has AP equal to prevalence and gives no alerts. With no alerts the precision and F1 convention is zero. Metrics are fractions unless marked as percentages.

| S5 finalist | Grouped AP | Grouped hits / 79 | Grouped false/h | Validation AP | Validation hits / 12 | Validation false/h | Normal flagged on validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF 300 s | .010653 | 10 | .135 | .017848 | 0 | 0 | 0% |
| XGBoost 300 s | .002444 | 4 | .219 | .005093 | 0 | 0 | 0% |
| LightGBM 300 s | .005336 | 3 | .004 | .008873 | 0 | 0 | 0% |
| RF 60 s | .000569 | 3 | .050 | .000320 | 0 | .085 | .087% |
| XGBoost 60 s | .005269 | 3 | .123 | .000314 | 0 | 1.147 | 8.905% |
| LightGBM 60 s | .000697 | 2 | .077 | .000294 | 0 | 1.374 | 9.027% |

Constant AP at 300 seconds was .002923 grouped and .001639 on validation. At 60 seconds it was .000578 and .000328. The five-minute forest ranked validation rows above the constant reference, yet its maximum score .643086 remained below its cutoff. All one-minute finalists had validation AP below prevalence. [Classifier table](../outputs/tables/stage8d_classifier_comparison.csv) · [Comparison chart](../outputs/figures/stage8d_classifiers.png)

| Research forest | Origin precision / recall / F1 | Event recall | Median matched lead | False starts / normal hours | Normal flagged |
|---|---|---:|---:|---:|---:|
| 300 s grouped | .071964 / .060759 / .065889 | 10/79 (12.66%) | 228 s | 302 / 2,244.06 | 0.230% |
| 300 s validation | 0 / 0 / 0 | 0/12 | None | 0 / 601.06 | 0% |
| 60 s grouped | .002474 / .025316 / .004508 | 3/79 (3.80%) | 51 s | 113 / 2,275.86 | 0.590% |
| 60 s validation | 0 / 0 / 0 | 0/12 | None | 52 / 609.38 | 0.087% |

**Warning within 300 seconds does not imply a full five-minute lead.** Grouped five-minute hits ranged from 65 to 282 seconds before onset. One-minute leads were 24, 51 and 60 seconds. All 52 one-minute validation false starts occurred on WELL-00006. [Event ledger](../outputs/tables/stage8d_event_evaluation.csv) · [Validation timelines](../outputs/figures/stage8d_timelines.png)

### What changed when training expanded?

The following comparison holds the RF settings and evaluation keys fixed. For each training population the cutoff was developed from its own grouped predictions. In the shared grouped comparison, only the original 55 events and their original negative exposure enter the metrics. This post-selection analysis also reports a common numeric cutoff in the downloadable table.

| Horizon and population | Original-training AP → expanded-training AP | Events warned before → after |
|---|---|---|
| 300 s, shared grouped | .007115 → .010507 | 3/55 → 9/55 |
| 300 s, original validation | .007619 → .008460 | 0/5 → 0/5 |
| 300 s, expanded validation | .005827 → .017848 | 0/12 → 0/12 |
| 60 s, shared grouped | .000531 → .001504 | 0/55 → 2/55 |
| 60 s, original validation | .000278 → .000168 | 0/5 → 0/5 |
| 60 s, expanded validation | .000354 → .000320 | 0/12 → 0/12 |

At the same numeric five-minute cutoff, the original-training forest warned on 1/55 versus 9/55 after expansion. At the same one-minute cutoff the former warned on 9/55 but produced 1.87 false episodes per hour and flagged 5.67% of normal origins. The same number on two uncalibrated score distributions can imply very different burdens. The original five-minute XGBoost recipe rose from .004027 to .008957 AP on identical grouped origins, still warning on 1/55 in both runs. [Matched forest chart](../outputs/figures/stage8d_matched.png) · [Earlier recipe comparisons](../outputs/tables/stage8d_population_comparison.csv)

**Two-sensor control.** The refitted original five-minute forest with its new grouped cutoff .8080035191759654 warned on 1/11 validation events, a class-5 onset on WELL-00016 with 263 seconds of lead. It produced 30 false episodes in 601.59 hours. The 60-second control warned on 0/11. In a separate fixed-cutoff comparison at the historical five-minute cutoff .7714724469783703, the saved original forest warned on 2/11 and the expanded refit on 3/11 at .228 and .140 false starts per hour. The expanded refit warned on two class-5 and one class-8 events there. That historical cutoff produced 0/71 hits on expanded grouped predictions. Its original selection also used some current validation wells. The historical one-minute cutoff flagged 62.46% of expanded validation negatives after refitting. These comparisons warrant caution about transferring thresholds. We did not select a new cutoff from these results.

### Robustness and limitations

- **Mechanisms and wells.** Grouped RF hits at 300 seconds were 7/18 class 2, 2/26 class 7 and 1/10 class 9. The other classes had none. At 60 seconds there was one each in classes 1, 2 and 7. Neither forest warned on class 5 or 6 in grouped evaluation. Class 1 reached 1/2 at one minute, too few cases for a dependable estimate. [By class](../outputs/tables/stage8d_class_performance.csv) · [By well](../outputs/tables/stage8d_well_performance.csv)
- **Concentration.** WELL-00011 accounted for six of ten five-minute warnings and 97 false episodes. Removing it reduced grouped AP to .005433 and hits to 4/66. The forest flagged 29.93% of that well's negative origins and 56.74% on WELL-00013. Pooled limits can conceal extreme local burdens. The first fold exceeded .25 false starts/h at five minutes and the second exceeded 1% flagged at one minute. Omitting WELL-00016 reduced five-minute validation AP from .017848 to .004362. Five validation wells cannot establish a precise transferable warning rate. [Omission sensitivity](../outputs/tables/stage8d_well_sensitivity.csv)
- **Sensors and histories.** On matched S2 origins the compact XGBoost probe achieved its highest AP with S2 at both horizons (.002676 and .000708). On matched S5 histories of 60, 120 and 300 seconds the corresponding five-minute AP was .001673, .001688 and .001773 with no event hit. Only the 60-second history warned once in the one-minute matched comparison. Longer history did not consistently improve warnings.
- **Feature sets and weighting.** At 300 seconds the class-weighted default XGBoost compact, basic, univariate and cross sets warned on 0, 0, 4 and 1 events respectively. Default basic RF improved from 3 to 8 grouped hits after well balancing, then to 10 with the deeper profile. At 60 seconds the default basic RF rose from zero to three hits with balancing. These differences did not transfer to S5 validation warnings.
- **Instrumentation and redundancy.** At both horizons the missingness-only model assigned just three validation scores and one fixed score within each of 125 files. Five-minute AP reached .006957 despite zero warnings. Equipment coverage can identify recordings without timing faults. The training Spearman correlation of T-TPT mean and latest value was .99976 over 9,440 jointly finite samples using up to the first 20 eligible negatives per file. Three within-recording circular shifts per channel increased five-minute AP on average for every sensor. Negative permutation importance and redundant features undermine strong sensor attribution. [Availability patterns](../outputs/tables/stage8d_instrumentation.csv) · [Correlations](../outputs/tables/stage8d_redundancy.csv) · [Permutation results](../outputs/tables/stage8d_permutation.csv) · [Sensitivity figure](../outputs/figures/stage8d_sensitivity.png)

## 5. Frozen research configurations and verification

Both research candidates use 120 seconds of S5 history, any two complete channels, float32 native NaNs, 25 basic features, seed 42 and well/event balancing. Basic features are latest, mean, sample SD, net change and maximum absolute one-second change. Neither qualifies for operational use.

| Horizon | Forest profile | Trees | Depth | Minimum leaf | Features per split | Full-precision cutoff |
|---|---|---:|---:|---:|---|---:|
| 300 s | Deeper | 64 | 6 | 5 | 0.5 fraction | 0.6573556677423702 |
| 60 s | Default | 48 | 4 | 10 | Square root | 0.5758829998748183 |

The local `models/stage_8d/selection.json` identifies the two research models by role, stores exact feature order and thresholds, and links the fitted joblib bundles by hash. The remaining bundles are comparison controls. The local `data/interim/stage_8d/` contains the nine separate Parquets, development scores and matched controls. Models and Parquet caches follow the repository's existing Git exclusions.

Run from the repository root with the existing environment, original data and Stage 7B and 8A artifacts. The notebook reads the results and verifies research metrics without refitting.

```powershell
.\.venv\Scripts\python.exe -m src.stage8d_data
.\.venv\Scripts\python.exe -m src.stage8d_training 300
.\.venv\Scripts\python.exe -m src.stage8d_training 60
.\.venv\Scripts\python.exe -m src.stage8d_results
.\.venv\Scripts\python.exe -m src.stage8d_controls
.\.venv\Scripts\python.exe -m src.stage8d_figures
.\.venv\Scripts\python.exe -m src.validate_stage8d
```

Verification covered allocation, original fold retention, unique owned origins, all nine target matrices, event support by design, negative exposure, future perturbations and truncated native feature replay for added development recordings. We reloaded the six finalists, reproduced validation scores and repeated fold 1 fits exactly. Independent confusion counts, PR steps, start times, leads and rates agreed with stored metrics. The notebook executed with seven embedded figures. Prior model and experimental file hashes remained unchanged. Stage 8E and Phase 9 have not started.

