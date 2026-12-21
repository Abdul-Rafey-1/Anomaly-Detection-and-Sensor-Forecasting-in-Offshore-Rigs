# Stage 8F-G secondary long-context experiment

The secondary design provided a limited research result, without establishing reliable earlier fault warning. RF-B warned on more events than its main counterpart on matched opportunities, but all five secondary RF-B warnings occurred within 15 minutes of onset. Alarm limits still failed, ranking gains did not exceed uncertainty, and the targeted temperature-variability precursor did not become stronger.

[Notebook](../notebooks/08FG_secondary_configuration.ipynb) · [Separate YAML](../experiments/stage_8f/secondary.yaml) · [Tables](../outputs/tables/stage_8f/secondary/) · [Figures](../outputs/figures/stage_8f/secondary/)

## Feasibility checkpoint and declared changes

Stage 8F-F allowed secondary work only for an explicit research question. We investigated whether class-8 temperature variability persists at a 30-minute lead and is captured better with longer history. This was motivated by the earlier four-well descriptive result, rather than simply by poor main-design predictions.

Native real recordings were reread individually using the approved ownership and label utilities. The secondary design retained 53 within-horizon events on 19 wells before normalization and calibration, versus 55/20 for the main design. Forty-eight events had at least 90 minutes of contiguous normal history and exact native 30-minute support. Only one onset aligned to an exact scheduled lead. A preliminary joint initialization/calibration screen retained 23 potential monitored events on ten event-bearing wells, including nine class-8 events on six wells. This was enough for a limited descriptive comparison, with substantial limitations.

All six reserved wells remained excluded. Well assignments and the outer-fold manifest were unchanged. The separate experiment uses S5, classes 0/6/7/8/9, native-complete one-minute means, a 60-minute input, 30-minute horizon and one-minute stride. It retains any two of the same complete sensor histories and excludes unknown labels and post-onset observations.

Necessary changes were declared before evaluation. The normalization reference remains 30 minutes immediately before the entire input. Forecaster fit and residual-reference durations remain 30 minutes each. Residual features therefore need 120 complete minutes. The recent contrast remains five minutes. CUSUM allowance remains .5 SD, EWMA alpha remains .2, and residual alarm accumulation is divided by 60 instead of 30 to retain per-window scaling. Threshold outcome maturation uses 31 minutes after the last calibration origin, followed by fresh 120-minute initialization. Four monitored calibration hours and both alarm constraints were retained.

Statistical persistence settings were frozen from the main per-well settings, with predefined 1/1 where no main setting existed. Forests retained predefined 1/1, zero refractory delay, 64 trees, depth six, leaf support five, max features .5, seed 42 and the approved well/event-balanced weights. All three forests used identical residual-eligible training origins and negative draws. No new parameter or feature search was conducted.

## Eligibility and coverage

| Class | At least 90 minutes / exact-native support | Within-horizon events | Event wells | Positive origins | Negative origins |
|---|---:|---:|---:|---:|---:|
| 6 | 3 | 3 | 1 | 90 | 238 |
| 7 | 24 | 27 | 5 | 731 | 7,641 |
| 8 | 13 | 13 | 8 | 390 | 14,069 |
| 9 | 8 | 10 | 5 | 257 | 1,148 |
| Total, including class-0 negative reference | 48 | 53 | 19 | 1,468 | 119,730 |

Class 0 supplies another 96,634 negative origins. Initial normal exposure is 1,989.02 hours, compared with 2,411.03 main hours. Negative-to-positive imbalance is 81.56, compared with 179.3. The more favorable apparent imbalance partly follows mechanically from doubling the positive warning interval. It does not demonstrate better precursors.

Twelve wells completed calibration; eleven supplied evaluated forest monitoring. Ten failed to complete or certify the first normal block and six had no origins. Calibrated physical evaluation contains 14 class-7 and nine class-8 events across ten event-bearing wells. Classes 6 and 9 still lack calibrated physical evaluation. RF-A has wider monitoring support than residual variants.

The eligibility and event ledgers preserve reasons for exclusion, sensor completeness and exact/scheduled lead differences. No history was shortened, completeness relaxed, calibration duration reduced or global threshold substituted. Complete-case S5 supports fewer events than the any-two policy. Per-sensor completeness describes raw opportunities and does not imply all later normalization/error scales are usable.

The original 58-event development cohort remains the coverage-adjusted denominator. The configured native-eligible count is 53 and final monitoring counts are smaller. This distinction prevents improved reported recall by dropping uncovered events.

Before threshold calibration, normalization retains 48 events and the full residual-feature policy retains 37. The corresponding main counts were 53 and 47. Class 8 retains all 13 events before calibration, so its later loss to nine monitored events reflects calibration and monitoring reservation rather than a missing raw 60-minute history. The separate initialization_coverage.csv records class-specific origins, event support and exposure. The summaries module reproduces these derived coverage tables without fitting models.

## Secondary model and baseline results

Full-population primary-budget points follow. AP is average precision. Forest and diagnostic outputs are uncalibrated scores.

| Method | Warned / monitored | AP / prevalence | False episodes/h | Normal origins flagged | Median lead |
|---|---:|---:|---:|---:|---:|
| Zabsolute | 2/23 | .00867 / .01388 | .498 | 6.32% | 1,002.5 s |
| Zup | 3/23 | .01361 / .01388 | .367 | 10.70% | 957 s |
| Zdown | 2/23 | .01182 / .01388 | .702 | 23.22% | 636.5 s |
| EWMA | 2/23 | .00853 / .01388 | .422 | 6.83% | 972.5 s |
| CUSUM | 2/23 | .00841 / .01388 | .460 | 9.69% | 876.5 s |
| Naive residual | 1/22 | .01421 / .01331 | .226 | 30.16% | 457 s |
| Holt residual | 1/23 | .01223 / .01392 | .216 | 22.84% | 697 s |
| ARIMA residual | 2/23 | .01184 / .01392 | .239 | 23.64% | 904 s |
| Selected residual | 2/23 | .01692 / .01392 | .268 | 27.65% | 904 s |
| RF-A | 3/30 | .01265 / .01397 | .402 | 2.99% | 830 s |
| RF-B | 5/23 | .01427 / .01399 | .368 | 7.39% | 520 s |
| RF-C | 1/23 | .01375 / .01399 | .374 | 9.04% | 596 s |
| Missingness only | 0/31 | .01659 / .01336 | .00188 | .012% | undefined |
| Constant / no-alert | 0/31 | .01336 / .01336 | 0 | 0% | undefined |

Lower episode counts for some residual methods coexist with long alert durations. None of the methods providing physical warnings met both .25 false episodes/hour and 1% normal flags. The diagnostic and zero-warning references do not demonstrate forecasting success.

RF-A supplied 913.23 normal hours; RF-B/C supplied 761.70. Coverage-adjusted recall is 3/58, 5/58 and 1/58. There are respectively 28, 35 and 35 uncovered original events. The shared-secondary-method comparison covers 22 events because of joint model/sensor support. On that population RF-A/B/C warn on 2/5/1 events. Residuals help this secondary forest comparison on observed warning counts, while explicit missingness does not. This result differs from the main experiment and is not robust evidence of general improvement.

Thirty-six forest bundles, local feature caches, out-of-sample scores, thresholds, event ledgers, training counts, feature importance and all budget results are stored separately under 8fg or secondary directories.

## Main versus secondary on matched populations

Comparisons require shared event IDs, wells and exact origins. The two designs keep their own labels because the targets differ. We separately report common negative exposure using only origins confirmed negative under both horizons, crediting the smaller exposure duration. Saved flags and starts remain unchanged. Filtering never creates a new episode.

| Method | Shared events | Main warnings / secondary | Main AP / prevalence | Secondary AP / prevalence | Joint-normal false rate, main / secondary |
|---|---:|---:|---:|---:|---:|
| RF-A | 30 | 3 / 3 | .00823 / .00772 | .01266 / .01398 | .290 / .402 |
| RF-B | 23 | 2 / 5 | .00920 / .00736 | .01433 / .01405 | .867 / .369 |
| RF-C | 23 | 4 / 1 | .00967 / .00736 | .01380 / .01405 | .882 / .376 |
| Zup | 23 | 6 / 3 | .00774 / .00728 | .01362 / .01389 | .484 / .368 |

Raw AP increases are not isolated evidence of a longer-history benefit. The positive interval doubles, prevalence changes, normalization reference timing moves earlier and calibration/monitoring coverage changes. In particular, matched RF-B AP lift falls from about 1.25 to 1.02 despite higher raw AP.

Secondary RF-B's five warnings have leads 20, 476, 520, 734 and 840 seconds. None starts between 15 and 30 minutes before onset. Three are class-8 events on WELL-00019 and two class-7 events on WELL-00023. Secondary RF-A has one 1,420-second warning on WELL-00019 and two later warnings on WELL-00024. RF-C warns once on WELL-00019. These successes are concentrated in few wells.

The lead-band ledger counts new starts in (0,15] and (15,30] minutes without resetting alarm state. Main-design starts in the latter band were false starts under its original 15-minute target. They are shown as exploratory earlier indications and never retroactively credited in main metrics. An event can have different new episodes in both bands, so band counts must not be summed as unique overall recall.

## Bootstrap uncertainty and robustness

Use 2,000 whole-development-well draws with seed 42, the same 28-well roster and frozen starts/exposure. The saved multiplicity matrix matches the main resampling methodology. All origins and events from a sampled well receive its multiplicity. No random window resampling occurs.

| Method | Full event recall, 95% CI | False episodes/h, 95% CI |
|---|---|---|
| RF-A | .100 [0,.152] | .402 [.138,.867] |
| RF-B | .217 [0,.500] | .368 [.144,.840] |
| RF-C | .043 [0,.139] | .374 [.139,.752] |
| Zup | .130 [0,.273] | .367 [.168,.539] |

The interval table includes AP, AP lift, coverage-adjusted recall, flag fractions and successful lead medians for every method, with undefined replicate counts. Lead intervals condition on successful warnings and omit draws without success. Class-level performance is descriptive because there are few independent wells.

Paired matched RF-B secondary-minus-main AP-lift interval is [−.925,.573] and event-recall interval [−.259,.435]. The ranking and recall changes remain inconclusive. Its own-target false-rate difference interval is [−.950,−.001], but horizon-specific negative definitions differ; the harmonized joint-negative point comparison is reported separately. No isolated causal improvement from window length is inferred.

These intervals condition on the observed wells and saved out-of-sample predictions. They omit retraining, calibration and selection uncertainty. Few successful wells, shared training data and operating changes constrain interpretation.

## Precursor comparison

The primary research question used fixed native 15- and 30-minute leads, rounded only to the first available minute at or after each requested origin. Controls end 120 minutes earlier in the same recording for both configurations. This deliberate change from the earlier 60-minute control separates the longer input/reference histories and is applied symmetrically. Comparisons use the same events, times and finite feature support. Outcomes never alter trained models or thresholds.

For class 8 at the 30-minute lead, six events on four wells supported the matched temperature analysis. Main temperature SD differences were positive on three wells, with median +.223 normalized units and effect .811. Secondary differences were positive on one and negative on three, median −.023 and effect −.207. The normalized SD pattern did not strengthen.

Temperature residual SD increased on three of four supported wells in both configurations. Its effect was .749 for main and .590 for secondary. Temperature slope was mixed in secondary, positive on two and negative on two. Main and secondary reference positions differ, so these normalized changes cannot be interpreted as direct physical deterioration magnitudes. The event/well effect table includes trends, level shifts, variability, recent contrasts, cross-sensor relationships, EWMA and directional accumulations.

Class 6 remains insufficiently supported. Class 7 responses vary by channel, lead and well. Class 9 has descriptive pressure changes but no calibrated physical warning evaluation. All effect screens are exploratory with multiple comparisons, missingness and possible already-deteriorating earlier controls. No inferential precursor claim or feature selection follows from these results.

Residual trend and cumulative deviation were generated as diagnostic candidates in the cache. The core forest block remains the approved 20 residual features. Cumulative sum remains redundant with 60 times mean, and the extra candidates were not added to the classifiers.

## Scientific interpretation and recommendation

The secondary design supplies a useful negative test of the proposed slower temperature-variability hypothesis. It does not strengthen that specific precursor or demonstrate reliable warnings 15–30 minutes ahead. RF-B's higher observed recall and lower episode rate deserve a descriptive note, but are concentrated on two wells, have wide intervals and fail the normal flag constraint. RF-C's decline further weakens a general instrumentation-independent interpretation.

For a future independent research evaluation, prefer the main 30-minute/15-minute design as the default because it preserves more monitored events and exposure. Keep temporal-only RF-A and upward Z-score as research references if a classifier/baseline comparison is required. Neither is operationally validated. Do not automatically select or score a reserved-test model from this report. An eventual test protocol must freeze the candidates and address commissioning/calibration feasibility before opening those wells.

Do not choose the secondary design merely for its higher raw AP or RF-B recall. The target, normalization timing and monitoring population all changed. No practical forecasting configuration met both alarm limits.

## Verification and reproduction

Code is isolated under src/stage8f/secondary. The separate YAML records every changed duration and retained parameter. The notebook executes saved analyses and displays ten figures. Feature/model generation and the full bootstrap are available through explicit rebuild commands, without affecting the main caches.

Verification checks future perturbation, truncated native/minute histories, exact 60-minute arithmetic, independent slope calculations, residual sum identities, missing and flat channels, strict native resampling, raw eligibility against Stage 8F-A, target timestamps, exact fold preservation, saved-model score replay, every primary cutoff, persistence/episode replay, calibration maturity and separation, bootstrap identity and weighted AP, reserved-well exclusion and earlier artifact hashes. A verification comparison initially mixed the 58 fault rows with 511 normal-reference rows; its population filter was corrected before passing.

No reserved test scores, further optimization, boosting model, Phase 9 work or automatic commit occurred. Stop after Stage 8F-G pending explicit approval.

