# Stage 8F-F final comparative evaluation

No method demonstrated meaningful advance warning while meeting both primary evaluation limits. Upward Z-score had the most shared warnings, but exceeded the alarm budget. Random Forest did not establish an improvement over statistical drift methods. Forecast-residual integration slightly increased AP without a dependable gain in warning performance.

All conclusions are development evidence. Models, features, thresholds and earlier results remained frozen. No reserved test data were scored or opened. The secondary configuration remains unexecuted.

[Executed notebook](../notebooks/08FF_final_comparative_evaluation.ipynb) · [Consolidated academic report](PHASE_08F_REPORT.md) · [Settings](../experiments/stage_8f/final_evaluation_settings.json)

## Populations and frozen definitions

The main design uses S5, real classes 0/6/7/8/9, one-minute means, a 30-minute input, a 15-minute forecast horizon and one-minute origins. The 28-well development roster includes 58 previously eligible events on 21 event-bearing wells. The exact six reserved test wells remain excluded.

The shared comparison uses 66,013 identical origins, 32 events and 1,089.32 normal monitoring hours. Its positive prevalence is .007029. Full populations differ by reference and initialization availability. We preserve saved flags and episode starts when filtering. An ongoing episode cannot turn into a new warning at a shared origin. False-start counts therefore include starts occurring on the shared grid, while normal flag fractions retain ongoing alert burden.

Thirteen wells completed the earlier four-hour calibration rule. Twelve supplied evaluation. Nine wells could not complete or certify the first calibration block, six lacked eligible origins and one calibrated well lacked later evaluation. This failure pattern must remain in coverage denominators. Calibration compliance is distinct from achieved evaluation compliance.

## Comprehensive primary comparison

The shared table below gives points on identical exposure. AP is average precision with the saved score ties respected. Constant-score AP equals prevalence. Model outputs are uncalibrated scores.

| Method | AP | AP lift | Warnings / 32 | False episodes/h | Normal flags | Median lead, s |
|---|---:|---:|---:|---:|---:|---:|
| Zabsolute | .00594 | .845 | 2 | .274 | 3.67% | 442.5 |
| Zup | .00722 | 1.027 | 8 | .436 | 7.86% | 328 |
| Zdown | .00638 | .908 | 0 | .404 | 4.89% | undefined |
| EWMA | .00549 | .781 | 1 | .266 | 5.74% | 614 |
| CUSUM | .00490 | .697 | 0 | .375 | 7.05% | undefined |
| Naive residual | .00754 | 1.073 | 0 | .371 | 36.02% | undefined |
| Holt residual | .00648 | .922 | 0 | .364 | 25.05% | undefined |
| ARIMA residual | .00655 | .932 | 0 | .438 | 25.43% | undefined |
| Selected residual | .00830 | 1.181 | 1 | .453 | 29.69% | 1 |
| RF-A | .00735 | 1.046 | 3 | .283 | 2.14% | 425 |
| RF-B | .00782 | 1.113 | 2 | .841 | 9.67% | 526 |
| RF-C | .00796 | 1.132 | 4 | .844 | 8.20% | 454 |
| Missingness only | .00886 | 1.260 | 0 | 0 | 3.42% | undefined |
| Constant | .00703 | 1 | 0 | 0 | 0% | undefined |
| No-alert | .00703 | 1 | 0 | 0 | 0% | undefined |

The missingness diagnostic's zero shared starts coexist with ongoing normal alerts. Its ranking advantage does not locate approaching faults. Neither that diagnostic nor the forests should be selected by AP alone.

Coverage-adjusted recall divides warnings by the original 58 events. Shared values are 13.79% for Zup, 5.17% for RF-A, 3.45% for RF-B and 6.90% for RF-C. Ordinary shared event recall divides by 32.

Full RF-A monitors 33 events in 1,250.21 normal hours, warning on four at .294 false episodes/h. Full RF-B/C monitor 32 in 1,089.32 hours, warning on two/four at .841/.844 per hour. Other full populations are given in the full table. Constant and diagnostic methods remain mathematically defined beyond physical-score support, which does not demonstrate sensor monitoring.

The comprehensive CSVs include origin precision, recall, F1, AP lift, contributing wells, all five event counts, hours, calibration failures and compliance. No method with successful physical warnings meets both .25 episodes/h and 1% flags. Zero-warning references meet the limits without demonstrating forecasting.

[Final comparison](../outputs/tables/stage_8f/final_model_baseline_comparison.csv) · [Shared](../outputs/tables/stage_8f/shared_population_comparison.csv) · [Full](../outputs/tables/stage_8f/full_population_comparison.csv)

## Whole-well bootstrap uncertainty

We used 2,000 replicates with seed 42. Each samples 28 development wells with replacement. All origins, events, saved starts and native exposure credits from a sampled well receive its multiplicity. A repeated well never creates a joined time series. Eligible events on unmonitored wells still contribute to coverage-adjusted denominators. No individual window or event was independently resampled.

For AP, combine score ties, accumulate weighted true positives and total positives, and sum precision weighted by recall increments. For other rates sum the weighted counts and exposures before dividing. Median lead repeats successful event leads by well multiplicity. Use percentile 2.5% and 97.5% limits on defined replicates. The same draw matrix serves every method and paired comparison.

Selected shared results follow.

| Method | AP, 95% CI | Event recall, 95% CI | False episodes/h, 95% CI |
|---|---|---|---|
| Zup | .00722 [.00220, .02463] | .250 [0, .361] | .436 [.195, .752] |
| RF-A | .00735 [.00247, .02002] | .094 [0, .169] | .283 [.129, .503] |
| RF-B | .00782 [.00206, .01944] | .063 [0, .250] | .841 [.213, 1.413] |
| RF-C | .00796 [.00223, .01957] | .125 [0, .364] | .844 [.395, 1.384] |
| Selected residual | .00830 [.00524, .02686] | .031 [0, .154] | .453 [.173, .815] |
| EWMA | .00549 [.00255, .02676] | .031 [0, .118] | .266 [.113, .518] |

AP-lift intervals include one for Zup (.843–2.300), RF-A (.829–1.749), RF-B (.704–2.901) and RF-C (.674–3.411). Shared coverage-adjusted recall intervals are 0–.222 for Zup, 0–.103 for RF-A, 0–.116 for RF-B and 0–.188 for RF-C.

All 2,000 replicates defined the non-lead metrics in this run. Lead medians were undefined in 740 RF-A, 260 RF-B, 84 RF-C, 90 Zup and 696 selected-residual replicates. Methods with no successful warnings had 2,000 undefined lead medians. Among defined draws the RF-A interval is [425,425] seconds because all shared successes come from a single well. This degenerate interval cannot imply precise or transferable warning timing. Zup's conditional lead interval is [157,558] seconds and RF-B's [508,544].

These intervals characterize sampling uncertainty conditional on observed wells and frozen predictions. They omit retraining, recalibration, feature selection and earlier model-selection uncertainty. Predictions from different held-out folds share training wells. Calibration dependence and the small number of independent wells further limit interpretation. We do not report class-specific confidence intervals from sparse well counts.

[All interval estimates and undefined counts](../outputs/tables/stage_8f/bootstrap_confidence_intervals.csv)

### Paired differences

Differences are method A minus B with identical well draws.

| Comparison | AP difference, 95% CI | Recall difference, 95% CI |
|---|---|---|
| RF-B minus RF-A | +.00047 [−.00180, .00407] | −.031 [−.154, .250] |
| RF-C minus RF-B | +.00014 [−.00077, .00187] | +.063 [0, .235] |
| RF-B minus Zup | +.00060 [−.00775, .00599] | −.188 [−.333, .176] |
| Selected residual minus Zup | +.00108 [−.00336, .00819] | −.219 [−.348, .083] |
| Selected minus Naive residual | +.00075 [−.00186, .00180] | +.031 [0, .154] |

The RF-B false-rate difference from RF-A was +.558/h [−.069,1.131]. Selected residuals added .082/h [.008,.288] relative to Naive residuals. These are exploratory intervals across many comparisons, without familywise inference. Median-lead differences condition on different methods' successful event sets and can have many undefined draws. They are not timing comparisons on identical successfully predicted faults.

Zup is the statistical reference because it had the most warnings in the published D comparison. That does not make it budget-compliant. The conditional bootstrap does not account for the choice of this reference.

[Paired comparisons](../outputs/tables/stage_8f/paired_model_comparisons.csv)

## Classes, wells and precursor evidence

All six class-6 and eleven class-9 events occur on wells that failed this calibration policy. They therefore provide no calibrated physical alarm evaluation. Class-7 and class-8 coverage is 21 and 11 events for RF-B/C. Full RF-A covers 22 class-7 and 11 class-8 events.

Zup's eight warnings comprise seven class-7 and one class-8 event, on three wells. Five warnings come from WELL-00024. Removing that well leaves three warnings. Shared RF-A warnings all disappear when WELL-00024 is omitted. RF-B warnings occur on WELL-00006 and WELL-00032. RF-C adds two events on WELL-00019. There is no broad replication across independent wells.

The final class table includes initial sensor-completeness support, calibrated-well exclusions, eligible event-bearing wells and monitored wells. Sensor completeness columns refer to the original main-grid opportunity screen, not guaranteed complete features after calibration. Per-well tables report calibration durations, cutoffs, normal exposure, alarm violations and lead quartiles. Unmonitored wells remain explicit.

Reuse of prior paired analyses gives the following qualified classification.

| Class | Evidence assessment | Actual support and limitation |
|---|---|---|
| 6 | Insufficient | Opposite P-TPT/T-TPT residual variability changes in one matched event; only two original development wells; no calibrated alarm evaluation |
| 7 | Weak or inconsistent | T-TPT slope, SD and recent contrast increased on four supported wells; P-MON-CKP SD decreased on five; warnings concentrated and residual responses mixed |
| 8 | Consistent and promising for a narrow measurement pattern | T-TPT and residual SD increased on four supported wells across seven paired events; alarm performance remains poor |
| 9 | Weak or inconsistent | P-JUS-CKGL SD increased and P-MON-CKP SD decreased on four supported wells across six paired events; no calibrated alarm evaluation |

Class-8 normalized temperature SD effect was 1.16 and residual SD effect 1.36 under the descriptive median-to-scaled-MAD definition. Class-7 temperature slope effect was 1.38. These finite-support screens involve many features. The leave-one-well-out effect ranges remain in the paired-feature table and no multiplicity-adjusted inference is claimed. EWMA detected one event overall. CUSUM had no successful starts, despite visible accumulations during ordinary operation. The earlier timing comparison did not consistently put residual changes before raw changes.

Class 1 had late pressure-variability evidence on one of two training wells. Class 2 showed a short-lead temperature slope pattern that weakened at longer histories, with warnings concentrated in one well. Class 5 had six original training events on one well and no grouped S5 forest warnings. These classes were excluded from the approved gradual experiment, not declared physically unpredictable. Classes 3 and 4 remain ineligible because they lack confirmed-normal lead-in.

[Class performance](../outputs/tables/stage_8f/final_class_performance.csv) · [Well performance](../outputs/tables/stage_8f/final_well_performance.csv) · [Sensitivity](../outputs/tables/stage_8f/well_sensitivity.csv) · [Precursor summary](../outputs/tables/stage_8f/precursor_evidence_summary.csv)

## Comparison with earlier Module B and six hypotheses

Stage 8A's five-minute XGBoost warned on 1/55 grouped training events and missed the five validation events. Stage 8B's reused test aggregates show no five-minute warnings on shared test events for the expanded XGBoost or original forest. Those previously inspected test results are supplementary context. We did not open or score their prediction files.

Stage 8D's five-minute forest warned on 10/79 grouped events and 0/12 validation events. Of the 32 RF-B monitored gradual events also present in D development, D warned on two and RF-B warned on two. Twenty-eight were earlier grouped training events and four earlier validation events. They are not equivalent prediction opportunities. The forecasts use five versus fifteen minutes, different strides and calibration, different features, expanded history and pooled development training. We do not attribute any difference to history alone.

| Hypothesis | Assessment |
|---|---|
| Longer histories capture more useful gradual precursors | Inconclusive; no isolated 30/60-minute contrast or equivalent short-history 15-minute experiment |
| Gradual-mechanism restriction improves consistency | Inconclusive; scope and several other components changed together |
| Per-well normalization reduces operating-level differences | Supported descriptively on matched normal data |
| Per-well calibration improves alarm transfer | Unsupported by achieved evaluation limits; superiority over global calibration was not isolated |
| Statistical baselines are competitive | Partially supported by shared warning counts and lower burden than RF-B/C, without reliable budget-compliant prediction |
| Forecast residuals add predictive information | Unsupported as useful warning improvement; small AP changes remain inconclusive |

Unsupported means not established by the current evidence. It does not establish the absence of physical precursor information.

[Previous-stage protocol table](../outputs/tables/stage_8f/previous_stage_comparison.csv) · [Event overlap](../outputs/tables/stage_8f/previous_stage_event_overlap.csv) · [Hypotheses](../outputs/tables/stage_8f/hypothesis_assessment.csv)

## Budget sensitivity and secondary recommendation

The unified sweep uses the existing .05/.10/.25/.50/1.00 episode/hour calibration budgets with the fixed 1% flagging constraint. It recalculates no threshold. Curves compare achieved evaluation rates, lead time, flag fractions and monitoring coverage. Only the constant and no-alert references meet both primary evaluation constraints throughout, with zero warnings. No more favorable threshold or budget is selected retrospectively.

**Proceed with the secondary configuration only for explicitly identified research reasons.** A defensible question is whether the replicated class-8 temperature-variability pattern persists at a 30-minute lead and survives normalization. Stage 8F-A supports 53 events on 19 wells before new initialization/calibration losses, versus 55/20 for the main design. Forty-eight support the exact native 30-minute lead; only 32 events on ten wells have all five complete sensors. Actual secondary post-calibration coverage remains unknown. The 24-hour calibration screen already removed classes 6 and 9 from the main design.

A later experiment would require a fresh joint eligibility/calibration checkpoint and predeclared hypotheses. Changing both history and horizon still cannot isolate a history-length benefit. Main-design failure alone is not a reason to use longer windows. No secondary data processing or modelling was executed.

## Reproduction and verification

The notebook executed with ten final figures and explanatory notes. Reusable evaluation code is in cluster_bootstrap.py, final_evaluation.py, final_interpretation.py, final_figures.py and verify_ff.py. Bootstrap multiplicities and all replicate metrics are stored separately in data/interim/stage_8f/8ff. The published settings fix seed 42, 2,000 draws, the full development roster and conditional percentile intervals.

Run final_evaluation, final_interpretation, final_figures and verify_ff in the project environment. Saving the notebook precedes ff_manifest. REBUILD in the notebook reruns this evaluation only, with no fitting.

Verification reproduced prior D/E metrics and checked saved-artifact hashes, shared targets and exposure, 58-event denominators, native onset and lead arithmetic, nonoverlapping minute exposure credits, paired draw alignment, AP with tied scores against weighted scikit-learn calculations, identity resampling, undefined replicate counts, calibration separation and reserved-well exclusion. Earlier causality tests remain valid for the hash-preserved code and inputs. We did not invoke earlier verification modules that refit forests.

Stage 8F-F stops here. No model retraining, threshold changes, reserved test scoring, secondary execution, Phase 9 work or automatic commit.

