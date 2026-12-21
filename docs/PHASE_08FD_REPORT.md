# Stage 8F-D statistical early-warning assessment

No method demonstrated reliable warning under both evaluation budgets. Upward sensor Z-score warned on 8 of 32 monitored events, but produced 0.435 false episodes/hour and flagged 7.82% of normal origins. The requested limits were 0.25/hour and 1%. Selected forecast residuals warned once, with one second of lead. No primary classifier or reserved test evaluation was run.

[Executed notebook](../notebooks/08FD_statistical_baselines.ipynb) and the stage configuration document this separate development experiment. Previous results and all six reserved wells remain preserved.

## Protocol

The existing 28-well development roster is unchanged. Use real classes 0, 6, 7, 8 and 9, S5, 30-minute histories, a 15-minute fault horizon and one-minute prediction steps. Stage 8F-A ownership, unknown labels, onset and censored targets remain authoritative. Read only the cached development minute data and origin ledger.

Every channel needs 90 consecutive complete minutes. The first 30 fit a local forecaster, the next 30 supply genuine one-step error mean and SD and the final 30 supply an input. For sensor deviations use the preceding 30-minute reference as in 8F-B. Missing or near-zero scales remain unavailable. At least two complete channel scores contribute to a simple average. Parameters and initialization are local. No future values or operational truth labels control updates.

Rolling Zabsolute averages absolute final standardized sensor readings. Zup and Zdown average signed final values and their negatives. EWMA starts at zero at the left edge of each input and updates with alpha .2. CUSUM starts each direction at zero at that edge, uses allowance .5 reference SD and combines the final upward/downward magnitudes. These window resets are scheduled and independent of onset. Residual scores take the maximum of absolute mean error, mean absolute error and the directional terminal accumulation divided by 30, then average across available sensors. Compare Naive, Holt, ARIMA(1,1,0) and the C-selected recipe.

The selected recipe repeats normal-only forecaster selection with the entire outer well excluded. Fixed detector families have no learned normalization across wells. Only prefix statistics are used. The missingness exception reuses the existing small forest recipe with 64 trees, depth four, leaf support four, balanced classes, seed 42, all positives and a seeded 5% negative sample. Fit separately excluding the outer well. Its inputs are five historical missing fractions and five incomplete flags. No physical sensor values enter it. Outputs are uncalibrated scores.

## Calibration reservation

Before reading fault outcomes, take the earliest origins where all nine physical detector scores are finite. Accumulate at least four monitoring hours using capped native negative exposure credits. Certification must cover the entire first block. If a positive origin is encountered before completion, reject the well rather than searching for a later quiet block. The archive's confirmed-normal annotations stand in for independent commissioning and calibration verification. This assumption cannot be validated prospectively here.

The last calibration origin is followed by 16 minutes for its final exposure outcome to mature. Restart every local reference and forecaster using subsequent observations. Require a fresh 90-minute initialization before evaluation. This excludes shared raw observations between calibration and evaluated inputs or local references. Gaps and recording boundaries restart local state. The first calibration block can span files, but no sensor history crosses a file boundary.

Thirteen wells completed calibration. Nine failed to obtain or certify the first required hours. Six had no in-scope eligible origins. One successfully calibrated well had no subsequent evaluation period. Thus thresholds on twelve contributing wells cannot represent all 28 development wells.

For each detector, budget and persistence rule, enumerate every distinct calibration score plus the smallest floating-point value greater than its maximum. Choose the lowest threshold satisfying both empirical constraints. Persistence is applied before counting flags and episodes. This procedure does not assume monotonic episode counts. There is no global fallback.

At four hours, the one-sided 95% Poisson upper bound is about .75 episodes/hour even with zero observed episodes. Across primary-budget calibration candidates the upper bounds were .746–1.186/hour. Dependence and nonstationarity make these illustrative bounds optimistic. They cannot certify the requested operating budget.

See calibration_periods.csv, per_well_thresholds.csv and calibration_coverage.csv. Full-precision thresholds are preserved in the saved prediction Parquet. The CSV is a human-readable summary.

## Episodes, persistence and outer evaluation

An alert begins when the score satisfies at least k of the most recent n scheduled steps. Require n observed steps to initialize. An alert ends when that condition fails. Missing scores and gaps reset history and terminate alerts. The next complete run must warm up again. A recording change always resets. The refractory period is zero minutes. Separate episodes are allowed after an alert ends.

A new start is successful only if it falls strictly before native onset and within the next 900 seconds. Starts before that interval remain false starts even if their episode continues through it. Lead time uses the exact onset second. All post-onset observations remain excluded.

For each fixed family, compare 1/1, 2/3 and 3/5 using other development wells' evaluation results at the primary budget. Rank by summed event hits, then fewer false episodes, then the simpler sorted rule. Those inner predictions use fixed feature definitions and local references. Freeze the rule for the outer well and all sensitivity budgets. The missingness and learned-forecaster recipes keep predefined 1/1 persistence to avoid nested selection contamination. This is a deliberate restriction on their optimization. No detector family is selected retrospectively as an operational winner.

The outer manifest includes all 28 wells so future Stage 8F-E can preserve the groups. Failed wells have no fallback predictions. The missingness forest and selected forecaster exclude each outer well. A future learned primary model must repeat every learned transformation within its own training folds.

## Primary results

AP is average precision using precision weighted by recall increments. Constant scores give AP equal to prevalence. A no-alert reference also has constant ranking scores. Undefined precision and recall use zero when no alerts occur. AP pools raw scores, whose scales may differ between wells. Threshold-dependent alarm metrics use local cutoffs.

| Method | Monitored events | Hits | Event recall | AP | Prevalence | False episodes/h | Median lead, seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zabsolute | 32 | 2 | .0625 | .005881 | .006978 | .2716 | 442.5 |
| Zup | 32 | 8 | .2500 | .007181 | .006978 | .4347 | 328 |
| Zdown | 32 | 0 | 0 | .006311 | .006978 | .4028 | unavailable |
| EWMA | 32 | 1 | .0313 | .005434 | .006978 | .2670 | 614 |
| CUSUM | 32 | 0 | 0 | .004858 | .006978 | .3755 | unavailable |
| Naive residual | 32 | 0 | 0 | .007504 | .006995 | .3700 | unavailable |
| Holt residual | 32 | 0 | 0 | .006452 | .006995 | .3654 | unavailable |
| ARIMA residual | 32 | 0 | 0 | .006522 | .006995 | .4385 | unavailable |
| Selected residual | 32 | 1 | .0313 | .008281 | .006995 | .4522 | 1 |
| Missingness forest | 34 | 0 | 0 | .007829 | .005836 | .0036 | unavailable |
| Constant / no-alert | 34 | 0 | 0 | .005836 | .005836 | 0 | unavailable |

Sensor detectors supplied 1,097.30 normal hours. Residual methods supplied 1,094.62 hours. Reference and diagnostic methods supplied 1,405.07 hours because they remain defined when physical scores are unavailable after calibration. This extra coverage must not be interpreted as physical monitoring. The ledger explicitly identifies uncovered events.

Coverage-adjusted recall divides hits by the original 58 development events. Zup reaches 8/58 or 13.8%. Ordinary recall divides by the events actually monitored by the method. These opportunities are dependent within wells. The 66,303 common origins contain 32 shared events. On this population Zup still warns eight times at .436 false episodes/hour and selected residual once at .452/hour. Shared comparisons preserve original episode starts so filtering cannot manufacture a new warning.

Zup warned on seven class-7 and one class-8 event. Five hits came from WELL-00024, two from WELL-00023 and one from WELL-00030. Classes 6 and 9 had no calibrated physical warning evaluation. This prevents claims about their alarm performance. Their absence is a calibration coverage failure.

All physical detectors exceeded an aggregate evaluation budget. Normal-origin flag fractions were 3.64% for Zabsolute, 7.82% for Zup, 5.71% for EWMA and 29.62% for selected residuals. Eight Zup wells and nine selected-residual wells violated at least one local constraint. The diagnostic forest flagged 2.87% of normal origins overall and violated a limit on one well despite its low episode rate. Long episodes can yield few starts and many flagged origins.

Calibration compliance therefore did not transfer to later operation. Zero-warning controls are useful references only. Forecast-residual alarms did not improve on simple upward deviations.

## Precursor assessment

The separate exploratory analysis uses predeclared 15- and five-minute leads, selecting the first scheduled origin at or after each desired lead. Controls end exactly one hour earlier in the same recording and must be confirmed normal. Compare 8F-B temporal and 8F-C residual features. Finite support varies by channel.

Aggregate paired differences by event and then take within-well medians. Report the median well difference, a descriptive effect equal to that median divided by 1.4826 times the well-difference MAD, direction counts and leave-one-well-out median ranges. Zero MAD yields an undefined effect. No inferential p-values are reported. This is an exploratory multiple-comparison screen, without multiplicity-adjusted evidence.

At the 15-minute opportunity, consistent directions on at least four supported wells included the following.

- Class 7 T-TPT slope, recent mean contrast and SD increased on four wells across 13 supported events. P-MON-CKP SD decreased on five wells across 17 events. Temperature slope's standardized paired effect was 1.38.
- Class 8 T-TPT SD increased on four wells across seven events, including in forecast residuals. Raw normalized SD effect was 1.16 and residual SD effect 1.36.
- Class 9 P-JUS-CKGL SD increased and P-MON-CKP SD decreased on four supported wells across six events. These descriptive patterns lack calibrated warning evaluation here.
- Class 6 lacks enough independent wells for a convincing shared precursor claim.

These findings suggest signals to test, with substantial risk from instrumentation, ordinary operations and multiple comparisons. They do not establish fault prediction. Cross-sensor summaries and bias changes were less consistent. No approved shorter window was introduced and the secondary configuration was not executed.

## Artifacts and checks

Code resides in statistical_baselines.py, calibration.py, alarm_evaluation.py, fd_analysis.py, fd_figures.py and verify_fd.py under src/stage8f. Stage-specific Parquets under data/interim/stage_8f/8fd contain scores and frozen outer predictions. Tables include the outer roster, calibration failures, selected persistence rules, all thresholds, budget sweep, shared comparison and an explicit all-event coverage ledger.

The notebook reuses saved computations, displays eight figures and runs verification. REBUILD regenerates only Stage 8F-D. From the project environment, run statistical_baselines, fd_analysis, fd_figures and verify_fd as modules in that order.

Verification covers synthetic future perturbation and truncated replay of the score pipeline, independent persistence replay, missing values, calibration/evaluation reference separation, threshold feasibility, exact episode matching, lead times, exposure and AP recomputation, unique prediction keys and reserved-well exclusion. Previous Stage 8F-C artifact hashes are checked using the archived configuration and status. No reserved source file or prediction was opened.

Important restrictions remain. The four-hour calibration choice trades large coverage losses against very uncertain rare-alarm estimates. Reference data are assumed independently verified normal. Persistence selection is development tuning with few event-bearing wells, and cannot establish independent confirmation. Missingness diagnostic performance reflects instrumentation as well as timing. All threshold-budget sweeps are exploratory and cannot justify choosing a more favorable budget after examining evaluation.

Stage 8F-D stops here. No primary Random Forest, boosting model, reserved test scoring, secondary configuration or Phase 9 work was performed.

