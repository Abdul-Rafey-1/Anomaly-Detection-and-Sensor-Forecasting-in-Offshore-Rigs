# Consolidated Stage 8F academic report

**Secondary experiment update.** [Stage 8F-G](PHASE_08FG_REPORT.md) is complete in separate directories. The 60-minute/30-minute design retained 53 native-eligible events on 19 wells, with residual-forest evaluation on 23 events and 761.70 normal hours. RF-B warned on five events at .368 false episodes/hour and 7.39% normal flags; every RF-B warning remained within 15 minutes. The matched class-8 temperature-variability analysis did not strengthen at a 30-minute lead. Wide well-cluster intervals and concentrated successes do not establish a reliable improvement. Prefer the main configuration for any later frozen independent research comparison, while retaining the conclusion that neither design is operationally validated. The sections below preserve the main-design synthesis and original secondary recommendation as historical context. All six reserved wells remain sealed.

The long-context experiment reduced operating-level differences between wells and identified a few reproducible measurement changes. It did not establish reliable advance fault forecasting. Statistical drift alarms remained competitive with Random Forest. Forecast-residual integration did not demonstrate useful warning improvement, and local calibration limits did not transfer to later operation.

These are development findings from pooled earlier training and validation wells. All six reserved wells stayed sealed. Original test wells had been examined in prior project stages, and Stage 8F provides no new independent test confirmation.

## Experiment progression and approval boundaries

| Stage | Purpose | Actual result |
|---|---|---|
| [8F-A](PHASE_08FA_REPORT.md) | Check long history, sensors, exact leads, schedule and calibration | 58 previous development events; main design retains 55 on 20 wells |
| [8F-B](PHASE_08FB_REPORT.md) | Reduce well offsets and form a compact causal representation | Trailing normalization retains 53 events on 19 wells; 23 temporal features |
| [8F-C](PHASE_08FC_REPORT.md) | Recheck minute-series properties and generate genuine forecast errors | 20 residual features; 47 events on 18 wells before alarm calibration |
| [8F-D](PHASE_08FD_REPORT.md) | Establish simple alarms and causal local thresholds | Thirteen wells complete calibration, twelve supply evaluation; physical methods monitor 32 events |
| [8F-E](PHASE_08FE_REPORT.md) | Compare matched-training forest feature groups | Common RF-A/RF-B/RF-C warnings 3/2/4 of 32; all violate evaluation limits |
| [8F-F](PHASE_08FF_REPORT.md) | Freeze results, quantify well-level uncertainty and compare protocols | Broad uncertainty; no established residual ranking gain or reliable alarm policy |

The source dataset, previous models, thresholds, predictions and well assignments remain intact. Separate caches and manifests preserve each stage. The secondary design remains eligibility-only. No Stage 8F final model has been selected.

## Data, eligibility and the meaning of an observation

Use real Petrobras 3W classes 6, 7, 8 and 9 with class 0 as the normal reference. S5 is P-TPT, T-TPT, P-ANULAR, P-MON-CKP and P-JUS-CKGL. Pressure remains in Pa and temperature in degrees Celsius until normalization. The roster pools 23 former training and five former validation wells. Twenty-three have in-scope recordings, with 58 previous fault events on 21 wells.

The first known abnormal label, including transients 106–109, defines native onset. Transients never supply normal inputs. Unknown labels remain unknown. Folder class and observation-level labels are distinct. Ownership prevents overlapping recordings from creating duplicate origins. Files remain separate time series, and gaps interrupt continuous histories.

A minute ending at t averages the native seconds in (t − 60 s, t]. All 60 must be finite for that sensor. The 30-minute input contains 30 such bins in (t − 30 min, t], with its native left boundary also owned and confirmed normal. At least two of the same S5 channels must be complete throughout. The target is one if onset lies strictly in the next 900 seconds. A negative needs the full future horizon confirmed normal. Censored futures are excluded. Predictions advance at the fixed one-minute clock.

Event counts are not window counts. Adjacent inputs share 29 minutes, and repeated faults within wells may share operating conditions. The 809 positive origins in the initial main grid represent 55 events. Normal exposure sums capped one-minute negative credits, stopping at ownership, history or target boundaries.

Before alarm calibration, history losses progress from 58 to 55 after the main input requirement, 53 after trailing normalization and 47 after forecaster initialization and valid error scaling. At the final shared comparison 32 events remain. Events outside monitoring still contribute to the 58-event coverage-adjusted denominator.

## Time-series concepts and what they established

The table preserves the role, implementation, observed finding and practical limits of each main analysis concept. Detailed statistics, units, parameters and per-recording support remain in the linked substage reports and saved tables.

| Concept | Purpose and implementation | Actual finding | Interpretation and limitation |
|---|---|---|---|
| Causal resampling | Right-closed one-minute means using 60 observed native values | 170,135 normal minute bins in 8F-A | Reduces computation and high-frequency noise; can attenuate short changes |
| Contiguous history | Require complete same-file clock intervals; ownership and labels gate eligibility | Main any-two design retains 55/58 events; complete S5 retains 33 | Availability depends on instrumentation; missing values cannot become normal readings |
| Exact versus within-horizon lead | Check native T−H separately from scheduled origins in (T−H,T) | Main has 53 exact-native opportunities but 55 within-horizon events | An eligible event may have only seconds of warning opportunity |
| Trend | Plot original means and fit bounded linear slopes | Minute pressure traces exhibit rises, declines, steps and reversals | A slope can reflect ordinary operations or model mismatch |
| ADF test | Unit-root null, constant regression, maximum 12 lags, AIC lag choice | Combined ADF/KPSS supports stationarity in 6/17 levels | Rejection alone does not prove stable variance or forecasting suitability |
| KPSS test | Level-stationarity null with automatic lag selection and table-bound reporting | Nine levels support nonstationarity jointly with ADF | Finite records, structural changes and table-limited p-values constrain inference |
| First differences | Compare successive minute increments without modifying the saved sensor dataset | 16/17 differenced segments have joint stationarity support | Can remove drift but amplify short noise; transformations belong inside models |
| Disagreeing stationarity tests | Treat both rejections or neither rejection as inconclusive | Two level segments and one difference had both nulls rejected | No forced stationary/nonstationary label |
| ACF | Measure serial dependence through bounded minute lags | Many level correlations persist; differencing often reduces persistence | Correlation bands are approximate and do not prove a model order |
| PACF | Examine conditional lag structure | Lag one is prominent, with remaining lag-two structure | Motivates low orders rather than identifying a unique ARIMA |
| Periodogram and recurring peaks | Detrended Hann spectrum plus repeated ACF peaks and split-half stability | Local 22.5-minute peaks on three channels of WELL-00019; 8.18 minutes on one other channel/well | No common stable seasonal period across wells |
| Seasonal decomposition and SARIMA | Consider only after convincing recurring seasonality | No STL, MSTL or SARIMA was fitted | Absence of sufficient evidence on bounded segments does not prove no long seasonal cycle |
| Fixed normalization | First 30 consecutive verified complete reference minutes per well/channel; freeze mean and sample SD | Retains 55 events but can give extreme standardized shifts | Old or quiet prefixes may have stale means and tiny scales |
| Trailing normalization | One preceding 30-minute reference transforms the whole current 30-minute input | Retains 53 events; reduces rank separation across all S5 channels | Moving reference can absorb deterioration and changes interpretation across origins |
| Frozen and unavailable channels | Apply relative numerical SD floor; leave unavailable scales and channels missing | 12 of 95 fixed commissioning blocks failed the SD guard; 17 had zero MAD | A robust MAD replacement would not eliminate zero-scale failures |
| Rolling mean and SD | Measure window level shift and variability using complete histories | Class-8 temperature variability replicated descriptively on four wells | Ordinary operating changes, noise and small denominators can produce similar shifts |
| Least-squares slope | Regress 30 standardized minute readings on minute index | Class-7 temperature slope tended upward in supported pairs | A statistical change is not a proven fault mechanism |
| Short versus long mean | Final five-minute mean minus full 30-minute mean | Captures recent movement while preserving long context | Shares data with the full mean and correlates with slope |
| Cross-sensor pressure contrast | Difference of mean pressures relative to reference differences, scaled by root-summed variances | Retained as an interpretable joint feature | Not a measured hydraulic loss; reference covariance is not corrected |
| Pearson correlation | Within-window P-TPT/T-TPT and P-TPT/choke pressure correlation | Changes sign in some examples; often unavailable for flat or missing channels | Association is not causality; excludes near-flat pairs |
| Spearman redundancy | Absolute rank correlation at least .95 with sufficient rows and wells | EWMAs often duplicate mean; no retained 23-feature pair crossed the trailing screen | Pooled exploratory screening must be repeated in relevant training folds if used for learned selection |
| SES | Fit alpha to earlier one-step squared errors, then update level causally | Did not beat the selected family on any sensor under the aggregate MASE rule | Alpha can reach one, making forecasts coincide with persistence |
| Holt linear | Fit level/trend smoothing on a 30-minute prefix; update state with observed values | Some normal MAE gains, but not selected overall | Trend extrapolation can overshoot reversals and adapt away deterioration |
| Low-order AR/ARIMA | Burg-estimated AR(1) on centered levels or zero-drift increments | ARIMA(1,1,0) wins normal MASE on four sensors; level AR often reverts poorly | Short local prefixes and residual dependence limit model adequacy |
| Causal residual | Forecast minute t from t−1, observe t, then update state | Better sensor errors did not establish better fault warning | A residual becomes available only after its actual observation |
| Residual standardization | First 30 genuine post-fit normal errors supply a fixed mean and SD | Requires 90 complete minutes before a full 30-minute residual input | Quiet or missing references remove channels; no future fitted residuals substitute |
| EWMA detector | Fixed alpha .2, zero initial state within the historical window | One warning in the main D comparison | Smooths sustained deviation but also ordinary operating changes |
| CUSUM detector | Positive/negative sums with .5-SD allowance and scheduled window resets | No successful sensor CUSUM warnings in D | Accumulations can be nonspecific; reset never uses actual onset |
| Residual CUSUM feature | Retain directional peak within the 30-minute window | Important to fitted forests but no useful warning improvement demonstrated | Importance does not establish transferable predictive value |
| Local threshold calibration | Enumerate all earlier score cutoffs subject to episode and flag constraints | Empirical calibration limits held, later evaluation limits failed | Four hours gives imprecise rare-event rate estimates and no transfer guarantee |
| Persistence | Require 1/1, 2/3 or 3/5 scheduled exceedances; reset on gap/file/missing prediction | D selected rules within other wells for fixed families; forests used predefined 1/1 | Changes detection delay and episode counts; no onset-dependent resets |
| Alarm episode and refractory | New sustained-condition start; end when condition fails; zero-minute refractory | Earlier ongoing alerts never earn a later positive match | Low episode counts can hide long normal alert duration |
| Warning lead | Exact native onset minus successful new start | Selected residual warning had one second; forest successes were sparse | Conditional successful timing can conceal missed or uncovered faults |
| AP and prevalence | Precision weighted by recall increments, respecting ties; constant AP equals prevalence | Shared forest AP lifts near one with intervals spanning one | AP alone ignores operating burden and cross-well score-scale differences |
| False-alarm exposure | False starts divided by eligible native normal hours, plus normal-origin flag fraction | All physical methods/forests violated an evaluation limit | Both episode rate and duration burden are necessary |
| Grouped evaluation and weighting | Whole-well exclusion; equal class/well/event masses for forest training | Forest results concentrated in few wells | Overlapping origins are not independent evidence |
| Paired precursor effects | Same-file earlier controls, aggregate events then wells; median/scaled-MAD effect | Some replicated directions, especially class-8 temperature SD | Many exploratory comparisons; no strong class-wide inferential claim |
| Well-cluster bootstrap | 2,000 whole-well resamples, seed 42, frozen state and shared draws | Wide recall/AP intervals; many undefined conditional lead medians | Conditional on saved predictions; omits retraining and selection uncertainty |

The minute diagnostic subset used the first eligible 180-minute varying class-0 segment per original training well and channel. Only three or four wells supported each sensor. This bounded choice controls computation and underrepresents flat signals.

## What normalization changed

On identical normal half-hour samples, the between-well share of rank variance decreased as follows.

| Sensor | Raw | Fixed | Trailing |
|---|---:|---:|---:|
| P-TPT | .883 | .687 | .237 |
| T-TPT | .794 | .511 | .087 |
| P-ANULAR | .909 | .572 | .186 |
| P-MON-CKP | .812 | .470 | .095 |
| P-JUS-CKGL | .818 | .537 | .359 |

This supports the descriptive claim that a local moving reference reduces operating-level separation. It does not isolate a forecasting benefit. Among 132 matched event–sensor pairs, moving the center attenuated 65 changes and reversed 36, with overlapping categories. Fixed scaling preserved direction but could create extreme shifts under small old SD. Both controls remain valuable for research.

The 23 retained temporal features consist of four per sensor plus three joint summaries. Endpoint latest value, EWMA, net change, range and a second recent-window contrast were excluded for redundancy, noise sensitivity or compactness. The feature definitions are preserved in the B report and tables.

## Module A integration and residual findings

After one-minute diagnostics, five methods were compared on identical class-0 run timestamps. Parameters fit the first 30 minutes. The next 30 genuine errors establish reference scaling, with later observations used for normal forecasting evaluation. Model choices for each well exclude that well from the cross-well normal selection table.

| Sensor | Naive MASE | Selected pooled family | Selected MASE |
|---|---:|---|---:|
| P-TPT | 1.154 | ARIMA(1,1,0) | 1.056 |
| T-TPT | 1.029 | ARIMA(1,1,0) | .787 |
| P-ANULAR | .998 | ARIMA(1,1,0) | .919 |
| P-MON-CKP | .984 | ARIMA(1,1,0) | .794 |
| P-JUS-CKGL | 3.392 | Naive | 3.392 |

MASE scales by the fitting prefix's average absolute one-minute difference, takes a median across runs per well and then averages wells. It can differ from pooled physical-unit MAE ranking. A zero denominator is undefined. Excluding WELL-00019 changed the gas-lift pressure choice, and the cross-fitted recipe underperformed constant persistence on that sensor.

ARIMA uses differencing inside its recurrence and returns original-scale forecasts. Prefix coefficients stay fixed while lags update. SES and Holt likewise update internal states without parameter re-estimation. One-step updating and a frozen 15-minute trajectory provide different information sets and cannot be treated as equivalent forecast tasks.

Of 11,885 local fits, 311 AR attempts failed on constant series or increments. Another 182 constant-prefix Holt fits produced logged fit-statistic warnings. Missing forecasts remained missing. Selected residuals often retained strong serial dependence. Ljung–Box at ten lags rejected frequently, with well-averaged rejection fractions about 84–96%. Subtracting one degree of freedom for AR models did not eliminate the evidence of misspecification.

The residual block adds mean, SD and positive/negative CUSUM peaks per sensor, for 20 extra predictors. Residual sum duplicates 30 times mean. Mean absolute residual and slope remain descriptive candidates. High forest residual importance did not establish early-warning benefit.

On common training and evaluation populations, RF-B AP exceeded RF-A by .00047 with interval −.00180 to +.00407. Recall fell from 3/32 to 2/32 and false rate rose from .283 to .841/hour. Explicit missingness in RF-C increased warnings to four while leaving .844/hour. Thus improved normal sensor forecasting is separate from successful fault forecasting.

## Calibration and achieved warning performance

The first four eligible hours per well provide the threshold block. A positive before block completion disqualifies the block; no later favorable period is chosen. The final outcome matures before a 16-minute separation and fresh 90-minute initialization. Calibration and evaluated histories share no raw observations. Later local state uses no future readings or true onset resets.

All forests use the saved D outer roster and the same approved calibration periods. Their 64 trees, depth six, minimum leaf five, max feature fraction .5 and seed 42 match the earlier D forest. Forest variants use identical training origins, seeded 5% negative draws and well/event-balanced weights. No feature or hyperparameter search was conducted. Native missing-value routing can encode instrumentation even without explicit flags.

The final common population has 32 events and 1,089.32 normal hours. Zup warns on eight events at .436 false episodes/hour and flags 7.86% of normal origins. RF-A/B/C warn on three/two/four at .283/.841/.844 per hour, flagging 2.14%/9.67%/8.20%. Selected-residual alarms warn once with one second of lead. Only zero-warning reference methods satisfy both primary evaluation limits.

Thirteen wells completed calibration and twelve supplied monitoring. All class-6 and class-9 development events occur on uncalibratable wells under this protocol. Long enough pre-fault history for an input does not imply enough commissioning, calibration and disjoint evaluation history.

## Uncertainty, robustness and evidence by class

The 2,000-replicate bootstrap draws the full 28-well development roster, preserving within-well dependence and coverage failures. The same well multiplicities provide paired comparisons. All non-lead metrics were defined in these draws. Lead medians were undefined in 740 shared RF-A, 260 RF-B, 84 RF-C and 90 Zup draws. A degenerate conditional RF-A lead interval occurs because its shared warnings all come from one well.

Zup event recall is .250 with interval [0,.361]. RF-B is .063 [0,.250]. The shared RF-B minus RF-A AP interval spans zero, as does RF-C minus RF-B. Intervals condition on fixed predictions and do not incorporate retraining or threshold-selection uncertainty. Earlier exploratory model selection and shared training across folds remain additional uncertainty sources.

Class-8 temperature variability is the narrowest consistent promising descriptive finding, on four supported wells across seven matched events. Class 7 has temperature trend and variability changes but mixed residual responses and concentrated warnings. Class 9 has pressure-variability directions on four supported wells but no calibrated alarm evaluation. Class 6 has insufficient independent support. Earlier class-1, class-2 and class-5 findings remain separate and weakly replicated. Classes 3 and 4 lack the necessary known-normal lead-in.

No absence of evidence is interpreted as physical unpredictability. The archive, sensor availability, cohort construction, initialization and calibration policies can all hide otherwise measurable precursors.

## Cross-stage interpretation and hypotheses

Stages 8A and 8D used native one-second data, short histories, one/five-minute horizons, 15-second strides, global cutoffs and grouped training plus separate validation. Stage 8F pooled development wells, reduced scope to gradual mechanisms, resampled to minutes, extended history/horizon, normalized locally and reserved per-well calibration. Stage 8B previously inspected test aggregates are supplementary context only.

Among 32 shared gradual development event IDs, the earlier D forest and RF-B each warned on two. That event overlap does not match origins, horizon, training protocol or exposure. No isolated longer-history effect can be inferred.

The research hypotheses are assessed as follows.

1. Longer histories give more useful gradual predictors remains inconclusive.
2. Restricting mechanisms improves precursor consistency remains inconclusive.
3. Local normalization reduces well operating-level differences is supported descriptively.
4. Per-well calibration improves alarm transfer is unsupported by observed later budget compliance.
5. Statistical methods are competitive is partially supported, without dependable operational prediction.
6. Forecast-residual integration adds useful warning information is unsupported; small ranking gains remain inconclusive.

## Secondary design and final boundary

Proceed only for a specifically declared research question about slower class-8 changes or earlier warning, with a fresh joint eligibility and calibration checkpoint. Existing secondary eligibility is 53 events on 19 wells before new initialization losses, versus 55/20 for the main design. Only 48 support the exact native 30-minute lead. No post-calibration secondary event count is established.

The secondary design must not become a response to an unfavorable main result or a way to select evaluated thresholds. Changing history and horizon together also preserves confounding. It was not executed.

The [final report](PHASE_08FF_REPORT.md), complete comparison tables, bootstrap intervals, paired differences, class/well breakdowns and reproducibility manifest preserve the final evidence. Existing causality checks, frozen artifact hashes and the evaluation-only notebook were verified. No new model fitting, recalibration, reserved test scoring, secondary execution or Phase 9 work occurred. Stop after Stage 8F-F pending explicit approval.

