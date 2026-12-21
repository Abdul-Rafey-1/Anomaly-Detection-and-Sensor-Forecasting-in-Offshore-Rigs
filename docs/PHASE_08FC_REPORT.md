# Stage 8F-C | One-minute forecasts and pre-fault residuals

**ARIMA(1,1,0) improved one-minute forecasting on four channels. Evidence for earlier fault warnings remains weak.** A separate 20-feature error block retains 47 events across 18 development wells. Only 36 events have matched earlier controls. A small number of sensor-specific patterns merit follow-up, but the timing comparison revealed no consistent advantage over raw changes.

[Executed notebook](../notebooks/08FC_forecast_residuals.ipynb) · [Configuration](../experiments/stage_8f/config.yaml) · [Manifest](../experiments/stage_8f/reproducibility_manifest.json) · [Forecasters](../src/stage8f/forecasters.py) · [Residual features](../src/stage8f/residual_features.py)

## Scope and diagnostics

The 28 development wells pool the former 23 training and five validation wells. Only 23 have in-scope recordings. We used [8F-A](PHASE_08FA_REPORT.md) owned real class-0 and pre-onset class-6/7/8/9 minutes and the [8F-B](PHASE_08FB_REPORT.md) trailing view. The six reserved wells stayed sealed. Some original test wells were inspected in earlier experiments. No original or newly assigned test well contributed here.

Every minute ending at t contains the 60 seconds in (t − 60 s, t]. All must be finite for that channel and confirmed normal for the archived bin. The forecast target is a sensor value one minute ahead. The fault target at t is the first abnormal or transient onset in (t, t + 900 s], with uninterrupted confirmed normal history. A negative needs the complete normal future. No unknown or censored targets were added. The main grid advances one minute.

Before fitting, we examined the first complete 180-minute segment of each sensor run meeting the variation rule on each original training well with class 0. A segment needs at least ten distinct levels and five distinct differences. Three to four wells contributed per sensor, giving 17 series. These deliberately varying segments underrepresent flat channels. We reused the [earlier diagnostics](../src/series_diagnostics.py) with a sample now interpreted as one minute.

| Sensor | Segments | Stationary support, level / difference | Median ACF(1), level / difference | Median PACF(2), level / difference |
|---|---:|---:|---:|---:|
| P-TPT | 4 | 1 / 4 | .939 / .361 | −.223 / −.101 |
| T-TPT | 4 | 2 / 4 | .597 / .038 | −.245 / −.384 |
| P-ANULAR | 3 | 0 / 2 | .982 / −.026 | .011 / −.306 |
| P-MON-CKP | 3 | 2 / 3 | .537 / −.405 | −.214 / −.360 |
| P-JUS-CKGL | 3 | 1 / 3 | .652 / −.466 | −.008 / −.237 |

ADF tests a unit root with a constant and AIC lag selection up to 12. KPSS tests level stationarity with automatic lags. At 5%, ADF rejection with KPSS non-rejection supported stationarity in 6/17 levels and 16/17 differences. Nine levels showed the opposite pattern. Both tests rejected on WELL-00001 P-TPT and T-TPT levels and WELL-00005 differenced P-ANULAR. These remain inconclusive. KPSS table limits are marked in the [diagnostic table](../outputs/tables/stage_8f/stationarity_diagnostics.csv).

[Minute series and first differences](../outputs/figures/stage_8f/fc_levels.png) show trends, reversals and steps. For example, the WELL-00002 P-TPT fitted descriptive slope was −681 Pa/min. [ACF and PACF](../outputs/figures/stage_8f/fc_dependence.png) support testing one lag on both levels and increments. Remaining lag-two structure makes order one a parsimonious approximation. With 30 fitting points, we limited the search to ARIMA(1,0,0) and ARIMA(1,1,0). Naive is also drift-free ARIMA(0,1,0).

The detrended Hann periodogram screen considered periods of 5–150 samples, requiring a ≥10% power share, similar peaks in both halves and repeated ACF peaks. Three local 22.5-minute candidates came from the same WELL-00019 segment, on P-TPT, P-MON-CKP and P-JUS-CKGL. WELL-00001 P-JUS-CKGL had an 8.18-minute candidate. No common stable period emerged across wells. Three-hour records cannot establish long cycles. We omitted seasonal models and decomposition.

## How the causal link works

1. **Initialize locally.** Start each complete same-file sensor run with 30 verified normal minutes. Use the first block, without optimizing its position around a fault. The historical normal archive stands in for independent commissioning. No true label or future onset controls state updates. Missing bins, clock gaps and file boundaries end the run. Restart from scratch. Forecast raw one-minute means to keep physical units and avoid repeatedly changing scales.
2. **Forecast before observation.** Naive carries the last value. SES chooses alpha on the prefix by minimizing one-step squared errors including endpoints. Holt uses a known initial level, zero trend and L-BFGS-B estimates of alpha and beta. The two AR models reuse Module A's Burg estimator, centering levels or using zero-drift first differences. At minute t each forecast uses only observations through t − 1. The error is observed minus predicted. The new value updates the lag, level or trend. Coefficients and smoothing parameters stay fixed throughout the run.
3. **Establish the error scale.** Collect 30 genuinely subsequent one-step errors. Freeze their mean and sample SD. Standardize each later error by subtracting this mean and dividing by this SD. A reference SD ≤ 10⁻⁸ × max(1, absolute fitting-prefix sensor mean) leaves standardized values unavailable. This protects against numerical artifacts and cannot guarantee physically meaningful scales. The initialization and reference errors cannot supply evaluated features.
4. **Build an input.** The earliest input ends after 90 consecutive minutes. For every sensor require 30 valid standardized errors ending at t and a usable 8F-B trailing input for that sensor. The 8F-B sensor reference is the preceding 30 complete minutes. At the earliest opportunity it coincides with the error-reference interval. Both precede the input. At later times only the sensor reference moves. Require at least two jointly usable S5 channels. Missing features remain NaN, and the reduced coverage is reported explicitly.

The forecasters produced 624,740 channel–minute rows with the preceding origin, actual timestamp, observations, forecasts, signed errors and standardized errors. Among 11,885 attempted fits, 311 AR fits failed on constant fitting levels or increments. We recorded missing forecasts for these methods. Another 182 Holt fits on zero-change prefixes reported logarithm warnings in fit statistics. Their finite forecasts are retained and warnings logged. No fallback or backfill was used.

## Normal-only model selection

Only class-0 runs with at least 50 evaluation minutes after fitting and error initialization and successful fits for all five methods enter the matched comparison. This restricts the comparison to better-instrumented, estimable runs. All methods share exactly the same times within each sensor. We used seven normal wells overall and five to seven per sensor.

For each development well, choose the forecaster from **other wells only**. Each run's MASE divides its MAE by the fitting prefix's mean absolute first difference. Exclude undefined scales from MASE. Take the median run score per well and then the equal-well average. Within 1% of the best MASE prefer smaller mean well-median absolute lag-one error ACF, then the simpler method in configuration order. This rule uses no fault-file outcomes. Local fitting on the held-out well uses only its own observed prefix. The pooled choices below describe the research recipe. The feature matrix uses the fold-specific choices.

| Sensor | Naive | SES | Holt | ARIMA(1,0,0) | ARIMA(1,1,0) | Pooled choice | Held-out selection MASE |
|---|---:|---:|---:|---:|---:|---|---:|
| P-TPT | 1.154 | 1.150 | 1.172 | 6.325 | **1.056** | ARIMA(1,1,0) | 1.056 |
| T-TPT | 1.029 | 1.026 | .859 | 1.644 | **.787** | ARIMA(1,1,0) | .787 |
| P-ANULAR | .998 | .975 | .959 | 2.154 | **.919** | ARIMA(1,1,0) | .919 |
| P-MON-CKP | .984 | 1.006 | .856 | 2.282 | **.794** | ARIMA(1,1,0) | .794 |
| P-JUS-CKGL | **3.392** | 6.651 | 6.254 | 99.954 | 3.951 | Naive | 4.376 |

The last column evaluates the recipe selected without the respective normal well. Excluding WELL-00019 switched P-JUS-CKGL to ARIMA(1,1,0), which scored 18.00 there versus 13.08 for Naive. The cross-fitted choice underperformed constant use of persistence on that channel. Quiet fitting prefixes and regime shifts can produce very high MASE. A value above one compares with prefix changes. Directly compare each forecaster with the Naive column for the same future data.

| Sensor | Pooled choice MAE / RMSE | Naive MAE / RMSE | Units |
|---|---:|---:|---|
| P-TPT | 4,140 / 20,981 | 4,805 / 25,358 | Pa |
| T-TPT | .00911 / .01735 | .01021 / .01850 | °C |
| P-ANULAR | 3,398 / 9,970 | 3,741 / 10,572 | Pa |
| P-MON-CKP | 20,535 / 75,887 | 23,623 / 78,178 | Pa |
| P-JUS-CKGL | 4,906 / 74,068 | 4,906 / 74,068 | Pa |

Physical errors pool individual minutes. P-MON-CKP SES and Holt achieved lower pooled MAE than ARIMA(1,1,0), but their well-balanced MASE and pooled RMSE were worse. Naive can closely match SES when alpha reaches one. The level AR model can revert toward an outdated operating point.

[All metrics](../outputs/tables/stage_8f/forecast_metrics.csv) · [Per well](../outputs/tables/stage_8f/forecast_by_well.csv) · [Training memberships and choices](../outputs/tables/stage_8f/forecaster_selection.csv) · [AR orders](../outputs/tables/stage_8f/arima_order_selection.csv) · [Held-out normal results](../outputs/tables/stage_8f/heldout_normal_metrics.csv)

### Adaptation and residual diagnostics

We compared the first 15 evaluation minutes as a single path without updates and as 15 consecutive one-step forecasts with updates. For P-TPT ARIMA(1,1,0), mean well-median MAE fell from 23,349 to 7,253 Pa. For temperature it fell from .0153 to .0064 °C. Updated forecasts receive more recent data. This comparison cannot establish 15-minute sensor forecasting performance from one-minute errors. Rapid adaptation can follow slow deterioration and shrink its residual.

[Normal trajectories](../outputs/figures/stage_8f/fc_normal_paths.png) use the first run by filename and timestamp per channel with 60 jointly available standardized errors. [Pre-fault trajectories](../outputs/figures/stage_8f/fc_prefault_paths.png) use the first matched jointly available recording per class and the first sensor in S5 order. They end at the first retained positive origin. Each dashed issuance line precedes a 15-minute path with no intermediate updates. Later observations are dotted. Overlap reflects equal or similar forecasts. None of these paths was used as a residual input.

The [error plots](../outputs/figures/stage_8f/fc_errors.png) and [run diagnostics](../outputs/tables/stage_8f/residual_diagnostics.csv) show considerable structure. In the matched P-TPT ARIMA(1,1,0) runs the median bias was −10.34 Pa and median variance 28.38 million Pa². For temperature the corresponding figures were −0.000003 °C and 0.000163 °C². Small median bias can mask different well-level errors. Mean well fractions with the same bias sign in both halves ranged from 32% to 58% for cross-fitted selections.

Ljung–Box tests used 10 lags, deducting one degree for AR models and none for the other methods. We required 50 points and varying residuals. Well-averaged rejection fractions at 5% for the selected methods were 92% for P-TPT, 87% for T-TPT, 86% for P-ANULAR, 96% for P-MON-CKP and 84% for P-JUS-CKGL. These are descriptive repeated diagnostics. High dependence makes independent-error assumptions questionable.

## Compact feature block and coverage

Retain four summaries per sensor, giving **20 residual features and 43 combined features**. The existing optional missingness group remains separate.

- Mean standardized error measures signed bias. Sample SD measures spread.
- For each 30-minute window start both directional sums at zero. At each standardized error z update upward by max(0, previous + z − 0.5) and downward by max(0, previous − z − 0.5). Retain each direction's peak magnitude. The allowance is fixed at half a reference SD to discount small fluctuations. No decision threshold, event-triggered reset or alarm is used. Incomplete histories invalidate the entire channel window.
- The signed sum equals 30 times the mean. Mean absolute residual correlated with SD at .91–.94 on four sensors and .67 on P-JUS-CKGL. Keep it and OLS error slope for descriptive comparisons only to limit dimensionality. The largest absolute rank correlation among the 20 retained features was .84 on half-hour normal samples.

[Definitions](../outputs/tables/stage_8f/residual_feature_definitions.csv) · [Correlations](../outputs/tables/stage_8f/residual_correlations.csv) · [Rolling predictions and signed CUSUMs](../outputs/figures/stage_8f/fc_cusum.png)

| Eligibility stage | Events / event wells | Positive origins | Normal monitoring hours |
|---|---:|---:|---:|
| 8F-A raw | 55 / 20 | 809 | 2,411.03 |
| 8F-B trailing | 53 / 19 | 747 | 2,127.06 |
| 90 complete minutes plus trailing eligibility | 48 / 18 | 687 | 1,847.99 |
| Selected fit available | 47 / 18 | 672 | 1,846.18 |
| Two valid standardized residual histories | 47 / 18 | 672 | 1,838.41 |

Three class-7 events on WELL-00024 and two class-9 events on WELL-00020 and WELL-00042 lacked initialization history. A class-6 recording on WELL-00002 lost fit support. Relative to 8F-B we lost 288.65 normal hours. There are 110,686 negative origins and 672 overlapping positive origins, with 21 wells contributing any origins. Exposure sums the original capped negative seconds for retained minutes. Earliest available lead had a median of 868 seconds, ranging from **one second** on a class-7 WELL-00006 recording to 900 seconds. Eligibility does not guarantee useful warning time.

[Coverage figure](../outputs/figures/stage_8f/fc_coverage.png) · [By class](../outputs/tables/stage_8f/forecaster_coverage.csv) · [Recording ledger](../outputs/tables/stage_8f/residual_recording_coverage.csv)

## Do residuals change before onset?

After normal-only selection, compare the first retained positive origin with an eligible confirmed-normal origin exactly one hour earlier in the same file. Use finite measurements at both ends. The 30-minute inputs do not overlap. Earlier periods can already contain deterioration. For each sensor summarize paired changes within wells by the median and compare wells equally. For the class summary, score each change −1, 0 or +1, averaging sensors within events, events within wells and wells within classes. Scores indicate direction only.

| Class | Eligible events / wells | Matched events / wells | Bias | SD | Slope | Up peak | Down peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 2 / 1 | 1 / 1 | .000 | .000 | .000 | −1.000 | .000 |
| 7 | 24 / 5 | 16 / 5 | .110 | −.195 | .365 | −.088 | −.178 |
| 8 | 13 / 8 | 13 / 8 | −.057 | −.148 | −.125 | .110 | −.148 |
| 9 | 8 / 4 | 6 / 4 | −.083 | .017 | .250 | .167 | −.050 |

- **Class 6** had opposite pressure and temperature spread changes in one matched event. No replication is available.
- **Class 7** showed increased P-ANULAR residual SD on four of four supported wells, but P-MON-CKP SD decreased on four of five. Mean slope direction was positive for Naive (+.365), Holt (+.212) and ARIMA(1,1,0) (+.345).
- **Class 8** showed higher T-TPT SD on four of four supported wells across seven events. Aggregate spread tended to fall with Naive, Holt and ARIMA. Bias direction differed by method.
- **Class 9** showed lower P-MON-CKP SD on all four supported wells, while P-JUS-CKGL SD increased on three. Slope direction ranged from +.033 for Naive to +.433 for Holt.

These isolated patterns emerge from many exploratory comparisons. Small samples, instrumentation, ordinary changes of regime and forecast misspecification are plausible explanations. No fault outcome entered the forecaster choice.

**Timing check.** Use four consecutive 30-minute inputs ending 90, 60, 30 and zero minutes before the first retained positive origin. Compare absolute movements between adjacent summaries. How often did the second movement exceed the first, before the final input? Use mean absolute standardized error and raw sensor mean separately. Balance sensors, events and wells as above. Across 35 events the earlier fractions for residual versus raw movement were 39.8% vs 44.3% in class 7, 62.8% vs 60.7% in class 8 and 60.8% vs 68.3% in class 9. Class 6 lacked sufficient matched history. This is a relative change comparison, with no fixed definition of a visibly obvious change. It gives no consistent indication that residuals move earlier. It cannot estimate event recall or false alarms.

[Matched pairs](../outputs/tables/stage_8f/residual_matched_pairs.csv) · [By class and sensor](../outputs/tables/stage_8f/prefault_residual_analysis.csv) · [Per well](../outputs/tables/stage_8f/residual_well_scores.csv) · [Timing](../outputs/tables/stage_8f/residual_timing_by_well.csv) · [Distributions](../outputs/figures/stage_8f/fc_pairs.png) · [Method contrasts](../outputs/figures/stage_8f/fc_classes.png)

## Reuse and verification

The six Parquets in `data/interim/stage_8f/8fc/` store forecasts, local parameters and failures, residual features, omitted candidates, method comparisons and availability. The separate matrix reader `src.stage8f.residual_features.matrix()` joins the saved 8F-B features by recording and origin. Metadata and outcomes stay outside the 43 predictors. For subsequent grouped evaluation repeat selection with the whole outer validation group excluded, including when preparing training rows. The existing leave-one-well-out matrix is exploratory. Do not use a pooled learned choice across outer folds. Keep raw, temporal-only and residual comparisons on common eligible origins and report lost exposure.

With the project environment active, execute the notebook with REBUILD enabled to regenerate C only. The saved notebook reuses computed tables and performs verification. Alternatively run the modules in order.

```powershell
python -m src.stage8f.minute_diagnostics
python -m src.stage8f.forecasters
python -m src.stage8f.residual_features
python -m src.stage8f.residual_analysis
python -m src.stage8f.residual_figures
python -m src.stage8f.verify_fc
# Save the executed notebook before refreshing the manifest.
python -c "from src.stage8f.verify_fc import manifest; manifest()"
```

Seed 42 controls the synthetic replay. Fits and sampling rules are deterministic. The notebook executed with nine embedded figures. Checks passed for future perturbations, truncated replay, Module A path equivalence, reference isolation, normalization, missing and flat series, file/gap resets, CUSUM replay, prediction and target timestamps, grid alignment, metric recalculation, 28 held-out well exclusions, six reserved well guards and preservation fingerprints. Target keys were reconciled against the verified main ledger. Earlier data and Parquet preservation uses size and modification time to avoid opening test data. Previous Stage 8F settings, status and manifest are archived in `experiments/stage_8f/archive_8fb/`.

**Checkpoint.** No secondary configuration, operational calibration, statistical alarms, classifier, test scoring or Phase 9 work. Further work requires explicit approval.

