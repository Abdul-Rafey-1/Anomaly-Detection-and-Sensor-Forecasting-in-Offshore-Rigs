# Phase 6 | Module A sensor forecasting

**Validation selected ARIMA(1,1,0) for pressure and persistence for temperature.** On the previously examined test wells, Holt's linear method reduced five-second MAE by 7.9% for pressure and 27.8% for temperature. At 30 seconds it increased MAE for both. The original three-model evaluation had already inspected these test episodes. This refinement is supplementary; an independent confirmation requires new wells or a separately reserved evaluation.

[Pressure forecast paths](../outputs/figures/forecast_paths_P-TPT.png) · [Temperature forecast paths](../outputs/figures/forecast_paths_T-TPT.png) · [Individual model views](../outputs/figures/forecast_paths_individual.png)

## Design and leakage controls

Seven different real wells contributed one 1,200-s native segment each. Both sensors had to be finite, owned by the recording, explicitly normal and in one known operating state, at consecutive one-second timestamps. Training reused the exact three normal intervals in Phase 4. Within each holdout split, the fixed selection considered wells in ID order, then folder and instance name, and nonoverlapping candidate segments in time order. The first two qualifying wells were used. Each sensor needed at least five distinct readings in the fitting prefix. We used future label and coverage information only to define a complete normal evaluation episode. No future sensor value or forecast score selected model parameters or test examples.

| Split | Well | Recording start identifier | Start of selected 20 minutes |
|---|---|---|---|
| Train | WELL-00005 | 0 / 20170403030000 | 2017-04-03 06:19:02 |
| Train | WELL-00001 | 0 / 20170201010207 | 2017-02-01 04:21:04 |
| Train | WELL-00002 | 0 / 20170210220203 | 2017-02-11 01:21:02 |
| Validation | WELL-00006 | 0 / 20170206210031 | 2017-02-06 22:00:31 |
| Validation | WELL-00030 | 8 / 20141108012623 | 2014-11-08 02:26:23 |
| Test | WELL-00003 | 0 / 20170514000000 | 2017-05-14 01:00:00 |
| Test | WELL-00022 | 7 / 20180802233838 | 2018-08-03 00:38:38 |

The folder-7 and folder-8 examples contain confirmed-normal observations during these intervals. The first 600 readings fit the local parameters. Origins begin at the last fitting reading and advance every 15 seconds while both horizons remain observable. Each model receives 39 identical origins per segment and sensor. Between origins every newly available reading can update the AR lags or SES level. A recursive 30-step forecast takes no intermediate future reading. Overlapping horizons make forecast errors dependent.

This evaluates **local initialization on unseen wells**. The globally reused choices are sensor, model order, fit length, stride and horizons. Coefficients and smoothing weights are estimated anew on each well's preceding ten minutes. The results do not measure transfer of previously fitted coefficients onto a new well without calibration.

## Models and selection

- **Naive persistence** holds the last observed value throughout the forecast. It provides a strong baseline over short periods of smooth operation.
- **SES** learns alpha by minimizing one-step squared errors on the first 600 readings. The search checks the interior and both endpoints. All 14 historical fits placed the minimum at alpha = 1. On these prefixes, smoothing older observations introduced lag without sufficient noise reduction. At this boundary the smoothed level equals the last observation and the entire SES and Naive paths coincide.
- **Holt's linear method** updates a level and an additive slope with estimated alpha and beta. The fit uses the same prefix, initialized at its first observation with zero slope. The level and slope update each second thereafter. A forecast issued at time t is the current level plus h times the current slope. It can follow a continuing change or overshoot when the change ends. Both fits on WELL-00022 estimated beta = 0, retaining the initial zero trend.
- **ARIMA** retains the original pressure (1,0,0)/(2,0,0) and temperature (0,1,0)/(1,1,0)/(2,1,0) candidates. The normal pressure series in WELL-00001 and WELL-00002 had persistent levels and changes in Phase 4. We added pressure (0,1,0) and (1,1,0) to test persistence and a decaying dependence in increments. For each sensor we also tested (0,1,0) with drift, estimated as the mean increment in the fitting prefix. A drift-free random walk has zero expected future increments, giving the same path as Naive. With drift it extrapolates the prefix's mean rate, which may age poorly. Other AR terms use the existing Burg estimator. The Phase 4 recurrence screen provided insufficient support for seasonal models.

The selection criterion remained mean validation MASE across both horizons; ties favor simpler families. No test errors entered that calculation. Pressure ARIMA(1,1,0) scored 18.534 versus 21.501 for Naive/SES, 25.082 for Holt, 29.152 for the original ARIMA(1,0,0) and 29.738 for the random walk with drift. For temperature, Naive, SES and drift-free ARIMA(0,1,0) tied at 4.321, followed by the drift variant at 5.161 and Holt at 8.000. All 91 model/recording evaluations completed without recorded fit warnings or failures, including the reused baseline fits. [ARIMA candidates](../outputs/tables/arima_model_comparison.csv) · [Validation family selection](../outputs/tables/forecast_validation_selection.csv) · [Fitted parameters and timings](../outputs/tables/sensor_forecasting_fits.csv)

### Validation by forecast horizon

Each column pair covers the same 78 validation forecasts (39 per well). Select the lowest MASE within each sensor and horizon, using the simpler model for an exact tie. MAE gives the error in sensor units. Models sharing a row had identical scores at full precision. [Validation metrics](../outputs/tables/sensor_forecasting_metrics.csv) · [All ARIMA candidates](../outputs/tables/arima_model_comparison.csv)

**P-TPT pressure**

| Model | 5 s MASE | 5 s MAE (Pa) | 30 s MASE | 30 s MAE (Pa) |
|---|---:|---:|---:|---:|
| ARIMA(1,1,0) | **3.562** | 882.66 | **33.505** | 8,840.32 |
| Holt’s linear | 4.415 | 1,246.64 | 45.749 | 13,772.18 |
| Naive / SES / ARIMA(0,1,0) | 6.213 | 1,423.85 | 36.789 | 8,724.49 |
| ARIMA(1,0,0) | 8.379 | 2,318.48 | 49.924 | 14,152.95 |
| ARIMA(0,1,0) with drift | 8.457 | 1,492.69 | 51.020 | 9,161.15 |
| ARIMA(2,0,0) | 13.583 | 5,021.48 | 170.958 | 65,406.90 |

**T-TPT temperature**

| Model | 5 s MASE | 5 s MAE (°C) | 30 s MASE | 30 s MAE (°C) |
|---|---:|---:|---:|---:|
| Naive / SES / ARIMA(0,1,0) | **1.331** | 0.008137 | **7.312** | 0.044709 |
| ARIMA(2,1,0) | 1.442 | 0.008820 | 8.501 | 0.051980 |
| ARIMA(1,1,0) | 1.460 | 0.008928 | 8.670 | 0.053012 |
| ARIMA(0,1,0) with drift | 1.587 | 0.008657 | 8.736 | 0.047129 |
| Holt’s linear | 1.749 | 0.010692 | 14.251 | 0.087142 |

**Decision.** ARIMA(1,1,0) wins pressure at both horizons. Naive wins the temperature simplicity tie at both horizons because SES with fitted alpha = 1 and drift-free ARIMA(0,1,0) issued the same forecasts. Holt improved five-second test MAE over Naive for both sensors, but its five-second validation MASE exceeded the selected model’s score for each. This horizon-specific reading of saved validation scores is supplementary because the test results had already been examined.

**Why the rankings differ.** At 30 seconds, pressure ARIMA has higher pooled MAE than Naive (8,840.32 versus 8,724.49 Pa) and lower MASE (33.505 versus 36.789). On WELL-00006, ARIMA reduced MAE by 236 Pa, equivalent to a 7.70-point MASE improvement relative to that well’s small fitting-period changes. On WELL-00030, it added 468 Pa but only 1.13 MASE points. MAE gives every pascal the same weight; MASE scales errors by each well’s own mean absolute one-second change before pooling. The same weighting explains how temperature’s drift variant can have lower MAE than ARIMA(2,1,0) while ranking behind it on MASE.

## Historical observations and future trajectories

Each panel starts at a single common forecast origin. The blue trace is observed history. Each forecast begins at the last observed reading and extends for every future second without updates. The dashed vertical marks issuance, and the black dotted curve shows subsequent observations for comparison. The 5-second panels zoom to 10 seconds of history; the 30-second panels show 60 seconds. The individual panels separate models visually while preserving coincident values. A separate walk-forward figure plots only horizon endpoints from successive origins. [Per-second example paths](../outputs/tables/forecast_example_paths.csv) · [Walk-forward endpoints](../outputs/figures/forecast_actual_predicted.png)

For interpretation only, each origin is classified using its preceding 61 readings. A span at most 5% of the local fitting-prefix range counts as **stable**. Otherwise a net change of at least 80% of total absolute one-second movement counts as **trending**. Remaining histories count as **fluctuating**, including mixed movement. These descriptions do not select the model used at an origin. The plotted examples use the middle origin after sorting eligible training cases by recording and time. Stable pressure used validation because no training origin met that rule. The stable example has essentially coincident paths; the trending pressure example shows Holt continuing a rise beyond the observed change in slope.

## Supplementary held-out results

There are 78 forecasts per sensor, model and horizon. MAE and RMSE retain sensor units. MASE divides each absolute error by the mean absolute one-second change in **that recording's fitting prefix**, then averages across origins. A zero scale leaves MASE undefined for that recording; none occurred. Quiet prefixes can give high weight to small physical errors, so the MAE and MASE rankings can differ.

| Sensor | Horizon | Model | MAE | RMSE | MASE |
|---|---:|---|---:|---:|---:|
| P-TPT (Pa) | 5 s | Naive / SES | 1,534.78 | 3,324.64 | 4.439 |
| | | Holt | 1,412.78 | 3,316.26 | 1.145 |
| | | ARIMA(1,1,0) | 1,549.50 | 3,815.52 | 1.510 |
| P-TPT (Pa) | 30 s | Naive / SES | 2,438.15 | 4,516.26 | 14.716 |
| | | Holt | 2,534.49 | 4,628.21 | 17.316 |
| | | ARIMA(1,1,0) | 2,434.03 | 4,784.37 | 13.091 |
| T-TPT (°C) | 5 s | Naive / SES / ARIMA(0,1,0) | 0.004650 | 0.006985 | 2.543 |
| | | Holt | 0.003357 | 0.006396 | 1.027 |
| T-TPT (°C) | 30 s | Naive / SES / ARIMA(0,1,0) | 0.011424 | 0.015759 | 9.776 |
| | | Holt | 0.012235 | 0.017512 | 10.727 |

**When a trend continued.** In the 15 trending temperature origins, Holt reduced 5-second MAE from 0.002127 to 0.000386 °C, but increased 30-second MAE from 0.011127 to 0.017850 °C. In the 61 fluctuating temperature origins, Holt slightly improved 30-second MAE (0.010554 versus 0.011074 °C). Among 76 fluctuating pressure origins, Holt improved 5-second MAE (1,448 versus 1,564 Pa) and worsened 30-second MAE (2,590 versus 2,455 Pa). There were only two trending pressure origins and no stable pressure origins in the test segments. These counts and the overlapping horizons limit regime-specific inference. [Scores by regime](../outputs/tables/forecast_regime_comparison.csv) · [Full recording and split metrics](../outputs/tables/sensor_forecasting_metrics.csv) · [All three error metrics](../outputs/figures/forecast_errors.png) · [Signed errors over time](../outputs/figures/forecast_errors_over_time.png)

## Residuals and limits

Residuals are actual minus causal one-step prediction over the 600 observations following each fit. On WELL-00003 the selected pressure model's mean residual was −0.004 Pa, SD 21.14 Pa, lag-1 ACF −0.016 and lag-20 Ljung–Box p = 0.996. WELL-00022 retained pressure autocorrelation (SD 2,613.57 Pa, lag-1 ACF 0.131, p < 0.001). Both test temperature series retained significant dependence. One validation temperature series was constant after fitting, so its residual ACF and test are undefined. The pressure test uses 19 degrees of freedom at lag 20 and temperature uses 20. Two test wells, one normal segment each, local fitting and dependent forecast origins limit generalization. [Residual summary](../outputs/tables/residual_diagnostics.csv) · [Residual series and ACF](../outputs/figures/forecast_residuals.png)

## Reproduction

Run `python -m src.sensor_forecasting` and `python -m src.validate_sensor_forecasting` in the project environment. The default rebuild estimates every fit. This refinement reused the saved Naive/SES forecasts and fit parameters on the unchanged segments. Forecast validation checks timestamps, common origins, target values, per-recording metrics, future-data perturbations and path endpoints. The [executed notebook](../notebooks/06_sensor_forecasting.ipynb) displays all figures and scores. The supplementary test outcomes did not change the validation-selected families.

