# Project status

**Phases 7–8 complete.** On held-out wells, the 300-second Random Forest warned on 0/11 eligible events with 4.62 false alarm episodes per eligible normal hour. The 60-second forest warned on 3/11 with 1.40 false episodes per hour and a median lead of 31 seconds. Both test average precisions fell below prevalence. The two event-bearing test wells cover classes 2 and 7. The [Module B report](PHASE_07_08_REPORT.md) documents the frozen models, event matching, executed notebooks and validation checks. Module C is pending.

The supplementary [Phase 6 validation comparison](PHASE_06_REPORT.md#validation-by-forecast-horizon) selects ARIMA(1,1,0) for pressure and Naive for temperature at both 5 and 30 seconds. At 30 seconds, pressure persistence has lower MAE, while the established MASE criterion favors ARIMA.

**Module A refinement complete.** Validation selected ARIMA(1,1,0) for pressure and persistence for temperature. Holt improved five-second MAE on the two previously examined test episodes and increased 30-second MAE for both sensors. The [Module A report](PHASE_06_REPORT.md) and [executed notebook](../notebooks/06_sensor_forecasting.ipynb) include full forecast paths, regime comparisons, residual diagnostics and limitations. Test results are supplementary.

**Phases 3 and 4 complete.** Phases 1 and 2 were approved. EDA used all 453 training recordings. Statistical diagnostics used six independent 20-minute training segments. Five of 12 native series supported level stationarity under both tests and one additional series did so after differencing. No tested series supported recurring 5–150 s seasonality. The [analysis report](PHASE_03_04_REPORT.md) documents the results and preliminary model candidates.

The real-only baseline uses classes 0, 2, 7 and 8, the existing seed-42 well split, and native one-second processing. All 666 recordings are preserved individually. The binary model's shared channels are P-TPT and T-TPT. A 60-second input is complete for 62 events from 17 wells at both the 300-second and 60-second horizons.

Training, validation and test contain 18, 4 and 4 distinct wells and 47, 4 and 11 eligible events. Validation lacks an eligible class-2 event and test lacks an eligible class-8 event. Later reporting must retain these denominators. The manifest identifies interval ownership and preserves event onsets.

The [Phase 2 report](PHASE_02_REPORT.md) contains the selection evidence, overlap rule, sampling comparison and tests. The [Phase 1 report](PHASE_01_REPORT.md) records the full audit. Phases 3 and 4 were approved before Module A began.

