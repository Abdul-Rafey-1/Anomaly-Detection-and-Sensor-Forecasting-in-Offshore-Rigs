# Semester project plan

1. **Dataset understanding.** Audit the local Petrobras 3W files, labels, timestamps, sensor quality and pre-onset history. Review class, source, frequency and horizon recommendations with the team.
2. **Preprocessing and time-series analysis, after approval.** Agree on real-well splits, exclusions, causal missing-data handling and a sampling grid. Examine trend, seasonality, periodogram, ADF, KPSS, ACF/PACF and cross-correlation on individual training series. Apply STL or MSTL only when supported by recurring cycles.
3. **Module A — sensor forecasting.** Compare naive forecasting, simple exponential smoothing and ARIMA. Add SARIMA only with evidence of seasonality. Examine residuals.
4. **Module B — fault forecasting.** Train a Random Forest classifier from historical sensor features and future first-abnormal-onset targets. Evaluate real held-out wells, lead time, event recall and false alerts per monitored hour.
5. **Module C — anomaly detection.** Compare rolling Z-score, ARIMA residuals and Isolation Forest. Calibrate thresholds on training/validation data and evaluate real events and false alerts.
6. **Dashboard.** Use Streamlit to replay one recording with forecasts, anomaly scores and alert times.

## Module B supplementary work

The two-sensor Random Forest in [Phases 7–8](PHASE_07_08_REPORT.md) remains the reference experiment. Its test results have already been examined. Further comparisons using those wells are supplementary.

**Stage 7A** screens all 27 raw channels on training wells, compares exact pre-onset windows with earlier normal controls, and measures coverage of four-, five- and six-channel configurations under different completeness rules. [Results and limitations](PHASE_07A_REPORT.md)

The next approval decision concerns the candidate channels and missing-data policy. A later comparison should report results on common eligible origins as well as on the additional coverage each policy provides. Preserve well separation and freeze choices before any further held-out scoring.

