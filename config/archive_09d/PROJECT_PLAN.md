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

**Stages 7B through 8C** established the [temporal features](PHASE_07B_REPORT.md), [grouped model comparison](PHASE_08A_REPORT.md), [supplementary evaluation](PHASE_08B_REPORT.md) and [all-class eligibility assessment](PHASE_08C_REPORT.md). These experiments remain separate from the expansion.

**Stage 8D** adds eligible real recordings in classes 1, 5, 6 and 9 in a separate experiment. Preserve the original well assignments, allocate new wells as groups, compare original versus expanded training on shared development opportunities and evaluate Random Forest, XGBoost and LightGBM. The [development report](PHASE_08D_REPORT.md) documents two frozen research forests and the comparison controls.

**Approval boundary.** Neither test population has been scored in Stage 8D. A separately approved Stage 8E would need to preserve the exact manifests and cutoffs and distinguish previously examined test wells from new wells. Phase 9 remains pending.

## Module B conclusion and Module C

Module B is concluded with limited demonstrated advance-warning performance. Stage 8A/8B supplementary results and the Stage 8D and 8F research experiments remain archived. Pending Stage 8E and independent Module B test work remain unperformed.

Phase 9 begins with the Stage 9A eligibility and exploratory audit across all ten real recording folders. Separate pointwise evaluation from detection delay. Compare native and causal aggregated inputs using training wells, preserve the Stage 8D assignments and keep the six reserved wells sealed. Approve the evaluation population and initialization design before implementing statistical detectors, forecast-residual methods or Isolation Forest.

