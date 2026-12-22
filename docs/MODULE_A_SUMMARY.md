# Module A: sensor forecasting summary

The comparison uses the saved, unchanged well-based evaluation. **Validation MASE** selects ARIMA(1,1,0) for P-TPT at both horizons and Naive for T-TPT at both horizons. SES and drift-free ARIMA(0,1,0) tie Naive for temperature; the simpler method wins the tie. Values below are pooled across two validation or two test wells. MAE retains each sensor's unit.

| Sensor | Horizon | Model | Validation MASE | Validation MAE | Test MAE |
|---|---:|---|---:|---:|---:|
| P-TPT (Pa) | 5 s | Naive / SES | 6.213 | 1,423.85 | 1,534.78 |
| P-TPT (Pa) | 5 s | Holt | 4.415 | 1,246.64 | **1,412.78** |
| P-TPT (Pa) | 5 s | **ARIMA(1,1,0), selected** | **3.562** | **882.66** | 1,549.50 |
| P-TPT (Pa) | 30 s | Naive / SES | 36.789 | **8,724.49** | 2,438.15 |
| P-TPT (Pa) | 30 s | Holt | 45.749 | 13,772.18 | 2,534.49 |
| P-TPT (Pa) | 30 s | **ARIMA(1,1,0), selected** | **33.505** | 8,840.32 | **2,434.03** |
| T-TPT (°C) | 5 s | **Naive / SES / ARIMA(0,1,0), Naive selected** | **1.331** | **0.008137** | 0.004650 |
| T-TPT (°C) | 5 s | Holt | 1.749 | 0.010692 | **0.003357** |
| T-TPT (°C) | 30 s | **Naive / SES / ARIMA(0,1,0), Naive selected** | **7.312** | **0.044709** | **0.011424** |
| T-TPT (°C) | 30 s | Holt | 14.251 | 0.087142 | 0.012235 |

SES estimated a smoothing weight of 1 on every fitting prefix, so it used only the latest value and matched Naive exactly. Drift-free ARIMA(0,1,0) also holds the latest value. Holt's slope helped at five seconds on the test examples, especially when a trend continued; it could overshoot at 30 seconds. Those test outcomes did not change the validation-based selections. Pressure's 30-second validation MAE slightly favoured Naive, while per-recording scaled MASE favoured ARIMA because the quiet validation well receives more weight after scaling.

Only two test wells, each with one normal segment, were evaluated. Their overlapping forecast windows are dependent, and local fitting on each well does not establish transfer to unseen wells without local initialization. The test results had been examined before this supplementary refinement, so they are not a fresh independent confirmation.
