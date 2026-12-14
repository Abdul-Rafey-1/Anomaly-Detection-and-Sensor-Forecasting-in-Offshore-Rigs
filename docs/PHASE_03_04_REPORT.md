# Phases 3–4 | Training EDA and statistical time-series analysis

**Start sensor forecasting with normal WELL-00005 pressure and temperature, evaluate short nonseasonal models, and retain the approved P-TPT/T-TPT pair for fault forecasting.** A developed fault can have a pronounced pressure or temperature change even when the five-minute-ahead input is nearly flat. The analysis found no repeatable short-period cycle under the tested criteria.

## What went into the analysis

The source was the existing Phase 2 split manifest and individual processed Parquets. Only the 453 real training recordings from 18 wells in folders 0, 2, 7 and 8 were opened. The EDA used 15,246,405 owned, explicitly labelled well-seconds. Pressure is expressed in MPa for display and temperature in °C. No source or processed file was edited. The stage plots give each recording-stage median one vote, while missing and fence percentages weight observed time. These denominators answer different questions.

| Sensor | Missing, owned labelled time | Median within-stage SD | Finite readings outside stage-specific Tukey fences | Observed range |
|---|---:|---:|---:|---:|
| P-TPT | 18.59% | 0.0473 MPa | 3.64% | −17.13 to 81.71 MPa |
| T-TPT | 14.45% | 0.0995 °C | 2.61% | −33.75 to 119.61 °C |
| P-MON-CKP | 24.76% | 0.0340 MPa | 2.63% | −0.24 to 24.75 MPa |

Fences use Q1 − 1.5 × IQR and Q3 + 1.5 × IQR within one recording and label. Near-flat periods produce narrow fences. The negative pressure extremes merit checking against instrument context before physical interpretation. All values, including abrupt changes, were retained. [Distribution and variability table](../outputs/tables/eda_stage_distributions.csv) · [Stage distributions](../outputs/figures/eda_stage_levels.png)

## How the stages differ

The table gives the median **within-recording** change from the normal-stage median to the developed-stage median. A recording contributes only if the sensor is observed in both stages. Stage membership comes from the observation label.

| Fault class | P-TPT change (paired recordings) | T-TPT change (paired recordings) |
|---|---:|---:|
| 2 · Downhole safety-valve closure | −7.98 MPa (7) | −105.26 °C (7) |
| 7 · Production-choke scaling | +0.0063 MPa (3) | −0.047 °C (3) |
| 8 · Hydrate in production line | +3.06 MPa (8) | −34.74 °C (7) |

Class 2 showed a pressure drop and cooling in these paired examples. Class 8 showed cooling alongside a pressure rise. Class 7 had only three complete stage pairs. Comparing unpaired group medians would mix different recordings and could suggest a much larger shift. The full traces show normal, transient and developed periods separately for one median-duration-nearby training example per class with adequate coverage. [Stage traces](../outputs/figures/eda_fault_stages.png) · [Example IDs and onsets](../outputs/tables/eda_examples.csv)

**Before onset**, the median 60-second P-TPT change in the window ending five minutes early was −0.00038 MPa for class 2 (18 complete windows), zero for class 7 (22), and zero for class 8 (8). The corresponding median within-window SDs were 0.00062, 0.00686 and 0.00186 MPa. Thus a small net change can coexist with measurable variation. The supplementary P-MON-CKP channel had only three complete class-2 windows at this horizon. The figure shows trailing means, SDs and one-second rates over the last ten normal minutes. The table uses windows ending at the approved 60- and 300-second decision times. No supervised training matrix was created. [Pre-onset summaries](../outputs/tables/eda_pre_onset.csv) · [Rolling behaviour](../outputs/figures/eda_pre_onset.png)

## Statistical segment design

Six independent training wells contributed one 1,200-s segment each. For each class, recordings were tried in order of distance from the class median duration, with filename breaking ties. The analysis took the middle 1,200 samples of the longest qualifying uninterrupted run. Each segment had one known operating state, one stage, unique consecutive one-second timestamps and finite P-TPT/T-TPT. Each channel needed at least eight distinct levels and five distinct one-second changes. Three segments were confirmed normal and one was transient for each fault class. This targeted sample favours varying signals. Flat, missing, long-cycle and rare operating regimes are underrepresented.

| Segment type | Training wells | Purpose |
|---|---|---|
| Normal | WELL-00002, WELL-00001, WELL-00005 | Compare stable and drifting signals under normal labels |
| Transient 102, 107, 108 respectively | WELL-00009, WELL-00024, WELL-00019 | Check how trends and dependence change inside a fault stage |

### Correlation and lead/lag

Pearson measures linear association, while Spearman compares ranks. Pairwise analysis used the longest uninterrupted jointly finite run within each selected segment, with at least 121 samples. P-MON-CKP qualified in five segments. For P-TPT/T-TPT, zero-lag Pearson ranged from −0.17 to +0.98 in levels and −0.22 to +0.61 in first differences. For the class-2 transient, Pearson was 0.976 and Spearman was approximately 1.000 in levels. Both channels fell together in this interval, at fitted slopes of −0.221 MPa/min and −1.559 °C/min. This shared trend can inflate level correlation.

Cross-correlation scanned integer lags from −30 to +30 seconds, recomputing Pearson on the overlapping samples. Positive lag means sensor A leads sensor B. Four of the six level P-TPT/T-TPT pairs reached their strongest absolute correlation at the search boundary. Differenced peaks ranged from −26 to +30 seconds. These are exploratory maxima from autocorrelated series. There is insufficient evidence for a common sensor lead or a fixed delay feature. [Correlation and peak lag by recording, pair and transformation](../outputs/tables/segment_correlations.csv)

### Stationarity, trends and candidate orders

ADF used a constant and AIC selection with at most 12 lagged differences. Its null is a unit root. KPSS used a constant and automatic lag selection. Its null is level stationarity. At 5%, ADF rejection and KPSS non-rejection jointly supported level stationarity in **5 of 12 native series**. Four of those were short slices within class-7 and class-8 transients. A locally stable slice does not establish that the full event is stationary.

The seven other series were tested after first differencing. Only **one of seven**, WELL-00005 temperature, then met both criteria. WELL-00002 pressure differences rejected a unit root (ADF p ≈ 0.0001) but also rejected level stationarity (KPSS p ≈ 0.025). Normal WELL-00001 showed persistent drift. Reconsider window length, smooth acquisition behaviour and regime changes before increasing the difference order. KPSS p-values at the lookup limits are recorded as bounds. These exploratory tests are conditional on segment selection and have no multiplicity adjustment.

At WELL-00005, normal pressure had level ACF(1) = 0.986 and PACF(2) = −0.833. Normal temperature differences had ACF(1) = 0.893 and PACF(2) = 0.531. Short autoregressive candidates are worth testing. There was no clear lag-1 ACF cutoff compelling a moving-average term. The diagnostics figures show original versus differenced signals, ACF/PACF through 30 s on the selected form, and detrended spectra. [Stationarity tests and short-lag coefficients](../outputs/tables/stationarity.csv) · [Pressure diagnostics](../outputs/figures/diagnostics_P-TPT.png) · [Temperature diagnostics](../outputs/figures/diagnostics_T-TPT.png)

### Seasonality

The periodogram used a Hann window after removing a linear trend. Within the 5–150 s band, a candidate needed at least 10% of in-band power at its dominant period, half-segment peaks agreeing within 15%, and positive detrended ACF peaks ≥0.25 near one and two cycles (within 12%, minimum one sample). None of the 12 series met the full screen. For instance, normal WELL-00002 pressure peaked at the 150 s search boundary in both halves without supporting repeated ACF peaks. A periodogram always has a largest bin, even during drift.

**Defer STL, MSTL and SARIMA.** No single recurring period, or combination of periods, was supported in this band. The 20-minute analysis cannot rule out longer operational cycles. If longer intact normal runs later show a repeatable period across subwindows and wells, reassess seasonal methods there. [Seasonality tests by segment](../outputs/tables/seasonality.csv)

## Modelling recommendations

| Module | Proposed first experiment | Training evidence and limitation |
|---|---|---|
| A · Sensor forecasting | Start with normal `0/WELL-00005_20170403030000.parquet`, 06:19:02–06:39:01 on April 3, 2017. For P-TPT, compare naive and SES with ARIMA(1,0,0) and (2,0,0). For T-TPT try (0,1,0), (1,1,0) and (2,1,0). Use `0/WELL-00002_20170210220203.parquet` and `0/WELL-00001_20170201010207.parquet` as drifting normal comparisons. | Level pressure was locally stable, making level-only SES a reasonable baseline. The strong partial correlations justify testing AR terms. Differencing helped temperature on WELL-00005. Recheck assumptions in later walk-forward training windows. |
| A · Forecast horizon | Start at 5 and 30 seconds, with 1 s as a persistence reference and 60 s as a sensitivity check. | Across three normal segments, the median of the segment-specific 90th-percentile absolute P-TPT changes was 0.00033, 0.00166, 0.00460 and 0.00668 MPa at 1, 5, 30 and 60 s respectively. Temperature values were 0.00060, 0.00300, 0.01160 and 0.01990 °C. Actual forecast errors still require evaluation. [Horizon evidence](../outputs/tables/sensor_horizon_changes.csv) |
| B · Fault forecasting | Retain the single binary RF with P-TPT/T-TPT. Candidate summaries over the approved 60-second history are last value, trailing mean, SD, net change and maximum absolute one-second rate. Compare levels versus changes in later training experiments. | Pre-onset net changes were often small. SD and rates describe activity hidden by cancelling changes. No fixed intersensor lag or future fault class is needed. Post-onset changes may help detection but cannot enter a pre-onset feature. |
| C · Anomaly detection | Compare rolling Z-score departures from local normal level, sustained ARIMA residual excursions and joint pressure/temperature departures for Isolation Forest. Track duration and the existing flat flags alongside alerts. | Direction differed by fault class. Near-zero rolling SD and existing flat runs need explicit handling. Review spikes in context, fit thresholds on training history and score each event once. Detection and warning performance remain unmeasured. |

## Visual review before Phase 6

For a direct comparison, the [pressure line graphs and correlograms](../outputs/figures/selected_acf_P-TPT.png) and [temperature line graphs and correlograms](../outputs/figures/selected_acf_T-TPT.png) pair the original readings with their raw-level ACF through 180 seconds. Each row uses one previously analysed training segment. The normal and transient stages are labelled explicitly. A slowly decaying ACF can arise from either persistence or trend; read these figures alongside the segment-specific stationarity tests.

The notebooks now place an interpretation immediately below each figure. The existing stage plots cover normal, transient and developed observations for classes 2, 7 and 8. The original pressure and temperature diagnostic panels already show native levels, first differences, ACF/PACF and detrended periodograms.

![Native pressure and temperature, trailing trend and original diagnostic interval on three training wells](../outputs/figures/eda_long_normal_trends.png)

Each row extends one original normal diagnostic interval to its surrounding uninterrupted, jointly observed run in the same operational state. These runs span about 4 h 58 min each. WELL-00002 shows a dip and rise in both channels. WELL-00005 pressure stays within a narrow band while temperature shifts late in the recording. The 15-minute trailing median describes local trend and responds slowly to turns. The shaded 20 minutes can understate longer variation. No common repeating interval is evident across these examples, and five hours cannot resolve a daily cycle. Retain nonseasonal models as the starting point.

![Temperature and its trailing standard deviation before three labelled training events](../outputs/figures/eda_temperature_rolling.png)

The maximum trailing temperature SD in the ten-minute pre-onset windows was 0.0231 °C for the closure example, 0.00055 °C for scaling and 0.0284 °C for hydrate. These specific events illustrate different amounts of local activity. Compare trailing variability with level and net change during later evaluation. A window near onset must still respect the chosen warning horizon.

![Pressure–temperature cross-correlation in levels and first differences over lags from minus to plus 30 seconds](../outputs/figures/eda_pressure_temperature_lags.png)

Four of six level curves peak in absolute magnitude at +30 seconds, the search boundary. The differenced curves show weaker or differently located peaks across wells. Shared trends can dominate level correlation. There is insufficient evidence to give the model a universal pressure-to-temperature delay. The zero-lag coefficients and signed peaks were checked against the existing correlation table.

## Reproduction and scope

Use the existing environment with the pinned SciPy and statsmodels dependencies. [Notebook 03](../notebooks/03_exploratory_data_analysis.ipynb) and [notebook 04](../notebooks/04_statistical_time_series_analysis.ipynb) display the saved results by default. Their setup cells identify the original analysis functions. To regenerate only the three supplemental figures, run `python -m src.visual_review` from the repository root. The review used the existing training examples and segment boundaries.

