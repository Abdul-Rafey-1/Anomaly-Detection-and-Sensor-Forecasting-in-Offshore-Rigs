# Stage 7B | Expanded temporal features for fault forecasting

**Prioritize S5 with 60- and 120-second histories for the next controlled comparison.** The 60-second history showed a clearer class-2 temperature slope shift five minutes before onset. A 120-second history revealed a change in class-7 pressure variability. The 300-second history captured slower variation in some channels and weakened shorter shifts in others. All three histories covered 55 training events from 15 wells when any two S5 channels were complete.

These results describe training signals. No new classifier was fitted or scored. The original test outcomes have already been inspected, so future comparisons reusing those wells are supplementary. [Stage 7B notebook](../notebooks/07B_expanded_feature_engineering.ipynb) · [Original Random Forest experiment](PHASE_07_08_REPORT.md) · [Stage 7A sensor screen](PHASE_07A_REPORT.md)

## What a row represents

The builder reads one original real Parquet at a time for the 666 recordings in classes 0, 2, 7 and 8. The Phase 2 manifest fixes recording ownership and well assignments. Only the 453 training recordings from 18 wells contributed to descriptive analysis and recommendations. Validation and test matrices were materialized separately and checked for integrity.

Each origin t lies on the original 15-second clock grid. An input contains every native second from t − W through t, giving 61, 121 or 301 timestamps. Every timestamp must belong to the recording and carry a confirmed-normal label. The first abnormal label, including a transient, ends the available history.

For each horizon H of 60 or 300 seconds, the positive target requires an owned first onset in (t, t + H] with uninterrupted confirmed-normal observations up to onset. A negative requires confirmed normal operation throughout the future horizon. The reader excludes unknown and censored targets. A row eligible for only one horizon uses −1 as an internal exclusion code for the other. Features depend exclusively on the history. Future sensor availability never determines the target. The shaded continuation on the [timelines](../outputs/figures/stage7b_timelines.png) shows why the final normal readings can still be too late for an earlier forecast.

## Training coverage

S2 uses P-TPT and T-TPT. S4 adds P-ANULAR and P-MON-CKP. S5 adds P-JUS-CKGL and S6 adds QGL. Each configuration uses the same channels for every class. The core policy requires S2 and accepts missing additional channels. The broader policy requires any two complete histories. The complete policy requires every selected channel.

Event counts below apply to all three history lengths and both horizons. An event needs at least one eligible positive grid origin. Each normal-hours cell shows **300-second horizon / 60-second horizon**. Exposure assigns up to 15 consecutive eligible negative seconds to each sampled negative origin, stopping at gaps and eligibility boundaries. Adjacent origins share history and are dependent.

| Eligibility | Events | 60 s history, hours | 120 s history, hours | 300 s history, hours |
|---|---:|---:|---:|---:|
| S2 complete or expanded on S2 origins | 47 | 2018.92 / 2048.59 | 2011.39 / 2041.05 | 1988.79 / 2018.45 |
| S4 any two | 54 | 2174.92 / 2205.05 | 2167.27 / 2197.40 | 2144.32 / 2174.45 |
| S5 any two | 55 | 2183.55 / 2213.75 | 2175.88 / 2206.08 | 2152.88 / 2183.08 |
| S6 any two | 55 | 2183.56 / 2213.76 | 2175.89 / 2206.09 | 2152.89 / 2183.09 |
| S4 complete | 26 | 891.50 / 905.63 | 887.87 / 902.01 | 877.02 / 891.16 |
| S5 complete | 23 | 842.42 / 855.55 | 839.06 / 852.19 | 829.01 / 842.14 |
| S6 complete | 23 | 578.47 / 586.21 | 576.49 / 584.22 | 570.54 / 578.27 |

With S5 and 120 seconds of history, the broad policy yielded 1,100 positive and 522,514 negative training origins at the 300-second horizon. At 60 seconds it yielded 220 positive and 529,762 negative origins. The same 55 events produce many overlapping positives. Expanding history from 60 to 300 seconds cost 30.67 monitored hours at either horizon. Common S2 origins remain the fairest comparison of additional sensors for a given history length. To isolate the effect of window length, match on instance and origin across windows as well. [Coverage chart](../outputs/figures/stage7b_coverage.png) · [Counts by class and policy](../outputs/tables/window_coverage_comparison.csv)

## Feature definitions and missing data

| Group | Computation and rationale |
|---|---|
| Basic | Latest, arithmetic mean, sample SD, last minus first and largest absolute one-second difference. These reproduce the original five features per channel. |
| Expanded univariate | Minimum, maximum, range and least-squares slope in native units per minute. Values 15 and 30 seconds ago span one and two evaluation strides. EWMA starts at the first reading with a 15-second half-life, so α = 1 − 2^(−1/15). |
| Dependence and increments | Overlapping Pearson autocorrelations at lags 1 and 15 seconds measure native and one-stride persistence. Sample SD and mean absolute value of first differences capture variability and movement. The mean signed difference would duplicate net change divided by W. |
| Cross-sensor | Latest P-TPT minus P-MON-CKP compares tree and upstream production-choke pressures. P-ANULAR minus P-TPT contrasts annulus and production pressure. These are gauge contrasts in Pa. Elevation, calibration and gauge positions preclude treating them as isolated component pressure losses. |
| Joint movement | Rolling level correlations cover the two pressure pairs, the TPT gauges and P-JUS-CKGL with QGL. For the latter two pairs and P-TPT with P-MON-CKP, correlations of one-second increments use both directions at 5 seconds. A leading B pairs ΔA(t − 5) with ΔB(t) over the overlapping historical samples. Five seconds probes short delays within one stride. Earlier diagnostics established no universal physical lag. |
| Optional missingness | Per-channel nonfinite fraction and incomplete flag, calculated over the historical input. Incomplete channel summaries and dependent cross-features are NaN. No filling, scaling or learned transformation was applied. |

Constant windows retain their measured levels and zero variation. Correlations are undefined if either input's centred RMS is at most 10⁻¹⁰ times the larger of one and its peak absolute value. This numerical tolerance avoids unstable division. For S5 the reader exposes 25 basic, 55 additional univariate and 9 cross-sensor features, plus 10 optional missingness fields. [Feature dictionary](../outputs/tables/stage7b_feature_definitions.csv)

On the illustrated class-2 recording, WELL-00011, short slopes reversed direction while the long slope stayed closer to zero. EWMA curves mostly overlapped because their recent observations received the same weights. Lag-1 temperature autocorrelation stayed near one. The level and shifted increment correlations varied in sign. This illustration required both channels to vary so the correlations could be computed. [Rolling statistics](../outputs/figures/stage7b_rolling.png) · [Dependence plots](../outputs/figures/stage7b_dependence.png)

## Paired training comparisons

The analysis compares the same event, forecast time and control times across all histories for each feature. It uses the first grid opportunity in the horizon, 286–300 or 46–60 seconds before onset. Five possible earlier control times fall 630–644, 945–959, 1260–1274, 1575–1589 and 1890–1904 seconds before onset. Their 315-second spacing prevents overlapping 301-point histories. Each comparison needs at least three controls and a pre-onset value finite at all three lengths. S5 any-two eligibility applies to its features. QGL and its joint measurements use S6 any-two. Of 55 events, 53 supplied at least one paired comparison. Support varies by feature.

Each pre-onset value scores +1, 0 or −1 against each earlier control according to its direction of change. We average comparisons within an event, then events within a well, then wells equally. A score near zero can reflect ties or opposing directions. Omitted-well ranges measure sensitivity to a single well. They carry no confidence-level interpretation.

| Class and lead | Feature | Events / wells | Direction score for 60 / 120 / 300 s history |
|---|---|---:|---:|
| 2 · 300 s | T-TPT slope | 16 / 5 | −0.712 / −0.285 / +0.025 |
| 2 · 60 s | T-TPT slope | 16 / 5 | −0.605 / −0.611 / −0.116 |
| 7 · 300 s | P-MON-CKP SD | 26 / 4 | +0.145 / +0.399 / +0.088 |
| 7 · 60 s | P-MON-CKP SD | 26 / 4 | −0.088 / −0.341 / −0.132 |
| 8 · 300 s | QGL range | 11 / 6 | +0.039 / +0.150 / +0.572 |
| 8 · 60 s | P-JUS-CKGL mean | 10 / 5 | −0.727 / −0.760 / −0.573 |

- **Class 2.** The 60-second temperature slope at the five-minute lead stayed negative when each well was omitted in turn (−0.850 to −0.640). With 300 seconds of history that range crossed zero. At the shorter lead the 60-second temperature ACF at lag 1 had a score of +0.771, but the pre-onset and earlier medians were both near unity (0.99955 and 0.99634).
- **Class 7.** At the five-minute lead the 120-second choke-pressure SD rose by a median paired 14.4 kPa and its omitted-well scores ranged from +0.332 to +0.498. At the one-minute lead the score reversed. The 120-second TPT level correlation scored +0.563 at five minutes on only 14 events from three wells.
- **Class 8.** The longer input captured increased gas-lift flow range at the five-minute lead. The 300-second omitted-well scores ranged from +0.487 to +0.707. A larger range can reflect one spike or sustained movement. At the short lead, P-JUS-CKGL mean was lower by a median paired 11.91 kPa over 120 seconds. Its omitted-well scores ranged from −0.800 to −0.700.

The 300-second window can reveal wider variation while diluting recent slope changes. These selected findings span many comparisons, few wells and possible changes of operating state. Earlier normal controls may contain slow deterioration. A directional score does not measure classification accuracy. [Matched distributions](../outputs/figures/stage7b_distributions.png) · [All paired scores](../outputs/tables/feature_relevance.csv)

## Redundancy and instrumentation

The broad S6 distribution summary uses all positive origins and negatives sampled on a fixed five-minute grid. Use the coverage table for natural prevalence. The Spearman screen uses at most the first 20 such negative samples per recording at the 300-second horizon and separately the first eligible positive per event. It requires ten jointly finite rows. In 8,745 normal samples at 120 seconds, T-TPT latest and EWMA had ρ = 0.99991, SD and range ρ = 0.98856, and net change and slope ρ = 0.87013. Pooled level correlations can reflect well differences. [Feature distributions](../outputs/tables/expanded_feature_summary.csv) · [Heatmaps](../outputs/figures/stage7b_correlations.png) · [Pairwise support and correlations](../outputs/tables/feature_redundancy.csv)

P-JUS-CKGL was incomplete in 17 of 18 class-2 events and none of 26 class-7 events for 120-second inputs at the 300-second horizon. Across sampled negative origins it was incomplete in all 210 contributing WELL-00002 recordings and complete in all 94 from WELL-00001. Missingness statistics give each recording one vote. Explicit indicators and native NaN handling can both encode instrumentation patterns. [Missingness by training well and class](../outputs/tables/stage7b_missingness.csv)

## Reuse and validation

Nine compressed Parquet matrices live in `data/interim/stage_7b/`, one per split and elapsed history. The 2,193,032 rows across lengths include repeated origins across different histories. Each matrix contains a single row per eligible well and time, both target fields, policy-specific exposure, identifiers and the feature columns. The separate training contrasts file is for descriptive analysis only. The following reader preserves feature order, excludes censored targets and keeps metadata separate.

```python
from src.expanded_feature_engineering import batches

for X, y, metadata in batches("train", 120, 300, config="S5", policy="core",
                              groups=("basic", "univariate", "cross"), indicators=False):
    print(X.shape, y.value_counts())
    break
```

Start a future comparison with S2 basic features, then compare S5 basic statistics on the same origins. Prioritize slope, first-difference variability and autocorrelation before adding more highly correlated levels. Evaluate joint features and indicators separately. Use the broader S5 population for a separate coverage comparison and S6 for the QGL hypothesis. No estimator, threshold, learned preprocessing or final feature subset was selected.

The notebook includes regeneration commands. All nine matrices passed checks for well separation, unique grid origins, historical completeness, targets, feature availability and reader alignment. Independent arithmetic checks covered slopes, EWMA, correlations and future perturbations. The 60-second S2 matrices reproduced the original per-recording positive, negative and exposure counts across splits. Training coverage matched Stage 7A for every sensor policy at that length. The baseline model files, settings, fault tables, report and split manifest retained their prior hashes. [Builder and reader](../src/expanded_feature_engineering.py) · [Training analysis](../src/stage7b_analysis.py) · [Validation](../src/validate_stage7b.py)

