# Stage 7A | Expanded sensor selection for Module B

**The five-channel candidate covers all 55 training events from 15 wells when any two channels have complete histories.** Requiring all five cuts that to 23 events from five wells, including only one event each from classes 2 and 8. For a later comparison, retain the original P-TPT and T-TPT pair, add P-ANULAR and P-MON-CKP first, then evaluate P-JUS-CKGL as the fifth channel. QGL is a lower-priority sixth candidate.

This is a training-only screen of historical observations. The previous Module B test scores have already been inspected. Any experiments reusing those test wells will be supplementary. Stage 7A measured signal behaviour and coverage without fitting a classifier or scoring validation or test recordings. Predictive improvement remains unmeasured. [Original two-sensor experiment](PHASE_07_08_REPORT.md) · [Executed notebook](../notebooks/07A_expanded_sensor_selection.ipynb)

## Population and timing

The Phase 2 manifest supplied 453 real training recordings from 18 wells. There were 398 normal files and 18, 26 and 11 fault files in classes 2, 7 and 8. Reading the original Parquets individually recovered all 18 continuous channels and nine discrete valve indicators. The analysis checked native one-second timestamps and respected the original overlap owner. The 8,028,635 owned, explicitly normal seconds include the pre-onset portions of fault recordings. Unknown labels and observations from the first abnormal label onward were excluded. The first transient counts as onset.

Two complementary views answer different questions.

- **Exact lead.** Each event contributes at most one 61-reading window per channel ending 300 or 60 seconds before onset. All timestamps from the start of the input up to onset must belong to the same owned normal run. The final sensor sample is at the decision time. These windows test how early a change can be seen.
- **Monitored coverage.** The original 15-second forecast grid counts an event if any eligible origin can warn within the horizon. Negative origins require complete normal labels through the future horizon. Each contributes at most one stride of uninterrupted eligible negative seconds, truncated at gaps and boundaries. Hours exclude positive windows and censored periods. For these configurations exact and grid event totals agreed. Hours differ by horizon.

## Channel quality

| Channel | Missing during normal time | Complete events at either lead | Varying at 300 / 60 s | Event wells |
|---|---:|---:|---:|---:|
| P-TPT | 7.1% | 48 | 38 / 42 | 13 |
| T-TPT | 5.6% | 50 | 41 / 41 | 13 |
| P-ANULAR | 8.3% | 44 | 41 / 41 | 11 |
| P-MON-CKP | 46.0% | 40 | 40 / 40 | 12 |
| P-JUS-CKGL | 48.3% | 37 | 32 / 31 | 10 |
| QGL | 61.5% | 37 | 30 / 30 | 12 |
| P-PDG | 15.8% | 46 | 20 / 20 | 12 |
| T-PDG | 59.4% | 48 | 19 / 19 | 12 |
| T-JUS-CKP | 60.8% | 23 | 19 / 19 | 4 |

Flat readings matter even when data are complete. A continuous reading is flagged once the same finite value has persisted for 300 elapsed seconds. Missing or unowned samples break the run. P-PDG had 5,734,045 flagged seconds out of 6,757,634 observed. In class 7, all 19 complete P-PDG and all 22 complete T-PDG windows were constant at each lead. A steady process or fixed control can produce a flat trace, so these readings were retained.

P-JUS-BS, P-MON-SDV-P, PT-P and QBS had no usable normal readings. P-MON-CKGL and ABER-CKGL each covered one event. ABER-CKP, P-JUS-CKP and T-MON-CKP each covered at most 11. None of the nine valve channels changed within a complete exact-lead window. Their codes are discrete states and their long runs do not diagnose a frozen instrument. [All 27 channels by class and horizon](../outputs/tables/expanded_sensor_analysis.csv) · [Availability heatmaps](../outputs/figures/expanded_availability.png)

## Earlier normal versus pre-onset signals

To limit differences between wells, each exact-lead input was paired with earlier windows in the same recording. Up to ten nonoverlapping 61-point controls ended at 600, 720, …, 1,680 seconds before onset. At least three complete controls were required. Each event contributes once to the distributions. Earlier values are event-specific medians. Mean level, least-squares slope per minute, sample standard deviation, net change and maximum absolute one-second rate use native units.

For a directional score, compare each feature with every available control. Higher scores +1, lower −1 and equal 0. Average over controls, then events within well, then wells. A positive value indicates a tendency toward higher readings. Zero can reflect ties or opposing shifts. The ranges below omit one contributing well at a time. They describe sensitivity to well composition and carry no confidence-level interpretation.

| Fault class | Training findings at 300 and 60 seconds |
|---|---|
| 2 · Downhole safety-valve closure | Over 17 matched events from five wells, T-TPT slope scores were −0.620 and −0.613. Median slope changes from the earlier reference were −0.00296 and −0.00576 °C/min. Omitting each well gave scores from −0.750 to −0.525 at 300 s and −0.767 to −0.517 at 60 s. P-ANULAR was complete in all 18 events. |
| 7 · Production-choke scaling | P-MON-CKP varied in all 26 events on four wells. Median SD was 242 kPa earlier, 271 kPa at 300 s and 218 kPa at 60 s. The SD score changed sign from +0.15 to −0.25. T-JUS-CKP mean level scored −0.70 then +0.06 on three wells. Evidence of a common direction is limited. |
| 8 · Production-line hydrate | P-JUS-CKGL mean level scored −0.427 and −0.650 over ten events on five wells. At 60 s the median paired change was −10.55 kPa and omitted-well scores ranged from −0.712 to −0.562. P-ANULAR slopes tended lower at both leads, based on just five events and three wells. |

The examples show ten minutes before onset. Selection favoured full channel coverage, then a duration close to the class median. Only one class-2 recording had complete P-JUS-CKGL, so this illustration overrepresents availability. Earlier controls may already include slow deterioration. Multiple features, classes and leads were screened, and repeated events from one well share conditions. No individual shift establishes forecasting skill. [Traces](../outputs/figures/expanded_traces.png) · [Matched distributions](../outputs/figures/expanded_distributions.png) · [Directional scores](../outputs/figures/expanded_relevance.png) · [Omitted-well ranges](../outputs/tables/expanded_well_sensitivity.csv)

## Correlation and redundancy

Earlier normal levels were sampled every 60th owned normal reading, excluding the last 300 seconds before onset. Pearson and Spearman correlations required 20 shared observations and variation. Medians summarize within-recording coefficients. In the six-channel set the largest median absolute Spearman correlation was 0.459 for P-ANULAR and P-TPT across 431 recordings from 11 wells. P-MON-CKP and P-ANULAR had a median absolute correlation of 0.117. Pairwise support varies and a small median can hide strong associations in some files.

For pre-onset redundancy we also correlated changes from each event's earlier median. Among candidate pairs with at least ten matched events and three wells, the largest absolute Spearman coefficient across levels, slopes and SD changes was 0.532 for changes in P-JUS-CKGL and QGL mean at 60 seconds (33 events, nine wells). Some shared variation is plausible. QGL's incremental forecasting value needs a future comparison. [Heatmaps](../outputs/figures/expanded_correlations.png) · [Normal correlations](../outputs/tables/expanded_correlations.csv) · [Paired changes](../outputs/tables/expanded_change_correlations.csv)

## Configuration trade-offs

The four-channel set adds annulus pressure and upstream production-choke pressure to the TPT pair. Five adds downstream gas-lift choke pressure and six adds gas-lift flow. The PDG alternative adds P-PDG and T-PDG to the pair. The gas alternative adds P-ANULAR and P-JUS-CKGL. The shortlist favours channels varying across many training events and wells, with complementary measurements across fault classes. These are practical candidates rather than an exhaustive ranking.

Event and well counts are identical at the two leads. Hours are shown in 300 / 60 second order.

| Configuration | All channels required, events / wells | Normal hours | Any two complete, events / wells | Normal hours |
|---|---:|---:|---:|---:|
| Baseline | 47 / 12 | 2,018.92 / 2,048.59 | 47 / 12 | 2,018.92 / 2,048.59 |
| Four | 26 / 7 | 891.50 / 905.63 | 54 / 15 | 2,174.92 / 2,205.05 |
| Five | 23 / 5 | 842.42 / 855.55 | 55 / 15 | 2,183.55 / 2,213.75 |
| Six | 23 / 5 | 578.47 / 586.21 | 55 / 15 | 2,183.56 / 2,213.76 |
| PDG four | 42 / 10 | 741.83 / 751.83 | 53 / 14 | 2,167.81 / 2,197.88 |
| Gas four | 23 / 5 | 842.44 / 855.57 | 54 / 15 | 2,174.92 / 2,205.05 |

**Keep a common comparison.** Requiring the original pair and treating additions as optional preserves the baseline's 47 events and monitored exposure. A later evaluation can compare added features on those same origins. Report broader coverage separately. At the five-channel exact 300-second lead, 23 events had five complete sensors, nine had four, 22 had three and one had two. Only 54 had two or more varying channels. The any-two rule keeps 18 class-2, 26 class-7 and 11 class-8 events. Of the 2,183.55 monitored hours, 1,341.13 were missing at least one full channel.

**Missing-value handling.** The causal carry sensitivity allowed the last finite reading to support at most the next two seconds inside an owned normal run. It recovered zero events and added only 6–14 seconds of normal exposure per configuration at each horizon. This simulated availability only. The raw values, summaries and original processed files retain their gaps. A future pipeline can mark incomplete channel features as NaN and calculate a historical missing fraction and incomplete-window flag for each channel. A boosting estimator with native NaN routing could learn a branch for missing features at training time. Verify the chosen implementation's behaviour for unseen missing patterns before use. No learned fill, backward fill or interpolation was used.

**Missingness can identify instrumentation.** At 300 seconds, 15 of 18 class-2 windows lacked both P-MON-CKP and P-JUS-CKGL, while all 26 class-7 windows had both. The same five-channel availability pattern could act as a proxy for well or operating regime. Compare explicit indicators with native missing handling alone in a future experiment. Both can exploit missingness. QGL added only 15 seconds of exposure at each horizon under the any-two rule and no extra events. [Configuration table](../outputs/tables/sensor_configuration_comparison.csv) · [Coverage charts](../outputs/figures/expanded_coverage.png) · [Individual sensor windows](../outputs/tables/sensor_event_coverage.csv)

## Reproduction and verification

Run these in the project environment, then execute the notebook.

```powershell
python -m src.expanded_sensors
python -m src.expanded_figures
python -m src.validate_expanded_sensors
```

The checks compared all exact windows and finite counts against the original training Parquets, independently recomputed slopes, tested the two-second rule against a streaming calculation and verified a leave-one-well-out result. All continuous-channel event counts matched Phase 2. Both horizons reproduced the original Random Forest inventory's training positives, negatives, eligible events and monitored seconds. Training intervals were disjoint within each well. The notebook executed with six embedded figures. Hashes of the split manifest, original Module B model bundles, settings, fault tables and report matched the pre-analysis values.

