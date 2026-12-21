# Stage 8F-A | Is longer pre-fault history available?

**The main design retains 55 of 58 development events on 20 wells.** Use a one-minute prediction stride as the planning assumption. The longer secondary design retains 53 events on 19 wells at that stride. Only 53 main and 48 secondary events have the full requested lead available at native resolution. Actual grid alignment is much rarer. These are opportunities to issue warnings. No forecasting ability has been demonstrated.

The largest limitation is earlier well-specific history. Reserving 24 hours of eligible normal exposure per well leaves only 27 main events across six wells, excluding all of classes 6 and 9. A 10-minute input is worth considering as a separate sensitivity experiment for short histories. No alternate input dataset or model was created.

[Executed notebook](../notebooks/08FA_eligibility_assessment.ipynb) · [Configuration](../experiments/stage_8f/config.yaml) · [Reproducibility manifest](../experiments/stage_8f/reproducibility_manifest.json)

## 1. Development population and history

The [Stage 8D split manifest](../outputs/tables/stage8d_split_manifest.csv) lists 70 events in classes 6, 7, 8 and 9 across all splits. The pooled development population has **53 former training and five former validation events**. The other 12 belong to the sealed group. We used administrative split metadata to exclude all six reserved wells before opening any source recording. No test sensor data, test matrices or test predictions were read.

Of the original 23 training and five validation wells, 19 and four respectively have in-scope recordings. Wells 09, 10, 11, 12 and 13 remain in the development roster with zero in-scope files. There are 511 class-0 files and 58 real fault files. Twenty-one wells contribute distinct events. Original split and recording ownership remain intact. Combining development groups removes the old validation group's status as an independent check for this experiment.

The first known nonzero class is onset. All 58 are transients, with codes 106–109. Confirmed-normal history counts consecutive owned one-second observations immediately before this timestamp. A missing label, earlier ownership or a recording boundary ends a run. We verified every event also had a valid S5 opportunity at the previous 120-second history and 300-second horizon on the 15-second grid.

| Class | Mechanism | Previous events / wells | Min | Q1 | Median | Q3 | Max |
|---|---|---:|---:|---:|---:|---:|---:|
| 6 | Quick restriction in production choke | 6 / 2 | 22.1 | 30.6 | 68.7 | 146.7 | 250.3 |
| 7 | Scaling in production choke | 28 / 5 | 31.4 | 107.0 | 286.5 | 528.4 | 1,139.4 |
| 8 | Hydrate in production line | 13 / 8 | 358.3 | 602.7 | 852.0 | 1,429.3 | 3,905.1 |
| 9 | Hydrate in service line | 11 / 6 | 9.2 | 88.2 | 235.2 | 292.8 | 301.5 |
| All | History in minutes | 58 / 21 | 9.2 | 106.7 | 294.3 | 590.6 | 3,905.1 |

Quartiles use linear interpolation. Distinct well/onset keys do not guarantee independent physical episodes. Three class-6 events occurred on WELL-00004 within 76 minutes. Class 7 has 19 events on WELL-00024. The term gradual describes the research question. In particular, a quick restriction may have little precursor time despite plentiful recorded history.

[History distributions](../outputs/figures/stage_8f/history.png) · [Exact quantiles](../outputs/tables/stage_8f/history_distribution.csv) · [Well roster](../outputs/tables/stage_8f/development_wells.csv) · [Development files and hashes](../outputs/tables/stage_8f/development_inputs.csv)

### Previous evidence for excluded classes

These observations come from earlier reports. No excluded recordings were reopened.

- **Class 1.** [Stage 8C](PHASE_08C_REPORT.md) found a late increase in pressure variability on one of two training wells and a flat comparison on the other. The [Stage 8D](PHASE_08D_REPORT.md) grouped forest warned on one of two events at one minute. Replication is weak.
- **Class 2.** [Stage 7B](PHASE_07B_REPORT.md) found lower 60-second temperature slopes near the five-minute lead. The direction was less stable with longer histories. Seven of 18 grouped five-minute warnings in this class included six on a single well in Stage 8D. Transfer remains uncertain.
- **Class 5.** All six Stage 8D training events came from one well. Neither S5 research forest warned on them in grouped evaluation. A two-sensor comparison forest warned on one validation event 263 seconds before onset at its grouped cutoff. This provides little evidence for 15–30 minute prediction.
- Classes 3 and 4 still have no confirmed-normal lead-in before their first known abnormal observation. Unknown labels cannot be repurposed as normal history.

## 2. Window and timing rules

The S5 channels are P-TPT, T-TPT, P-ANULAR, P-MON-CKP and P-JUS-CKGL. No sensor was added or selected by outcome. We preserved Stage 8D ownership even where an earlier overlapping file is now excluded.

1. The clock is the original 1 Hz recording clock. We verified consecutive timestamps. Each right-closed minute ending at t contains the 60 samples from t − 59 s through t. Only fully owned, known normal bins enter the minute cache. For each channel, one nonfinite reading invalidates its mean. The missing fraction is the count of nonfinite readings divided by 60. The cache stores this fraction, a completeness indicator and a missing mean when incomplete. No filling is performed.
2. A W-minute input uses W non-overlapping bins in (t − W, t]. The left boundary at t − W must also be owned and labelled normal to retain the earlier elapsed-duration convention. It contributes no extra sensor reading. At least two of the same five sensors must be finite across **every second** of those W bins. The complete-case comparison requires all five.
3. For onset T, an origin is positive if 0 < T − t ≤ H and all intervening labels remain confirmed normal. A negative requires a confirmed normal future through t + H. Unknown or censored futures cannot supply negatives. No post-onset origin is used. Negative monitoring time counts up to one stride per eligible origin, truncated at the first native second losing input or negative-target eligibility. One origin can thus represent less than one stride.
4. **Exact native support** asks whether an input ending at T − H could be formed, with bins shifted to that second for the availability calculation only. It requires at least W + H minutes of normal history. **Exact scheduled support** additionally requires T − H to land on the fixed grid. **Within-horizon support** requires at least one eligible scheduled opportunity, even if later. Grids use second 00 every minute or every fifth minute. No onset or label is rounded.

The 170,135 complete normal minute bins and main eligibility metadata are stored separately in `data/interim/stage_8f/`. The [example traces](../outputs/figures/stage_8f/readings.png) show native pressure and means at their actual right endpoints. The plotted selection is the first eligible file by name per class with a complete, varying 30-minute trace in S5 order. Averaging can attenuate short movements. Later pre-onset readings shown for context would have been unavailable at the earlier lead.

## 3. Eligibility and exclusions

At one-minute scheduling the duration-qualified and exact-native any-two counts coincide. Only the class-7 onset on WELL-00023 at 2018-08-27 07:11:00 aligns with an exact lead on the minute grid. No onset aligns at a five-minute tick for either horizon.

| Class | Previous | ≥45 min / exact 15 min | Main within / wells | Main lost | ≥90 min / exact 30 min | Secondary within / wells | Secondary lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 6 | 3 | 4 / 2 | 2 (33.3%) | 3 | 3 / 1 | 3 (50.0%) |
| 7 | 28 | 27 | 28 / 5 | 0 | 24 | 27 / 5 | 1 (3.6%) |
| 8 | 13 | 13 | 13 / 8 | 0 | 13 | 13 / 8 | 0 |
| 9 | 11 | 10 | 10 / 5 | 1 (9.1%) | 8 | 10 / 5 | 1 (9.1%) |
| Total | 58 | 53 | 55 / 20 | 3 (5.2%) | 48 | 53 / 19 | 5 (8.6%) |

The main losses were two class-6 histories of 1,326 and 1,573 seconds and one class-9 history of 553 seconds. Two retained events lack the exact 15-minute lead. Their earliest minute-grid opportunities were 778 seconds before a class-6 onset and **only 55 seconds** before a class-7 onset. The secondary history also excludes the 2,629-second class-6 file and 1,881-second class-7 file. A class-9 file on WELL-00020 has 3,642 seconds of history, leaving a single 42-second lead under the secondary minute grid. The five-minute grid loses this event and well.

[Class coverage figure](../outputs/figures/stage_8f/coverage.png) · [Exclusion figure](../outputs/figures/stage_8f/exclusions.png) · [Per-event ledger](../outputs/tables/stage_8f/event_eligibility_audit.csv) · [Exclusion counts](../outputs/tables/stage_8f/exclusion_reasons.csv)

### S5 coverage and missingness

Any two channels retained every label-supported minute-grid event in both configurations. All five complete would retain **33 events on 10 wells** for the main design and 32 on 10 for the secondary. The table counts main events with at least one complete scheduled positive input for the named channel. Individual sensor support can come from different origins. Joint coverage was checked on the same origin.

| Class | P-TPT | T-TPT | P-ANULAR | P-MON-CKP | P-JUS-CKGL | All five | Any two |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 4 | 4 | 4 | 1 | 0 | 0 | 4 |
| 7 | 24 | 27 | 23 | 28 | 28 | 23 | 28 |
| 8 | 10 | 9 | 6 | 13 | 12 | 2 | 13 |
| 9 | 10 | 10 | 8 | 10 | 10 | 8 | 10 |

Among all label-supported main origins in class 8, 57.2% had complete P-TPT and 54.5% complete T-TPT. In class 6 P-JUS-CKGL was absent throughout the eligible histories. The [sensor table](../outputs/tables/stage_8f/sensor_completeness.csv) reports full-input and positive-input coverage plus nonfinite sample counts before applying the two-channel rule. Missing fractions weight overlapping inputs repeatedly. They describe forecasting opportunities, not distinct source rows. [Heatmaps](../outputs/figures/stage_8f/sensors.png)

### Shorter history sensitivity

Class 6 loses exactly one third of scheduled opportunities at the event level and half its native exact leads. We screened the requested alternatives for this class only. With the 15-minute horizon and a one-minute schedule, histories of 10, 15 and 20 minutes each recover all six events on two wells. They support five, four and four exact native leads and 88, 79 and 69 positive origins respectively. The five-minute schedule also retains all six for each alternative. None of these exact class-6 leads aligns with either scheduled grid.

**Proposal requiring approval.** Compare a shared 10-minute history with the 30-minute main design. It recovers the most full native leads in this screen. It also provides fewer observations for any later local estimation. A deployable choice cannot depend on knowing the upcoming class. No shorter-window dataset was generated. [Counts only](../outputs/tables/stage_8f/shorter_history_screen.csv)

## 4. Stride and monitoring exposure

| History / horizon | Stride | Events / wells | Positive / negative origins | Negatives per positive | Normal h | Adjacent input overlap | Median earliest lead |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30 / 15 min | 1 min | 55 / 20 | 809 / 145,053 | 179.3 | 2,411.03 | 96.7% | 14 min 31 s |
| 30 / 15 min | 5 min | 55 / 20 | 162 / 29,102 | 179.6 | 2,396.06 | 83.3% | 11 min 59 s |
| 60 / 30 min | 1 min | 53 / 19 | 1,468 / 119,730 | 81.6 | 1,989.02 | 98.3% | 29 min 30 s |
| 60 / 30 min | 5 min | 52 / 18 | 295 / 24,036 | 81.5 | 1,974.17 | 91.7% | 26 min 48 s |

The main one-minute schedule has 145,862 total evaluations versus 29,264 at five minutes. This is a workload proxy, not a measured training runtime. The one-minute stride gains 152 seconds in median earliest opportunity, preserves the secondary event and allows finer alarm timing. Use it as the proposed schedule. One-minute spacing still shares 29 of 30 adjacent input bins. The 809 positive origins represent 55 events, with dependence within wells.

Class 0 contributes 1,987.97 of the 2,411.03 main normal hours. The remaining 423.06 hours come from the included fault files before their warning intervals. WELL-00002 alone supplies 858.62 hours. The [full class table](../outputs/tables/stage_8f/eligibility_by_class.csv) includes origin counts, imbalance, exposure and complete-case alternatives by class and stride. [Stride comparison](../outputs/tables/stage_8f/stride_comparison.csv) · [Stride figure](../outputs/figures/stage_8f/stride.png) · [Well and class exposure](../outputs/tables/stage_8f/monitoring_by_well.csv)

## 5. Earlier history and calibration feasibility

These are separate duration screens for the main configuration. We estimated no normalization constants, parameters or thresholds. At the first eligible minute-grid warning opportunity the median event had 254 prior continuous local minutes, 1,419 earlier minutes by well and 22.32 hours of mature earlier negative exposure. These quantities use different completeness criteria.

- **Local initialization** requires two of the evaluated channels to be continuously complete in the same recording for the requested extra minutes immediately before the input. No transition between recordings can supply local Holt or ARIMA state.
- **Per-well normalization** allows earlier complete owned normal minutes accumulated separately per channel in the same well. At least two complete input channels must each meet the duration. This is an optimistic marginal-availability screen. Earlier observations may span different dates or regimes. Flat readings could yield unusable scales.
- In both screens a bin ending at t − W may precede the input, whose first reading is t − W + 1 second. At least one later eligible origin suffices for event retention. The CSV separately records whether the earliest opportunity survives.

| Additional history | Local events / wells | Earlier per-well events / wells |
|---:|---:|---:|
| 15 min | 53 / 19 | 55 / 20 |
| 30 min | 53 / 19 | 55 / 20 |
| 60 min | 48 / 18 | 53 / 19 |
| 120 min | 37 / 18 | 52 / 19 |
| 240 min | 32 / 16 | 52 / 19 |

**Threshold calibration** counts only earlier eligible negative exposure on the same well. For each normal origin c credited with s seconds, the final credited second's outcome must be confirmed by c + s − 1 + H ≤ t − W. Thus every calibration input and its outcome precede the evaluated input. A future implementation would reserve the first qualifying block and freeze calibration before evaluating later windows. We allow summing disjoint intervals within one well, never bridging sensor histories across files. No simultaneous normalization and calibration policy was selected.

| Prior normal hours required | Surviving events / wells | Events lost from 55 | Remaining main normal hours |
|---:|---:|---:|---:|
| 1 | 52 / 19 | 3 | 2,375.54 |
| 4 | 47 / 17 | 8 | 2,317.78 |
| 8 | 39 / 14 | 16 | 2,248.31 |
| 24 | 27 / 6 | 28 | 2,085.49 |
| 48 | 13 / 5 | 42 | 1,893.87 |
| 100 | 4 / 3 | 51 | 1,555.75 |

Both strides retain the same event and well counts for these calibration durations. The remaining hours shown use a one-minute stride. Twenty-four hours preserves 21 class-7 and six class-8 events only. Large pooled exposure masks scarce history on many event-bearing wells.

At 0.25 false episodes per hour, four hours corresponds to just one expected episode at the budget and 24 hours to six. At a 1% flag rate, four hours of uninterrupted monitoring corresponds to about 2.4 flagged minute origins or 0.48 five-minute origins. Heavy overlap further limits effective sample size. Even 100 hours, corresponding to 25 episodes at the budget, leaves only four events on three wells. The archive does not support precise separate per-well budget estimates across all four mechanisms. Duration alone cannot establish stationarity, transferable thresholds or a suitable local fitting length.

[Duration screens](../outputs/tables/stage_8f/calibration_feasibility.csv) · [Per-event history](../outputs/tables/stage_8f/prior_history_by_event.csv) · [Well exposure](../outputs/tables/stage_8f/well_exposure.csv) · [Feasibility figure](../outputs/figures/stage_8f/calibration.png)

## 6. Reproduction and verification

The separate [experiment directory](../experiments/stage_8f/) contains the configuration, data guard, resampling and audit code. Seed 42 controls only deterministic visual jitter. The original allocation was inherited. The manifest records Python and library versions and SHA-256 hashes of source code, settings, tables, figures, notebook, report and Stage 8F caches. The file inventory records SHA-256 for each of the 569 development inputs. Earlier content fingerprints exclude the updated status and this experiment. Earlier data and Parquet files were checked using file size and modification time only, without opening reserved sensor files.

From the repository root in the project environment, run the following commands. The notebook also supports a full rebuild. Run the final manifest command after saving the notebook. The preservation snapshot is specific to this workspace.

```powershell
.\.venv\Scripts\python.exe -m experiments.stage_8f.inputs
.\.venv\Scripts\python.exe -m experiments.stage_8f.eligibility
.\.venv\Scripts\python.exe -m experiments.stage_8f.feasibility
.\.venv\Scripts\python.exe -m experiments.stage_8f.figures
.\.venv\Scripts\python.exe -m experiments.stage_8f.verify
.\.venv\Scripts\python.exe -m experiments.stage_8f.manifest
```

The notebook executed with seven embedded figures. Checks covered synthetic missing and infinite readings, exact bin boundaries, unknown labels, truncated replay and future perturbations. Direct native slices reproduced the 232 event/design/stride combinations. Independent minute-based checks recovered negative counts and the main negative keys. The tests verified unique ownership, rejection of every reserved key before file access, and non-overlapping earlier history at each first eligible main opportunity.

**Checkpoint.** No normalization, forecasting features, statistical baseline, Holt, ARIMA, classifier, threshold fitting or test scoring was implemented. Stage 8E and Phase 9 remain untouched. Any further experiment requires explicit approval.

