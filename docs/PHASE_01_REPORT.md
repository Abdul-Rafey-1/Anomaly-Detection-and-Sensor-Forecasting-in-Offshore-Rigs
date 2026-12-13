# Phase 1 findings | Petrobras 3W

**The five-minute fault-forecasting experiment has 107 candidate real events across 31 wells when the input window is one minute.** The dataset contains 525 real recordings in fault folders. Only about one in five has a labelled onset with enough immediately preceding normal history. The remaining recordings can still contribute to other questions, such as detecting an event already in progress.

## Local inventory

The scan covered every Parquet file in numbered folders 0–9 of the local 3W version 2.0.0 dataset. It read the footer and original columns of each recording separately. Folder names supply the recording-level class. Filename prefixes identify the source and real well. The scan found **40 distinct real well IDs**. A well number appearing in several folders counts once.

| Source | Recordings | Observations |
|---|---:|---:|
| Real | 1,119 | 32,872,250 |
| Simulated | 1,089 | 40,748,658 |
| Hand-drawn | 20 | 2,966,410 |
| **Total** | **2,228** | **76,587,318** |

Parquet files occupy **1,873,131,359 bytes** (1.74 GiB). The complete local dataset directory occupies 1,939,087,122 bytes including demos and documentation. The local release notes mention 42 wells. For this project the reproducible denominator is the 40 IDs observed in filenames. The difference's cause is unverified.

### Classes and real forecasting coverage

The last two columns use a five-minute horizon and a one-minute input window. They count real recordings and distinct real wells with qualifying pre-onset history. Well counts overlap between classes.

| Folder | Event | Real | Simulated | Drawn | Eligible real | Eligible wells |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Normal operation | 594 | 0 | 0 | — | — |
| 1 | Abrupt increase of BSW | 4 | 114 | 10 | 4 | 3 |
| 2 | Spurious closure of downhole safety valve | 22 | 16 | 0 | 22 | 7 |
| 3 | Severe slugging | 32 | 74 | 0 | 0 | 0 |
| 4 | Flow instability | 343 | 0 | 0 | 0 | 0 |
| 5 | Rapid productivity loss | 11 | 439 | 0 | 11 | 3 |
| 6 | Quick restriction in production choke | 6 | 215 | 0 | 6 | 2 |
| 7 | Scaling in production choke | 36 | 0 | 10 | 36 | 6 |
| 8 | Hydrate in production line | 14 | 81 | 0 | 14 | 9 |
| 9 | Hydrate in service line | 57 | 150 | 0 | 14 | 7 |

[Recording inventory](../outputs/tables/inventory.csv) · [Class and source counts](../outputs/tables/distribution.csv) · [Class chart](../outputs/figures/classes.png) · [Source chart](../outputs/figures/sources.png)

## Time, schema and labels

All 2,228 files contain the same 30 fields. The 27 sensor/valve channels are Arrow double, the nullable observation labels `class` and `state` are int16 (Parquet INT32), and `timestamp` is a nanosecond timestamp (Parquet INT64). Every consecutive timestamp pair inside every file is exactly one second apart. The scan found zero missing timestamps, duplicates, reversals or gaps. Durations span **1.45–213.42 hours**, with a median of **7.50 hours**, measured from first to last timestamp. Median real-recording duration is 5.93 hours. A regular exported grid does not establish when each field instrument took a fresh measurement. Petrobras describes interpolation in the source historian. [Schema](../outputs/tables/schema.csv) · [Duration chart](../outputs/figures/durations.png) · [3W data paper, acquisition method](https://doi.org/10.1038/s41597-026-07225-z)

- **Folder class** describes the recording. A folder-9 recording, for example, can contain normal rows or even lack a labelled event.
- **Observation class** is 0 for normal, 1–9 for developed faults, and 100 plus the fault code for a documented transient. Observed transients were 101, 102, 105, 106, 107, 108 and 109. Both the configuration and the files omit transient codes for classes 3 and 4. There are 17,305,269 explicitly normal observations.
- **Operational state** describes the well's operating condition independently of its fault label. All nine codes occur: 0 open, 1 shut-in, 2 flushing diesel, 3 flushing gas, 4 bullheading, 5 closed with diesel, 6 closed with gas, 7 restart and 8 depressurization. Open is most frequent at 69,660,362 rows. Missing means unknown. [3W data paper, Table 5](https://doi.org/10.1038/s41597-026-07225-z)
- **Unknown labels** matter for forecasting. In every real file, the first 3,600 observations have both labels missing. The remaining labels are present. This accounts for all 4,028,400 missing values in each label field. Counting this leading hour as normal would create false training examples.

[Label counts by folder and source](../outputs/tables/labels.csv) · [Real normal and fault traces with annotated stages](../outputs/figures/examples_and_stages.png)

## Sensor availability and flat readings

The sensor dictionary records every channel's description and documented unit or permitted states from the local INI. Pressure uses Pa, temperature uses degrees Celsius, flow uses m³/s and choke opening uses percent. The nine discrete valve channels have documented codes 0, 0.5 and 1. They are excluded from continuous flatline screening.

| Sensor | Missing observations, all sources | Files entirely missing | Files constant on observed values | Files with a flat run ≥5 min |
|---|---:|---:|---:|---:|
| P-TPT | 7.03% | 159 | 38 | 774 |
| P-MON-CKP | 9.24% | 397 | 0 | 682 |
| P-PDG | 10.34% | 292 | 652 | 955 |
| T-TPT | 13.40% | 299 | 20 | 829 |

Four channels have **zero readings across the entire dataset**: P-JUS-BS, P-MON-SDV-P, PT-P and QBS. P-MON-CKGL appears in only two files. Missing percentages count rows, so long recordings contribute more. An entirely missing file has no observed value for the channel. A constant file has two or more observed values, all equal. The five-minute flag requires exact equality throughout a consecutive timestamp run lasting at least 300 seconds. A stable process or fixed control setting can legitimately produce a flat trace. The two flags overlap and neither diagnoses sensor failure.

[All sensor descriptions, units and counts](../outputs/tables/sensors.csv) · [Coverage by class and source](../outputs/tables/sensor_by_group.csv) · [Missingness chart](../outputs/figures/availability.png) · [Flatline chart](../outputs/figures/flatlines.png)

## Pre-onset forecasting feasibility

For each fault-folder file, the onset is the **first explicitly abnormal observation**, including a transient. The inventory records its zero-based row, timestamp and label. Starting immediately before onset, count backwards while labels equal 0 and consecutive timestamps are one nominal step apart. Unknown labels and recording boundaries end the run. The history duration is the elapsed time from the first qualifying normal timestamp to onset. If the first abnormal observation follows an unknown label directly, the available history is zero.

To predict an onset at time *t* with horizon *H* and input duration *W*, the historical window spans *t − H − W* through *t − H*. Both endpoints must be available. Eligibility therefore requires at least *H + W* seconds of contiguous normal history. At 1 Hz a 60-second elapsed window includes 61 timestamps when both endpoints are kept. Each recording counts at most once.

Of 1,634 fault-folder recordings, 1,591 have a labelled onset. Of those, 449 have zero consecutive normal history. All 106 class-3 and all 343 class-4 recordings fall in this category. A separate 43 real class-9 files have only normal and unknown observation labels. Their onset is unavailable and they remain in the feasibility denominator. Of the 39 real wells represented in fault folders, 31 have an eligible real recording.

| Horizon | Input window | Eligible real / 525 | Simulated / 1,089 | Drawn / 20 | Total / 1,634 | Eligible real wells |
|---:|---:|---:|---:|---:|---:|---:|
| 1 min | 30 s | 107 | 1,015 | 20 | 1,142 | 31 |
| 1 min | 1 min | 107 | 1,015 | 20 | 1,142 | 31 |
| 1 min | 5 min | 107 | 1,015 | 20 | 1,142 | 31 |
| 5 min | 30 s | 107 | 1,015 | 20 | 1,142 | 31 |
| 5 min | 1 min | 107 | 1,015 | 20 | 1,142 | 31 |
| 5 min | 5 min | 104 | 576 | 20 | 700 | 31 |
| 10 min | 30 s | 104 | 576 | 20 | 700 | 31 |
| 10 min | 1 min | 104 | 576 | 20 | 700 | 31 |
| 10 min | 5 min | 104 | 576 | 20 | 700 | 31 |

The 439 simulated class-5 files account for the drop in simulated eligibility when switching from a five-minute to a ten-minute horizon with a one-minute input. Eligibility measures timestamp and label support. It does not establish sensor coverage inside the input window, useful predictive signal, independent events or achievable lead time.

[All nine combinations by class, source, class × source and individual real well](../outputs/tables/feasibility.csv) · [Real pre-onset history by fault class](../outputs/figures/history.png)

## Recommendations awaiting approval

1. **Classes.** Start Module B with classes 2 and 7. Together they provide 58 eligible real recordings at five minutes. Consider class 8 for a third event type: its 14 real positives span nine wells. Class 9 needs case review because 43 of 57 real files lack a labelled onset. Classes 1, 5 and 6 have few real wells per class. Classes 3 and 4 can support Module C detection of developed faults, but this extract cannot test advance warning for them. For Module A, start with a varying, sufficiently observed channel in a labelled normal interval.
2. **Sensors.** Try T-TPT and P-TPT for real class 2: their missing-row rates are 0.83% and 5.67%. For classes 7 and 8, P-MON-CKP varies in every real file and is over 99.9% observed in both groups. In class 2 it is entirely absent in 15 of 22 real files. Treat P-PDG cautiously: of 36 real class-7 files, it is absent in five and constant in the other 31. Check availability within the actual input windows and retained wells before choosing a shared sensor set.
3. **Sources.** Establish a real-only training baseline and evaluate on separate real wells. As a later comparison, add simulated class-2 or class-8 training recordings and measure the change on the same real validation wells. There are no simulated class-7 files. Keep hand-drawn recordings separately identified for illustration or sensitivity analysis. Source-specific missingness and synthetic class counts could otherwise dominate the result.
4. **Horizons and grid.** Start with one- and five-minute horizons and a one-minute input. Both preserve all 107 qualifying real events. Ten minutes is a secondary experiment with 104 real events, subject to sensor coverage and well-level split sizes. Retain the native one-second baseline. Try five-second trailing bins only after approval, and compare with native data for short transients. A 30-second window contains only three ten-second bins, which limits features that need several readings.
5. **Preprocessing and leakage.** Check overlapping real timestamps within each well before splitting. Assign whole wells to train/validation/test before extracting windows. Choose sufficient class coverage in each split. Exclude unknown labels from targets and from confirmed normal history. Keep class, state annotations, folder names, source and well identifiers out of the sensor predictor matrix. Audit channel availability, flat runs and operational state within each class and window. Fit any preprocessing on training data only, preserve missingness flags and avoid filling across files, future times or fault boundaries. Derive future targets separately from historical features.

## Verification and scope

The validator reconciled the unique file list, row totals, label totals, per-sensor denominators and all nine class/source feasibility aggregations. It independently read timestamp and class from every fault recording, checked first abnormal rows, and reconstructed eligibility for the longest combined window. Seven figures were checked as readable PNGs. The notebook executed using the project environment. The original inputs were opened read-only. No cleaning, resampling, statistical tests or model fitting were performed.

