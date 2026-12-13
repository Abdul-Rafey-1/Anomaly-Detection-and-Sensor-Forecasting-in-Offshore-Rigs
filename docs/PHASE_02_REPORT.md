# Phase 2 | Real-well preprocessing and splitting

**Use P-TPT and T-TPT together for the binary Random Forest baseline. Keep native one-second samples.** Of 72 real fault recordings in approved classes 2, 7 and 8, 62 events from 17 wells have complete shared-sensor windows at each approved horizon. The same 62 qualify at both horizons. All 666 recordings in classes 0, 2, 7 and 8 remain available individually for sensor forecasting and anomaly detection.

## Split and overlap

We filtered the existing Phase 1 inventory to the approved real recordings. With seed 42, we compared 8,000 well permutations with fixed split sizes, penalizing missing folder classes and then minimizing deviations from target class proportions. No sensor values, window completeness or model performance entered the split. The resulting well proportions are 69.2%, 15.4% and 15.4%. Differences in event counts reflect wells contributing different numbers of recordings.

| Split | Wells | Files by folder 0 / 2 / 7 / 8 | Label-feasible events | Complete events 2 / 7 / 8 | Wells with complete events | Confirmed normal hours | Normal hours with both sensors |
|---|---:|---|---:|---|---:|---:|---:|
| Train | 18 | 398 / 18 / 26 / 11 | 55 | 18 / 22 / 7 | 12 | 2,230.18 | 2,064.04 |
| Validation | 4 | 113 / 1 / 2 / 2 | 5 | 0 / 2 / 2 | 3 | 587.16 | 585.52 |
| Test | 4 | 83 / 3 / 8 / 1 | 12 | 3 / 8 / 0 | 2 | 544.87 | 251.84 |

Exposure counts assign one second to each owned native sample. All three fault folders occur in each split. After the shared-sensor requirement, **class 2 has no usable validation positive, and class 8 has no usable test positive**. Report binary results with these denominators. These holdouts cannot support class-specific claims for those cells. Keep the split fixed. A future well-grouped sensitivity analysis would need separate approval.

Within the 26 selected wells, 552 pairs of recordings intersect in 9 wells. Of those pairs, 551 are normal/normal and one is class 7/class 7. The class-7 pair has distinct labelled onsets. No two candidate recordings share a well and exact onset timestamp. The 25,109,164 native rows cover **23,199,754 distinct well-seconds**. The earlier-starting recording owns each intersection, with filename breaking start-time ties. All rows remain available and the later copy carries `evaluation_owner=False`. This removes 1,909,410 repeat seconds from exposure accounting. The manifest supplies each ownership boundary and exact onset. The interval table supplies the actual overlapping pairs.

For later evaluation, use owned samples and count an onset once by well and onset timestamp. Reject windows crossing a recording or ownership boundary. Require known labels through the target horizon when constructing negative examples. Keep the event count and unique exposure separate from sliding-window counts. An exact timestamp match is an auditable event key, not proof that all labelled episodes have independent physical causes.

[Split manifest](../outputs/tables/split_manifest.csv) · [Overlapping intervals](../outputs/tables/recording_overlaps.csv) · [Split and class totals](../outputs/tables/preprocessing_summary.csv)

## Sensor selection

All 18 continuous channels were assessed for finite samples, whole-window completeness, variability and well coverage. Confirmed normal means an owned observation explicitly labelled 0. A positive input spans the 61 timestamps from onset minus horizon minus 60 seconds through onset minus horizon, inclusive. The two candidate horizons are 300 and 60 seconds. A sensor window is complete when all 61 measurements are finite. In confirmed normal periods, rolling counts also require 61 consecutive normal and owned samples.

We compared every one of the 153 two-channel combinations on training wells. We preferred pairs with more complete primary windows in which both channels varied. Ties favored more complete events, then more event wells and normal coverage. P-TPT + T-TPT tied P-ANULAR + T-TPT at 35 complete, jointly varying training events, but retained 47 complete windows versus 41. Variability was a channel-selection criterion. A complete constant window remains eligible for the model. The shared pair is the same for every fault class.

| Training input at five-minute horizon | Complete events / 55 | Event wells | Confirmed normal windows with complete input |
|---|---:|---:|---:|
| T-TPT | 50 | 13 | 7,555,668 |
| P-TPT | 48 | 13 | 7,429,313 |
| P-MON-CKP | 40 | 12 | 4,322,291 |
| **P-TPT + T-TPT** | **47** | **12** | **7,403,409** |
| P-TPT + T-TPT + P-MON-CKP | 32 | 9 | 3,727,183 |

The pair retains pressure and temperature while losing three training events relative to temperature alone. Requiring P-MON-CKP would cost another 15 events. Training P-PDG was complete in 46 event windows but varied in only 20. Four channels had no readings in Phase 1 and no eligible training windows. Overlapping normal windows are coverage counts and must not be interpreted as independent examples.

[Individual sensor results](../outputs/tables/sensor_window_coverage.csv) · [All training pairs](../outputs/tables/training_sensor_combinations.csv) · [Candidate sets by split and horizon](../outputs/tables/candidate_set_coverage.csv) · [Normal coverage by set](../outputs/tables/normal_set_coverage.csv)

## Native preprocessing and module access

- Each selected source file has a corresponding Parquet under `data/processed/<class>/<original filename>`. Files preserve native timestamps, instance ID, well, source, folder class and original nullable class/state. Exact onsets are stored separately in the manifest. These annotations and identifiers are metadata. The binary model's only sensor inputs are P-TPT and T-TPT.
- P-MON-CKP is available separately for Modules A/C. If a file lacks standard-channel support in labelled or normal intervals, its other measured continuous channels are retained for those modules. This recovered P-JUS-CKGL for 57 normal recordings. All 666 files have at least one observed reading in an owned, explicitly normal period. That is a minimum availability check. Later Module A experiments still require a sufficiently long, varying segment for the chosen sensor.
- The three standard channels contained zero infinite values. Nonfinite input is represented as missing. In training, there were **zero internal gaps of one or two seconds** in any standard channel. P-TPT, T-TPT and P-MON-CKP had 27, 28 and 27 longer internal gaps, respectively. They were wholly absent in 7, 5 and 224 training files. We left missing values in place. This preserves spikes and long outages and avoids using future values to decide how to fill a gap.
- A per-sensor flat flag first becomes true after 300 elapsed seconds of identical consecutive finite levels. A missing or changed reading resets it. It never backfills the flag to the start of a run and does not alter the signal. There are 7,798,384 flagged sensor-samples across the three standard channels, including overlapping source rows. A flat flag alone does not diagnose a failed sensor.
- No scalers, imputers, forecasting features, supervised targets or models were fitted or generated. Future Module B negative examples require explicit normal labels, complete inputs and an observable future target inside the same owned recording.

[Training gap counts](../outputs/tables/training_gaps.csv) · [Original and processed flat-run example](../outputs/figures/phase2_flat_flag.png)

## One-second versus five-second sampling

The training comparison used five-sample trailing means at each full bin's right endpoint, anchored within each recording. Each mean required five finite readings. We compared those means with the native signal at the same endpoint within 60 seconds either side of the first labelled abnormal onset. Labels were never averaged.

Across 55 training events, **47 exact onsets fell between bin endpoints**, with a delay of up to four seconds to the next endpoint. The shortest first abnormal stage lasted 937 seconds, so none of these labelled stages would disappear solely because of its duration. Local sensor changes can still be smoothed. Of 86 sensor/event comparisons with finite values and a nonzero local range, 52 had a maximum endpoint difference exceeding 10% of that range. The median maximum difference was 14.5%, and the largest was 40%. A large relative difference can occur in a small absolute range. This measures smoothing, not model accuracy.

Retaining native sampling preserves the original changes, exact label transitions and the 61-point input convention. The comparison figure shows the largest relative difference available for each training fault class to illustrate what aggregation can remove. The tabulated results include all evaluable training comparisons.

[Sampling comparison](../outputs/tables/sampling_comparison.csv) · [Exact training onset alignment](../outputs/tables/training_onset_alignment.csv) · [Before-and-after traces](../outputs/figures/phase2_sampling.png)

## Reproduce and verify

From the repository root, run the following in the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.validate_preprocessing
```

The validator reads each processed file, checks native row counts, unique event keys, whole-well splits, disjoint owned intervals and agreement between the selected-set coverage and manifest. It compares raw and processed values, labels and timestamps in each split/class, checks an auxiliary-channel recording, and tests missing gaps, causal flat flags and right-aligned aggregation on small controlled signals. [Phase 2 notebook](../notebooks/02_data_preprocessing.ipynb)

