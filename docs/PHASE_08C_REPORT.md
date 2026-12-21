# Stage 8C | All-class fault forecasting eligibility

**Only classes 6 and 1 can add positive training examples under the fixed well split.** With a 120-second history and any two complete S5 channels, they could raise the training population from 55 to 63 distinct onsets (+14.5%), from 15 to 16 event-bearing wells and from three to five fault mechanisms. The extra events provide limited evidence about new wells. Prioritize class 6 in a future controlled comparison and treat class 1 as a small sensitivity check. The current forecasting dataset remains unchanged.

[Executed notebook](../notebooks/08C_all_class_assessment.ipynb) · [Training scenarios](../outputs/tables/potential_class_expansion.csv) · [Population comparison](../outputs/figures/stage8c_expansion.png)

## Decisions for future work

The counts below use training wells only, S5 with any two complete channels, a 120-second history and at least one valid 15-second grid origin within 300 seconds. The same training event counts hold at 60 seconds. Classes without training recordings have zero support. No validation or test sensor behaviour or predictive result informed these recommendations.

| Class | Mechanism | Training events / event wells | Recommendation and reason |
|---:|---|---:|---|
| 1 | Abrupt increase of BSW | 2 / 2 | Consider separately. Both wells already supply events. Two cases cannot establish a repeatable precursor. |
| 2 | Spurious closure of downhole safety valve | 18 / 5 | Retain. Both original gauges support all 18 training events. |
| 3 | Severe slugging | 0 / 0 | Exclude from advance warning. The sole training file starts its known labels in fault. |
| 4 | Flow instability | 0 / 0 | Exclude from advance warning. None of 239 training files has a confirmed normal lead-in. |
| 5 | Rapid productivity loss | 0 / 0 | Defer. No recordings on existing training wells. Any split extension needs separate approval. |
| 6 | Quick restriction in production choke | 6 / 2 | First expansion candidate. All six have complete TPT histories. One well becomes newly represented among training events. Check sensitivity to three closely spaced onsets. |
| 7 | Scaling in production choke | 26 / 4 | Retain. Substantial event count, concentrated on four wells. |
| 8 | Hydrate in production line | 11 / 6 | Retain. Widest training well coverage of the existing mechanisms under S5. |
| 9 | Hydrate in service line | 0 / 0 | Defer. No training cases. Any later evaluation would need well allocation and review of missing onset annotations. |

## What the real archive contains

We read timestamps, observation class and the six existing sensor channels from each original real recording. No simulated or hand-drawn file contributed. Of **1,119 recordings from 40 wells**, 594 are the class-0 normal reference from nine wells. Among 525 fault-folder files, 482 have a first nonzero known label. There are no duplicate well/onset keys. Three onsets fall in intervals owned by earlier class-4 files. That leaves **479 owned labelled onsets**, of which **107 on 31 wells** have a confirmed-normal history. All 107 begin with transient labels.

The transient and developed columns count files containing each stage. They can overlap. History is the median of the contiguous owned normal seconds immediately before a labelled onset, excluding files with no onset. The final column uses the same S5 design as above across all real wells, including unassigned wells.

| Class | Files | Wells | Distinct / owned onsets | Transient | Developed | No onset | Median history (s) | Within 300 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 3 | 4 / 4 | 4 | 4 | 0 | 43,572.5 | 4 |
| 2 | 22 | 7 | 22 / 22 | 22 | 11 | 0 | 3,545.5 | 22 |
| 3 | 32 | 2 | 32 / 32 | 0 | 32 | 0 | 0 | 0 |
| 4 | 343 | 7 | 343 / 340 | 0 | 343 | 0 | 0 | 0 |
| 5 | 11 | 3 | 11 / 11 | 11 | 7 | 0 | 7,508 | 11 |
| 6 | 6 | 2 | 6 / 6 | 6 | 6 | 0 | 4,122.5 | 6 |
| 7 | 36 | 6 | 36 / 36 | 36 | 5 | 0 | 23,270.5 | 36 |
| 8 | 14 | 9 | 14 / 14 | 14 | 12 | 0 | 50,092 | 14 |
| 9 | 57 | 15 | 14 / 14 | 14 | 3 | 43 | 14,462 | 14 |

Class 3 and 4 recordings transition directly from unknown to developed labels. We never count the initial unknown hour as normal. The 43 class-9 files with no abnormal label yield no positive event. Their fully confirmed normal spans may supply negatives under the existing target rules. None is on a training well. The exclusion table gives one primary reason per fault recording for each design and timing mode. Ownership takes priority over missing history, so class 4 contributes three ownership exclusions and 340 history exclusions.

[Recording inventory](../outputs/tables/all_class_inventory.csv) · [Class and split summary](../outputs/tables/all_class_summary.csv) · [History distributions](../outputs/figures/stage8c_history.png) · [Exclusion reasons](../outputs/tables/all_class_exclusion_reasons.csv) · [Exclusion chart](../outputs/figures/stage8c_exclusions.png)

### Overlaps and independence

Across all classes we found 912 overlapping same-well pairs. The earlier start owns the shared seconds, with filename breaking ties. The local assessment removes 3,162,615 repeated seconds from 32,872,250 raw samples. Four existing recordings would start ownership later in the all-class view. Every affected label was unknown. The original manifest is unchanged. The baseline training counts and exposure reproduce Stage 7B for every configuration.

We also merged overlapping or adjacent first abnormal spans within each well and class as a sensitivity check. The resulting 479 blocks agree with the owned event total. Distinct labels cannot prove independent physical incidents. The WELL-00004 class-6 files overlap but have distinct abnormal intervals separated by confirmed normal history. Their onsets span 75 minutes 54 seconds on the same day. Collapsing those three into one hypothetical incident would reduce the incremental count from eight to six. The official counts retain the established event rule. [Overlap ledger](../outputs/tables/all_class_overlaps.csv)

### Preserve the well split

| Existing group | Wells | Real files across all classes | Eligible S5 events | Event wells |
|---|---:|---:|---:|---:|
| Training | 18 | 701 | 63 | 16 |
| Validation | 4 | 208 | 7 | 4 |
| Test | 4 | 95 | 12 | 3 |
| Unassigned | 14 | 115 | 25 | 8 |

The unassigned well numbers are 14, 15, 16, 20 and 33–42. Their 115 files comprise 31 class 3, 21 class 4, 11 class 5 and 52 class 9. The 25 eligible events are 11 class 5 on three wells and 14 class 9 on seven wells, with two wells in common. None entered training, validation or test. The notebook lists each unassigned well separately. The remaining five class-9 files belong to a validation well and have no onset.

The original split was designed around classes 0, 2, 7 and 8. Class 6 has no holdout recording. Class 1 has two validation recordings on one well and no test recording. Thus the fixed test split cannot measure generalization to either new mechanism. Previous results on the original test wells have also been inspected. Any future reuse is supplementary.

## Timing and eligibility

We preserved the [Phase 2 ownership rule](PHASE_02_REPORT.md), [Stage 7A exact-lead comparison](PHASE_07A_REPORT.md) and [Stage 7B target and feature definitions](PHASE_07B_REPORT.md). Each input spans W elapsed seconds with W + 1 consecutive owned, explicitly normal samples at 1 Hz. At origin t, the first transient or developed onset T must satisfy 0 < T − t ≤ H with uninterrupted owned normal labels up to onset. A negative requires the entire future through t + H to be confirmed normal. Censoring, unknowns, ownership breaks and post-onset data cannot supply targets. Each negative grid origin contributes at most 15 consecutive eligible negative seconds. No future sensor reading is required.

- **Within horizon** counts an event once if any scheduled origin qualifies in the warning interval. The grid uses seconds 00, 15, 30 and 45 of each minute.
- **Exact native lead** requires the full input ending at T − H. At least W + H seconds of contiguous normal history are needed. This tests availability even when the exact timestamp is off grid.
- **Exact on grid** additionally requires T − H to be a scheduled 15-second origin. We never round onset times.

| S5 any two, all real wells | Within events | Exact native | Exact on grid | Positive origins |
|---|---:|---:|---:|---:|
| 60 s input, 60 s horizon | 107 | 107 | 6 | 428 |
| 120 s input, 60 s horizon | 107 | 107 | 6 | 428 |
| 300 s input, 60 s horizon | 107 | 107 | 6 | 428 |
| 60 s input, 300 s horizon | 107 | 107 | 6 | 2,140 |
| 120 s input, 300 s horizon | 107 | 106 | 6 | 2,137 |
| 300 s input, 300 s horizon | 107 | 104 | 6 | 2,116 |

For the longest history and horizon, two class-5 events and one class-9 event have enough history for later warnings only. All eight additional training events support both native exact leads at every history length. None falls exactly on the grid at those leads. Positive origins overlap, so their number cannot serve as an independent sample size.

[Eligibility across all designs](../outputs/tables/all_class_forecasting_eligibility.csv) · [Per-recording event audit](../outputs/tables/all_class_event_audit.csv) · [Window and horizon comparison](../outputs/figures/stage8c_windows.png)

## Sensor support

S2 contains P-TPT and T-TPT. S4 adds P-ANULAR and P-MON-CKP. S5 adds P-JUS-CKGL. S6 adds QGL. Complete requires every sensor in the set. Core retains the complete S2 pair and leaves other channels optional. Any two requires two or more complete channels across the whole history. S2 has the same eligibility under all three rules. Incomplete channel features remain missing. No filling or channel substitution occurred.

| 120 s input, within 300 s | Complete, all real | Any two, all real | Complete, training | Any two, training |
|---|---:|---:|---:|---:|
| S2 | 97 | 97 | 55 | 55 |
| S4 | 69 | 106 | 30 | 62 |
| S5 | 60 | 107 | 24 | 63 |
| S6 | 52 | 107 | 24 | 63 |

All eight additional training events have complete P-TPT and T-TPT at every requested design. Requiring all five S5 channels retains only one class-1 event and no class-6 event. P-JUS-CKGL and QGL are missing throughout all 36,023 owned pre-onset normal samples for class 6. P-MON-CKP is missing for 30,495 of them. The channel pattern could identify a well or mechanism without giving any timing information.

The [sensor table](../outputs/tables/all_class_sensor_coverage.csv) reports original full-file rows, missing readings, absent files, flat flags, owned normal quality and per-sensor event support for all six designs. Full-file counts describe raw availability and include overlapping copies. Owned normal counts exclude duplicates and stop before the first onset. A potential freeze requires 300 elapsed seconds of consecutive identical finite readings. A missing or non-normal sample resets the normal-run flag. Class-1 P-TPT had 28,844 flagged training samples out of 48,770 normal readings. Class 6 had 11,899 of 36,023. A stable level is also possible. Flat readings remain eligible. [Sensor heatmaps](../outputs/figures/stage8c_sensors.png)

## Training scenarios

The following hypothetical counts retain class 0 and the current three mechanisms. Each scenario uses the fixed S5 any-two rule and 120 seconds of history. Adding classes 3, 4, 5 or 9 individually changes no training count. The all-class training totals therefore equal adding 1 and 6 together.

| Horizon | Scenario | Events / wells | Positive origins | Negative origins | Negatives per positive | Normal hours |
|---|---|---:|---:|---:|---:|---:|
| 300 s | Current | 55 / 15 | 1,100 | 522,514 | 475.0 | 2,175.88 |
| 300 s | Add 1 | 57 / 15 | 1,140 | 525,709 | 461.1 | 2,189.20 |
| 300 s | Add 6 | 61 / 16 | 1,220 | 524,748 | 430.1 | 2,185.18 |
| 300 s | Add both | 63 / 16 | 1,260 | 527,943 | 419.0 | 2,198.49 |
| 60 s | Current | 55 / 15 | 220 | 529,762 | 2,408.0 | 2,206.08 |
| 60 s | Add 1 | 57 / 15 | 228 | 532,989 | 2,337.7 | 2,219.53 |
| 60 s | Add 6 | 61 / 16 | 244 | 532,092 | 2,180.7 | 2,215.78 |
| 60 s | Add both | 63 / 16 | 252 | 535,319 | 2,124.3 | 2,229.23 |

The original S2 complete design with 60-second history would rise from 47 to 55 events and 12 to 13 event wells. At five minutes its positive origins would rise from 940 to 1,100 and its ratio would fall from 515.8 to 445.7 negatives per positive. Neither design resolves the imbalance. WELL-00004 is already a training well. It would supply fault examples for the first time.

## Training-only signal assessment

We reused the Stage 7B feature calculator and paired comparisons. The earliest grid opportunity within each horizon gives a lead of 46–60 or 286–300 seconds. Up to five earlier controls fall 630–644, 945–959, 1,260–1,274, 1,575–1,589 and 1,890–1,904 seconds before the same onset. These confirmed normal histories do not overlap. We require at least three matched controls and a finite feature at all three history lengths. We average the signs of pre-onset minus earlier differences first by event, then by well with equal well weights. A score near zero may reflect ties or disagreement.

- **Class 1** has two paired training events. At 120 seconds of history the median P-TPT SD was 699 Pa in earlier controls, zero near the five-minute lead and 2,257 Pa near the one-minute lead. The late increase came from WELL-00002. WELL-00001 was flat in the comparison windows. This is too little replication to establish a precursor.
- **Class 6** has five paired TPT events from two wells. One short history lacked three earlier controls. At five minutes the pressure slope direction score was +0.067, −0.100 and +0.067 for histories of 60, 120 and 300 seconds. The temperature slope score ranged from −0.067 to −0.633. At one minute the 120-second pressure slope score was −0.367, with opposing movements between events. No consistent pressure change emerged across windows and wells.

[Training traces](../outputs/figures/stage8c_traces.png) show the first file by name per additional class and training well with 900 seconds of normal history. Shading illustrates native exact leads. [Paired observations](../outputs/tables/all_class_training_pairs.csv) and [feature summaries](../outputs/tables/all_class_training_signals.csv) use the 15-second grid. These are descriptive contrasts, with no model fitting, feature selection or predictive evaluation.

## Reproduction and checks

Run these commands from the repository root in the project environment.

```powershell
.\.venv\Scripts\python.exe -m src.all_class_assessment
.\.venv\Scripts\python.exe -m src.stage8c_figures
.\.venv\Scripts\python.exe -m src.validate_stage8c
```

The notebook executed with six embedded figures. Validation reconstructed the overlap pairs, checked the immutable well mapping, reproduced the original training denominators across all designs, and compared eligibility against direct native slices for all positive-history recordings. Synthetic checks covered window arithmetic, unknowns, censoring, lead boundaries and future perturbations. The original [Module B baseline](PHASE_07_08_REPORT.md), [Stage 8A](PHASE_08A_REPORT.md) and [Stage 8B](PHASE_08B_REPORT.md) remain intact. No expansion or Phase 9 work was performed.

