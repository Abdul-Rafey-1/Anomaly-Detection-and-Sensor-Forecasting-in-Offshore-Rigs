# Stage 8F-B | Normalization and long-context features

**Use a trailing 30-minute reference as the main research comparison.** It reduced differences between wells for every S5 channel and preserved 53 events on 19 wells. Keep fixed and raw versions as controls. A moving reference can remove a gradual change. Nothing in this assessment establishes forecasting skill.

[Notebook](../notebooks/08FB_normalization_features.ipynb) · [Settings](../experiments/stage_8f/config.yaml) · [Manifest](../experiments/stage_8f/reproducibility_manifest.json) · [Reference code](../src/stage8f/normalization.py) · [Feature code](../src/stage8f/temporal_features.py)

## Population and timing

We reused the owned [8F-A](PHASE_08FA_REPORT.md) minute bins and main eligibility ledger. The Stage 8D roster has 23 training and five validation wells in development. Twenty-three have real in-scope files, 22 supply eligible inputs and 20 supply eligible events before normalization. The six reserved wells stayed sealed. Earlier inspection of some original test wells still limits future claims. Pooling development removes independent validation status.

Use class 0 and pre-onset history in classes 6, 7, 8 and 9. We took the recommended one-minute stride as the schedule. Each input ending at t has 30 right-closed bins in (t − 30 min, t]. A bin needs 60 finite one-second readings per channel. The left boundary must also be owned and labelled normal. Any two of the same S5 channels must cover the entire input. A positive requires a first abnormal or transient onset in (t, t + 900 s] with uninterrupted normal history until onset. A negative requires a complete normal future. Unknown labels, gaps, duplicate ownership and censored outcomes cannot contribute. Only input timestamps and sensor measurements enter feature calculations.

## Reference choice and isolation

[8F-A's duration screen](../outputs/tables/stage_8f/calibration_feasibility.csv) found that 15 and 30 earlier local minutes each preserved up to 53 events, while 60 minutes preserved 48. We chose 30 to double the observations available at the shorter duration without losing additional events in that screen. Thirty correlated minutes can still yield a poor scale estimate.

- **Fixed per well and channel.** Use the earliest block of 30 consecutive complete verified minutes within one recording, determined chronologically. Freeze that block even when flat. The reference may carry into later recordings of the same well. No window spans recordings. The first possible use is when the block ends at or before t − 30 min. Each channel commissions independently. Later availability cannot unlock it for earlier origins.
- **Trailing within a recording.** Use exactly (t − 60 min, t − 30 min]. Move one minute at a time. A break or incomplete bin forces a new 30-minute reference for that channel, in addition to the complete input. A new file starts without local state. The same mean and sample SD apply to all 30 values in one input. A local level change therefore remains visible within that input even when the reference tracks long-term drift.
- **Missing or flat.** Require 30 of 30 complete reference bins. Standardize by (x − mean) / sample SD with divisor 29 for the variance. If SD ≤ 10⁻⁸ × max(1, |mean|), leave that channel unavailable. This is a numerical safeguard. It cannot guarantee a physically adequate scale. Of 95 [commissioning blocks](../outputs/tables/stage_8f/commissioning_blocks.csv), 12 failed the SD check and 17 had zero median absolute deviation. A blanket MAD replacement would encounter more zero denominators. No clipping, filling, future interpolation or substitution was applied. Flat inputs with a valid reference have zero slope and SD. Correlation is missing for a near-flat pair member using the same tolerance on raw input SD.
- **Prospective assumption.** For a new well, an independent process must verify normal commissioning from the beginning of monitoring. Take the first qualifying consecutive block without looking up a future onset or choosing a quiet period in retrospect. Here, the archived owned normal bins stand in for external verification. The offline cohort is restricted by labels. The reference and feature functions consume no truth labels or onset times. Trailing updates use only the clock and complete observations. During actual service they could incorporate unrecognized deterioration. The archive cannot validate independent clearance or ongoing normality.
- **Calibration still unresolved.** No calibration observations were designated and no thresholds were learned. A later protocol must close commissioning before a disjoint calibration period, keep its rows out of evaluated inputs and reference updates and allow its last credited outcome to mature. For a negative origin c covering s seconds, require c + (s − 1) seconds + 15 minutes ≤ the next evaluation input's left boundary. Restart local history after a reserved block and collect a fresh 30 minutes before an evaluated input. Freeze the fixed roster before calibration. Recompute coverage under that joint policy. Even calibration alone at 24 hours retained just 27 events on six wells in 8F-A, losing classes 6 and 9. A 0.25 episode/h and 1% flag budget cannot be precisely checked per well here.

## Coverage after requiring two usable channels

| View | Class 6 | Class 7 | Class 8 | Class 9 | Events / wells | Positive / negative origins | Normal hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 4 / 2 | 28 / 5 | 13 / 8 | 10 / 5 | 55 / 20 | 809 / 145,053 | 2,411.03 |
| Fixed | 4 / 2 | 28 / 5 | 13 / 8 | 10 / 5 | 55 / 20 | 782 / 144,421 | 2,400.51 |
| Trailing | 3 / 1 | 27 / 5 | 13 / 8 | 10 / 5 | 53 / 19 | 747 / 128,011 | 2,127.06 |

Class cells give events / event-bearing wells. All 145,862 source rows remain aligned across views, including unusable origins. The reader filters by channel count for each view. Hours sum 8F-A's capped negative seconds at retained scheduled origins. They represent monitoring credits at those decisions. No subminute validity of a moving scale was inferred. The median earliest opportunity was 870 seconds before onset for both transforms. The minimum was 42 seconds fixed and 34 seconds trailing. Coverage within 15 minutes does not guarantee 15 minutes of lead. Adjacent windows share 29 minutes, and events also cluster within wells.

[Coverage table](../outputs/tables/stage_8f/normalization_coverage.csv) · [Availability](../outputs/tables/stage_8f/feature_availability.csv) · [Chart](../outputs/figures/stage_8f/fb_coverage.png)

The fixed method retains every raw event but supports P-TPT at only 23 events, compared with 41 for trailing and 48 for raw. The trailing pressure correlation is available at 48.3% of usable origins. Missingness may reveal instrumentation and well identity, an issue already observed in [8D](PHASE_08D_REPORT.md). Keep optional indicators separate.

## Do wells become more comparable?

Compare each sensor on identical negative origins at clock minutes 00 and 30, requiring both normalizations and their two-channel rules. Rank each view's window means within its pooled sample. Divide the variance of the well-average ranks by that variance plus the average within-well rank variance. Both terms weight wells equally after ranking. Lower values mean less separation in mean ranks. This descriptive measure depends on sample composition. Some wells contribute fewer than five windows. Quantiles in the [diagnostic table](../outputs/tables/stage_8f/normalization_diagnostics.csv) weight rows.

| Sensor | Matched windows / wells | Raw | Fixed | Trailing |
|---|---:|---:|---:|---:|
| P-TPT | 2,928 / 13 | .883 | .687 | .237 |
| T-TPT | 3,717 / 14 | .794 | .511 | .087 |
| P-ANULAR | 3,531 / 14 | .909 | .572 | .186 |
| P-MON-CKP | 2,800 / 20 | .812 | .470 | .095 |
| P-JUS-CKGL | 1,783 / 17 | .818 | .537 | .359 |

Fixed references can be old or unusually quiet. The 99th percentile of absolute standardized P-MON-CKP means was about 46,173 for fixed and 8.6 for trailing. Extreme fixed values are a warning about scale stability. Even trailing P-ANULAR reached 27.4 at that percentile. Retain raw controls and do not interpret these units as calibrated tail probabilities.

### Does moving the center absorb changes?

Match the first eligible raw positive origin with a negative exactly one hour earlier in the same recording. Require the sensor and two usable channels under both methods at both times. Each trailing reference plus input spans 60 minutes, so the two blocks do not overlap. This yields 132 event–sensor pairs from 38 events on 18 wells, including only two class-6 events. For raw mean difference Δx and change in local reference mean Δμ, compare Δx with Δx − Δμ in original units. This isolates centering from rescaling. Magnitude shrank in 65 pairs and direction reversed in 36. The categories overlap. Full trailing scaling also changed direction in 36 comparisons. Fixed scaling preserves direction when the same reference is available.

Class-7 P-MON-CKP increased in 12 of 17 pairs, with median change +1.97 kPa. WELL-00024 supplied eight increases among nine pairs. Removing that well leaves four increases in eight. Class-8 P-TPT increased in five of eight pairs. Such mixed evidence cannot establish a consistent precursor. Earlier controls may already contain deterioration.

[Paired measurements](../outputs/tables/stage_8f/paired_changes.csv) · [Class summaries](../outputs/tables/stage_8f/paired_summary.csv) · [Matched effects](../outputs/figures/stage_8f/fb_effects.png)

The illustrated class-9 recording on WELL-00042 shows a declining [pressure level](../outputs/figures/stage_8f/fb_levels.png) and late rebound. Fixed scaling preserves the decline. The [trailing reference](../outputs/figures/stage_8f/fb_references.png) follows it, while the short comparison and [trend](../outputs/figures/stage_8f/fb_features.png) still respond to the rebound. Similar movements occur earlier. This joint-support example was chosen for readability.

## Compact representation

Use **23 features total**. For each of P-TPT, T-TPT, P-ANULAR, P-MON-CKP and P-JUS-CKGL retain the mean, sample SD, least-squares slope against minute index 0–29 and last-five minus full-30 mean. For standardized views the mean measures shift from reference. Add three joint measurements.

1. Mean P-TPT minus mean P-MON-CKP in Pa for raw. For normalized views subtract the corresponding baseline difference and divide by the root sum of the two reference variances. This is a pressure contrast, without a covariance correction or a claim of a measured hydraulic loss.
2. Pearson correlation of P-TPT and P-MON-CKP.
3. Pearson correlation of P-TPT and T-TPT.

The optional table keeps five native missing fractions over 1,800 readings each, five incomplete-input flags and available counts by view. A missing scale is distinct from missing input readings. Identifiers, times, labels, exposure and split stay outside X.

### Redundancy screen

Following [7B](PHASE_07B_REPORT.md), examine redundancy before adding more level summaries. Within each view use eligible development negatives on the half-hour grid. Flag |Spearman ρ| ≥ .95 with at least 100 jointly finite windows from at least three wells. A separate [original training screen](../outputs/tables/stage_8f/original_train_feature_redundancy.csv) checks sensitivity to pooling. Any learned selection or preprocessing must be repeated inside each future grouped training fold.

- Omit EWMA (normalized exponential weights with five-minute half-life). Four of five trailing EWMAs met the criterion against mean in both screens. All five fixed EWMAs and latest values did so. Latest values are noisy endpoints and were less redundant after trailing normalization.
- Omit the final-ten minus full mean. Four trailing versions met the criterion against slope. The five-minute contrast still correlates with slope (.877–.943) but emphasizes recent changes.
- Omit net change and range. Net uses only endpoints and range depends on extremes. Their trailing correlations with slope and SD respectively stayed below the criterion. These exclusions favor compactness. All five fixed ranges met the criterion with SD.
- No pair among the 23 retained trailing features crossed the criterion. This does not establish incremental predictive value.

[Definitions](../outputs/tables/stage_8f/feature_definitions.csv) · [Screen](../outputs/tables/stage_8f/feature_redundancy.csv) · [Omissions](../outputs/tables/stage_8f/removed_features.csv) · [Heatmaps](../outputs/figures/stage_8f/fb_correlations.png) · [Candidate comparisons](../outputs/figures/stage_8f/fb_redundancy.png)

## Reproduction and checks

The development-only directory `data/interim/stage_8f/8fb/` holds keyed Parquets for origins, optional indicators, three feature matrices, three diagnostic candidate tables and two normalized history tables. Each normalized history contains 30 values oldest first and its reference mean, SD and end time per sensor. Use `matrix("trailing")` from `src.stage8f.temporal_features` for X, y and metadata. Match instance and origin when comparing views. The main ledger and minute cache remain unchanged.

Run in the project environment from the repository root with Stage 8F-A caches present.

```powershell
.\.venv\Scripts\python.exe -m src.stage8f.temporal_features
.\.venv\Scripts\python.exe -m src.stage8f.analysis
.\.venv\Scripts\python.exe -m src.stage8f.figures
.\.venv\Scripts\python.exe -m src.stage8f.verify
# Execute and save the notebook before refreshing hashes.
.\.venv\Scripts\python.exe -m src.stage8f.reproducibility
```

Seed 42 is inherited. All calculations are deterministic. Verification replayed all target intervals against original development labels, checked origin ownership, feature order and eligibility, reconstructed normalized histories, tested nonoverlap, missing and nearly flat inputs, file and gap resets, synthetic future perturbations, truncation and independent slope, short comparison, contrast and correlation arithmetic. The mean comparison allows 10⁻¹² absolute rounding error near zero. All reserved paths were rejected. The earlier 36 file hashes including archived settings and eight workspace fingerprints matched. Prior data and Parquet preservation uses size and modification time to avoid opening reserved files. The [8F-A archive](../experiments/stage_8f/archive_8fa/) preserves its original configuration and manifest.

**Stop at Stage 8F-B.** The secondary design, shorter histories, forecast residuals, alarms, models, test evaluation and Phase 9 were left untouched. Further work needs explicit approval.

