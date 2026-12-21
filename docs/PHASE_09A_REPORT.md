# Phase 9A | Anomaly eligibility and exploratory analysis

The next experiment should use native one-second observations with a 60-second trailing context as its primary design. S5 with at least two complete channel histories is the multivariate candidate. Single-sensor P-TPT and T-TPT and complete S2 are useful controls. All nine faults have labelled training observations. Classes 3 and 4 are eligible for pointwise evaluation and lack observable development onsets for delay measurement.

Module B is concluded with limited demonstrated warning performance. Its Stage 8E and independent test evaluations remain unperformed. Phase 9A fitted no detector, forecaster, threshold or classifier. No reserved recording was opened or scored.

[Notebook](../notebooks/09A_anomaly_eda.ipynb) · [Configuration](../config/phase_09.yaml) · [Tables](../outputs/tables/phase_09/) · [Figures](../outputs/figures/phase_09/)

## Definitions, data and ownership

The names below are the descriptions in local Petrobras 3W 2.0.0 dataset.ini. DHSV is the downhole safety valve and PCK is the production choke. The same file defines a transient offset of 100 and designates classes 3 and 4 as having no transient label.

- Class 0 is confirmed normal and maps to target 0.
- The folder's fault label 1–9 and its permitted transient label map to target 1. We retain the two stages separately.
- Unknown is excluded from binary labels and normal-reference fitting. A bin with different labels across its constituent seconds is labelled mixed for the resolution comparison.
- Observable onset is the first owned abnormal second immediately preceded by owned confirmed normal. An initial abnormal stage without earlier observed normal is left censored. An unknown gap between a known normal segment and the first abnormal observation would make the onset interval censored. No such development event occurred in this audit.
- One event means one recording with owned abnormal labels. Event counts are descriptive rather than independent episode counts. In particular, repeatedly observed flow instability from a small number of wells must not be treated as hundreds of independent replications.

Start from the archived all-class inventory, which already applies earliest-start ownership with filename ties. We revalidated the interval frontier across all wells. Owned time on a later recording starts strictly after the earlier coverage frontier. We reread 967 development timestamp and label streams and independently checked timestamps, counts and first raw abnormal labels against the earlier inventory. We used historical metadata for 152 recordings on the sealed wells.

| Scope | Rows | Normal | Transient | Developed | Unknown |
|---|---:|---:|---:|---:|---:|
| All real before ownership | 32,872,250 | 14,570,142 | 11,003,115 | 3,270,593 | 4,028,400 |
| Development before ownership | 26,571,684 | 12,538,502 | 7,992,994 | 2,558,988 | 3,481,200 |
| Development after ownership | 23,798,997 | 12,538,492 | 7,992,994 | 2,558,985 | 708,526 |
| All real after ownership | 29,709,635 | 14,327,425–14,570,132 | 11,003,115 | 3,123,369–3,270,590 | 865,798–1,255,726 |

All-real after-ownership stage bounds are marginal and cannot be added as if attained together. Sealed metadata supplies exact raw counts and exact total retained rows. Where overlaps affected those files it could not assign every dropped second to a specific stage without opening them. We bound each retained stage by its raw count and the number removed. All 3,162,615 dropped seconds are accounted for in the total. Development owned monitoring comprises 3,482.9 normal and 2,931.1 abnormal hours, plus unknown time. Folder- and split-specific exposure, seconds and duration quartiles are saved in the class table.

## Split proposal and class coverage

All 34 Stage 8D assignments are retained. The proposed audit roster has 29 training wells and 752 recordings, five validation wells and 215 recordings, and six reserved wells and 152 recordings. Only training sensor columns were read. Validation contributed timestamps and labels. On the reserved wells even these came from metadata.

The six formerly unassigned wells are WELL-00033, WELL-00034, WELL-00035, WELL-00036, WELL-00038 and WELL-00039. Their 25 class-9 recordings have no labelled anomaly and contain 791,308 raw normal and 90,000 unknown observations before deduplication. Propose training-side audit and eligible owned normal-reference use only, subject to approval. They add no positive event. The proposal uses only metadata, and no old assignment is edited.

| Folder and official name | Real files / wells | Development owned events / wells | Observable | Left censored | S5 any-two training pointwise events / wells |
|---|---:|---:|---:|---:|---:|
| 0 Normal Operation | 594 / 9 | — | — | — | — |
| 1 Abrupt Increase of BSW | 4 / 3 | 4 / 3 | 4 | 0 | 2 / 2 |
| 2 Spurious Closure of DHSV | 22 / 7 | 19 / 6 | 19 | 0 | 18 / 5 |
| 3 Severe Slugging | 32 / 2 | 1 / 1 | 0 | 1 | 1 / 1 |
| 4 Flow Instability | 343 / 7 | 322 / 6 | 0 | 322 | 239 / 5 |
| 5 Rapid Productivity Loss | 11 / 3 | 10 / 2 | 10 | 0 | 6 / 1 |
| 6 Quick Restriction in PCK | 6 / 2 | 6 / 2 | 6 | 0 | 6 / 2 |
| 7 Scaling in PCK | 36 / 6 | 28 / 5 | 28 | 0 | 26 / 4 |
| 8 Hydrate in Production Line | 14 / 9 | 13 / 8 | 13 | 0 | 11 / 6 |
| 9 Hydrate in Service Line | 57 / 15 | 11 / 6 | 11 | 0 | 10 / 5 |

The inventory contains 482 recordings with an archived abnormal label including 68 on reserved wells. Development has 414 owned event recordings, 91 observable and 323 left censored. The sealed pool contains 31 of the 32 class-3 recordings and only one additional class-3 well. Class 3 is therefore useful descriptively, with no basis for a strong independent class-specific conclusion. Class 4 dominates the event count and deserves separate reporting by well. Stage 9A made no claims of sensor eligibility on validation or reserved wells.

## Sensor support and behaviour

All 27 channels are screened for finite readings, complete absence, constants, repeated identical finite runs of at least 300 seconds and within-stage variability. Stage-specific availability and per-well ranges in the tables distinguish instrumentation from physical signals. A flat signal is retained for review. QBS and P-JUS-BS are completely unavailable in training. P-TPT is 15.09% nonfinite across training ownership and has potential frozen runs in 406 recordings. T-TPT is 14.49% nonfinite with frozen runs in 464. P-MON-CKP has only 19 such recordings but is entirely missing in 340. Binary valve states remain separate from continuous measurement candidates.

| Pointwise training policy | Labelled event recordings | Normal seconds | Transient seconds | Developed seconds |
|---|---:|---:|---:|---:|
| S2 complete, equivalent to any two | 311 | 8,849,155 | 4,936,985 | 1,901,124 |
| S5 complete | 113 | 4,296,166 | 2,818,545 | 585,704 |
| S5 any two | 319 | 10,056,531 | 7,522,911 | 1,910,049 |
| S6 complete | 75 | 3,316,582 | 2,817,693 | 314,190 |
| S6 any two | 319 | 10,056,532 | 7,522,945 | 1,910,049 |

Single-channel pointwise support is 312 events for P-TPT, 314 for T-TPT and 188 for P-MON-CKP. S6 adds 34 transient seconds, one normal second and zero events to S5 any-two. S5 is the coverage-first multivariate candidate. Missing-channel branches can encode instrumentation. Calibration and evaluation should report well-level missingness patterns and common as well as method-specific coverage.

All major paired results use recording summaries then within-well medians. Histogram overlap uses at most 1,200 evenly spaced finite samples per recording and stage with pooled quantile edges. It is descriptive and can vary with binning. Variability, slope, lag-one dependence, trailing mean/SD and cross-sensor correlations retain their within-recording date order. Slopes over a whole stage describe a linear component and may mask oscillations. Rolling calculations use complete trailing 60-second windows and an earlier disjoint 60-second mean for the plot, with stage labels used only to group the resulting descriptions. These rolling summaries may span a transition. Relative shifts are omitted for zero reference medians.

- **Class 2:** P-TPT developed minus normal median was −7.98 MPa over seven recordings on five wells, with median histogram overlap .018. T-TPT transient-to-developed difference was −11.82 °C on the same support, with overlap .032. Verify sensor tags and operating context before interpreting large shifts physically.
- **Class 6:** T-TPT developed minus normal median shift was only −.009 °C, with .484 overlap across six recordings on two wells. Transient and developed temperatures overlapped .543. The class-6 raw pressure illustration shows that an abrupt change can be smoothed away.
- **Class 7:** T-TPT transient-to-developed overlap was .608 across three supported recordings on three wells. Its median shift was +.016 °C. Scaling should not be assumed obvious from temperature alone.
- **Class 8:** Developed P-MON-CKP was +1.51 MPa relative to normal over nine recordings on six wells, with overlap .040. Developed versus transient T-TPT median shift was +3.852 °C across seven recordings on four wells, with overlap .216.
- **Classes 3 and 4:** A within-recording normal comparison is unavailable. Separate same-well comparisons against other owned normal files show a developed P-TPT median shift of −89.7 kPa on the one class-3 well and −68.2 kPa across five class-4 wells and 239 recordings. These comparisons can confound operating regime and fault.
- All other class/channel pairs, stage-specific statistics, changes in SD, temporal dependence and cross-sensor correlation are in the CSVs. A missing paired row denotes unavailable finite support. No observation-level significance test was used.

Raw plots show the pressure/temperature readings in native units, labelled stages, first abnormal and developed timestamps, unknown intervals, and missing strips where present. Each class has a training coverage example and a low-shift or low-coverage comparator where available. Excerpts may omit intervening times. Stage boxplots summarize well medians. The overlap and correlations show both clear shifts and ambiguous cases. Representative plots are descriptive and do not select models.

## Resolution, context and initialization

S5 any-two with a 60-second history gave the following training coverage. Coarse bins are causal strict-complete means, scored conceptually at the end timestamp. A mixed-label bin is excluded from its normal and abnormal exposure counts.

| Bin size | Scheduled owned bins | Mixed bins | Supported normal hours | Supported abnormal hours | Events with supported abnormal origin |
|---|---:|---:|---:|---:|---:|
| 1 s | 20,097,648 | 0 | 2,792.60 | 2,618.43 | 319 |
| 5 s | 4,019,214 | 714 | 2,792.30 | 2,618.36 | 319 |
| 15 s | 1,339,491 | 789 | 2,791.70 | 2,618.20 | 319 |
| 60 s | 334,584 | 755 | 2,788.03 | 2,615.80 | 319 |

Coarser bins reduce the number of inputs but coarsen alarm timing. They can dilute short changes even when the event still has eligible origins. The illustrated class-6 P-TPT range retained 67.5%, 40.8% and 2.1% at five, fifteen and sixty seconds. These are example attenuation ratios, not detector performance. At one-second resolution, 120- and 300-second histories retain all 319 events but reduce supported abnormal exposure to 2,614.99 and 2,602.92 hours. Keep those lengths for sensitivity and use five-second aggregation as a computational sensitivity design.

The S5 any-two onset initialization screen requires the same sensors to be finite and continuously normal for the entire earlier prefix and finite at onset. Of 319 training events, 79 have observable onsets and pass the 60, 120, 300 and 600-second prefixes. A one-hour contiguous prefix retains 63. None of the 240 left-censored training events earn a delay. Where later policy needs additional fitting or alarm warm-up, recheck comparability against the exact first eligible alarm opportunity.

A separate same-well exposure table counts eligible normal seconds from strictly earlier, distinct, owned files ending before each labelled event. It can support a commissioning feasibility discussion, but it does not demonstrate contiguous state, independent verification, calibration transfer, or earlier knowledge of true operating labels. Global normal references can use eligible training normal data even when the evaluated recording has no local normal prefix. P-TPT and T-TPT have normal-reference support on 26 and 23 training wells. Any local calibration must precede evaluation and remain disjoint from scored inputs. Validation and reserved sensor reference feasibility remains unmeasured.

| Future method | Proposed first comparison | Initialization or limitation |
|---|---|---|
| Rolling Z-score | P-TPT and T-TPT separately, 60-second native reference excluding current reading | Require complete earlier normal history for local fitting and guard zero variance |
| EWMA | Univariate S2 channels with a training-normal reference and a declared warm-up | Streaming state restarts at file boundaries and gaps. Compare 60/120 seconds for sensitivity |
| CUSUM | Univariate S2 and available pressure channels in S5 | Estimate training reference levels and evaluate sustained shifts. Drift can reflect ordinary operation |
| Naive residual | P-TPT and T-TPT persistence baseline | One prior reading for prediction plus a separately verified normal error-reference block |
| Holt residual | Channels with varying normal prefixes | Assess an earlier 300/600-second fit prefix plus disjoint error reference. Trend tracking can absorb faults |
| ARIMA residual | Start with Module A pressure and temperature comparators | Recheck stationarity and normal residual dependence on training. Separate fit, residual reference and evaluation |
| Isolation Forest | S5 historical inputs with any-two support and complete S2 control | Use only training confirmed-normal histories. Define missing representation before fitting and report instrumentation sensitivity |

No detector results were used to make these recommendations. They are candidates for approval, with no final warning thresholds.

## Reproducibility and verification

Run the project environment modules src.module_c.eda, src.module_c.summaries, src.module_c.figures and src.module_c.verify in that order. The executed notebook displays sixteen figures and runs verification. REBUILD regenerates only this stage. Run src.module_c.manifest after saving the notebook to refresh the separate artifact manifest.

Verification covers 967 development clocks and label streams, archive reconciliation for all-real raw labels, ownership and nonoverlap, first abnormal label, left censoring, sampled direct sensor coverage, causal bins, future perturbation and truncated-history replay for bins and rolling summaries, split isolation, six reserved-path guards and preservation of prior hashes. A plotting attempt initially used a read-only pandas array and was corrected by requesting a copy. A verification field name was corrected from the summarized folder field to the source manifest field. Neither issue changed the audit results.

Stop at Stage 9A for approval. No detector implementation, test scoring, thresholds or Module A changes were made.

