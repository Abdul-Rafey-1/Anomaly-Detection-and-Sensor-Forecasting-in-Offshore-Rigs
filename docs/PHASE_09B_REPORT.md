# Stage 9B | Causal anomaly preprocessing and normal references

This stage prepares inputs for statistical detectors, forecast-residual detection and Isolation Forest. It uses the approved real Petrobras 3W population, all nine labelled fault classes and the frozen well assignments. The six additional wells contribute only eligible training-normal history. All six reserved wells remain sealed.

[Notebook](../notebooks/09B_anomaly_preprocessing.ipynb) · [Configuration](../config/phase_09.yaml) · [Tables and manifest](../outputs/tables/phase_09/) · [Figures](../outputs/figures/phase_09/9b/)

## Native inputs and evaluation masks

Keep the current timestamp and exactly the preceding 60, 120 or 300 elapsed seconds, for 61, 121 and 301 observations. One recording and a contiguous one-second clock define the input. Reset on timestamp jumps. Earliest-start ownership removes overlapping observations before any history is constructed. Infinite values become NaN. Missing samples are never interpolated, and finite frozen measurements remain present.

The sensor-only function receives neither label nor well identity. Unknown or abnormal history does not blank a finite sensor window. Labels annotate the current observation separately. Confirmed normal maps to 0, transient and developed to 1, and unknown to −1. The last is excluded from labelled evaluation and normal-reference fitting. Stage, original class label, observed onset, censoring status, well and file are metadata. Later learners must select the explicit feature columns. A normal-fit mask requires every label over the full elapsed history to be normal and the split to be training.

S5 eligibility requires two of the same complete channel histories. Complete S2 and five S5 single-sensor controls retain distinct masks. The global mask represents sensor history eligibility without a local prefix. Local masks additionally require a usable fixed reference, with the beginning of every evaluated input strictly later than its last reference observation. Both pointwise and event-detection populations may include left-censored or interval-censored events. Delay availability additionally requires an observable onset and complete eligible inputs at that exact second. The ledger's optional first available timestamp is a monitoring time, not an alarm or measured delay.

## Normal references and missing values

For a **global** reference, sampled training-normal feature windows supply pooled mean and SD diagnostics, feature median and IQR, and per-well median levels and within-well IQRs. The global standardized level view centers on the median of training-well centers and uses the median positive within-well IQR divided by 1.349. It can be applied without a local history. It does not guarantee removal of unseen operating-level offsets. Differences, variability and correlations give complementary information.

For a **fixed local** reference, use the first contiguous 300 owned seconds certified normal within the first native clock run. The certification becomes effective at the end of that block. Archived labels stand in for external certification in this audit. The earlier strict requirement that the first row begin this block left every training fault recording without an initial reference. We therefore report that policy as a control and permit certification after an initial unknown interval. The commissioning rule uses the first certified interval and does not search for favorable sensor statistics. Mean and sample SD require all 300 readings to be finite for the channel. If SD is at or below 10⁻⁸ times max(1, absolute mean), that channel has no standardized local reference. It may still contribute finite raw features. The reference stays fixed for that recording and expires at a clock gap. It does not borrow state across files.

The native Parquet local columns retain the strict first-row control. The recommended commissioning masks are derived with local_reference.apply_registry using the saved normal_reference_instances.csv. That registry includes the end of the certified reference and the first clock run. The function accepts sensor-completeness flags and timestamps and does not inspect evaluation labels. The coverage and delay tables use the commissioning registry.

The adaptive description substitutes a center from the prior 300 complete readings excluding the current reading, without consulting labels. It retains the same fixed normal SD, which isolates the effect of moving the center. Per-recording median absolute deviations are compared and then summarized within wells. Long abnormal episodes can pull the moving center toward their own level. These are descriptive reference deviations and no alarm threshold is applied.

Robust feature scaling uses the training-normal median and IQR divided by 1.349 for each context and sensor policy. An unusable robust scale leaves the transformed coordinate NaN. The separate scaling table reports mean, SD and their usability alongside IQR. The installed scikit-learn 1.10.0 Isolation Forest declares NaN input support and its scoring input validation permits nonfinite values. Only these declarations and code paths were inspected. No tree was fitted. Prepared matrices use NaN for unavailable measurements, with no imputation and no manufactured zeros. The complete S2 control still admits missing correlations for flat channels.

Saved contiguous normal-only source pointers provide candidate sequences for later Naive, Holt and ARIMA fitting. They record coverage for 300- and 600-second fit lengths and a separate 300-second error-reference block. Stage 9B does not fix a forecast order or generate residuals. For later deployment local certification must be obtained externally and state must advance without label access. The global reference remains the coverage-first candidate for left-censored recordings.

| Sensor | Recordings with 300 s fit + 300 s error reference | Recordings with 600 s fit + 300 s error reference |
|---|---:|---:|
| P-TPT | 507 | 505 |
| T-TPT | 494 | 492 |
| P-ANULAR | 479 | 477 |
| P-MON-CKP | 290 | 289 |
| P-JUS-CKGL | 271 | 270 |

## Features and training sample

The 28 core features are current level, sample SD, OLS slope per second, last-11-point mean minus full historical mean, and maximum absolute one-second rate for each of P-TPT, T-TPT, P-ANULAR, P-MON-CKP and P-JUS-CKGL. Three joint features are current P-TPT minus P-MON-CKP in Pa, P-TPT/P-MON-CKP Pearson correlation and P-TPT/T-TPT Pearson correlation. The tuples characterize level shifts, drift, spread, rapid changes and unusual joint behavior. Correlation can be undefined near zero variance. Global and local standardization are views of level, so a second affine copy of current level is not included among the core predictors.

Trailing mean, net change and first-difference SD were investigated as alternative summaries. The saved redundancy table compares them with latest, slope and maximum rate on the training-normal sample. The rule flags absolute Spearman correlation at least .95 on at least 100 finite rows from at least three wells. The temporal mean adds a second level feature, net change describes only endpoints, and first-difference SD overlaps aspects of volatility already represented by rolling SD and extreme rate. The table distinguishes measured redundancy from compactness decisions. No claim is made that every candidate met the rule. Missing fractions and availability are separate diagnostics.

For normal reference sampling, visit candidate origins every 15 native seconds per file. Take up to 256 evenly spaced eligible normal windows per recording, then cap each well at 4,096 equally spaced chronological candidates. A sensor-policy mask on the common candidate ledger determines its final sample. This bounds the most prolific wells and represents many recordings and dates. It is not a stratified sample of documented operational states. Validation retains natural native prevalence. No random window split was applied.

Every context has an original-scale training and validation Parquet with all owned seconds, explicit masks and metadata. Normal-only Parquets are feature-scaled and keep metadata separate by schema. Feature comparisons use capped training samples and summarize stage differences within wells. Distribution overlap is descriptive on the finite well-median samples. An absent stage or feature does not contribute evidence. Instrumentation patterns remain a potential source of apparent separation.

## Actual coverage and exploratory results

All six native matrices keep the same 20,097,648 training and 3,701,349 validation timestamps per context. Their eligible subsets differ. The following counts use the primary context, with the registry used for local rows.

| Split | Policy | Reference | Normal | Transient | Developed | Events / event wells | Normal / abnormal hours |
|---|---|---|---:|---:|---:|---:|---:|
| Train | S5 | Global | 10,053,230 | 7,521,891 | 1,904,280 | 319 / 23 | 2,792.56 / 2,618.38 |
| Validation | S5 | Global | 2,478,681 | 468,696 | 645,944 | 95 / 5 | 688.52 / 309.62 |
| Train | S5 | Fixed local | 9,496,696 | 7,354,707 | 169,837 | 75 / 21 | 2,637.97 / 2,090.15 |
| Validation | S5 | Fixed local | 2,431,793 | 468,696 | 55,386 | 12 / 5 | 675.50 / 145.58 |
| Train | S2 complete | Global | 8,845,854 | 4,936,085 | 1,895,205 | 311 / 20 | 2,457.18 / 1,897.58 |
| Validation | S2 complete | Global | 2,265,643 | 466,537 | 53,640 | 11 / 4 | 629.35 / 144.49 |

Global S5 retains all 414 owned labelled event recordings at all three lengths. At 60 seconds, 79 training and 12 validation events are eligible at observable onset under the global policy. Local commissioning retains 75 and 12 for delay. At 120 and 300 seconds, local validation onset support falls to 11 and 9. Classes 3 and 4 contribute pointwise and event observations with no delay assignment. Global training abnormal exposure falls from 2,618.38 to 2,614.93 and 2,602.85 hours across contexts. Validation declines from 309.62 to 308.49 and 304.35 hours. These are input eligibility results.

| Fault class | Training events / wells | Validation events / wells |
|---|---:|---:|
| 1 | 2 / 2 | 2 / 1 |
| 2 | 18 / 5 | 1 / 1 |
| 3 | 1 / 1 | 0 / 0 |
| 4 | 239 / 5 | 83 / 1 |
| 5 | 6 / 1 | 4 / 1 |
| 6 | 6 / 2 | 0 / 0 |
| 7 | 26 / 4 | 2 / 1 |
| 8 | 11 / 6 | 2 / 2 |
| 9 | 10 / 5 | 1 / 1 |

Class 4 accounts for 83 of 95 validation event recordings, all from one well. Report class- and well-level results alongside pooled metrics in detector evaluation.

| Context | Normal S5 windows / wells | Normal S2 windows / wells |
|---|---:|---:|
| 60 s | 41,291 / 29 | 33,890 / 22 |
| 120 s | 41,208 / 29 | 33,811 / 22 |
| 300 s | 40,961 / 29 | 33,576 / 22 |

At 60 seconds all five historical means are near-duplicates of latest level on sampled normal data (Spearman .992–1.000). First-difference SD meets that criterion against maximum absolute rate on two sensors, P-TPT and P-ANULAR. Net-change correlations with slope are .758–.926, below the .95 threshold for every sensor, so its removal is a compactness choice. These findings do not establish redundancy after a fault.

The moving center reduced the fixed-reference deviation in 86 of 87 supported class–sensor–well groups over 21 wells. For P-TPT, the median across 16 group summaries fell from 106.61 to 1.01 fixed-reference SD units. Very quiet commissioning periods can make fixed deviations large. The comparison nevertheless shows how sustained deviations can be attenuated by label-independent adaptation. It motivates keeping the fixed reference as a comparison in the next stage.

The following examples compare developed-stage feature medians with normal reference medians within the same training well. The table records selected descriptive contrasts, including ambiguous and sparse cases. These features were already fixed before comparison.

| Class | Candidate feature | Median within-well change | Paired wells | Abnormal recordings with feature |
|---|---|---:|---:|---:|
| 1 | P-TPT level | +4.699 MPa | 2 | 2 |
| 2 | P-TPT level | −7.093 MPa | 5 | 7 |
| 3 | P-TPT maximum rate | +275 Pa/s | 1 | 1 |
| 4 | P-TPT maximum rate | +265 Pa/s | 5 | 239 |
| 5 | P-TPT level | −3.231 MPa | 1 | 3 |
| 6 | P-TPT maximum rate | +3,587.5 Pa/s | 2 | 6 |
| 7 | P-TPT maximum rate | +1 Pa/s | 3 | 3 |
| 8 | P-MON-CKP SD | −17.638 kPa | 6 | 9 |
| 9 | P-TPT level | −.432 MPa | 1 | 1 |

Class 4 illustrates why a level-only approach can struggle. P-TPT level has well-median histogram overlap of 1.00 in these five wells, while its maximum rate overlaps .60. Class 7 maximum rate has .667 overlap and a small median difference. Class 8 choke-pressure SD also has .667 overlap despite its median change. Stage-specific comparisons, finite support, monitoring coverage and missingness by well are available in the ledgers. Sparse support and changing instrumentation limit per-class conclusions.

## Verification

The Stage 9B verifier passed future perturbation and truncated replay for all three window lengths, direct slope and spread arithmetic, constant and missing channel handling, gap resets, label-independent inference eligibility, commissioning isolation and local registry replay. It reconciled all six native feature matrices with owned row counts, checked split membership and absence of reserved wells, verified retention of abnormal inputs and independently checked sampled full normal histories against native labels. It reproduced the S5 scaling transforms from training-normal samples, checked guards against invalid fitting inputs, and verified that censored onsets receive no delay value. Ownership arithmetic is checked against the saved inventory. The verifier confirmed six reserved-well read guards, 62 Stage 9A fingerprints and 450 earlier experiment fingerprints. Shared configuration and status files are versioned separately.

## Rebuild and boundary

Run src.module_c.temporal_features, src.module_c.local_reference, src.module_c.normal_reference, src.module_c.reference_blocks and src.module_c.figures_09b in that order. Then run src.module_c.verify_09b, execute and save the notebook, and run src.module_c.manifest_09b. The notebook defaults to cached outputs and follows the same build order when REBUILD is enabled. The new manifest is separate from the preserved Stage 9A manifest.

No anomaly detector, forecaster, residual detection score or alarm threshold was fitted, and no validation outcome was used to select the feature list. Stage 9B stops pending approval for detector work.

