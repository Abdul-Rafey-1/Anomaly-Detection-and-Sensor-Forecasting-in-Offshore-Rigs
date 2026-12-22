# Final Module C anomaly detection comparison

These are frozen validation results. The five validation wells have been examined repeatedly. Six reserved test wells were not evaluated. Event detection can occur after fault onset.

## Full eligible population

| Detector | Events / wells | Detected | AP / prevalence | Abnormal recall | False episodes/h | Normal flagged | Median onset delay | Both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9C_robust_z | 95 / 5 | 5 | 0.418 / 0.310 | 0.201% | 0.099 | 0.034% | 1191 s | yes |
| 9D | 95 / 5 | 1 | 0.379 / 0.310 | 0.015% | 0.001 | 0.000% | 22249 s | yes |
| local | 12 / 5 | 2 | 0.632 / 0.177 | 3.018% | 0.001 | 0.001% | 59198 s | yes |
| 9F | 95 / 5 | 88 | 0.566 / 0.310 | 28.938% | 31.056 | 5.457% | 2155 s | no |
| missingness | 95 / 5 | 0 | 0.573 / 0.310 | 0.000% | 0.000 | 0.000% | — | yes |
| constant | 95 / 5 | 0 | 0.310 / 0.310 | 0.000% | 0.000 | 0.000% | — | yes |

## Identical eligible observations and events

All six methods share 12 monitored events, 675.50 normal hours and 145.58 abnormal hours after restricting the saved chronological alarms. The full 95-event Stage 9E matched comparison reports rolling SD at 89 detections and the global forest at three.

| Detector | Events / wells | Detected | AP / prevalence | Abnormal recall | False episodes/h | Normal flagged | Median onset delay | Both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9C_robust_z | 12 / 5 | 5 | 0.232 / 0.177 | 0.428% | 0.101 | 0.035% | 1191 s | yes |
| 9D | 12 / 5 | 1 | 0.231 / 0.177 | 0.031% | 0.001 | 0.000% | 22249 s | yes |
| local | 12 / 5 | 2 | 0.632 / 0.177 | 3.018% | 0.001 | 0.001% | 59198 s | yes |
| 9F | 12 / 5 | 5 | 0.172 / 0.177 | 0.533% | 31.353 | 5.503% | 2155 s | no |
| missingness | 12 / 5 | 0 | 0.196 / 0.177 | 0.000% | 0.000 | 0.000% | — | yes |
| constant | 12 / 5 | 0 | 0.177 / 0.177 | 0.000% | 0.000 | 0.000% | — | yes |

## Well, class and onset checks

| Detector | Well | Detected / monitored | False episodes/h |
|---|---|---:|---:|
| local | WELL-00006 | 0 / 4 | 0.000 |
| local | WELL-00010 | 0 / 1 | 0.000 |
| local | WELL-00016 | 0 / 5 | 0.063 |
| local | WELL-00030 | 1 / 1 | 0.000 |
| local | WELL-00032 | 1 / 1 | 0.000 |
| 9C_robust_z | WELL-00006 | 1 / 4 | 0.005 |
| 9C_robust_z | WELL-00010 | 1 / 84 | 0.000 |
| 9C_robust_z | WELL-00016 | 1 / 5 | 0.060 |
| 9C_robust_z | WELL-00030 | 1 / 1 | 7.353 |
| 9C_robust_z | WELL-00032 | 1 / 1 | 0.000 |
| 9C_rolling_sd | WELL-00006 | 1 / 4 | 0.005 |
| 9C_rolling_sd | WELL-00010 | 82 / 84 | 0.287 |
| 9C_rolling_sd | WELL-00016 | 4 / 5 | 2.103 |
| 9C_rolling_sd | WELL-00030 | 1 / 1 | 0.000 |
| 9C_rolling_sd | WELL-00032 | 1 / 1 | 0.000 |

| Detector | Fault class | Detected / monitored |
|---|---:|---:|
| local | 1 | 0 / 2 |
| local | 7 | 0 / 2 |
| local | 2 | 0 / 1 |
| local | 4 | 0 / 0 |
| local | 9 | 0 / 1 |
| local | 5 | 0 / 4 |
| local | 8 | 2 / 2 |
| 9C_robust_z | 1 | 0 / 2 |
| 9C_robust_z | 7 | 1 / 2 |
| 9C_robust_z | 2 | 1 / 1 |
| 9C_robust_z | 4 | 0 / 83 |
| 9C_robust_z | 9 | 0 / 1 |
| 9C_robust_z | 5 | 1 / 4 |
| 9C_robust_z | 8 | 2 / 2 |
| 9C_rolling_sd | 1 | 0 / 2 |
| 9C_rolling_sd | 7 | 1 / 2 |
| 9C_rolling_sd | 2 | 1 / 1 |
| 9C_rolling_sd | 4 | 81 / 83 |
| 9C_rolling_sd | 9 | 0 / 1 |
| 9C_rolling_sd | 5 | 4 / 4 |
| 9C_rolling_sd | 8 | 2 / 2 |

| Detector | Onset status | Detected / events |
|---|---|---:|
| 9C_robust_z | left censored | 0 / 83 |
| 9C_robust_z | observable | 5 / 12 |
| 9C_rolling_sd | left censored | 81 / 83 |
| 9C_rolling_sd | observable | 8 / 12 |
| local | left censored | 0 / 83 |
| local | observable | 2 / 12 |

## Conclusion

Rolling standard deviation is the best research detector among these frozen choices. It detected 89/95 events while meeting both pooled alarm limits at 0.080 false episodes per normal hour and 0.361% normal seconds flagged. Eight of twelve observable-onset events generated new detections, with median delay 171.5 seconds. Its performance is concentrated in class 4, with 81 detections on one well. Two validation wells individually exceeded 0.25 false episodes per normal hour, at 0.287 and 2.103. The locally initialized Isolation Forest monitored 12 events and detected two, with median delay 59,198 seconds. Stage 9F detected 88 events but exceeded both alarm limits. Independent reliability remains unestablished.

Verification checked exact timestamp and instance alignment, equal exposure within every saved matched comparison, 95 unique event records per detector, and omission of physical delay for left-censored events. No new thresholds, detector fits, or CSV files were created.
