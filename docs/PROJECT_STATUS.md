# Project status

**Phases 3 and 4 complete.** Phases 1 and 2 were approved. EDA used all 453 training recordings. Statistical diagnostics used six independent 20-minute training segments. Five of 12 native series supported level stationarity under both tests and one additional series did so after differencing. No tested series supported recurring 5–150 s seasonality. The [analysis report](PHASE_03_04_REPORT.md) documents the results and preliminary model candidates.

The real-only baseline uses classes 0, 2, 7 and 8, the existing seed-42 well split, and native one-second processing. All 666 recordings are preserved individually. The binary model's shared channels are P-TPT and T-TPT. A 60-second input is complete for 62 events from 17 wells at both the 300-second and 60-second horizons.

Training, validation and test contain 18, 4 and 4 distinct wells and 47, 4 and 11 eligible events. Validation lacks an eligible class-2 event and test lacks an eligible class-8 event. Later reporting must retain these denominators. The manifest identifies interval ownership and preserves event onsets.

The [Phase 2 report](PHASE_02_REPORT.md) contains the selection evidence, overlap rule, sampling comparison and tests. The [Phase 1 report](PHASE_01_REPORT.md) records the full audit. Both analysis notebooks have executed. Model fitting, evaluation and supervised feature generation remain pending.

