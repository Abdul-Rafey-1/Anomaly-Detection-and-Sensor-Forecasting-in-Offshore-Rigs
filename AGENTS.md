# Project conventions

Use the repository's Python environment and config.yaml. Keep student-facing code readable. Read docs/PROJECT_STATUS.md before starting a phase. Stop at the current approval boundary.

Treat dataset/ as read-only. Read selected Parquet fields one instance at a time. Keep instance IDs, timestamps, source and labels intact. Record counts and eligibility rules explicitly. Separate missing sensors, flat signals, fault annotations and operational state.

For later modelling, split by well and recording before fitting transforms or constructing windows. Keep synthetic sources out of real evaluation. Only use information available at the prediction time. Implement only the approved methods in docs/PROJECT_PLAN.md. Never commit or push automatically.

