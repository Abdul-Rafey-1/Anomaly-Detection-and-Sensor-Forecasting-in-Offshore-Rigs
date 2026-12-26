# Fault Forecasting and Anomaly Detection in Offshore Oil Wells

## Interactive results dashboard

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit. The overview and six module pages use
saved reports, result tables and figures from `docs/` and `outputs/`.
The raw Petrobras dataset is not needed to browse the dashboard.

## Final project documents

- [Detailed final project report](docs/FINAL_PROJECT_REPORT.pdf) ([Word](docs/FINAL_PROJECT_REPORT.docx), [Markdown source](docs/FINAL_PROJECT_REPORT.md)). The report includes the Air University title page, separate relevant plots, methods, results and limitations.
- [Time series concepts explained](docs/TIME_SERIES_CONCEPTS.docx).
- Module A: [sensor forecasting](docs/MODULE_A_SUMMARY.md). Module B: [fault forecasting conclusion](docs/PHASE_08F_REPORT.md). Module C: [final anomaly detector comparison](docs/FINAL_MODULE_C_COMPARISON.md).

The report distinguishes the earlier supplementary test results from repeatedly examined validation results. Module C's six reserved test wells were not evaluated.

A university time-series project using Petrobras 3W. Phase 1 inventories the local recordings, examines signal quality and measures how much labelled normal history precedes each fault. See [the Phase 1 report](docs/PHASE_01_REPORT.md), [status](docs/PROJECT_STATUS.md) and [project plan](docs/PROJECT_PLAN.md).

## Run Phase 1

From the repository root in PowerShell, with Python 3.14 and the original dataset under `dataset/<class>/*.parquet`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.audit
.\.venv\Scripts\python.exe -m src.figures
.\.venv\Scripts\python.exe -m src.validate
```

On a fresh checkout, first run `py -3.14 -m venv .venv`. In a notebook editor select this environment as the kernel and open [the dataset walkthrough](notebooks/01_dataset_understanding.ipynb). It reads the saved tables by default. The configuration sets paths, candidate windows/horizons and the descriptive flatline threshold.

## Repository layout

Phase 2 prepares the approved real recordings and assigns each well to one split.
The [Phase 2 report](docs/PHASE_02_REPORT.md) includes the commands to regenerate and
validate the processed files. Open the [preprocessing notebook](notebooks/02_data_preprocessing.ipynb)
to inspect the results.

- `src/` contains the selective loader, audit and chart code.
- `outputs/tables/` holds the recording inventory, schema, sensor and label counts and forecasting eligibility. `outputs/figures/` holds presentation PNGs.
- `data/processed/` contains the individual Phase 2 recordings. `models/` holds local model artifacts and `dashboard/` contains the Streamlit presentation.
- `docs/` contains findings, decisions and status.

Data attribution: Petrobras 3W Dataset, distributed under CC BY 4.0. Keep the original dataset and its licence locally. [Petrobras 3W](https://github.com/petrobras/3W)

