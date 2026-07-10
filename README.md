# Flexa Data Science Challenge — Submission

Two independent, object-oriented Python pipelines:

- **Task 1** — forecast hourly net energy (production − consumption) for
  14 residential pools (without pool 6 and 12), Jan–May 2023.
- **Task 2** — find the profit-maximising daily battery charge/discharge
  schedule against historical wholesale electricity prices under varying efficiency configurations.

Each task has its own detailed README (`task1_forecasting/README.md`,
`task2_optimization/README.md`) with design rationale, full results, data
quality findings, and known limitations. This top-level README covers
environment setup, how to run everything robustly, and a summary of headline
results.

## Project structure

```text
├── README.md                  <- you are here
├── requirements.txt            <- single dependency list for both tasks
├── setup.sh / setup.bat        <- virtual environment bootstrap 
├── run_all.py                  <- UNIFIED ENTRY POINT: runs Task 1 then Task 2
├── task1_main.py               <- internal execution logic
├── task2_main.py             
├── common/
│   └── timezone_utils.py        # audit_timestamp_timezone(), convert_local_to_utc()
│                                 #   shared by both tasks
├── tests/
│   └── test_timezone_utils.py    # unit tests for the shared timezone utility
├── data/
│   ├── 1_measurements.csv
│   ├── 1_weather.csv
│   └── 2_electricity_prices.csv
├── outputs/                    <- all generated CSVs/plots/reports land here
├── task1_forecasting/
│   ├── data_loader.py           # MeasurementsWeatherLoader, DataQualityReport
│   ├── feature_engineering.py   # FeatureEngineer
│   ├── models.py                 # BaseForecaster (ABC) + concrete models
│   ├── evaluation.py              # ForecastEvaluator
│   ├── pipeline.py                 # ForecastingPipeline (orchestration)
└── task2_optimization/
    ├── data_loader.py             # PriceLoader
    ├── battery.py                 # Battery (physical constraints)
    ├── optimizer.py                 # BaseOptimizer (ABC) + LP/MILP optimizers
    ├── evaluation.py                 # RevenueEvaluator

## Environment setup (virtual environment required)

**Linux / macOS:**

```bash
bash setup.sh
source flexa_env/bin/activate
```
Both scripts create a `flexa_env/` virtual environment in the project root and 
install everything in `requirements.txt` (pandas, numpy, scikit-learn, 
lightgbm, pulp, matplotlib) into it. Nothing is installed globally.

If you'd rather do it manually:

```bash
python3 -m venv flexa_env
source flexa_env/bin/activate        #flexa_env\Scripts\activate on Windows
pip install -r requirements.txt
```


## Execution Instructions (Important)

To evaluate the entire pipeline locally without path resolution or namespace issues, **ensure your terminal's current working directory is at the project root** (where this `README.md` is located), then execute the unified entry script:

```bash
python run_all.py
```

This script sequentially executes Task 1's full pipeline (data load → features → train 3 models → evaluate) followed by Task 2's full pipeline (load prices → solve daily LP for both battery sizes → evaluate). All CSVs, metrics, and plots will be cleanly generated and saved to the `outputs/` directory.

*(Note: Path resolution is handled dynamically via `pathlib` within the pipeline. To guarantee execution stability, please strictly use `run_all.py` from the root directory rather than running sub-module scripts directly from within their respective folders.)*

## Running the tests
```bash
python -m pytest tests/
```
# or, without pytest:
```bash
python tests/test_timezone_utils.py
```

## Timezone handling (shared utility)

`common/timezone_utils.py` provides two reusable, unit-tested functions
used by both tasks' data loaders on every load:

* **`audit_timestamp_timezone(series)`** — inspects an hourly timestamp
series and reports whether its gap pattern is consistent with genuine
UTC or with local civil time that observes DST (by checking whether
irregular-hour-count days fall exactly on the EU's last-Sunday-of-
March/October transition dates). Both task loaders call this
automatically and log the verdict; Task 1's `DataQualityReport` records
it, and `PriceLoader` raises a warning if the result ever contradicts
the stated assumption.
* **`convert_local_to_utc(series, tz)`** — converts a local-time series to
UTC, correctly handling the DST spring-forward gap (marks it `NaT`) and
fall-back ambiguity (configurable, defaults to the earlier/summer-time
instance). Wired into `PriceLoader.load(add_utc_column=True)` as an
**opt-in** column — Task 2's per-day optimisation deliberately keeps
using the local calendar day for grouping (that's the real trading-day
boundary), so this conversion is available for anyone wanting to merge
price data with Task 1's UTC-based panel, without silently changing
Task 2's day boundaries.

Building and testing this utility surfaced a genuine, easy-to-miss data
quirk worth calling out: the price file's actual DST gap sits at local
`02:00`, but the real IANA rule for Estonia's EET zone places it at
`03:00` (the EU-wide transition instant, 01:00 UTC, lands on a different
local hour for EET vs. CET zones). This suggests the source file was
generated with a simplified/generic DST rule rather than the real
Baltic-specific one. It's a 2-rows-a-year edge case that doesn't affect
either task's core results (Task 2 never uses the converted UTC column
for its day grouping) — documented and regression-tested in
`tests/test_timezone_utils.py` rather than silently patched.
