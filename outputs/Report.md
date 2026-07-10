# Flexa Data Science Challenge — Executive Summary

*Generated automatically from the pipeline run on 2026-07-10 18:29. Every figure and chart below is produced directly by the code in this repository — re-running `python run_all.py` regenerates this report from scratch against whatever data is in `data/`.*

## Overview

This project answers two independent questions for the business:

1. **Forecasting** — how much net energy (production minus consumption) will each asset pool have in a given hour, using only information genuinely available at prediction time?
2. **Optimisation** — how much revenue could a battery capture by buying and selling on hourly price swings, and is a bigger battery worth it?

Both are solved end-to-end: data ingestion and quality checks, model/strategy design, and a quantified, test-set-validated result.

---

## Part 1 — Net Energy Forecasting

### 1.1 What this solves

Every hour, each of the company's asset pools produces and consumes electricity; the difference (**net energy** = production − consumption) is what the pool needs to buy or can sell on the market. Knowing that number *ahead of time* — using only information that would genuinely be available at the moment of prediction — is what lets a trading desk plan positions instead of reacting after the fact. This model produces that forecast.

### 1.2 Data quality

- **Pools in the data**: 14 of 16 expected (missing: [6, 12]). Flagged rather than silently patched — see `outputs/task1_data_quality_report.md` for the full breakdown.
- **Timezone integrity verified**: timestamps confirmed genuinely UTC (Irregular day(s) found but they do NOT line up with EU DST transition dates - likely genuine data gaps rather than a timezone issue.) using an automated DST-fingerprint check, not just trusted from the column name — this matters because a silent timezone error would shift every prediction by 1-2 hours without raising any error.
- **Duplicate rows**: 0. **Negative readings**: 0. Neither required cleaning.

See the correlation matrix below for how the input weather variables relate to net energy:

![Feature correlation matrix](task1_correlation_heatmap.png)

**Strongest weather drivers of net energy:**

| Weather variable | Correlation with net energy |
|---|---|
| surface_solar_radiation_downwards | 0.556 |
| direct_solar_radiation | 0.521 |
| temperature | 0.330 |

Solar radiation dominates, consistent with PV production being the main driver of net energy during daylight hours.

### 1.3 Methodology — how the champion model was chosen

A common mistake in forecasting projects is picking the 'best' model by how well it does on the final test set — which quietly turns the test set into part of the training process and overstates how well the model will really generalise. To avoid that, the champion here was selected using **two independent validation strategies that never touch the test set**:

1. **Chronological split** — train on the earliest ~85% of the training window, validate on the most recent ~15%. Mirrors the actual gap between training data and the live forecast period.
2. **Seasonal-analogy split** — train on Sep–Dec 2021, validate on Jan–May 2022 (the same calendar months as the real test period, Jan–May 2023). Checks that the model captures genuine seasonal behaviour, not just short-term momentum.

Four candidate models were compared: a seasonal-naive baseline ('same hour, last week'), a Ridge linear regression, a LightGBM gradient-boosted tree model, and a pool-normalised variant of the LightGBM model (see 1.5 below for why normalisation was needed).

**Validation scoreboard — chronological split:**

|                          |     MAE |    RMSE |
|:-------------------------|--------:|--------:|
| ridge_linear             |  80.446 | 172.763 |
| lightgbm                 | 102.202 | 312.465 |
| seasonal_naive           | 104.877 | 277.802 |
| lightgbm_pool_normalized | 168.706 | 357.091 |

**Validation scoreboard — seasonal-analogy split:**

|                          |     MAE |    RMSE |
|:-------------------------|--------:|--------:|
| lightgbm                 | 101.441 | 298.575 |
| lightgbm_pool_normalized | 111.533 | 299.526 |
| seasonal_naive           | 147.63  | 420.796 |
| ridge_linear             | 750.95  | 797.866 |

⚠️ The two strategies disagreed (chronological: `ridge_linear`, seasonal: `lightgbm`). The chronological split's champion was used as it most closely mirrors the real train/test gap; this disagreement is flagged for visibility rather than hidden.

### 1.4 Final result on the held-out test set

The test set (Jan–May 2023) was touched exactly once, after the champion was already chosen — purely to report how well it generalises to genuinely unseen data.

| Metric | Value |
|---|---|
| Champion model | `ridge_linear` |
| MAE | 186.326 |
| RMSE | 508.706 |
| Bias (mean error) | -18.546 |
| Test-set size | 50,694 hourly observations |

### 1.5 Why per-pool normalisation mattered

Pools differ in scale by roughly two orders of magnitude (see table below). A model trained with a plain absolute-error objective implicitly prioritises getting the *largest* pools right, since their errors dominate the total loss — smaller pools get a worse-fitting model by default. Normalising the target per pool before training (and un-normalising the predictions afterwards) equalises the learning signal across pools, without fragmenting the training data into separate per-pool models (which was tried and performed worse).

|   pool |   count |   mean |    std |     min |     max |   pct_zero |
|-------:|--------:|-------:|-------:|--------:|--------:|-----------:|
|      0 |   15309 | -787.8 | 2968.2 | -6134.9 | 14479.1 |          0 |
|     11 |   15309 | -130.9 | 1249   | -2146.6 |  6823.8 |          0 |
|      7 |   15309 |  -18.4 |  704.8 |  -919.9 |  3708.7 |          0 |
|     10 |   15309 |   28.4 |  502.7 |  -570.2 |  2491.9 |          0 |
|     14 |   15309 |  -14.7 |  454.7 |  -614.4 |  2235.1 |          0 |
|      5 |   15309 |  -16.1 |  429.8 |  -688.6 |  2265.5 |          0 |
|      9 |   15309 |  -38.3 |  406   |  -578.6 |  1982.7 |          0 |
|      3 |   15309 |   -7.7 |  287.5 |  -439.7 |  1529.7 |          0 |
|     15 |   15309 |  -23   |  281.2 |  -445.1 |  1678.6 |          0 |
|      8 |   15309 |    5.2 |  224.1 |  -311   |  1186.5 |          0 |
|     13 |   15309 |    5.9 |  191.6 |  -298.8 |   898.1 |          0 |
|      4 |   15309 |    8   |  173.3 |  -269.1 |   925.9 |          0 |
|      2 |   15309 |   -8.1 |  171.7 |  -257.4 |   920.2 |          0 |
|      1 |   15309 |    0.5 |  145.8 |  -201.3 |   544.4 |          0 |

**Per-pool test-set accuracy (worst 3 vs. best 3):**

Worst-performing:

|   group |    MAE |    RMSE |    n |
|--------:|-------:|--------:|-----:|
|       0 | 917.76 | 1628.02 | 3621 |
|      11 | 393.62 |  714.2  | 3621 |
|       7 | 209.2  |  383.89 | 3621 |

Best-performing:

|   group |   MAE |   RMSE |    n |
|--------:|------:|-------:|-----:|
|       1 | 75.85 | 107.23 | 3621 |
|       4 | 74.61 | 108.15 | 3621 |
|       2 | 73.75 | 107.75 | 3621 |

### 1.7 Supporting files

- `task1_merged_panel.csv` — the clean, merged measurements+weather dataset used for all analysis.
- `task1_predictions.csv` — every test-set prediction, for audit.
- `task1_data_quality_report.md` — full data quality writeup.

---

## Part 2 — Battery Arbitrage Optimisation

### 2.1 What this solves

A battery can profit from hourly electricity price swings by charging when prices are low and discharging when prices are high, as long as it ends each day back at empty (its required state). This analysis computes the **maximum possible arbitrage revenue** a battery could have captured over 2021-09-01 to 2023-05-30, and how much more a larger battery — or a more realistic efficiency assumption — would change that.

Prices in the sample ranged from €-10.06 to €4000.00/MWh (mean €157.06/MWh), with 29 hours of negative prices — a real arbitrage opportunity a battery can directly exploit by charging on the market's own dime.

### 2.2 Methodology

Each calendar day is solved independently as a **mathematical program**: maximise revenue from discharging minus the cost of charging, subject to the battery's power/capacity limits and the constraint that it starts and ends the day empty. This is solved exactly, not with a greedy 'charge at the N cheapest hours' heuristic, because a greedy rule can be wrong once the hour-to-hour state-of-charge coupling matters — e.g. for a 2-hour-capacity battery, the best hours to charge are not always simply the 2 cheapest hours in isolation. See Part 3 below for the exact mathematical formulation and why two different solvers are used depending on the efficiency assumption.

A key data-quality finding: the price file's timestamps are in **local Eastern European time, not UTC**, confirmed by an automated check that found the exact hourly gaps of the EU daylight-saving transitions. Each day was optimised using the market's actual local trading day — using UTC days instead would have shifted day boundaries by 2-3 hours and misrepresented when the market day starts and ends.

### 2.3 Results

**Required configurations (idealized 100% efficiency):**

| Metric | 1 MW / 1 MWh (mandatory) | 1 MW / 2 MWh (optional) |
|---|---|---|
| Solver used | `LinearProgramBatteryOptimizer` | `LinearProgramBatteryOptimizer` |
| Total revenue | €181,561 | €307,419 |
| Mean daily revenue | €285 | €483 |
| Median daily revenue | €220 | €372 |
| Best day | €4,019 | €4,736 |
| Worst day | €17 | €25 |
| Days with negative revenue | 0 | 0 |
| Days simulated | 637 | 637 |

**Doubling capacity from 1 MWh to 2 MWh increases total revenue by €125,857 (69.3%).** This is a sub-linear return (revenue does not double even though capacity does) — expected, since extra capacity captures progressively smaller intraday price spreads once the largest daily swings are already exploited by the smaller battery.

**Efficiency sensitivity run (1 MW / 1 MWh, realistic 90% round-trip efficiency, solved via `MILP_BatteryOptimizer`):**

| Metric | 100% efficiency | 90% efficiency |
|---|---|---|
| Total revenue | €181,561 | €125,121 |

**Dropping round-trip efficiency from 100% to a realistic 90% reduces total revenue by €56,440 (31.1%).** This is not a hypothetical — every MWh cycled through the battery now genuinely loses energy, so part of every arbitrage spread is consumed by the round trip itself rather than captured as revenue.

### 2.4 When does the battery actually trade?

![Hourly charge/discharge profile — 1MW/1MWh](task2_1MW_1MWh_hourly_profile.png)

Charging concentrates in low-price overnight/early-morning hours; discharging concentrates in the evening demand peak — consistent with typical wholesale price shape.

![Example day — price vs. state of charge](task2_1MW_1MWh_example_day.png)

### 2.5 Is revenue seasonally stable?

![Monthly revenue — 1MW/1MWh](task2_1MW_1MWh_monthly_revenue.png)

### 2.6 Caveats for any investment decision

- **Efficiency**: the two required configurations use the idealized 100% assumption; see the 90% sensitivity run above for the realistic picture — round-trip losses are a first-order effect on revenue, not a rounding error.
- **Perfect foresight of prices within each day.** This is a theoretical revenue ceiling (an upper bound), not what a real-time trading strategy operating on forecasts would achieve.
- **No degradation cost modelled.** Cycling wear-and-tear should be netted against these revenue figures for a real investment case (see Part 3, Audit Item 3).
- **Independent daily optimisation.** Each day is solved in isolation with a hard 'empty at midnight' constraint, which forecloses profitable cross-day positions (see Part 3, Audit Item 2).

### 2.7 Supporting files

- `task2_{label}_daily_revenue.csv`, `_hourly_profile.csv`, `_monthly_revenue.csv` — full numeric results per battery config (labels: `1MW_1MWh`, `1MW_2MWh`, `1MW_1MWh_eta90`).
- `task2_{label}_report.md` — narrative report per battery config.

---

## Part 3 — Mathematical Formulation & Quantitative Risk Audit

### 3.1 Decision variables

For each hour $t \in \{0, \dots, T-1\}$ of a trading day (T = 24, or 23/25 on DST transition days):

* $c_t \ge 0$ — charging power drawn from the grid (MW)
* $d_t \ge 0$ — discharging power injected into the grid (MW)
* $S_t \in [0, E_{\max}]$ — state of charge at the end of hour $t$ (MWh)
* $u_t \in \{0, 1\}$ — commitment variable, **used only when efficiency $\eta < 1$** (see 3.3); $u_t=1$ permits charging, $u_t=0$ permits discharging/idle

### 3.2 Common constraints (both solvers)

$$S_t = S_{t-1} + \eta \cdot c_t - \frac{1}{\eta} \cdot d_t, \quad \forall t = 1, \dots, T-1 \qquad S_0 = S_{\text{start}} + \eta \cdot c_0 - \frac{1}{\eta} \cdot d_0$$
$$0 \le c_t \le P_{\max}, \quad 0 \le d_t \le P_{\max}, \quad 0 \le S_t \le E_{\max}$$
$$S_{T-1} = 0 \quad \text{(battery must end the day empty)}$$

### 3.3 Two solvers, chosen automatically by efficiency

**LP** (`LinearProgramBatteryOptimizer`) — used when $\eta = 1.0$:

$$\max_{c_t, d_t, S_t} \sum_{t=0}^{T-1} \left[ (d_t - c_t) \cdot \text{price}_t - \epsilon (d_t + c_t) \right], \quad \epsilon = 10^{-6}$$

$\epsilon$ breaks the tie between 'do nothing' and 'charge+discharge simultaneously', which are objective-equivalent at $\eta=1$.

**MILP** (`MILP_BatteryOptimizer`) — used when $\eta < 1.0$, adding:

$$c_t \le P_{\max} \cdot u_t, \qquad d_t \le P_{\max} \cdot (1 - u_t)$$

At $\eta < 1$, simultaneous charge/discharge can become **strictly more profitable** than doing nothing during negative-price hours (the market pays to consume, twice — once to charge, once to discharge — even after round-trip losses), so the LP's $\epsilon$ tie-break is no longer sufficient; the binary commitment variable makes the loophole infeasible rather than merely unattractive.

**Solver actually used for each run in this report:**

| Battery config | Efficiency | Solver |
|---|---|---|
| `1MW_1MWh` | 100% | `LinearProgramBatteryOptimizer` |
| `1MW_2MWh` | 100% | `LinearProgramBatteryOptimizer` |
| `1MW_1MWh_eta90` | 90% | `MILP_BatteryOptimizer` |

### 3.4 Solve reliability

Every day across every battery configuration solved to optimality — 0 days were excluded from any revenue total.

### 3.5 Structural risks (unchanged by LP vs. MILP)

**Audit Item 1 — Idealized-efficiency loophole: resolved by design, not just documented.** The mutually-exclusive-action loophole described in 3.3 is closed automatically whenever $\eta<1$, because `select_optimizer_for_battery()` routes that case to the MILP solver — this is verified by the solver table in 3.3 above, not merely asserted.

**Audit Item 2 — Independent daily slicing loses cross-day arbitrage.** Fragmenting the horizon into independent 24-hour blocks with a hard $S_{T-1}=0$ constraint means the model cannot hold charge across midnight even when that would be profitable (e.g. prices dip late on day $n$ and spike early on day $n+1$). A rolling-horizon or overlapping-window formulation would recover this, at the cost of solving one larger, coupled problem instead of hundreds of independent small ones.

**Audit Item 3 — No cell degradation cost.** The objective function only counts price-spread cashflow; it applies no penalty for the physical wear caused by charge/discharge cycling. In live trading this would let the strategy chase economically trivial spreads (a few cents/MWh) at real cycling cost. A defensible next step is adding a linear wear term $\sum_t \beta (c_t + d_t)$ to the objective, calibrated against the battery's warranty cycle count and replacement cost — no NPV-impact percentage is quoted here, since one hasn't actually been calculated against this project's data; treat any such figure you see elsewhere as illustrative, not derived.

---

## Summary for decision-makers

- The forecasting model reaches a test-set MAE of **186.33** net-energy units per hour, selected through a methodology that avoids overstating performance via test-set leakage.
- The battery arbitrage strategy captures **€181,561** over the sampled period with the mandatory 1MW/1MWh configuration, **69.3% more** with the larger optional configuration, and **31.1% less** once a realistic 90% efficiency is assumed instead of the idealized 100% — useful evidence for both a capacity-sizing and a efficiency-realism discussion, subject to the caveats in section 2.6.
- The efficiency sensitivity run is solved with a different, purpose-built solver (MILP, see Part 3) than the two idealized-efficiency configurations (LP) — this is not a cosmetic detail: the LP formulation is provably wrong once efficiency < 100% (see Part 3, section 3.3) for the reasons explained there.
- All numbers above are reproducible from the code and the input data; no manual/ad-hoc adjustments were made to any figure in this report, and any day that failed to solve to optimality is disclosed in Part 3 rather than silently dropped.
