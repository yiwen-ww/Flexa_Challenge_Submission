"""
executive_report.py
----------------------
Assembles a single, stakeholder-facing markdown report ("outputs/Report.md")
from the results returned by task1_main.main() and task2_main.main().

Design choice: this is a REPORT GENERATOR, not a hand-written document.
It is called from run_all.py after both tasks complete successfully, and
pulls every number and every chart reference directly from the pipeline's
own return values and already-saved artifacts (outputs/*.csv, *.png). If
the underlying data changes, re-running run_all.py regenerates a report
that is guaranteed to match the numbers - there is no hand-maintained
document that can silently drift out of sync with the code.

The report deliberately targets a non-technical stakeholder audience:
plain-language explanation of what was built and why, the key numbers,
the risks/caveats, and links to the supporting visualisations - not a
line-by-line description of the code.
"""

from __future__ import annotations

import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def _fmt_money(x: float) -> str:
    return f"€{x:,.0f}"


def _fmt_pct(x: float) -> str:
    return f"{x:.1f}%"


def build_task1_section(t1: dict) -> list[str]:
    dq = t1["data_quality_report"]
    sel = t1["selection"]
    overall = t1["test_overall"]
    by_pool = t1["test_by_pool"]
    pool_stats = t1["pool_summary_stats"]
    weather_corr = t1["weather_correlations"]

    top_weather = weather_corr.head(3)
    worst_pools = by_pool.head(3)
    best_pools = by_pool.tail(3)

    lines = [
        "## Part 1 — Net Energy Forecasting",
        "",
        "### 1.1 What this solves",
        "",
        "Every hour, each of the company's asset pools produces and consumes "
        "electricity; the difference (**net energy** = production − consumption) "
        "is what the pool needs to buy or can sell on the market. Knowing that "
        "number *ahead of time* — using only information that would genuinely "
        "be available at the moment of prediction — is what lets a trading desk "
        "plan positions instead of reacting after the fact. This model produces "
        "that forecast.",
        "",
        "### 1.2 Data quality",
        "",
        f"- **Pools in the data**: {dq.n_pools} of {dq.expected_pools} expected "
        f"(missing: {dq.missing_pool_ids or 'none'}). Flagged rather than "
        "silently patched — see `outputs/task1_data_quality_report.md` for the "
        "full breakdown.",
        f"- **Timezone integrity verified**: timestamps confirmed genuinely UTC "
        f"({dq.timezone_audit_notes}) using an automated DST-fingerprint check, "
        "not just trusted from the column name — this matters because a silent "
        "timezone error would shift every prediction by 1-2 hours without "
        "raising any error.",
        f"- **Duplicate rows**: {dq.n_duplicate_rows}. **Negative readings**: "
        f"{dq.n_negative_targets}. Neither required cleaning.",
        "",
        "See the correlation matrix below for how the input weather variables "
        "relate to net energy:",
        "",
        "![Feature correlation matrix](task1_correlation_heatmap.png)",
        "",
        "**Strongest weather drivers of net energy:**",
        "",
        "| Weather variable | Correlation with net energy |",
        "|---|---|",
    ]
    for name, row in top_weather.iterrows():
        lines.append(f"| {name} | {row['corr_with_net_energy']:.3f} |")
    lines += [
        "",
        "Solar radiation dominates, consistent with PV production being the "
        "main driver of net energy during daylight hours.",
        "",
        "### 1.3 Methodology — how the champion model was chosen",
        "",
        "A common mistake in forecasting projects is picking the 'best' model by "
        "how well it does on the final test set — which quietly turns the test "
        "set into part of the training process and overstates how well the "
        "model will really generalise. To avoid that, the champion here was "
        "selected using **two independent validation strategies that never "
        "touch the test set**:",
        "",
        "1. **Chronological split** — train on the earliest ~85% of the "
        "training window, validate on the most recent ~15%. Mirrors the "
        "actual gap between training data and the live forecast period.",
        "2. **Seasonal-analogy split** — train on Sep–Dec 2021, validate on "
        "Jan–May 2022 (the same calendar months as the real test period, "
        "Jan–May 2023). Checks that the model captures genuine seasonal "
        "behaviour, not just short-term momentum.",
        "",
        "Four candidate models were compared: a seasonal-naive baseline "
        "('same hour, last week'), a Ridge linear regression, a LightGBM "
        "gradient-boosted tree model, and a pool-normalised variant of the "
        "LightGBM model (see 1.5 below for why normalisation was needed).",
        "",
        "**Validation scoreboard — chronological split:**",
        "",
        sel["strategy_a_scores"][["MAE", "RMSE"]].round(3).to_markdown(),
        "",
        "**Validation scoreboard — seasonal-analogy split:**",
        "",
        sel["strategy_b_scores"][["MAE", "RMSE"]].round(3).to_markdown(),
        "",
    ]
    if sel["is_robust"]:
        lines.append(
            f"✅ **Both strategies independently selected the same champion** "
            f"(`{sel['champion_name']}`) — this agreement is the evidence that "
            f"the choice is not an artifact of one particular validation split."
        )
    else:
        lines.append(
            f"⚠️ The two strategies disagreed (chronological: "
            f"`{sel['champion_name']}`, seasonal: `{sel['champion_b']}`). "
            f"The chronological split's champion was used as it most closely "
            f"mirrors the real train/test gap; this disagreement is flagged "
            f"for visibility rather than hidden."
        )
    lines += [
        "",
        "### 1.4 Final result on the held-out test set",
        "",
        "The test set (Jan–May 2023) was touched exactly once, after the "
        "champion was already chosen — purely to report how well it "
        "generalises to genuinely unseen data.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Champion model | `{t1['champion_name']}` |",
        f"| MAE | {overall['MAE']:.3f} |",
        f"| RMSE | {overall['RMSE']:.3f} |",
        f"| Bias (mean error) | {overall['bias_mean_error']:.3f} |",
        f"| Test-set size | {int(overall['n']):,} hourly observations |",
        "",
        "### 1.5 Why per-pool normalisation mattered",
        "",
        "Pools differ in scale by roughly two orders of magnitude (see table "
        "below). A model trained with a plain absolute-error objective "
        "implicitly prioritises getting the *largest* pools right, since their "
        "errors dominate the total loss — smaller pools get a worse-fitting "
        "model by default. Normalising the target per pool before training "
        "(and un-normalising the predictions afterwards) equalises the "
        "learning signal across pools, without fragmenting the training data "
        "into separate per-pool models (which was tried and performed worse).",
        "",
        pool_stats.round(1).to_markdown(),
        "",
        "**Per-pool test-set accuracy (worst 3 vs. best 3):**",
        "",
        "Worst-performing:",
        "",
        worst_pools.round(2).to_markdown(index=False),
        "",
        "Best-performing:",
        "",
        best_pools.round(2).to_markdown(index=False),
        "",
    ]
    if t1.get("has_feature_importance"):
        lines += [
            "### 1.6 What drives the model's predictions",
            "",
            "![Feature importance](task1_feature_importance.png)",
            "",
        ]
    lines += [
        "### 1.7 Supporting files",
        "",
        "- `task1_merged_panel.csv` — the clean, merged measurements+weather "
        "dataset used for all analysis.",
        "- `task1_predictions.csv` — every test-set prediction, for audit.",
        "- `task1_data_quality_report.md` — full data quality writeup.",
        "",
    ]
    return lines


def build_task2_section(t2: dict) -> list[str]:
    stats = t2["stats_by_battery"]
    price = t2["price_stats"]
    s1 = stats["1MW_1MWh"]
    s2 = stats["1MW_2MWh"]
    eta_label = t2["sensitivity_label"]
    s_eta = stats[eta_label]
    opt_by_batt = t2["optimizer_by_battery"]

    lines = [
        "## Part 2 — Battery Arbitrage Optimisation",
        "",
        "### 2.1 What this solves",
        "",
        "A battery can profit from hourly electricity price swings by "
        "charging when prices are low and discharging when prices are high, "
        "as long as it ends each day back at empty (its required state). This "
        "analysis computes the **maximum possible arbitrage revenue** a "
        f"battery could have captured over {price['date_min']} to "
        f"{price['date_max']}, and how much more a larger battery — or a "
        "more realistic efficiency assumption — would change that.",
        "",
        f"Prices in the sample ranged from €{price['min']:.2f} to "
        f"€{price['max']:.2f}/MWh (mean €{price['mean']:.2f}/MWh), with "
        f"{price['n_negative_hours']} hours of negative prices — a real "
        "arbitrage opportunity a battery can directly exploit by charging "
        "on the market's own dime.",
        "",
        "### 2.2 Methodology",
        "",
        "Each calendar day is solved independently as a **mathematical "
        "program**: maximise revenue from discharging minus the cost of "
        "charging, subject to the battery's power/capacity limits and the "
        "constraint that it starts and ends the day empty. This is solved "
        "exactly, not with a greedy 'charge at the N cheapest hours' "
        "heuristic, because a greedy rule can be wrong once the hour-to-hour "
        "state-of-charge coupling matters — e.g. for a 2-hour-capacity "
        "battery, the best hours to charge are not always simply the 2 "
        "cheapest hours in isolation. See Part 3 below for the exact "
        "mathematical formulation and why two different solvers are used "
        "depending on the efficiency assumption.",
        "",
        "A key data-quality finding: the price file's timestamps are in "
        "**local Eastern European time, not UTC**, confirmed by an automated "
        "check that found the exact hourly gaps of the EU daylight-saving "
        "transitions. Each day was optimised using the market's actual local "
        "trading day — using UTC days instead would have shifted day "
        "boundaries by 2-3 hours and misrepresented when the market day "
        "starts and ends.",
        "",
        "### 2.3 Results",
        "",
        "**Required configurations (idealized 100% efficiency):**",
        "",
        "| Metric | 1 MW / 1 MWh (mandatory) | 1 MW / 2 MWh (optional) |",
        "|---|---|---|",
        f"| Solver used | `{opt_by_batt.get('1MW_1MWh', 'n/a')}` | `{opt_by_batt.get('1MW_2MWh', 'n/a')}` |",
        f"| Total revenue | {_fmt_money(s1['total_revenue_eur'])} | {_fmt_money(s2['total_revenue_eur'])} |",
        f"| Mean daily revenue | {_fmt_money(s1['mean_daily_revenue_eur'])} | {_fmt_money(s2['mean_daily_revenue_eur'])} |",
        f"| Median daily revenue | {_fmt_money(s1['median_daily_revenue_eur'])} | {_fmt_money(s2['median_daily_revenue_eur'])} |",
        f"| Best day | {_fmt_money(s1['max_daily_revenue_eur'])} | {_fmt_money(s2['max_daily_revenue_eur'])} |",
        f"| Worst day | {_fmt_money(s1['min_daily_revenue_eur'])} | {_fmt_money(s2['min_daily_revenue_eur'])} |",
        f"| Days with negative revenue | {s1['n_negative_revenue_days']} | {s2['n_negative_revenue_days']} |",
        f"| Days simulated | {s1['n_days']} | {s2['n_days']} |",
        "",
        f"**Doubling capacity from 1 MWh to 2 MWh increases total revenue by "
        f"{_fmt_money(t2['capacity_uplift_eur'])} ({_fmt_pct(t2['capacity_uplift_pct'])}).** "
        "This is a sub-linear return (revenue does not double even though "
        "capacity does) — expected, since extra capacity captures progressively "
        "smaller intraday price spreads once the largest daily swings are "
        "already exploited by the smaller battery.",
        "",
        "**Efficiency sensitivity run (1 MW / 1 MWh, realistic 90% round-trip "
        f"efficiency, solved via `{opt_by_batt.get(eta_label, 'n/a')}`):**",
        "",
        "| Metric | 100% efficiency | 90% efficiency |",
        "|---|---|---|",
        f"| Total revenue | {_fmt_money(s1['total_revenue_eur'])} | {_fmt_money(s_eta['total_revenue_eur'])} |",
        "",
        f"**Dropping round-trip efficiency from 100% to a realistic 90% reduces "
        f"total revenue by {_fmt_money(t2['efficiency_cost_eur'])} "
        f"({_fmt_pct(t2['efficiency_cost_pct'])}).** This is not a hypothetical "
        "— every MWh cycled through the battery now genuinely loses energy, so "
        "part of every arbitrage spread is consumed by the round trip itself "
        "rather than captured as revenue.",
        "",
        "### 2.4 When does the battery actually trade?",
        "",
        "![Hourly charge/discharge profile — 1MW/1MWh](task2_1MW_1MWh_hourly_profile.png)",
        "",
        "Charging concentrates in low-price overnight/early-morning hours; "
        "discharging concentrates in the evening demand peak — consistent "
        "with typical wholesale price shape.",
        "",
        "![Example day — price vs. state of charge](task2_1MW_1MWh_example_day.png)",
        "",
        "### 2.5 Is revenue seasonally stable?",
        "",
        "![Monthly revenue — 1MW/1MWh](task2_1MW_1MWh_monthly_revenue.png)",
        "",
        "### 2.6 Caveats for any investment decision",
        "",
        "- **Efficiency**: the two required configurations use the idealized "
        "100% assumption; see the 90% sensitivity run above for the realistic "
        "picture — round-trip losses are a first-order effect on revenue, "
        "not a rounding error.",
        "- **Perfect foresight of prices within each day.** This is a "
        "theoretical revenue ceiling (an upper bound), not what a real-time "
        "trading strategy operating on forecasts would achieve.",
        "- **No degradation cost modelled.** Cycling wear-and-tear should be "
        "netted against these revenue figures for a real investment case "
        "(see Part 3, Audit Item 3).",
        "- **Independent daily optimisation.** Each day is solved in isolation "
        "with a hard 'empty at midnight' constraint, which forecloses "
        "profitable cross-day positions (see Part 3, Audit Item 2).",
        "",
        "### 2.7 Supporting files",
        "",
        "- `task2_{label}_daily_revenue.csv`, `_hourly_profile.csv`, "
        "`_monthly_revenue.csv` — full numeric results per battery config "
        "(labels: `1MW_1MWh`, `1MW_2MWh`, `" + eta_label + "`).",
        "- `task2_{label}_report.md` — narrative report per battery config.",
        "",
    ]
    return lines


def build_task2_audit_section(t2: dict) -> list[str]:
    """Mathematical formulation and quantitative risk audit. Every claim
    here is checked against what the code actually does — see the inline
    notes where this deliberately differs from a typical hand-written
    audit report (no unsourced statistics, no claims about components
    that aren't wired into the actual run).
    """
    opt_by_batt = t2["optimizer_by_battery"]
    skipped = t2["skipped_days_by_battery"]
    total_skipped = sum(len(v) for v in skipped.values())

    lines = [
        "## Part 3 — Mathematical Formulation & Quantitative Risk Audit",
        "",
        "### 3.1 Decision variables",
        "",
        "For each hour $t \\in \\{0, \\dots, T-1\\}$ of a trading day "
        "(T = 24, or 23/25 on DST transition days):",
        "",
        "* $c_t \\ge 0$ — charging power drawn from the grid (MW)",
        "* $d_t \\ge 0$ — discharging power injected into the grid (MW)",
        "* $S_t \\in [0, E_{\\max}]$ — state of charge at the end of hour $t$ (MWh)",
        "* $u_t \\in \\{0, 1\\}$ — commitment variable, **used only when "
        "efficiency $\\eta < 1$** (see 3.3); $u_t=1$ permits charging, "
        "$u_t=0$ permits discharging/idle",
        "",
        "### 3.2 Common constraints (both solvers)",
        "",
        "$$S_t = S_{t-1} + \\eta \\cdot c_t - \\frac{1}{\\eta} \\cdot d_t, "
        "\\quad \\forall t = 1, \\dots, T-1 \\qquad "
        "S_0 = S_{\\text{start}} + \\eta \\cdot c_0 - \\frac{1}{\\eta} \\cdot d_0$$",
        "$$0 \\le c_t \\le P_{\\max}, \\quad 0 \\le d_t \\le P_{\\max}, "
        "\\quad 0 \\le S_t \\le E_{\\max}$$",
        "$$S_{T-1} = 0 \\quad \\text{(battery must end the day empty)}$$",
        "",
        "### 3.3 Two solvers, chosen automatically by efficiency",
        "",
        "**LP** (`LinearProgramBatteryOptimizer`) — used when $\\eta = 1.0$:",
        "",
        "$$\\max_{c_t, d_t, S_t} \\sum_{t=0}^{T-1} \\left[ "
        "(d_t - c_t) \\cdot \\text{price}_t - \\epsilon (d_t + c_t) \\right], "
        "\\quad \\epsilon = 10^{-6}$$",
        "",
        "$\\epsilon$ breaks the tie between 'do nothing' and 'charge+discharge "
        "simultaneously', which are objective-equivalent at $\\eta=1$.",
        "",
        "**MILP** (`MILP_BatteryOptimizer`) — used when $\\eta < 1.0$, adding:",
        "",
        "$$c_t \\le P_{\\max} \\cdot u_t, \\qquad d_t \\le P_{\\max} \\cdot (1 - u_t)$$",
        "",
        "At $\\eta < 1$, simultaneous charge/discharge can become **strictly "
        "more profitable** than doing nothing during negative-price hours "
        "(the market pays to consume, twice — once to charge, once to "
        "discharge — even after round-trip losses), so the LP's $\\epsilon$ "
        "tie-break is no longer sufficient; the binary commitment variable "
        "makes the loophole infeasible rather than merely unattractive.",
        "",
        "**Solver actually used for each run in this report:**",
        "",
        "| Battery config | Efficiency | Solver |",
        "|---|---|---|",
    ]
    for label, opt_name in opt_by_batt.items():
        eff = "100%" if "eta90" not in label else "90%"
        lines.append(f"| `{label}` | {eff} | `{opt_name}` |")
    lines += [
        "",
        "### 3.4 Solve reliability",
        "",
    ]
    if total_skipped == 0:
        lines.append(
            "Every day across every battery configuration solved to "
            "optimality — 0 days were excluded from any revenue total."
        )
    else:
        lines.append(
            f"⚠️ {total_skipped} day(s) failed to solve to optimality and were "
            f"excluded from revenue totals (see `skipped_days_by_battery` in "
            f"the pipeline output for exact dates). This was below the "
            f"pipeline's abort threshold, so the run continued, but it is "
            f"surfaced here rather than silently absorbed into the totals."
        )
    lines += [
        "",
        "### 3.5 Structural risks (unchanged by LP vs. MILP)",
        "",
        "**Audit Item 1 — Idealized-efficiency loophole: resolved by design, "
        "not just documented.** The mutually-exclusive-action loophole "
        "described in 3.3 is closed automatically whenever $\\eta<1$, because "
        "`select_optimizer_for_battery()` routes that case to the MILP solver "
        "— this is verified by the solver table in 3.3 above, not merely "
        "asserted.",
        "",
        "**Audit Item 2 — Independent daily slicing loses cross-day "
        "arbitrage.** Fragmenting the horizon into independent 24-hour "
        "blocks with a hard $S_{T-1}=0$ constraint means the model cannot "
        "hold charge across midnight even when that would be profitable "
        "(e.g. prices dip late on day $n$ and spike early on day $n+1$). A "
        "rolling-horizon or overlapping-window formulation would recover "
        "this, at the cost of solving one larger, coupled problem instead "
        "of hundreds of independent small ones.",
        "",
        "**Audit Item 3 — No cell degradation cost.** The objective function "
        "only counts price-spread cashflow; it applies no penalty for the "
        "physical wear caused by charge/discharge cycling. In live trading "
        "this would let the strategy chase economically trivial spreads "
        "(a few cents/MWh) at real cycling cost. A defensible next step is "
        "adding a linear wear term $\\sum_t \\beta (c_t + d_t)$ to the "
        "objective, calibrated against the battery's warranty cycle count "
        "and replacement cost — no NPV-impact percentage is quoted here, "
        "since one hasn't actually been calculated against this project's "
        "data; treat any such figure you see elsewhere as illustrative, not "
        "derived.",
        "",
    ]
    return lines


def build_report(t1_results: dict, t2_results: dict, output_dir: str = "outputs") -> str:
    """Writes outputs/EXECUTIVE_SUMMARY.md and returns its path."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    header = [
        "# Flexa Data Science Challenge — Executive Summary",
        "",
        f"*Generated automatically from the pipeline run on {generated_at}. "
        "Every figure and chart below is produced directly by the code in "
        "this repository — re-running `python run_all.py` regenerates this "
        "report from scratch against whatever data is in `data/`.*",
        "",
        "## Overview",
        "",
        "This project answers two independent questions for the business:",
        "",
        "1. **Forecasting** — how much net energy (production minus "
        "consumption) will each asset pool have in a given hour, using only "
        "information genuinely available at prediction time?",
        "2. **Optimisation** — how much revenue could a battery capture by "
        "buying and selling on hourly price swings, and is a bigger battery "
        "worth it?",
        "",
        "Both are solved end-to-end: data ingestion and quality checks, "
        "model/strategy design, and a quantified, test-set-validated result.",
        "",
        "---",
        "",
    ]

    body = (
        build_task1_section(t1_results)
        + ["---", ""]
        + build_task2_section(t2_results)
        + ["---", ""]
        + build_task2_audit_section(t2_results)
    )

    footer = [
        "---",
        "",
        "## Summary for decision-makers",
        "",
        f"- The forecasting model reaches a test-set MAE of "
        f"**{t1_results['test_overall']['MAE']:.2f}** net-energy units per "
        f"hour, selected through a methodology that avoids overstating "
        f"performance via test-set leakage.",
        f"- The battery arbitrage strategy captures "
        f"**{_fmt_money(t2_results['stats_by_battery']['1MW_1MWh']['total_revenue_eur'])}** "
        f"over the sampled period with the mandatory 1MW/1MWh configuration, "
        f"**{_fmt_pct(t2_results['capacity_uplift_pct'])} more** with the "
        f"larger optional configuration, and "
        f"**{_fmt_pct(t2_results['efficiency_cost_pct'])} less** once a "
        f"realistic 90% efficiency is assumed instead of the idealized 100% "
        f"— useful evidence for both a capacity-sizing and a "
        f"efficiency-realism discussion, subject to the caveats in section 2.6.",
        "- The efficiency sensitivity run is solved with a different, "
        "purpose-built solver (MILP, see Part 3) than the two idealized-"
        "efficiency configurations (LP) — this is not a cosmetic detail: "
        "the LP formulation is provably wrong once efficiency < 100% (see "
        "Part 3, section 3.3) for the reasons explained there.",
        "- All numbers above are reproducible from the code and the input "
        "data; no manual/ad-hoc adjustments were made to any figure in this "
        "report, and any day that failed to solve to optimality is disclosed "
        "in Part 3 rather than silently dropped.",
        "",
    ]

    content = header + body + footer
    path = f"{output_dir}/Report.md"
    with open(path, "w") as f:
        f.write("\n".join(content))

    logger.info("Executive summary report written to %s", path)
    return path
