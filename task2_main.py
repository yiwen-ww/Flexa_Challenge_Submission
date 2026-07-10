"""
main.py (Task 2)
------------------
Entry point. Run with:

    python task2_main.py

from the project root directory. Solves the battery-arbitrage optimisation
for every day in the price history, for the two required battery
configurations (mandatory 1MW/1MWh, optional 1MW/2MWh - both at the
idealised efficiency=1.0 assumption), plus one additional efficiency
sensitivity run (1MW/1MWh at 90% round-trip efficiency) that exercises the
MILP solver path for real (see task2_optimization/optimizer.py's module
docstring for why efficiency<1 needs MILP rather than LP). Prints summary
statistics and saves plots + CSVs + a combined markdown report to outputs/.

`run_for_battery()` is the single code path that produces every CSV/PNG
for a given battery config; the executive report (see executive_report.py)
only assembles narrative text and links to those already-generated files.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from task2_optimization.battery import Battery
from task2_optimization.data_loader import PriceLoader
from task2_optimization.evaluation import RevenueEvaluator
from task2_optimization.optimizer import PortfolioOptimizer, select_optimizer_for_battery
from task2_optimization.reporting import Task2Reporter

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def run_for_battery(prices: pd.DataFrame, battery: Battery, label: str):
    optimizer = select_optimizer_for_battery(battery)
    logger.info(
        "Solving daily schedule for %s using %s ...",
        battery.describe(), optimizer.__class__.__name__,
    )

    portfolio = PortfolioOptimizer(optimizer, battery)
    daily_summary = portfolio.run(prices)
    hourly = portfolio.all_hourly_schedules()

    evaluator = RevenueEvaluator(daily_summary, hourly)
    stats = evaluator.overall_stats()
    profile = evaluator.hourly_charge_discharge_profile()
    monthly = evaluator.monthly_revenue()

    logger.info("[%s] Overall stats: %s", label, stats)

    daily_summary.to_csv(f"outputs/task2_{label}_daily_revenue.csv", index=False)
    profile.to_csv(f"outputs/task2_{label}_hourly_profile.csv")
    monthly.to_csv(f"outputs/task2_{label}_monthly_revenue.csv", index=False)

    _plot_hourly_profile(profile, label)
    _plot_monthly_revenue(monthly, label)
    _plot_example_day(hourly, label)

    return {
        "stats": stats,
        "daily_summary": daily_summary,
        "profile": profile,
        "optimizer_class": optimizer.__class__.__name__,
        "battery": battery,
        "skipped_days": portfolio.skipped_days_,
    }


def _plot_hourly_profile(profile: pd.DataFrame, label: str):
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.bar(profile.index - 0.2, profile["avg_charge_mw"], width=0.4, label="avg charge (MW)", color="#1f77b4")
    ax1.bar(profile.index + 0.2, profile["avg_discharge_mw"], width=0.4, label="avg discharge (MW)", color="#d62728")
    ax1.set_xlabel("Hour of day (local)")
    ax1.set_ylabel("Average power (MW)")
    ax1.set_xticks(range(0, 24))
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(profile.index, profile["avg_price_eur_mwh"], color="black", marker="o", markersize=3, label="avg price")
    ax2.set_ylabel("Average price (EUR/MWh)")

    plt.title(f"Average charge/discharge by hour of day - {label}")
    fig.tight_layout()
    fig.savefig(f"outputs/task2_{label}_hourly_profile.png", dpi=130)
    plt.close(fig)


def _plot_monthly_revenue(monthly: pd.DataFrame, label: str):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(monthly["month"].astype(str), monthly["revenue_eur"], color="#2ca02c")
    ax.set_ylabel("Revenue (EUR)")
    ax.set_title(f"Monthly battery-arbitrage revenue - {label}")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(f"outputs/task2_{label}_monthly_revenue.png", dpi=130)
    plt.close(fig)


def _plot_example_day(hourly: pd.DataFrame, label: str, example_date=None):
    dates = sorted(hourly["date"].unique())
    example_date = example_date or dates[len(dates) // 2]
    day = hourly[hourly["date"] == example_date].sort_values("hour")

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(day["hour"], day["price"], color="black", marker="o", label="price (EUR/MWh)")
    ax1.set_xlabel("Hour of day")
    ax1.set_ylabel("Price (EUR/MWh)")

    ax2 = ax1.twinx()
    ax2.plot(day["hour"], day["soc_mwh"], color="#1f77b4", drawstyle="steps-post", label="SoC (MWh)")
    ax2.set_ylabel("State of charge (MWh)")

    plt.title(f"Example day ({example_date}) — price vs. battery SoC — {label}")
    fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.9))
    fig.tight_layout()
    fig.savefig(f"outputs/task2_{label}_example_day.png", dpi=130)
    plt.close(fig)


def main(prices_path: str = str(PROJECT_ROOT / "data" / "2_electricity_prices.csv")) -> dict:
    os.makedirs("outputs", exist_ok=True)

    prices = PriceLoader(prices_path).load()

    # The two REQUIRED configurations from the task brief (idealised
    # efficiency=1.0 -> both automatically routed to the LP solver).
    required_batteries = [
        (Battery(power_mw=1.0, capacity_mwh=1.0), "1MW_1MWh"),
        (Battery(power_mw=1.0, capacity_mwh=2.0), "1MW_2MWh"),
    ]

    run_results = {}
    for bat, label in required_batteries:
        run_results[label] = run_for_battery(prices, bat, label)
        reporter = Task2Reporter(battery_label=label)
        reporter.write_markdown_report(
            stats=run_results[label]["stats"],
            daily_summary=run_results[label]["daily_summary"],
            battery=bat,
            optimizer_class=run_results[label]["optimizer_class"],
        )

    # Additional efficiency-sensitivity run (NOT part of the required
    # deliverable, but addresses the "100% efficiency is unrealistic"
    # caveat every task2_*_report.md already raises): 90% round-trip
    # efficiency, same 1MW/1MWh sizing. This is the run that actually
    # exercises MILP_BatteryOptimizer - at efficiency=1.0 there would be
    # no reason to pay for the slower branch-and-bound solve.
    sensitivity_battery = Battery(power_mw=1.0, capacity_mwh=1.0, efficiency=0.90)
    sensitivity_label = "1MW_1MWh_eta90"
    run_results[sensitivity_label] = run_for_battery(prices, sensitivity_battery, sensitivity_label)
    reporter = Task2Reporter(battery_label=sensitivity_label)
    reporter.write_markdown_report(
        stats=run_results[sensitivity_label]["stats"],
        daily_summary=run_results[sensitivity_label]["daily_summary"],
        battery=sensitivity_battery,
        optimizer_class=run_results[sensitivity_label]["optimizer_class"],
    )

    stats_1 = run_results["1MW_1MWh"]["stats"]
    stats_2 = run_results["1MW_2MWh"]["stats"]
    stats_eta90 = run_results[sensitivity_label]["stats"]
    uplift = stats_2["total_revenue_eur"] - stats_1["total_revenue_eur"]
    uplift_pct = uplift / stats_1["total_revenue_eur"] * 100
    efficiency_cost = stats_1["total_revenue_eur"] - stats_eta90["total_revenue_eur"]
    efficiency_cost_pct = efficiency_cost / stats_1["total_revenue_eur"] * 100

    print(f"\n[Summary] Doubling capacity increases total revenue by {uplift:,.0f} EUR ({uplift_pct:.1f}%).")
    print(
        f"[Summary] Dropping efficiency from 100% to 90% (realistic RTE, solved via MILP) "
        f"reduces total revenue by {efficiency_cost:,.0f} EUR ({efficiency_cost_pct:.1f}%)."
    )

    return {
        "stats_by_battery": {
            "1MW_1MWh": stats_1,
            "1MW_2MWh": stats_2,
            sensitivity_label: stats_eta90,
        },
        "optimizer_by_battery": {
            label: run_results[label]["optimizer_class"] for label in run_results
        },
        "skipped_days_by_battery": {
            label: run_results[label]["skipped_days"] for label in run_results
        },
        "capacity_uplift_eur": uplift,
        "capacity_uplift_pct": uplift_pct,
        "efficiency_cost_eur": efficiency_cost,
        "efficiency_cost_pct": efficiency_cost_pct,
        "sensitivity_label": sensitivity_label,
        "price_stats": {
            "min": float(prices["price"].min()),
            "max": float(prices["price"].max()),
            "mean": float(prices["price"].mean()),
            "n_negative_hours": int((prices["price"] < 0).sum()),
            "date_min": str(prices["date"].min()),
            "date_max": str(prices["date"].max()),
        },
        "output_dir": "outputs",
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    main()
