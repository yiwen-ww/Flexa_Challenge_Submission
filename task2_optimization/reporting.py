"""
reporting.py (Task 2)
------------------------
Generates a polished, board-ready markdown executive summary for a given
battery configuration's results.

Deliberately does NOT duplicate CSV/plot generation: `task2_main.py`'s
`run_for_battery()` is the single source of truth for saving the daily
revenue / hourly profile / monthly revenue CSVs and PNGs (see its
docstring). This class only assembles the narrative report and links to
those already-generated files by their known filenames, so there is
exactly one code path that produces each artifact - no duplicate,
diverging implementations of the same plot.
"""

from __future__ import annotations

import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)


class Task2Reporter:
    def __init__(self, battery_label: str, output_dir: str = "outputs"):
        self.label = battery_label
        self.output_dir = output_dir

    def write_markdown_report(
        self,
        stats: dict,
        daily_summary: pd.DataFrame,
        battery=None,
        optimizer_class: str | None = None,
    ) -> str:
        """Generates a board-ready executive report referencing the plots
        already produced by `task2_main.run_for_battery()` for this label.

        `battery`/`optimizer_class` are optional so this stays
        backward-compatible, but passing them makes the efficiency
        assumption and solver choice described in the text match what
        actually ran, instead of a hardcoded "100% efficiency" claim that
        would be wrong for a sensitivity run at a different efficiency.
        """
        max_day = stats.get("max_daily_revenue_eur", 0)
        efficiency = battery.efficiency if battery is not None else 1.0
        efficiency_clause = (
            "idealized 100% round-trip efficiency"
            if efficiency >= 1.0
            else f"a realistic {efficiency:.0%} round-trip efficiency"
        )
        solver_note = (
            f" Solved via `{optimizer_class}`."
            if optimizer_class
            else ""
        )

        content = [
            f"# Battery Arbitrage Strategy Report: {self.label}",
            "",
            f"> **Executive Summary**: This report evaluates the profit-maximization "
            f"potential of a {self.label} battery system. Under {efficiency_clause}, "
            f"the system captures arbitrage revenue by charging in low-price hours "
            f"and discharging in high-price hours, subject to the constraint that it "
            f"starts and ends each day empty.{solver_note}",
            "",
            "## 1. Financial Performance Summary",
            "| Key Performance Indicator | Value |",
            "| :--- | :--- |",
            *[f"| {k.replace('_', ' ').title()} | {v:,.2f} |" for k, v in stats.items()],
            "",
            "## 2. Operational Profile",
            f"- **Peak daily revenue**: €{max_day:,.0f}, showing the system's ability "
            "to extract value during extreme price spreads.",
            "- The chart below shows the average charge/discharge power by hour of "
            "day, overlaid with the average price - this is the clearest evidence of "
            "*when* the strategy charges (troughs) and discharges (peaks).",
            f"![Hourly Operational Profile](task2_{self.label}_hourly_profile.png)",
            "",
            "## 3. Seasonal Pattern",
            "- Monthly revenue shows whether performance depends on a single season "
            "(e.g. winter price volatility) or is stable across the year - relevant "
            "for assessing revenue risk of an actual asset investment.",
            f"![Monthly Revenue Trend](task2_{self.label}_monthly_revenue.png)",
            "",
            "## 4. Caveats & Next Steps",
            (
                "1. **Efficiency**: results assume 100% round-trip efficiency (see "
                "`battery.py`); see the `_eta90` sensitivity run for a realistic "
                "90% RTE comparison."
                if efficiency >= 1.0
                else f"1. **Efficiency**: this run already reflects a realistic "
                f"{efficiency:.0%} round-trip efficiency (vs. the idealized 100% "
                "assumption in the two required configurations) - compare its "
                "total revenue directly against the 1MW_1MWh report to see the "
                "efficiency cost."
            ),
            "2. **Capacity sizing**: see the console summary for the exact revenue "
            "uplift from doubling capacity (1MWh -> 2MWh) - decreasing marginal "
            "returns are expected as more hours' worth of arbitrage gets captured.",
            "3. **Degradation cost**: battery cycling/degradation cost is not modelled "
            "here; a realistic investment case should net it against the revenue "
            "figures above.",
        ]

        os.makedirs(self.output_dir, exist_ok=True)
        path = f"{self.output_dir}/task2_{self.label}_report.md"
        with open(path, "w") as f:
            f.write("\n".join(content))

        logger.info("Task 2 executive report generated for %s -> %s", self.label, path)
        return path
