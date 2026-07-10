"""
evaluation.py (Task 2)
------------------------
Summarises optimizer output into the numbers/patterns the task explicitly
asks to "illustrate": total/average revenue, and what time of day it's
usually best to charge vs. discharge.
"""

from __future__ import annotations

import pandas as pd


class RevenueEvaluator:
    def __init__(self, daily_summary: pd.DataFrame, hourly_schedules: pd.DataFrame):
        self.daily_summary = daily_summary
        self.hourly_schedules = hourly_schedules

    def overall_stats(self) -> dict:
        return {
            "total_revenue_eur": float(self.daily_summary["revenue_eur"].sum()),
            "mean_daily_revenue_eur": float(self.daily_summary["revenue_eur"].mean()),
            "median_daily_revenue_eur": float(self.daily_summary["revenue_eur"].median()),
            "min_daily_revenue_eur": float(self.daily_summary["revenue_eur"].min()),
            "max_daily_revenue_eur": float(self.daily_summary["revenue_eur"].max()),
            "n_days": int(len(self.daily_summary)),
            "n_negative_revenue_days": int((self.daily_summary["revenue_eur"] < 0).sum()),
        }

    def hourly_charge_discharge_profile(self) -> pd.DataFrame:
        """Average charge/discharge power by hour-of-day across all days -
        answers "when is it usually best to charge / discharge"."""
        return (
            self.hourly_schedules.groupby("hour")[["charge_mw", "discharge_mw", "price"]]
            .mean()
            .rename(
                columns={
                    "charge_mw": "avg_charge_mw",
                    "discharge_mw": "avg_discharge_mw",
                    "price": "avg_price_eur_mwh",
                }
            )
        )

    def monthly_revenue(self) -> pd.DataFrame:
        df = self.daily_summary.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["month"] = df["date"].dt.to_period("M")
        return df.groupby("month")["revenue_eur"].sum().reset_index()
