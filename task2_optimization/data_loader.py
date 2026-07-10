"""
data_loader.py (Task 2)
-------------------------
Loads the hourly wholesale electricity price series.

Important nuance (assumption, stated explicitly per task instructions):
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The column is named `forecast_date_EET/EEST` - i.e. the timestamps are in
**local Eastern European (Summer) Time**, not UTC (unlike the Task 1
files, which are explicitly `_utc`). This is confirmed by the data itself:
exactly two hourly timestamps are missing from an otherwise gap-free hourly
series, at 2022-03-27 02:00 and 2023-03-26 02:00 - precisely the EU
spring-forward clock changes, where local time jumps from 02:00 to 03:00.

Because the task asks to optimise "per day" with the battery "discharged
at the end of the day", the natural definition of "day" for a market
operating in the EET timezone is the **local calendar day**, not a UTC
day. We therefore group directly by the date part of the local timestamp.
Two consequences we make explicit rather than silently patching:
  * The DST spring-forward day has 23 hourly prices instead of 24.
  * The DST fall-back day (last Sunday of October) has 25 hourly prices
    (one hour repeats in local time) - we keep both observations, so that
    day is optimised as a 25-step problem.
This is the most faithful interpretation of "per day" for this market;
converting to UTC first would shift day boundaries by 2-3 hours and
misrepresent when the market day actually starts/ends.
"""

from __future__ import annotations

import logging

import pandas as pd

from common.timezone_utils import audit_timestamp_timezone, convert_local_to_utc

logger = logging.getLogger(__name__)


class PriceLoader:
    def __init__(self, prices_path: str, local_tz: str = "Europe/Tallinn"):
        self.prices_path = prices_path
        self.local_tz = local_tz

    def load(self, add_utc_column: bool = False) -> pd.DataFrame:
        """Loads the price file.

        Parameters
        ----------
        add_utc_column : if True, adds a `datetime_utc` column (in
            addition to the local-time columns) for callers that want to
            merge this data with Task 1's UTC-based panel. This does NOT
            change `date`/`hour`, which remain based on local time and are
            what the optimizer groups on - per-day battery optimisation
            should use the market's actual local trading day, not a UTC
            day, so this stays opt-in rather than the default.
        """
        df = pd.read_csv(self.prices_path)
        time_col = [c for c in df.columns if c.startswith("forecast_date")][0]
        df = df.rename(columns={time_col: "local_datetime", "euros_per_mwh": "price"})
        df["local_datetime"] = pd.to_datetime(df["local_datetime"])
        df = df.sort_values("local_datetime").reset_index(drop=True)

        df["date"] = df["local_datetime"].dt.date
        df["hour"] = df["local_datetime"].dt.hour

        tz_report = self._audit_and_log(df)

        if add_utc_column:
            df["datetime_utc"] = convert_local_to_utc(df["local_datetime"], tz=self.local_tz)
            n_dropped = df["datetime_utc"].isna().sum()
            if n_dropped:
                logger.info(
                    "%d row(s) have no valid UTC equivalent (DST spring-forward gap) "
                    "and will have datetime_utc = NaT.", n_dropped,
                )

        self.timezone_audit_ = tz_report
        self._log_quality(df)
        return df

    def _audit_and_log(self, df: pd.DataFrame):
        tz_report = audit_timestamp_timezone(df["local_datetime"])
        logger.info(
            "Price timestamp timezone audit: likely_utc=%s (%s)",
            tz_report.likely_utc,
            "; ".join(tz_report.notes) or "no notes",
        )
        if tz_report.likely_utc:
            logger.warning(
                "Price timestamps were expected to be local EET/EEST time (per the "
                "column name 'forecast_date_EET/EEST'), but the audit found no DST "
                "fingerprint. Re-check the local_tz assumption before trusting "
                "day-boundary-sensitive results (e.g. Task 2's per-day optimisation)."
            )
        return tz_report

    @staticmethod
    def _log_quality(df: pd.DataFrame) -> None:
        hours_per_day = df.groupby("date").size()
        irregular = hours_per_day[hours_per_day != 24]
        logger.info(
            "Loaded %d hourly price rows spanning %s to %s.",
            len(df), df["date"].min(), df["date"].max(),
        )
        if len(irregular):
            logger.info(
                "%d day(s) with a non-24-hour count (DST transitions): %s",
                len(irregular), irregular.to_dict(),
            )
        logger.info(
            "Price stats: min=%.2f max=%.2f mean=%.2f (negative prices: %d)",
            df["price"].min(), df["price"].max(), df["price"].mean(),
            int((df["price"] < 0).sum()),
        )
