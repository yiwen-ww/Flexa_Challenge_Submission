"""
data_loader.py
----------------
Responsible for loading, validating and aligning the raw input files for
Task 1 (net-energy forecasting):

    * 1_measurements.csv  -> per-pool, per-hour production/consumption
    * 1_weather.csv       -> single-location hourly weather forecast

Design notes
~~~~~~~~~~~~
- Kept intentionally separate from FeatureEngineer: this class only deals
  with *raw* data hygiene (parsing, validation, pivoting into a clean
  panel). Feature construction is a modelling decision and lives in
  feature_engineering.py.
- All timestamps in this task are UTC (see docstring warnings in Task 2
  data_loader.py for the price file, which is NOT in UTC).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common.timezone_utils import audit_timestamp_timezone

logger = logging.getLogger(__name__)


@dataclass
class DataQualityReport:
    """Small container so validation findings can be inspected/logged/tested
    instead of being buried in print statements."""

    n_pools: int
    expected_pools: int
    missing_pool_ids: list
    n_timestamps: int
    n_missing_hours_per_pool: dict
    n_duplicate_rows: int
    n_negative_targets: int
    n_zero_targets: int
    timezone_verified_utc: bool
    timezone_audit_notes: str

    def summary(self) -> str:
        lines = [
            f"Pools found: {self.n_pools} (expected {self.expected_pools}); "
            f"missing pool ids: {self.missing_pool_ids}",
            f"Timestamps in full hourly grid: {self.n_timestamps}",
            f"Duplicate (pool, datetime, is_consumption) rows: {self.n_duplicate_rows}",
            f"Negative target values: {self.n_negative_targets}",
            f"Zero target values: {self.n_zero_targets} "
            "(expected for production at night / low-consumption hours)",
            f"Timezone check: datetime_utc column verified as UTC = {self.timezone_verified_utc} "
            f"({self.timezone_audit_notes})",
        ]
        gaps = {k: v for k, v in self.n_missing_hours_per_pool.items() if v > 0}
        lines.append(f"Pools with missing hourly timestamps: {gaps if gaps else 'none'}")
        return "\n".join(lines)


class MeasurementsWeatherLoader:
    """Loads and aligns measurements + weather into a single tidy panel.

    Parameters
    ----------
    measurements_path : str | Path
    weather_path : str | Path
    expected_n_pools : int
        Used only for the data-quality report (Task description mentions 16
        pools; we validate against that expectation and report deviations
        rather than silently assuming).
    """

    def __init__(
        self,
        measurements_path: str | Path,
        weather_path: str | Path,
        expected_n_pools: int = 16,
    ):
        self.measurements_path = Path(measurements_path)
        self.weather_path = Path(weather_path)
        self.expected_n_pools = expected_n_pools
        self.quality_report: DataQualityReport | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load(self) -> pd.DataFrame:
        """Returns a tidy panel with one row per (pool, datetime_utc) and
        columns: production, consumption, net_energy, plus raw weather
        columns joined in.
        """
        raw = self._read_measurements()
        self.quality_report = self._validate(raw)
        logger.info("\n%s", self.quality_report.summary())

        panel = self._pivot_to_net_energy(raw)
        weather = self._read_weather()
        merged = self._merge_weather(panel, weather)
        return merged

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------
    def _read_measurements(self) -> pd.DataFrame:
        df = pd.read_csv(self.measurements_path)
        # The raw file has a stray unnamed index column from the export.
        drop_cols = [c for c in df.columns if c.startswith("Unnamed")]
        df = df.drop(columns=drop_cols)
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"])
        df["pool"] = df["pool"].astype(int)
        df["is_consumption"] = df["is_consumption"].astype(int)
        return df

    def _read_weather(self) -> pd.DataFrame:
        df = pd.read_csv(self.weather_path)
        df["forecast_datetime_utc"] = pd.to_datetime(df["forecast_datetime_utc"])
        df = df.rename(columns={"forecast_datetime_utc": "datetime_utc"})
        if df["datetime_utc"].duplicated().any():
            raise ValueError("Duplicate timestamps found in weather file.")

        tz_report = audit_timestamp_timezone(df["datetime_utc"])
        logger.info("Weather timestamp timezone check: %s", tz_report.summary().splitlines()[0])
        if not tz_report.likely_utc:
            logger.warning(
                "Weather datetime_utc column does NOT look like genuine UTC despite its name."
            )
        return df

    def _validate(self, df: pd.DataFrame) -> DataQualityReport:
        pool_ids = sorted(df["pool"].unique().tolist())
        full_grid = pd.date_range(
            df["datetime_utc"].min(), df["datetime_utc"].max(), freq="h"
        )

        missing_per_pool = {}
        for pool_id in pool_ids:
            sub = df[(df["pool"] == pool_id) & (df["is_consumption"] == 1)]
            present = pd.DatetimeIndex(sub["datetime_utc"].unique())
            missing_per_pool[pool_id] = len(full_grid.difference(present))

        dup_rows = df.duplicated(subset=["pool", "datetime_utc", "is_consumption"]).sum()

        tz_report = audit_timestamp_timezone(df["datetime_utc"].drop_duplicates())
        if not tz_report.likely_utc:
            logger.warning(
                "datetime_utc column does NOT look like genuine UTC (DST fingerprint "
                "detected) despite its name - see timezone_audit_notes."
            )

        return DataQualityReport(
            n_pools=len(pool_ids),
            expected_pools=self.expected_n_pools,
            missing_pool_ids=sorted(set(range(self.expected_n_pools)) - set(pool_ids))
            if self.expected_n_pools
            else [],
            n_timestamps=len(full_grid),
            n_missing_hours_per_pool=missing_per_pool,
            n_duplicate_rows=int(dup_rows),
            n_negative_targets=int((df["target"] < 0).sum()),
            n_zero_targets=int((df["target"] == 0).sum()),
            timezone_verified_utc=tz_report.likely_utc,
            timezone_audit_notes="; ".join(tz_report.notes) or "no DST-transition gap pattern found",
        )

    @staticmethod
    def _pivot_to_net_energy(df: pd.DataFrame) -> pd.DataFrame:
        """Pivots the long (pool, datetime, is_consumption, target) table
        into one row per (pool, datetime) with explicit production /
        consumption / net_energy columns.

        net_energy := production - consumption   (as defined in the task)
        """
        wide = df.pivot_table(
            index=["pool", "datetime_utc"],
            columns="is_consumption",
            values="target",
            aggfunc="first",
        )
        wide.columns = ["production", "consumption"]
        wide["net_energy"] = wide["production"] - wide["consumption"]
        wide = wide.reset_index().sort_values(["pool", "datetime_utc"])
        return wide

    @staticmethod
    def _merge_weather(panel: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
        merged = panel.merge(weather, on="datetime_utc", how="left")
        n_missing = merged.filter(like="temperature").isna().sum().sum()
        if n_missing:
            logger.warning("%d rows have no matching weather data after merge.", n_missing)
        return merged
