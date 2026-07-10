"""
feature_engineering.py
------------------------
Turns the tidy (pool, datetime_utc, net_energy, weather...) panel produced
by DataLoader into a model-ready feature matrix.

Feature families
~~~~~~~~~~~~~~~~~
1. Calendar   - hour/day-of-week/month, weekend flag, cyclical encodings.
               Net energy has two strong periodicities (daily solar cycle,
               weekly consumption pattern), so sin/cos encodings are used
               instead of raw integers to avoid an artificial discontinuity
               at midnight / Sunday-Monday.
2. Weather    - passed through, plus a couple of interaction terms that are
               physically motivated (solar radiation is the main driver of
               PV production, and only matters during daylight hours).
3. Lags       - autoregressive lag features (t-24h, t-48h, t-168h) of
               net_energy, per pool. IMPORTANT: per the task's prediction
               protocol, at prediction time for point t we are allowed to
               use any *actual* data preceding t -- including test-period
               points once they are "in the past" relative to the point
               being predicted. Lag features implement exactly this: they
               are computed by a plain shift() over the full (train+test)
               series, so they never look into the future relative to the
               row being predicted, but they *are* allowed to reach into
               the test period's past. This is walk-forward-safe.
4. Rolling    - rolling mean/std of net_energy (24h, 168h windows) as a
               smoothed level indicator, same leakage-safety logic as lags.

Any feature that would need knowledge of the current or future target
(e.g. same-hour production) is intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FeatureEngineeringConfig:
    lag_hours: list = field(default_factory=lambda: [24, 48, 168])
    rolling_windows: list = field(default_factory=lambda: [24, 168])
    diff_hours: list = field(default_factory=lambda: [24])
    target_col: str = "net_energy"


class FeatureEngineer:
    """Stateless-ish transformer (fit stores nothing target-dependent, so
    there is no risk of leaking test-set statistics into training - the
    only "fit" state is the list of weather columns to keep).
    """

    def __init__(self, config: FeatureEngineeringConfig | None = None):
        self.config = config or FeatureEngineeringConfig()
        self._weather_cols: list[str] | None = None

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        known_non_weather = {
            "pool", "datetime_utc", "production", "consumption", "net_energy",
        }
        self._weather_cols = [c for c in df.columns if c not in known_non_weather]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._weather_cols is None:
            raise RuntimeError("Call fit() before transform().")

        out = df.sort_values(["pool", "datetime_utc"]).copy()
        out = self._add_calendar_features(out)
        out = self._add_weather_interactions(out)
        out = self._add_lag_and_rolling_features(out)
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    # ------------------------------------------------------------------
    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        dt = df["datetime_utc"]
        df["hour"] = dt.dt.hour
        df["dow"] = dt.dt.dayofweek
        df["month"] = dt.dt.month
        df["is_weekend"] = (df["dow"] >= 5).astype(int)

        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        return df

    def _add_weather_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        if "surface_solar_radiation_downwards" in df.columns:
            df["is_daylight"] = (df["surface_solar_radiation_downwards"] > 0).astype(int)
            df["solar_x_clearsky"] = df["surface_solar_radiation_downwards"] * (
                1 - df.get("cloudcover_total", 0)
            )
        return df

    def _add_lag_and_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        target = self.config.target_col
        grouped = df.groupby("pool")[target]

        for lag in self.config.lag_hours:
            df[f"{target}_lag_{lag}h"] = grouped.shift(lag)

        for window in self.config.rolling_windows:
            shifted = grouped.shift(1)  # avoid leaking current value into its own window
            df[f"{target}_rollmean_{window}h"] = (
                shifted.groupby(df["pool"]).rolling(window, min_periods=max(1, window // 4))
                .mean().reset_index(level=0, drop=True)
            )
            df[f"{target}_rollstd_{window}h"] = (
                shifted.groupby(df["pool"]).rolling(window, min_periods=max(1, window // 4))
                .std().reset_index(level=0, drop=True)
            )

        # "Acceleration" features: momentum over the last 24h *as observed
        # from the point of prediction* - i.e. lag_24h minus lag_48h, both
        # already-shifted (leakage-safe) values, so no extra grouping is
        # needed. Motivation: a model leaning heavily on net_energy_lag_24h
        # alone is effectively a "yesterday's value" tracker; this gives it
        # a direct trend signal for regime changes (e.g. a cloud front
        # moving in) that a static lag doesn't provide.
        for dh in self.config.diff_hours:
            df[f"{target}_diff_{dh}h"] = grouped.shift(dh) - grouped.shift(2 * dh)
        return df

    def feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Convenience: returns the list of columns intended as model input.
        `pool` IS included (models use it as a categorical/grouping
        feature); datetime_utc, production, consumption and the target
        itself are excluded (the latter two would leak the answer)."""
        exclude = {
            "datetime_utc", "production", "consumption", self.config.target_col,
        }
        return [c for c in df.columns if c not in exclude]
