"""
pipeline.py
------------
Orchestrates DataLoader -> FeatureEngineer -> Model -> Evaluator.

Train/test split (per task spec):
    train: 2021-09 .. 2022-12
    test : 2023-01 .. 2023-05

Leakage handling:
    Lag/rolling features are computed once, globally, via shift() over the
    full chronologically-sorted (train+test) panel. Because shift() only
    ever looks backwards, a lag feature at test timestamp t only uses
    *actual* values strictly before t - exactly the protocol described in
    the task ("your model can use any data point preceding the target data
    point"). The MODEL PARAMETERS themselves are fit using ONLY rows whose
    datetime falls in the training window; test rows are never used for
    fitting, only for evaluation and as a source of "preceding" lag values
    for later test timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data_loader import MeasurementsWeatherLoader
from .evaluation import ForecastEvaluator
from .feature_engineering import FeatureEngineer, FeatureEngineeringConfig
from .models import BaseForecaster


@dataclass
class SplitConfig:
    train_start: str = "2021-09-01"
    train_end: str = "2022-12-31 23:59:59"
    test_start: str = "2023-01-01"
    test_end: str = "2023-05-31 23:59:59"


class ForecastingPipeline:
    def __init__(
        self,
        measurements_path: str,
        weather_path: str,
        split_config: SplitConfig | None = None,
        feature_config: FeatureEngineeringConfig | None = None,
        expected_n_pools: int = 16,
    ):
        self.measurements_path = measurements_path
        self.weather_path = weather_path
        self.split_config = split_config or SplitConfig()
        self.feature_engineer = FeatureEngineer(feature_config)
        self.expected_n_pools = expected_n_pools

        self.panel_: pd.DataFrame | None = None
        self.featurized_: pd.DataFrame | None = None
        self.train_df_: pd.DataFrame | None = None
        self.test_df_: pd.DataFrame | None = None
        self.data_quality_report_ = None

    def prepare_data(self) -> "ForecastingPipeline":
        loader = MeasurementsWeatherLoader(
            self.measurements_path, self.weather_path, expected_n_pools=self.expected_n_pools
        )
        self.panel_ = loader.load()
        self.data_quality_report_ = loader.quality_report

        self.featurized_ = self.feature_engineer.fit_transform(self.panel_)

        sc = self.split_config
        dt = self.featurized_["datetime_utc"]
        self.train_df_ = self.featurized_[(dt >= sc.train_start) & (dt <= sc.train_end)].copy()
        self.test_df_ = self.featurized_[(dt >= sc.test_start) & (dt <= sc.test_end)].copy()
        return self

    def xy(self, df: pd.DataFrame):
        """Splits a (already featurized) dataframe into (X, y) using the
        pipeline's own feature-column logic. Public so external callers
        (e.g. model_selection.TimeSeriesModelSelector) can build train/val
        matrices from arbitrary sub-slices of train_df_ using the exact
        same column selection as `run()` - a single source of truth for
        "what counts as a model input feature" instead of each caller
        re-implementing the exclusion list.
        """
        feature_cols = self.feature_engineer.feature_columns(self.featurized_)
        X = df[feature_cols]
        y = df[self.feature_engineer.config.target_col]
        return X, y

    def run(self, model: BaseForecaster, fit_kwargs: dict | None = None) -> dict:
        """Fits `model` on the training window and evaluates on the test
        window. Returns a dict with overall metrics, per-pool breakdown,
        and the fitted model/predictions for further inspection/plotting.
        """
        if self.train_df_ is None:
            self.prepare_data()

        X_train, y_train = self.xy(self.train_df_)
        X_test, y_test = self.xy(self.test_df_)

        model.fit(X_train, y_train, **(fit_kwargs or {}))
        preds = model.predict(X_test)

        evaluator = ForecastEvaluator(y_test, preds, groups=self.test_df_["pool"])
        return {
            "model_name": getattr(model, "name", model.__class__.__name__),
            "overall": evaluator.overall(),
            "by_pool": evaluator.by_group(),
            "model": model,
            "predictions": preds,
            # Reset to a default RangeIndex, in the SAME row order used to
            # build `predictions` and `test_meta` below. Label-based joins
            # downstream (e.g. task1_main.analyze_mae_contribution, which
            # uses pd.concat to align y_test/predictions/test_meta by
            # index) would otherwise silently produce all-NaN rows: this
            # dataframe's pandas index is a permutation inherited from
            # earlier sort_values() calls, not the sequential 0..N-1 range
            # that `test_meta` below gets from its own reset_index(drop=True).
            "y_test": y_test.reset_index(drop=True),
            "test_meta": self.test_df_[["pool", "datetime_utc"]].reset_index(drop=True),
        }
