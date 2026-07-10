"""
models.py
----------
Forecasting models for net-energy prediction.

BaseForecaster defines the interface used by the pipeline. Concrete models
implement fit()/predict(); the pipeline never needs to know which model it
is running against, so swapping models (or adding a new one) is a one-class
change with no other code touched -> this is the "OOP" part of the
requirement doing real work rather than being decorative.

Three models are provided, from simplest to most expressive, to make the
value added by each step measurable:

  * SeasonalNaiveForecaster - predicts net_energy(t) = net_energy(t-168h)
                              (same hour, same weekday, previous week).
                              A forecasting exercise without a naive
                              baseline can hide a model that is barely
                              better than "copy last week".
  * LinearForecaster        - per-pool-agnostic Ridge regression on the
                              engineered features. Cheap, interpretable,
                              a sanity check on whether the tree model's
                              extra complexity is earning its keep.
  * LightGBMForecaster      - gradient-boosted trees, pool id as a
                              categorical feature. Handles the strongly
                              non-linear relationship between solar
                              radiation/cloud cover and PV production,
                              and interactions between pool and season,
                              without manual feature crosses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class BaseForecaster(ABC):
    """Common interface every forecaster must satisfy."""

    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseForecaster":
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...


class SeasonalNaiveForecaster(BaseForecaster):
    """Predicts using a pre-computed lag column (net_energy 168h ago).

    Requires the feature matrix to contain a `net_energy_lag_168h` column
    (produced by FeatureEngineer). Needs no training beyond remembering the
    fallback value for rows where the lag is unavailable (start of series).
    """

    name = "seasonal_naive"

    def __init__(self, lag_col: str = "net_energy_lag_168h"):
        self.lag_col = lag_col
        self._fallback = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaiveForecaster":
        self._fallback = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.lag_col].fillna(self._fallback).to_numpy()


class LinearForecaster(BaseForecaster):
    """Ridge regression baseline. Categorical `pool` is one-hot encoded;
    numeric features are standardised (helps Ridge's L2 penalty treat all
    features comparably).
    """

    name = "ridge_linear"

    def __init__(self, alpha: float = 5.0):
        self.alpha = alpha
        self._model = Ridge(alpha=alpha)
        self._scaler = StandardScaler()
        self._feature_cols: list[str] | None = None
        self._pool_dummies_cols: list[str] | None = None

    def _build_matrix(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        numeric_cols = [c for c in X.columns if c != "pool"]
        pool_dummies = pd.get_dummies(X["pool"], prefix="pool")

        if fit:
            self._feature_cols = numeric_cols
            self._pool_dummies_cols = pool_dummies.columns.tolist()
        else:
            pool_dummies = pool_dummies.reindex(columns=self._pool_dummies_cols, fill_value=0)

        numeric = X[self._feature_cols].fillna(0.0).to_numpy()
        numeric = self._scaler.fit_transform(numeric) if fit else self._scaler.transform(numeric)
        return np.hstack([numeric, pool_dummies.to_numpy()])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearForecaster":
        mat = self._build_matrix(X, fit=True)
        self._model.fit(mat, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        mat = self._build_matrix(X, fit=False)
        return self._model.predict(mat)


class PoolNormalizedLightGBMForecaster(BaseForecaster):
    """Same LightGBM model as `LightGBMForecaster`, but the target is
    z-scored **per pool** (using each pool's TRAINING-set mean/std) before
    fitting, and predictions are inverse-transformed back to raw units
    before being returned.

    Why per-pool and not a single global rescale: this dataset has pools
    whose net_energy differs by roughly two orders of magnitude (pool 0's
    MAE was >1000 vs. pool 1's ~27 under the plain model - see
    task1_forecasting/README.md, section "Pool-level heteroskedasticity").
    A global Z-score (subtract one dataset-wide mean, divide by one
    dataset-wide std) is a single affine transform applied uniformly to
    every row; it does not change the *relative* magnitude of pools to
    each other, so a tree model splitting on absolute error is affected
    no differently than on the raw target - it does not address the
    dominant-pool problem. Per-pool normalisation actually equalises the
    scale of the learning signal across pools, which is the mechanism
    that's supposed to fix it.

    This is deliberately kept as a SINGLE joint model (all pools share one
    LightGBM booster, `pool` still a categorical feature) rather than
    training separate per-pool models or decoupling production/consumption
    into two models - both of those were tried and made things worse (see
    README) by fragmenting the training signal / breaking the implicit
    production-consumption coupling the model can otherwise learn.
    """

    name = "lightgbm_pool_normalized"

    def __init__(self, params: dict | None = None, num_boost_round: int = 800):
        self._inner = LightGBMForecaster(params=params, num_boost_round=num_boost_round)
        self._pool_mean: pd.Series | None = None
        self._pool_std: pd.Series | None = None
        self._global_std: float = 1.0

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> "PoolNormalizedLightGBMForecaster":
        stats = y.groupby(X["pool"]).agg(["mean", "std"])
        self._pool_mean = stats["mean"]
        # Guard against a pool with ~zero variance in the training window
        # (would blow up the z-score) by falling back to the global std.
        self._global_std = float(y.std()) or 1.0
        self._pool_std = stats["std"].replace(0, self._global_std).fillna(self._global_std)

        y_norm = self._normalize(X["pool"], y)
        y_val_norm = self._normalize(X_val["pool"], y_val) if X_val is not None else None

        self._inner.fit(X, y_norm, X_val=X_val, y_val=y_val_norm)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds_norm = self._inner.predict(X)
        return self._denormalize(X["pool"], preds_norm)

    def _normalize(self, pool_col: pd.Series, y: pd.Series) -> pd.Series:
        mean = pool_col.map(self._pool_mean).fillna(0.0)
        std = pool_col.map(self._pool_std).fillna(self._global_std)
        return (y.to_numpy() - mean.to_numpy()) / std.to_numpy()

    def _denormalize(self, pool_col: pd.Series, y_norm: np.ndarray) -> np.ndarray:
        mean = pool_col.map(self._pool_mean).fillna(0.0).to_numpy()
        std = pool_col.map(self._pool_std).fillna(self._global_std).to_numpy()
        return y_norm * std + mean

    def feature_importance(self) -> pd.Series:
        return self._inner.feature_importance()


class LightGBMForecaster(BaseForecaster):
    """Gradient-boosted trees (LightGBM), `pool` treated as a native
    categorical feature so the model can learn pool-specific behaviour
    (e.g. differing PV capacity or household consumption levels) without
    one-hot blow-up.
    """

    name = "lightgbm"

    def __init__(self, params: dict | None = None, num_boost_round: int = 800):
        self.params = params or {
            "objective": "regression_l1",  # optimise MAE directly
            "metric": "mae",
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_data_in_leaf": 50,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "verbose": -1,
        }
        self.num_boost_round = num_boost_round
        self._booster: lgb.Booster | None = None
        self._feature_cols: list[str] | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> "LightGBMForecaster":
        self._feature_cols = list(X.columns)
        X = X.copy()
        X["pool"] = X["pool"].astype("category")

        train_set = lgb.Dataset(X, label=y, categorical_feature=["pool"], free_raw_data=False)
        valid_sets = [train_set]
        callbacks = []
        if X_val is not None:
            X_val = X_val.copy()
            X_val["pool"] = X_val["pool"].astype("category")
            val_set = lgb.Dataset(
                X_val, label=y_val, categorical_feature=["pool"], reference=train_set
            )
            valid_sets.append(val_set)
            callbacks.append(lgb.early_stopping(stopping_rounds=50, verbose=False))

        self._booster = lgb.train(
            self.params,
            train_set,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self._feature_cols].copy()
        X["pool"] = X["pool"].astype("category")
        return self._booster.predict(X)

    def feature_importance(self) -> pd.Series:
        imp = self._booster.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self._feature_cols).sort_values(ascending=False)
