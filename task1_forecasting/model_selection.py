"""
model_selection.py
---------------------
Fixes a real methodological gap identified during review: comparing
candidate models directly on the TEST set and picking the lowest-MAE one
as "the winner" is a mild form of data snooping - the test set stops
being a clean, once-only estimate of generalisation error for whichever
model ends up selected, because the selection itself was informed by test
performance.

`TimeSeriesModelSelector` fixes this by carving a chronological
validation slice off the END of the training window (never touching the
test window at all) and selecting the champion model based on validation
MAE only. The test set is then touched exactly once, at the very end,
purely to report how the already-selected champion generalises - it plays
no role in choosing which model that is.

This is wired into task1_main.py's main() using two independent, legitimate
validation strategies (chronological tail-split, and a seasonal-analogy
split) as a robustness check on the champion choice - see main() for how
the two are combined and reconciled if they disagree.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .evaluation import ForecastEvaluator
from .models import BaseForecaster


@dataclass
class SelectionResult:
    champion_name: str
    validation_scores: pd.DataFrame  # model_name -> MAE/RMSE on the validation slice
    validation_frac: float


class TimeSeriesModelSelector:
    def __init__(self, validation_frac: float = 0.15):
        if not (0 < validation_frac < 1):
            raise ValueError("validation_frac must be in (0, 1).")
        self.validation_frac = validation_frac

    def split(self, train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Chronological split of the TRAINING window only (test window is
        never passed into this class at all, so it physically cannot leak).
        """
        train_df = train_df.sort_values("datetime_utc")
        cutoff_idx = int(len(train_df) * (1 - self.validation_frac))
        cutoff_time = train_df["datetime_utc"].iloc[cutoff_idx]
        sub_train = train_df[train_df["datetime_utc"] < cutoff_time]
        validation = train_df[train_df["datetime_utc"] >= cutoff_time]
        return sub_train, validation

    def select(
        self,
        candidates: dict[str, BaseForecaster],
        train_df: pd.DataFrame,
        xy_fn,
        fit_kwargs_map: dict[str, dict] | None = None,
    ) -> SelectionResult:
        """
        Parameters
        ----------
        candidates : {model_name: unfitted BaseForecaster instance}
        train_df : the FULL training-window dataframe (this method does
            its own internal chronological sub-split - never pass the test
            dataframe here).
        xy_fn : callable(df) -> (X, y), reused from the pipeline (its
            public `ForecastingPipeline.xy` method) so the same
            feature-column logic is used everywhere.
        fit_kwargs_map : optional per-model extra kwargs for `.fit()`.
        """
        fit_kwargs_map = fit_kwargs_map or {}
        sub_train, validation = self.split(train_df)
        X_sub_train, y_sub_train = xy_fn(sub_train)
        X_val, y_val = xy_fn(validation)

        rows = {}
        for name, model in candidates.items():
            kwargs = dict(fit_kwargs_map.get(name, {}))
            model.fit(X_sub_train, y_sub_train, **kwargs)
            preds = model.predict(X_val)
            rows[name] = ForecastEvaluator(y_val, preds).overall()

        scores = pd.DataFrame(rows).T.sort_values("MAE")
        champion = scores.index[0]
        return SelectionResult(
            champion_name=champion, validation_scores=scores, validation_frac=self.validation_frac
        )
