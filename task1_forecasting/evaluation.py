"""
evaluation.py
--------------
Computes and reports forecast accuracy metrics.

MAE is the primary metric per the task spec. RMSE is included as a
secondary metric since it penalises large errors more (useful for spotting
whether a model has occasional big misses even if average error looks ok).
sMAPE-style percentage metrics are deliberately *not* used as headline
numbers: many net_energy values are close to zero (see EDA), which makes
percentage errors explode/undefined - a well-known pitfall for this kind
of data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class ForecastEvaluator:
    def __init__(self, y_true: pd.Series, y_pred: np.ndarray, groups: pd.Series | None = None):
        self.y_true = np.asarray(y_true)
        self.y_pred = np.asarray(y_pred)
        self.groups = groups

    @staticmethod
    def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_true - y_pred)))

    @staticmethod
    def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    def overall(self) -> dict:
        return {
            "MAE": self._mae(self.y_true, self.y_pred),
            "RMSE": self._rmse(self.y_true, self.y_pred),
            "bias_mean_error": float(np.mean(self.y_pred - self.y_true)),
            "n": len(self.y_true),
        }

    def by_group(self) -> pd.DataFrame:
        if self.groups is None:
            raise ValueError("No group labels (e.g. pool id) were provided.")
        df = pd.DataFrame({"group": self.groups, "y_true": self.y_true, "y_pred": self.y_pred})
        rows = []
        for group_val, sub in df.groupby("group"):
            rows.append(
                {
                    "group": group_val,
                    "MAE": self._mae(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy()),
                    "RMSE": self._rmse(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy()),
                    "n": len(sub),
                }
            )
        return pd.DataFrame(rows).sort_values("MAE", ascending=False).reset_index(drop=True)

    @staticmethod
    def compare_models(results: dict[str, dict]) -> pd.DataFrame:
        """results: {model_name: overall()-dict}"""
        return pd.DataFrame(results).T.sort_values("MAE")
