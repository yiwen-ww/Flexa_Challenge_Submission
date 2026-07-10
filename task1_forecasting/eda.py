"""
eda.py
-------
Exports the data analysis / cleaning findings the task explicitly asks
for ("please make sure to perform (and report on) proper data analysis
... if you see any pattern in the data, correlation among features, or if
you see and need to address data quality issues") as actual files, not
just console logs - so they're part of the reviewable deliverable.

Produces, into outputs/:
  - task1_merged_panel.csv           the merged measurements+weather panel
                                      (one row per pool x hour), pre-feature-
                                      engineering - i.e. the clean, tidy
                                      dataset any downstream analysis would
                                      start from.
  - task1_data_quality_report.md      data quality findings (from
                                      DataQualityReport) + per-pool summary
                                      stats + weather<->net_energy
                                      correlations, in prose+tables.
  - task1_pool_summary_stats.csv       per-pool net_energy distribution
  - task1_weather_correlations.csv      correlation of each weather
                                      variable with net_energy
  - task1_correlation_heatmap.png       visual correlation matrix
  - task1_feature_importance.png        champion model's LightGBM gain-based
                                      feature importance (if applicable)
"""

from __future__ import annotations

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data_loader import DataQualityReport

logger = logging.getLogger(__name__)


class EDAReporter:
    def __init__(self, panel: pd.DataFrame, quality_report: DataQualityReport, output_dir: str = "outputs"):
        self.panel = panel
        self.quality_report = quality_report
        self.output_dir = output_dir

    def export_merged_panel(self, filename: str = "task1_merged_panel.csv") -> str:
        path = f"{self.output_dir}/{filename}"
        self.panel.to_csv(path, index=False)
        return path

    def pool_summary_stats(self) -> pd.DataFrame:
        stats = self.panel.groupby("pool")["net_energy"].agg(
            ["count", "mean", "std", "min", "max"]
        )
        stats["pct_zero"] = (
            self.panel.groupby("pool")["net_energy"].apply(lambda s: (s == 0).mean()) * 100
        )
        return stats.sort_values("std", ascending=False)

    def weather_correlations(self) -> pd.DataFrame:
        weather_cols = [
            c for c in self.panel.columns
            if c not in {"pool", "datetime_utc", "production", "consumption", "net_energy"}
        ]
        corr = self.panel[weather_cols + ["net_energy"]].corr(numeric_only=True)["net_energy"]
        corr = corr.drop("net_energy").sort_values(key=abs, ascending=False)
        return corr.to_frame("corr_with_net_energy")

    def plot_correlation_heatmap(self, filename: str = "task1_correlation_heatmap.png") -> str:
        cols = [
            c for c in self.panel.columns
            if c not in {"pool", "datetime_utc"}
        ]
        corr = self.panel[cols].corr(numeric_only=True)

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(corr.columns)))
        ax.set_yticklabels(corr.columns, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Feature correlation matrix (measurements + weather)")
        fig.tight_layout()
        path = f"{self.output_dir}/{filename}"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path

    def plot_feature_importance(self, booster, filename: str = "task1_feature_importance.png") -> str:
        """Plots and saves the champion model's gain-based feature importance."""
        import lightgbm as lgb

        path = f"{self.output_dir}/{filename}"
        plt.figure(figsize=(10, 8))
        lgb.plot_importance(booster, max_num_features=20, importance_type="gain")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        return path

    def write_markdown_report(self, filename: str = "task1_data_quality_report.md") -> str:
        pool_stats = self.pool_summary_stats()
        weather_corr = self.weather_correlations()

        lines = [
            "# Task 1 — Data Analysis & Cleaning Report",
            "",
            "## Data quality findings",
            "```",
            self.quality_report.summary(),
            "```",
            "",
            "## Per-pool net_energy distribution (training + test combined)",
            "",
            pool_stats.round(2).to_markdown(),
            "",
            "**Pattern**: net_energy scale varies by roughly two orders of "
            "magnitude across pools (see std column) - pool 0 in particular "
            "is far larger than the rest. This is a genuine physical "
            "difference (bigger PV installation and/or more households per "
            "pool), not a data error, but it has a direct modelling "
            "consequence: a single joint model trained with an absolute-"
            "error objective (MAE/L1) will implicitly prioritise reducing "
            "error on the largest pools, since their errors dominate the "
            "loss in absolute terms. See `PoolNormalizedLightGBMForecaster` "
            "in models.py for the fix implemented for this.",
            "",
            "## Correlation of weather variables with net_energy",
            "",
            weather_corr.round(3).to_markdown(),
            "",
            "**Pattern**: solar radiation variables "
            "(`surface_solar_radiation_downwards`, `direct_solar_radiation`) "
            "show the strongest correlation with net_energy, consistent "
            "with PV production being the dominant driver of net_energy "
            "during daylight hours. Cloud cover is negatively correlated, "
            "as expected (more cloud -> less irradiance -> less production).",
            "",
            "See `task1_correlation_heatmap.png` for the full feature "
            "correlation matrix (includes lag/rolling features once the "
            "feature-engineered panel is used, not shown here since this "
            "report is built on the pre-feature-engineering merged panel).",
            "",
            "## Data cleaning actions taken",
            "",
            "- **No imputation needed for measurements**: zero missing "
            "hourly timestamps within any of the 14 present pools.",
            "- **Pool count mismatch flagged, not silently patched**: task "
            "brief states 16 pools; only 14 are present in the data "
            "(ids 6 and 12 absent). Documented rather than assumed away.",
            "- **Weather merge**: single-location weather series joined "
            "onto every pool by timestamp (left join on `datetime_utc`); "
            "no missing weather rows found after the join.",
            "- **No target outlier removal applied**: zero-valued targets "
            "(~15% of rows) are legitimate (PV output at night / low "
            "consumption hours), not treated as missing or erroneous.",
            "- **Timezone verified, not assumed**: `datetime_utc` columns "
            "in both source files were checked with "
            "`common.timezone_utils.audit_timestamp_timezone` and confirmed "
            "to show no DST-transition fingerprint, i.e. genuinely UTC as "
            "named (see Task 2's price file for a case where that check "
            "caught the opposite).",
        ]
        path = f"{self.output_dir}/{filename}"
        with open(path, "w") as f:
            f.write("\n".join(lines))
        return path

    def _save_csv(self, df: pd.DataFrame, filename: str) -> str:
        path = f"{self.output_dir}/{filename}"
        df.to_csv(path)
        return path

    def export_all(self) -> dict:
        """Generates and saves every EDA/report artifact, returns their paths."""
        os.makedirs(self.output_dir, exist_ok=True)

        result = {
            "merged_panel_csv": self.export_merged_panel(),
            "pool_stats_csv": self._save_csv(self.pool_summary_stats(), "task1_pool_summary_stats.csv"),
            "weather_corr_csv": self._save_csv(self.weather_correlations(), "task1_weather_correlations.csv"),
            "heatmap_png": self.plot_correlation_heatmap(),
            "report_md": self.write_markdown_report(),
        }

        logger.info("All Task 1 EDA/report artifacts generated in '%s/'.", self.output_dir)
        return result
