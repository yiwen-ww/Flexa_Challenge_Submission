"""
main.py (Task 1) - Final Orchestration Script
-----------------------------------------------
This script manages the end-to-end pipeline:
1. Data ingestion & quality gatekeeping.
2. Model selection via TWO independent, test-set-blind validation
   strategies (chronological tail-split, seasonal-analogy split) - never
   the test set itself, to avoid data snooping (see model_selection.py).
3. Final champion training on the full training window, evaluation on the
   held-out test window (touched exactly once), and attribution analysis.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from task1_forecasting.data_loader import DataQualityReport
from task1_forecasting.eda import EDAReporter
from task1_forecasting.evaluation import ForecastEvaluator
from task1_forecasting.model_selection import TimeSeriesModelSelector
from task1_forecasting.models import (
    LightGBMForecaster,
    LinearForecaster,
    PoolNormalizedLightGBMForecaster,
    SeasonalNaiveForecaster,
)
from task1_forecasting.pipeline import ForecastingPipeline

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def get_new_candidates() -> dict:
    """Return fresh instances of models to avoid internal state contamination."""
    return {
        "seasonal_naive": SeasonalNaiveForecaster(),
        "ridge_linear": LinearForecaster(alpha=5.0),
        "lightgbm": LightGBMForecaster(),
        "lightgbm_pool_normalized": PoolNormalizedLightGBMForecaster(),
    }


def validate_data_quality(report: DataQualityReport, threshold: float = 0.1) -> None:
    """Flags (but does not hard-stop) the pipeline if the fraction of
    missing pools exceeds `threshold`. Kept non-blocking on purpose: in
    this dataset, 2 of the 16 expected pools (ids 6, 12) are genuinely
    absent from the source file rather than corrupted or partially
    missing - that's a data-availability fact worth surfacing loudly, not
    a corruption signal that should abort a pipeline that can otherwise
    run correctly on the 14 pools that ARE present. A hard `raise` is
    intentionally not used here; see the logged warning for the actual
    numbers so this decision is auditable rather than silent.
    """
    total_pools = report.expected_pools
    missing_count = len(report.missing_pool_ids)

    if missing_count / total_pools > threshold:
        logger.warning(
            "Data quality warning: %d pools missing (expected %d, ids=%s). "
            "This exceeds the %.0f%% threshold but will NOT stop the pipeline "
            "(see validate_data_quality() docstring for why).",
            missing_count, total_pools, report.missing_pool_ids, threshold * 100,
        )
    else:
        logger.info("Data quality validation passed.")


def analyze_mae_contribution(y_true: pd.Series, y_pred, test_meta: pd.DataFrame) -> pd.DataFrame:
    """
    Quantify MAE contribution by explicitly aligning indices.
    y_true: pd.Series (has an index aligned with the prediction pipeline)
    y_pred: np.ndarray (must be mapped to the same index)
    test_meta: pd.DataFrame (contains the 'pool' column)
    """
    pred_series = pd.Series(y_pred, index=y_true.index, name="y_pred")

    df_eval = pd.concat([y_true.rename("y_true"), pred_series, test_meta["pool"]], axis=1).dropna()

    pool_metrics = df_eval.groupby("pool").apply(
        lambda x: pd.Series({"MAE": (x["y_true"] - x["y_pred"]).abs().mean()})
    )
    pool_scale = df_eval.groupby("pool")["y_true"].mean().rename("avg_scale")

    return pool_metrics.join(pool_scale).sort_values("MAE", ascending=False)


def select_champion(pipeline: ForecastingPipeline) -> dict:
    """Picks the champion model using two independent, test-set-blind
    validation strategies, and cross-checks that the choice is robust to
    which one is used. The test set is NEVER touched here - see
    model_selection.py's module docstring for why that matters.

    Strategy A (chronological tail-split, 15%): mirrors the actual
    train/test gap most closely (most-recent-history validation).
    Strategy B (seasonal-analogy split): trains on Sep-Dec 2021, validates
    on Jan-May 2022 - the same months of year as the real test window
    (Jan-May 2023), so it directly probes whether a model captures the
    right *seasonal* behaviour rather than just recent-history behaviour.

    Returns a dict with every diagnostic needed both for console output
    and for the executive summary report (see executive_report.py) -
    champion name, both scoreboards, and whether the two strategies agree.
    """
    full_train_df = pipeline.train_df_.sort_values("datetime_utc")

    # --- Strategy A: chronological tail-split (delegated to the reusable,
    # test-set-blind TimeSeriesModelSelector) ---
    selector = TimeSeriesModelSelector(validation_frac=0.15)
    selection_a = selector.select(get_new_candidates(), full_train_df, pipeline.xy)

    print("\n=== Model Selection — Strategy A (chronological 15% tail-split) ===")
    print(selection_a.validation_scores.to_string())
    print(f"Champion (Strategy A): {selection_a.champion_name}")

    # --- Strategy B: seasonal-analogy split, as a robustness check ---
    train_b = full_train_df[
        (full_train_df["datetime_utc"] >= "2021-09-01") & (full_train_df["datetime_utc"] <= "2021-12-31")
    ]
    val_b = full_train_df[
        (full_train_df["datetime_utc"] >= "2022-01-01") & (full_train_df["datetime_utc"] <= "2022-05-31")
    ]
    X_train_b, y_train_b = pipeline.xy(train_b)
    X_val_b, y_val_b = pipeline.xy(val_b)

    rows_b = {}
    for name, model in get_new_candidates().items():
        model.fit(X_train_b, y_train_b)
        preds_b = model.predict(X_val_b)
        rows_b[name] = ForecastEvaluator(y_val_b, preds_b).overall()
    scores_b = pd.DataFrame(rows_b).T.sort_values("MAE")
    champion_b = scores_b.index[0]

    print("\n=== Model Selection — Strategy B (seasonal-analogy: train Sep-Dec'21, validate Jan-May'22) ===")
    print(scores_b.to_string())
    print(f"Champion (Strategy B): {champion_b}")

    is_robust = selection_a.champion_name == champion_b
    if not is_robust:
        logger.warning(
            "Model selection is NOT robust to validation strategy: Strategy A picked "
            "'%s', Strategy B picked '%s'. Defaulting to Strategy A's champion, since "
            "its chronological tail-split most closely mirrors the actual train/test gap.",
            selection_a.champion_name, champion_b,
        )
    else:
        logger.info(
            "Model selection is robust: both strategies agree on champion '%s'.",
            selection_a.champion_name,
        )

    return {
        "champion_name": selection_a.champion_name,
        "strategy_a_scores": selection_a.validation_scores,
        "strategy_b_scores": scores_b,
        "champion_b": champion_b,
        "is_robust": is_robust,
    }


def main(
    measurements_path: str = str(PROJECT_ROOT / "data" / "1_measurements.csv"),
    weather_path: str = str(PROJECT_ROOT / "data" / "1_weather.csv"),
) -> dict:
    # 1. Initialize and prepare data
    pipeline = ForecastingPipeline(measurements_path, weather_path)
    pipeline.prepare_data()

    # 2. Data Quality Gatekeeping
    validate_data_quality(pipeline.data_quality_report_, threshold=0.1)

    # 3. Model selection - test-set-blind, via two independent strategies
    selection = select_champion(pipeline)
    champion_name = selection["champion_name"]
    champion = get_new_candidates()[champion_name]

    # 4. Train the selected champion on the FULL training window and
    # evaluate ONCE on the held-out test window.
    results = pipeline.run(champion)

    # 5. Reporting & Attribution
    evaluator = ForecastEvaluator(results["y_test"], results["predictions"], groups=results["test_meta"]["pool"])
    print("\n=== Final Test-Set Performance (MAE/RMSE) ===")
    print(pd.Series(evaluator.overall()).to_string())
    print("\n=== Per-Pool Performance (By Group) ===")
    print(evaluator.by_group().to_string())

    os.makedirs("outputs", exist_ok=True)
    reporter = EDAReporter(pipeline.panel_, pipeline.data_quality_report_)

    # Feature importance export (only meaningful for tree-based champions)
    if hasattr(champion, "_inner"):
        reporter.plot_feature_importance(champion._inner._booster)

    # MAE Attribution
    attribution = analyze_mae_contribution(results["y_test"], results["predictions"], results["test_meta"])
    logger.info("MAE Attribution Summary:\n%s", attribution.head())

    # Persistence
    results["test_meta"].assign(pred=results["predictions"]).to_csv("outputs/task1_predictions.csv", index=False)

    # Generate and save all EDA and performance reports
    eda_artifacts = reporter.export_all()

    logger.info("Pipeline execution completed. Outputs saved to 'outputs/' directory.")

    # Everything the executive summary report (executive_report.py) needs,
    # returned rather than re-derived, so there is one source of truth for
    # these numbers between the console output, the CSV/PNG artifacts, and
    # the stakeholder-facing report.
    return {
        "data_quality_report": pipeline.data_quality_report_,
        "selection": selection,
        "champion_name": champion_name,
        "test_overall": evaluator.overall(),
        "test_by_pool": evaluator.by_group(),
        "mae_attribution": attribution,
        "pool_summary_stats": reporter.pool_summary_stats(),
        "weather_correlations": reporter.weather_correlations(),
        "has_feature_importance": hasattr(champion, "_inner"),
        "eda_artifacts": eda_artifacts,
        "output_dir": "outputs",
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    main()
