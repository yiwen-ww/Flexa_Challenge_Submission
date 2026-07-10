"""
run_all.py
-----------
Unified execution entry point for the Flexa Data Science Challenge.
Runs Task 1 (Net Energy Forecasting) and Task 2 (Battery Arbitrage)
sequentially.

Ensure this script is executed from the project root directory.
"""

import logging
import traceback
from pathlib import Path

# Import the main functions from the refactored entry points
import task1_main
import task2_main
import executive_report

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    logger.info("===" * 15)
    logger.info("Starting Flexa Data Science Challenge Pipeline")
    logger.info("===" * 15)

    # 1. Execute Task 1: Net Energy Forecasting
    logger.info("[Initiating Task 1: Net Energy Forecasting]")
    try:
        task1_data_path = PROJECT_ROOT / "data" / "1_measurements.csv"
        task1_weather_path = PROJECT_ROOT / "data" / "1_weather.csv"
        task1_results = task1_main.main(
            measurements_path=str(task1_data_path),
            weather_path=str(task1_weather_path),
        )
        logger.info("Task 1 completed successfully.")
    except Exception:
        logger.error("Task 1 failed:")
        traceback.print_exc()
        return

    # 2. Execute Task 2: Battery Arbitrage Optimization
    logger.info("[Initiating Task 2: Battery Arbitrage Optimization]")
    try:
        task2_prices_path = PROJECT_ROOT / "data" / "2_electricity_prices.csv"
        task2_results = task2_main.main(prices_path=str(task2_prices_path))
        logger.info("Task 2 completed successfully.")
    except Exception:
        logger.error("Task 2 failed:")
        traceback.print_exc()
        return

    # 3. Assemble the stakeholder-facing executive summary from both
    # tasks' results (see executive_report.py) - only runs if BOTH tasks
    # produced results, so a partial/failed run never generates a
    # misleading report.
    try:
        report_path = executive_report.build_report(task1_results, task2_results, output_dir="outputs")
        logger.info("Executive summary report available at: %s", report_path)
    except Exception:
        logger.error("Executive summary generation failed (pipeline results are still valid):")
        traceback.print_exc()

    logger.info("===" * 15)
    logger.info("Pipeline Execution Completed Successfully.")
    logger.info("===" * 15)


if __name__ == "__main__":
    # Configured HERE, once, for the whole pipeline (task1_main.py and
    # task2_main.py each also configure logging in their own __main__
    # block, so they still print diagnostics when run standalone).
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    main()
