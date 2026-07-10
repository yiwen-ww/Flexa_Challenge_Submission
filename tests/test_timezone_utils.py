"""
test_timezone_utils.py
------------------------
Run with: python -m pytest tests/  (or: python -m unittest discover tests)

Covers the reusable timezone audit/conversion utility with small synthetic
series, so correctness doesn't rely on eyeballing the real project data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.timezone_utils import audit_timestamp_timezone, convert_local_to_utc


def test_clean_utc_series_is_detected_as_utc():
    ts = pd.date_range("2023-01-01", "2023-06-30 23:00", freq="h")
    report = audit_timestamp_timezone(pd.Series(ts))
    assert report.likely_utc is True
    assert report.n_irregular_days_matching_eu_dst_pattern == 0


def test_local_time_series_with_dst_gap_is_detected_as_local():
    # Build a full 2023 hourly UTC range, then simulate what a *local*
    # EET/EEST series looks like: drop the row corresponding to the
    # nonexistent 02:00 local time on the spring-forward date (2023-03-26).
    ts = pd.Series(pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h"))
    gap_timestamp = pd.Timestamp("2023-03-26 02:00:00")
    ts = ts[ts != gap_timestamp]
    report = audit_timestamp_timezone(ts)
    assert report.likely_utc is False
    assert report.n_irregular_days_matching_eu_dst_pattern >= 1


def test_convert_local_to_utc_matches_known_offset():
    # 2021-09-01 00:00 EEST (UTC+3, summer) should become 2021-08-31 21:00 UTC.
    local = pd.Series([pd.Timestamp("2021-09-01 00:00:00")])
    utc = convert_local_to_utc(local, tz="Europe/Tallinn")
    assert utc.iloc[0] == pd.Timestamp("2021-08-31 21:00:00")


def test_convert_local_to_utc_marks_nonexistent_hour_as_nat():
    # Real Europe/Tallinn (EET, UTC+2 winter / UTC+3 summer) observes the
    # EU-wide spring-forward instant at 01:00 UTC, which is 03:00 local in
    # an EET zone (NOT 02:00, as it would be for a CET zone like Germany).
    # So 03:00 local does not exist on the transition date - verified here
    # against a short range so pandas can infer the hourly step.
    local = pd.Series(pd.date_range("2023-03-26 01:00", "2023-03-26 04:00", freq="h"))
    utc = convert_local_to_utc(local, tz="Europe/Tallinn")
    nonexistent_row = local[local == pd.Timestamp("2023-03-26 03:00:00")].index[0]
    assert pd.isna(utc.loc[nonexistent_row])


def test_price_file_gap_hour_differs_from_standard_tallinn_rule():
    """Documents a real data quirk found while building this utility:

    The raw price file (data/2_electricity_prices.csv) is missing local
    timestamp XX:02:00 on each spring-DST date, but the *real*, IANA-
    database Europe/Tallinn rule (verified above) says the nonexistent
    hour on those dates is 03:00, not 02:00 - Estonia is in the EET zone
    (UTC+2/+3), whose EU-mandated transition instant (01:00 UTC) falls on
    the local 03:00 hour, unlike CET-zone countries (UTC+1/+2, e.g.
    Germany) where it falls on local 02:00.

    This means the file's DST gap is NOT exactly what a textbook-correct
    Europe/Tallinn conversion would produce - the source data was very
    likely generated with a simplified/generic "European DST" rule (a
    2 AM transition) rather than the real Baltic-specific rule. It's a
    minor discrepancy (2 rows/year, at the single boundary hour), it does
    NOT affect Task 2's core results (which group by local calendar date,
    never by the converted UTC value), and it's flagged here rather than
    silently "corrected" by guessing a non-standard timezone rule for a
    synthetic exercise dataset.
    """
    data_path = Path(__file__).resolve().parents[1] / "data" / "2_electricity_prices.csv"
    if not data_path.exists():
        return  # data not present in this checkout; nothing to check

    df = pd.read_csv(data_path, parse_dates=["forecast_date_EET/EEST"])
    full_range = pd.date_range(
        df["forecast_date_EET/EEST"].min(), df["forecast_date_EET/EEST"].max(), freq="h"
    )
    missing = full_range.difference(df["forecast_date_EET/EEST"])
    missing_hours = {ts.strftime("%H:%M") for ts in missing}
    assert missing_hours == {"02:00"}, (
        f"Expected the known 02:00 gap quirk, found: {missing_hours}. "
        "If this changed, re-check whether the timezone assumption still holds."
    )


if __name__ == "__main__":
    test_clean_utc_series_is_detected_as_utc()
    test_local_time_series_with_dst_gap_is_detected_as_local()
    test_convert_local_to_utc_matches_known_offset()
    test_convert_local_to_utc_marks_nonexistent_hour_as_nat()
    test_price_file_gap_hour_differs_from_standard_tallinn_rule()
    print("All timezone_utils tests passed.")
