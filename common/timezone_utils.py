"""
timezone_utils.py
-------------------
Reusable, testable helpers to (a) check whether an hourly timestamp series
is genuinely UTC or actually local civil time mislabeled as UTC, and
(b) convert a local-time series to UTC when that's actually what's wanted.

Why this needs an explicit check instead of trusting a column name like
`datetime_utc`: column names are a claim, not a guarantee. In this
project, `1_measurements.csv`/`1_weather.csv` are genuinely UTC, but
`2_electricity_prices.csv`'s `forecast_date_EET/EEST` column name is
honest about being local time - the risk this module guards against is
the *next* dataset where a `..._utc`-looking column quietly isn't, or an
un-suffixed column that people assume is local when it's actually UTC.

Detection heuristic
~~~~~~~~~~~~~~~~~~~~
A genuinely UTC hourly series, sampled at a fixed 1-hour step, has no
"structural" gaps beyond whatever real data-collection gaps exist. A
series that is actually **local civil time** in a zone that observes
Daylight Saving Time will systematically:
  * be missing exactly the wall-clock hour(s) that don't exist at the
    spring-forward transition (e.g. 02:00 local on the DST-start date), and
  * contain a day with 25 hourly rows (a repeated wall-clock hour) at the
    fall-back transition, UNLESS the source already deduplicated it (in
    which case that day instead looks "short" by one at the local level
    while still being a clean 24-hour UTC day).
Two or more calendar dates whose hour-count deviates from 24 in a pattern
that lines up with known EU/US DST transition dates is strong evidence of
local time. This is a heuristic, not a proof - it can't distinguish UTC
from a fixed (non-DST) offset - but it's exactly the failure mode that bit
us with the price file, so it's worth automating.

This module is intentionally dependency-light (only pandas) and contains
no task-specific logic, so it can be reused unchanged by any future
dataset in this project or elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# Northern-hemisphere EU DST transition dates are always the last Sunday
# of March (spring forward, 02:00->03:00 local) and the last Sunday of
# October (fall back, 03:00->02:00 local, i.e. 02:00 repeats). We don't
# hardcode the dates; instead we check whether irregular-hour-count days
# fall on a Sunday in March or October, which is a stable, calendar-rule
# based check that works for any year in the data without a lookup table.


@dataclass
class TimezoneAuditReport:
    n_rows: int
    n_irregular_days: int
    irregular_days: dict  # {date: hour_count}
    n_irregular_days_matching_eu_dst_pattern: int
    likely_utc: bool
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        verdict = "UTC (no DST fingerprint found)" if self.likely_utc else "LOCAL TIME (DST fingerprint found)"
        lines = [
            f"Timezone audit verdict: {verdict}",
            f"Rows: {self.n_rows} | Days with != 24 hourly rows: {self.n_irregular_days}",
        ]
        if self.irregular_days:
            lines.append(f"Irregular days: {self.irregular_days}")
        lines.extend(self.notes)
        return "\n".join(lines)


def audit_timestamp_timezone(timestamps: pd.Series) -> TimezoneAuditReport:
    """Inspects an hourly timestamp series and reports whether its gap
    pattern is consistent with local civil time (DST-observing) rather
    than UTC.

    Parameters
    ----------
    timestamps : pd.Series of datetime64
        Should already be parsed to datetime (not raw strings).

    Returns
    -------
    TimezoneAuditReport
    """
    ts = pd.to_datetime(pd.Series(timestamps)).sort_values()
    dates = ts.dt.date
    hour_counts = ts.groupby(dates).size()
    irregular = hour_counts[hour_counts != 24]

    dst_pattern_matches = 0
    for d in irregular.index:
        d = pd.Timestamp(d)
        is_last_sunday_march = d.month == 3 and d.dayofweek == 6 and (d + pd.Timedelta(days=7)).month == 4
        is_last_sunday_october = d.month == 10 and d.dayofweek == 6 and (d + pd.Timedelta(days=7)).month == 11
        if is_last_sunday_march or is_last_sunday_october:
            dst_pattern_matches += 1

    notes = []
    likely_utc = dst_pattern_matches == 0
    if not likely_utc:
        notes.append(
            f"{dst_pattern_matches} irregular day(s) fall exactly on the last Sunday of "
            "March/October - the EU DST transition dates. This is the fingerprint of "
            "local civil time, not UTC."
        )
    elif len(irregular):
        notes.append(
            "Irregular day(s) found but they do NOT line up with EU DST transition "
            "dates - likely genuine data gaps rather than a timezone issue."
        )

    return TimezoneAuditReport(
        n_rows=len(ts),
        n_irregular_days=len(irregular),
        irregular_days={str(k): int(v) for k, v in irregular.items()},
        n_irregular_days_matching_eu_dst_pattern=dst_pattern_matches,
        likely_utc=likely_utc,
        notes=notes,
    )


def convert_local_to_utc(
    timestamps: pd.Series,
    tz: str,
    ambiguous: str = "earliest",
    nonexistent: str = "NaT",
) -> pd.Series:
    """Converts a naive local-time series to UTC (returned tz-naive, i.e.
    UTC wall-clock, to match the convention used elsewhere in this
    project's UTC columns).

    Parameters
    ----------
    tz : IANA timezone name, e.g. "Europe/Tallinn".
    ambiguous : how to resolve the repeated hour at the DST fall-back
        transition. "earliest" (default) picks the first (pre-transition,
        still-summer-time) occurrence - a defensible default when the
        source system's behaviour is unknown, but callers with more
        context (e.g. a source system known to log the post-transition
        instance) should pass "latest" instead. Any other value is passed
        straight through to `pandas.Series.dt.tz_localize` (e.g. "infer",
        "NaT", or an explicit boolean array).
    nonexistent : how to resolve the missing hour at the DST spring-
        forward transition. "NaT" (default) marks it missing rather than
        silently guessing a shifted time; callers can then decide whether
        to drop or impute those rows.

    Caveat found while validating this function against this project's
    actual price file: the file's real gap sits at local 02:00 on each
    spring-DST date, whereas the standard IANA rule for an EET zone (e.g.
    "Europe/Tallinn") places the gap at local 03:00 (EU transitions occur
    at 01:00 UTC, which is 02:00 local for CET zones but 03:00 local for
    EET zones). This function correctly implements the real IANA rule; if
    the source system generating a given file used a simplified/generic
    "2 AM" DST rule instead, this function's UTC output will be off by
    exactly one hour for the single boundary hour each year. See
    `tests/test_timezone_utils.py::test_price_file_gap_hour_differs_from_standard_tallinn_rule`
    for the concrete finding on this project's data - it's a 2-rows-a-year
    edge case, flagged rather than silently patched.
    """
    naive = pd.to_datetime(pd.Series(timestamps))

    # pandas' tz_localize doesn't accept the strings "earliest"/"latest"
    # directly (only 'infer' | 'NaT' | 'raise' | a bool array) - "earliest"
    # means "treat the repeated hour as still being in DST", i.e. True;
    # "latest" means the post-transition, standard-time instance, i.e.
    # False. Translate our friendlier API into what pandas expects.
    if ambiguous == "earliest":
        ambiguous_arg = True
    elif ambiguous == "latest":
        ambiguous_arg = False
    else:
        ambiguous_arg = ambiguous

    localized = naive.dt.tz_localize(tz, ambiguous=ambiguous_arg, nonexistent=nonexistent)
    utc = localized.dt.tz_convert("UTC").dt.tz_localize(None)
    return utc
