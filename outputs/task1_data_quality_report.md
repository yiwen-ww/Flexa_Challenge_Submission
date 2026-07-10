# Task 1 — Data Analysis & Cleaning Report

## Data quality findings
```
Pools found: 14 (expected 16); missing pool ids: [6, 12]
Timestamps in full hourly grid: 15309
Duplicate (pool, datetime, is_consumption) rows: 0
Negative target values: 0
Zero target values: 32070 (expected for production at night / low-consumption hours)
Timezone check: datetime_utc column verified as UTC = True (Irregular day(s) found but they do NOT line up with EU DST transition dates - likely genuine data gaps rather than a timezone issue.)
Pools with missing hourly timestamps: none
```

## Per-pool net_energy distribution (training + test combined)

|   pool |   count |    mean |     std |      min |      max |   pct_zero |
|-------:|--------:|--------:|--------:|---------:|---------:|-----------:|
|      0 |   15309 | -787.78 | 2968.18 | -6134.88 | 14479.1  |       0.01 |
|     11 |   15309 | -130.88 | 1249.01 | -2146.58 |  6823.83 |       0.01 |
|      7 |   15309 |  -18.4  |  704.77 |  -919.89 |  3708.74 |       0.01 |
|     10 |   15309 |   28.38 |  502.75 |  -570.18 |  2491.87 |       0.01 |
|     14 |   15309 |  -14.75 |  454.68 |  -614.4  |  2235.05 |       0.01 |
|      5 |   15309 |  -16.12 |  429.77 |  -688.6  |  2265.5  |       0.01 |
|      9 |   15309 |  -38.28 |  406.01 |  -578.58 |  1982.7  |       0.01 |
|      3 |   15309 |   -7.73 |  287.46 |  -439.75 |  1529.65 |       0.01 |
|     15 |   15309 |  -23.02 |  281.21 |  -445.13 |  1678.56 |       0.01 |
|      8 |   15309 |    5.24 |  224.07 |  -311.05 |  1186.49 |       0.01 |
|     13 |   15309 |    5.85 |  191.59 |  -298.77 |   898.14 |       0.01 |
|      4 |   15309 |    8.04 |  173.34 |  -269.11 |   925.94 |       0.01 |
|      2 |   15309 |   -8.14 |  171.71 |  -257.42 |   920.24 |       0.01 |
|      1 |   15309 |    0.47 |  145.85 |  -201.33 |   544.4  |       0.01 |

**Pattern**: net_energy scale varies by roughly two orders of magnitude across pools (see std column) - pool 0 in particular is far larger than the rest. This is a genuine physical difference (bigger PV installation and/or more households per pool), not a data error, but it has a direct modelling consequence: a single joint model trained with an absolute-error objective (MAE/L1) will implicitly prioritise reducing error on the largest pools, since their errors dominate the loss in absolute terms. See `PoolNormalizedLightGBMForecaster` in models.py for the fix implemented for this.

## Correlation of weather variables with net_energy

|                                   |   corr_with_net_energy |
|:----------------------------------|-----------------------:|
| surface_solar_radiation_downwards |                  0.556 |
| direct_solar_radiation            |                  0.521 |
| temperature                       |                  0.33  |
| cloudcover_low                    |                 -0.261 |
| dewpoint                          |                  0.226 |
| cloudcover_total                  |                 -0.203 |
| cloudcover_mid                    |                 -0.141 |
| snowfall                          |                 -0.129 |
| cloudcover_high                   |                 -0.083 |
| total_precipitation               |                 -0.06  |
| 10_metre_v_wind_component         |                 -0.053 |
| 10_metre_u_wind_component         |                  0.033 |

**Pattern**: solar radiation variables (`surface_solar_radiation_downwards`, `direct_solar_radiation`) show the strongest correlation with net_energy, consistent with PV production being the dominant driver of net_energy during daylight hours. Cloud cover is negatively correlated, as expected (more cloud -> less irradiance -> less production).

See `task1_correlation_heatmap.png` for the full feature correlation matrix (includes lag/rolling features once the feature-engineered panel is used, not shown here since this report is built on the pre-feature-engineering merged panel).

## Data cleaning actions taken

- **No imputation needed for measurements**: zero missing hourly timestamps within any of the 14 present pools.
- **Pool count mismatch flagged, not silently patched**: task brief states 16 pools; only 14 are present in the data (ids 6 and 12 absent). Documented rather than assumed away.
- **Weather merge**: single-location weather series joined onto every pool by timestamp (left join on `datetime_utc`); no missing weather rows found after the join.
- **No target outlier removal applied**: zero-valued targets (~15% of rows) are legitimate (PV output at night / low consumption hours), not treated as missing or erroneous.
- **Timezone verified, not assumed**: `datetime_utc` columns in both source files were checked with `common.timezone_utils.audit_timestamp_timezone` and confirmed to show no DST-transition fingerprint, i.e. genuinely UTC as named (see Task 2's price file for a case where that check caught the opposite).