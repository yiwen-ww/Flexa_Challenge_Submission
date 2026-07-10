# Battery Arbitrage Strategy Report: 1MW_1MWh

> **Executive Summary**: This report evaluates the profit-maximization potential of a 1MW_1MWh battery system. Under idealized 100% round-trip efficiency, the system captures arbitrage revenue by charging in low-price hours and discharging in high-price hours, subject to the constraint that it starts and ends each day empty. Solved via `LinearProgramBatteryOptimizer`.

## 1. Financial Performance Summary
| Key Performance Indicator | Value |
| :--- | :--- |
| Total Revenue Eur | 181,561.02 |
| Mean Daily Revenue Eur | 285.03 |
| Median Daily Revenue Eur | 220.04 |
| Min Daily Revenue Eur | 16.60 |
| Max Daily Revenue Eur | 4,018.86 |
| N Days | 637.00 |
| N Negative Revenue Days | 0.00 |

## 2. Operational Profile
- **Peak daily revenue**: €4,019, showing the system's ability to extract value during extreme price spreads.
- The chart below shows the average charge/discharge power by hour of day, overlaid with the average price - this is the clearest evidence of *when* the strategy charges (troughs) and discharges (peaks).
![Hourly Operational Profile](task2_1MW_1MWh_hourly_profile.png)

## 3. Seasonal Pattern
- Monthly revenue shows whether performance depends on a single season (e.g. winter price volatility) or is stable across the year - relevant for assessing revenue risk of an actual asset investment.
![Monthly Revenue Trend](task2_1MW_1MWh_monthly_revenue.png)

## 4. Caveats & Next Steps
1. **Efficiency**: results assume 100% round-trip efficiency (see `battery.py`); see the `_eta90` sensitivity run for a realistic 90% RTE comparison.
2. **Capacity sizing**: see the console summary for the exact revenue uplift from doubling capacity (1MWh -> 2MWh) - decreasing marginal returns are expected as more hours' worth of arbitrage gets captured.
3. **Degradation cost**: battery cycling/degradation cost is not modelled here; a realistic investment case should net it against the revenue figures above.