# Battery Arbitrage Strategy Report: 1MW_1MWh_eta90

> **Executive Summary**: This report evaluates the profit-maximization potential of a 1MW_1MWh_eta90 battery system. Under a realistic 90% round-trip efficiency, the system captures arbitrage revenue by charging in low-price hours and discharging in high-price hours, subject to the constraint that it starts and ends each day empty. Solved via `MILP_BatteryOptimizer`.

## 1. Financial Performance Summary
| Key Performance Indicator | Value |
| :--- | :--- |
| Total Revenue Eur | 125,120.88 |
| Mean Daily Revenue Eur | 196.42 |
| Median Daily Revenue Eur | 142.59 |
| Min Daily Revenue Eur | 0.56 |
| Max Daily Revenue Eur | 3,422.02 |
| N Days | 637.00 |
| N Negative Revenue Days | 0.00 |

## 2. Operational Profile
- **Peak daily revenue**: €3,422, showing the system's ability to extract value during extreme price spreads.
- The chart below shows the average charge/discharge power by hour of day, overlaid with the average price - this is the clearest evidence of *when* the strategy charges (troughs) and discharges (peaks).
![Hourly Operational Profile](task2_1MW_1MWh_eta90_hourly_profile.png)

## 3. Seasonal Pattern
- Monthly revenue shows whether performance depends on a single season (e.g. winter price volatility) or is stable across the year - relevant for assessing revenue risk of an actual asset investment.
![Monthly Revenue Trend](task2_1MW_1MWh_eta90_monthly_revenue.png)

## 4. Caveats & Next Steps
1. **Efficiency**: this run already reflects a realistic 90% round-trip efficiency (vs. the idealized 100% assumption in the two required configurations) - compare its total revenue directly against the 1MW_1MWh report to see the efficiency cost.
2. **Capacity sizing**: see the console summary for the exact revenue uplift from doubling capacity (1MWh -> 2MWh) - decreasing marginal returns are expected as more hours' worth of arbitrage gets captured.
3. **Degradation cost**: battery cycling/degradation cost is not modelled here; a realistic investment case should net it against the revenue figures above.