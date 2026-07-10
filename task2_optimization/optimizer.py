"""
optimizer.py
-------------
Per-day battery-arbitrage optimizer.

Two solver strategies are provided:

  * LinearProgramBatteryOptimizer - continuous LP. Exact and fast whenever
    efficiency = 1.0 (see `select_optimizer_for_battery()` below for why
    that condition matters).
  * MILP_BatteryOptimizer - adds a binary commitment variable to forbid
    simultaneous charging/discharging. Needed once efficiency < 1.0, where
    the LP's epsilon tie-break is no longer sufficient (see below).

Formulation (LP, solved independently for each calendar day):

    variables (for each hour t = 1..T of the day):
        charge_t    >= 0   [MW]   power drawn from the grid to charge
        discharge_t >= 0   [MW]   power delivered to the grid by discharging
        soc_t       in [0, capacity_mwh]   state of charge at END of hour t

    dynamics:
        soc_0 = battery.start_of_day_soc_mwh          (given, default 0)
        soc_t = soc_(t-1) + efficiency * charge_t - discharge_t / efficiency

    bounds:
        0 <= charge_t    <= power_mw
        0 <= discharge_t <= power_mw
        0 <= soc_t        <= capacity_mwh

    terminal constraint (from the task):
        soc_T = 0   ("battery is discharged at the end of the day")

    objective:
        maximise  sum_t ( discharge_t - charge_t ) * price_t

Why LP by default, and when MILP is actually needed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The profit function is linear in the decision variables and all
constraints are linear, so the daily problem is a genuine LP - solving it
exactly with a solver (CBC, via PuLP) is both simpler to justify and
provably optimal, unlike a hand-rolled greedy rule ("charge at the N
cheapest hours, discharge at the M priciest") which can be wrong once the
state-of-charge coupling across hours matters.

At efficiency = 1.0, a pure revenue objective is degenerate whenever
charge_t == discharge_t (net zero cashflow): "do nothing" and "charge +
discharge simultaneously at full power" have the SAME objective value, so
CBC can pick either. A vanishingly small throughput penalty
(~1e-6 EUR/MW, see LinearProgramBatteryOptimizer) breaks the tie toward
"do nothing" WITHOUT changing revenue, because at eta=1 both solutions are
truly worth the same.

Once efficiency < 1.0, that tie-break is no longer just cosmetic. Charging
then immediately discharging at a round-trip loss can become the
STRICTLY better choice during negative-price hours (the market pays you
to consume, so "losing" some energy to inefficiency while being paid
twice - once to charge, once to discharge - can beat doing nothing). The
epsilon penalty only nudges among equally-optimal solutions; it cannot
prevent a genuinely more profitable but physically nonsensical solution
from being selected by an LP relaxation. `MILP_BatteryOptimizer`'s binary
commitment variable structurally forbids simultaneous action, closing
this loophole exactly - at the cost of a slower branch-and-bound solve
instead of a single LP relaxation. `select_optimizer_for_battery()` below
makes this choice automatically based on `battery.efficiency`, so callers
never have to remember which solver a given battery configuration needs.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd
import pulp

from .battery import Battery

logger = logging.getLogger(__name__)


@dataclass
class DaySchedule:
    date: object
    hours: pd.DataFrame  # columns: hour, price, charge_mw, discharge_mw, soc_mwh, net_cashflow
    revenue: float
    status: str


class BaseOptimizer(ABC):
    @abstractmethod
    def solve_day(self, day_prices: pd.DataFrame, battery: Battery) -> DaySchedule:
        ...


def _rows_from_solved_vars(day_prices: pd.DataFrame, charge, discharge, soc) -> pd.DataFrame:
    """Shared row-building logic for both LP and MILP solvers, so the two
    optimizer classes don't maintain two copies of the same "read .value()
    off each PuLP variable and assemble a DataFrame" logic."""
    rows = []
    T = len(day_prices)
    for t in range(T):
        c = charge[t].value() or 0.0
        d = discharge[t].value() or 0.0
        s = soc[t].value() or 0.0
        price = float(day_prices.loc[t, "price"])
        rows.append(
            {
                "hour": int(day_prices.loc[t, "hour"]),
                "price": price,
                "charge_mw": c,
                "discharge_mw": d,
                "soc_mwh": s,
                "net_cashflow_eur": (d - c) * price,
            }
        )
    return pd.DataFrame(rows)


class LinearProgramBatteryOptimizer(BaseOptimizer):
    """Solves the per-day battery arbitrage LP described in the module
    docstring using PuLP's default CBC backend. Correct and fast whenever
    battery.efficiency == 1.0 (see module docstring); use
    `select_optimizer_for_battery()` rather than instantiating this class
    directly when efficiency might be < 1.0.
    """

    def __init__(self, solver: pulp.LpSolver | None = None):
        self.solver = solver or pulp.PULP_CBC_CMD(msg=False)

    def solve_day(self, day_prices: pd.DataFrame, battery: Battery) -> DaySchedule:
        day_prices = day_prices.reset_index(drop=True)
        T = len(day_prices)
        prices = day_prices["price"].to_numpy()

        prob = pulp.LpProblem("battery_arbitrage_day", pulp.LpMaximize)

        charge = [pulp.LpVariable(f"charge_{t}", lowBound=0, upBound=battery.power_mw) for t in range(T)]
        discharge = [
            pulp.LpVariable(f"discharge_{t}", lowBound=0, upBound=battery.power_mw) for t in range(T)
        ]
        soc = [
            pulp.LpVariable(f"soc_{t}", lowBound=0, upBound=battery.capacity_mwh) for t in range(T)
        ]

        # Dynamics
        prev_soc = battery.start_of_day_soc_mwh
        for t in range(T):
            prob += (
                soc[t]
                == prev_soc + battery.efficiency * charge[t] - discharge[t] * (1.0 / battery.efficiency)
            )
            prev_soc = soc[t]

        # Terminal constraint: discharged (empty) at end of day
        prob += soc[T - 1] == 0

        # Objective: maximise revenue from discharging minus cost of charging.
        # See module docstring for why the throughput_penalty tie-break is
        # only sufficient (not just convenient) when efficiency == 1.0.
        throughput_penalty = 1e-6
        prob += pulp.lpSum(
            (discharge[t] - charge[t]) * prices[t]
            - throughput_penalty * (discharge[t] + charge[t])
            for t in range(T)
        )

        prob.solve(self.solver)
        status = pulp.LpStatus[prob.status]

        hours_df = _rows_from_solved_vars(day_prices, charge, discharge, soc)
        revenue = float(hours_df["net_cashflow_eur"].sum())

        return DaySchedule(
            date=day_prices["date"].iloc[0], hours=hours_df, revenue=revenue, status=status
        )


class MILP_BatteryOptimizer(BaseOptimizer):
    """MILP variant: adds a binary commitment variable per hour to
    structurally forbid simultaneous charging and discharging, which
    matters once `battery.efficiency < 1.0` (see module docstring - the
    LP's epsilon tie-break is not sufficient in that regime). Solved with
    the same CBC backend as the LP variant, via branch-and-bound.
    """

    def __init__(self, solver: pulp.LpSolver | None = None):
        self.solver = solver or pulp.PULP_CBC_CMD(msg=False)

    def solve_day(self, day_prices: pd.DataFrame, battery: Battery) -> DaySchedule:
        day_prices = day_prices.reset_index(drop=True)
        T = len(day_prices)
        prices = day_prices["price"].to_numpy()

        prob = pulp.LpProblem("battery_arbitrage_day_milp", pulp.LpMaximize)

        charge = [pulp.LpVariable(f"charge_{t}", lowBound=0, upBound=battery.power_mw) for t in range(T)]
        discharge = [
            pulp.LpVariable(f"discharge_{t}", lowBound=0, upBound=battery.power_mw) for t in range(T)
        ]
        soc = [
            pulp.LpVariable(f"soc_{t}", lowBound=0, upBound=battery.capacity_mwh) for t in range(T)
        ]
        # 1 => charging permitted this hour, 0 => discharging/idle permitted.
        is_charging = [pulp.LpVariable(f"is_charging_{t}", cat=pulp.LpBinary) for t in range(T)]

        # Mutually-exclusive disjunction: forbids charge_t > 0 and
        # discharge_t > 0 in the same hour, regardless of price incentives.
        for t in range(T):
            prob += charge[t] <= battery.power_mw * is_charging[t]
            prob += discharge[t] <= battery.power_mw * (1 - is_charging[t])

        # Dynamics (identical to the LP variant)
        prev_soc = battery.start_of_day_soc_mwh
        for t in range(T):
            prob += (
                soc[t]
                == prev_soc + battery.efficiency * charge[t] - discharge[t] * (1.0 / battery.efficiency)
            )
            prev_soc = soc[t]

        # Terminal constraint: discharged (empty) at end of day
        prob += soc[T - 1] == 0

        # No throughput-penalty tie-break needed here: the binary variable
        # already makes "simultaneous charge+discharge" infeasible, not
        # just suboptimal, so there's nothing left to break a tie between.
        prob += pulp.lpSum((discharge[t] - charge[t]) * prices[t] for t in range(T))

        prob.solve(self.solver)
        status = pulp.LpStatus[prob.status]

        hours_df = _rows_from_solved_vars(day_prices, charge, discharge, soc)
        revenue = float(hours_df["net_cashflow_eur"].sum())

        return DaySchedule(
            date=day_prices["date"].iloc[0], hours=hours_df, revenue=revenue, status=status
        )


def select_optimizer_for_battery(battery: Battery) -> BaseOptimizer:
    """Picks LP or MILP automatically based on `battery.efficiency`, so
    callers never have to remember which solver a given configuration
    needs (see module docstring for the underlying reasoning):

      * efficiency == 1.0  -> LinearProgramBatteryOptimizer (exact, faster:
        a single LP relaxation per day rather than branch-and-bound).
      * efficiency  < 1.0  -> MILP_BatteryOptimizer (needed to structurally
        forbid the "virtual cycling on negative prices" loophole that the
        LP's epsilon tie-break can no longer prevent once efficiency < 1).
    """
    if battery.efficiency >= 1.0:
        return LinearProgramBatteryOptimizer()
    return MILP_BatteryOptimizer()


class PortfolioOptimizer:
    """Runs the per-day optimizer across an entire price history and
    aggregates the results. Kept separate from the day-level optimizers so
    the "loop over all days + aggregate" logic can be tested/reused
    independently (e.g. to later parallelise the day loop without
    touching the LP/MILP code).

    Days that fail to solve to optimality are NOT silently dropped: they
    are recorded in `skipped_days_` and logged loudly, and if more than
    `max_skipped_frac` of all days fail, `run()` raises rather than
    quietly returning a revenue total that excludes an unexpectedly large,
    invisible fraction of the price history. A handful of solver hiccups
    (e.g. a single-hour day at a DST boundary that happens to be
    infeasible) is tolerated and reported; a systematic solver failure is
    not swallowed.
    """

    def __init__(self, optimizer: BaseOptimizer, battery: Battery, max_skipped_frac: float = 0.02):
        self.optimizer = optimizer
        self.battery = battery
        self.max_skipped_frac = max_skipped_frac
        self.schedules_: list[DaySchedule] = []
        self.skipped_days_: list[dict] = []

    def run(self, prices: pd.DataFrame) -> pd.DataFrame:
        self.schedules_ = []
        self.skipped_days_ = []
        total_days = 0

        for _, day_prices in prices.groupby("date"):
            total_days += 1
            schedule = self.optimizer.solve_day(day_prices, self.battery)
            if schedule.status != "Optimal":
                logger.warning(
                    "Day %s did not solve to optimality (status=%s) - excluded from "
                    "revenue totals, recorded in skipped_days_.",
                    schedule.date, schedule.status,
                )
                self.skipped_days_.append({"date": schedule.date, "status": schedule.status})
                continue
            self.schedules_.append(schedule)

        if total_days and len(self.skipped_days_) / total_days > self.max_skipped_frac:
            raise RuntimeError(
                f"{len(self.skipped_days_)}/{total_days} days "
                f"({len(self.skipped_days_) / total_days:.1%}) failed to solve to "
                f"optimality, exceeding the {self.max_skipped_frac:.0%} tolerance. "
                f"Aborting rather than silently reporting a revenue total that "
                f"excludes this many days. Failed dates: "
                f"{[d['date'] for d in self.skipped_days_]}"
            )
        elif self.skipped_days_:
            logger.warning(
                "%d/%d day(s) were skipped (non-optimal solve) but this is within "
                "the %.0f%% tolerance - proceeding. See skipped_days_ for details.",
                len(self.skipped_days_), total_days, self.max_skipped_frac * 100,
            )

        summary_rows = [
            {"date": s.date, "revenue_eur": s.revenue, "n_hours": len(s.hours)}
            for s in self.schedules_
        ]
        return pd.DataFrame(summary_rows)

    def all_hourly_schedules(self) -> pd.DataFrame:
        frames = []
        for s in self.schedules_:
            df = s.hours.copy()
            df["date"] = s.date
            frames.append(df)
        return pd.concat(frames, ignore_index=True)
