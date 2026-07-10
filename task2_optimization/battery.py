"""
battery.py
-----------
A small value object describing the physical constraints of the battery.
Kept deliberately dumb (no optimisation logic here) so the same class
describes both the 1MW/1MWh battery (mandatory task) and the 1MW/2MWh
battery (optional subtask) - the optimizer reads these numbers and stays
identical either way.

Assumptions (stated explicitly, as requested by the task):
    * Round-trip efficiency = 100% (no charge/discharge losses). This is a
      simplification; real batteries lose 5-15% round-trip. Modelled as a
      configurable parameter (`efficiency`) defaulting to 1.0 so it's a
      one-line change to make the model more realistic.
    * The battery starts the day empty (SoC=0) and, per the task's own
      constraint, must end the day empty (SoC=0) too.
    * Power is constant within each hourly interval (i.e. "charging at 1MW
      for 1h" moves exactly 1MWh - true by definition when efficiency=1).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Battery:
    power_mw: float
    capacity_mwh: float
    efficiency: float = 1.0
    start_of_day_soc_mwh: float = 0.0

    def __post_init__(self):
        if self.power_mw <= 0 or self.capacity_mwh <= 0:
            raise ValueError("power_mw and capacity_mwh must be positive.")
        if not (0 < self.efficiency <= 1.0):
            raise ValueError("efficiency must be in (0, 1].")
        if not (0 <= self.start_of_day_soc_mwh <= self.capacity_mwh):
            raise ValueError("start_of_day_soc_mwh must be within [0, capacity_mwh].")

    @property
    def hours_to_full_charge(self) -> float:
        """How many hours of full-power charging to go from empty to full."""
        return self.capacity_mwh / self.power_mw

    def describe(self) -> str:
        return (
            f"{self.power_mw:.0f} MW / {self.capacity_mwh:.0f} MWh battery "
            f"(full charge/discharge in {self.hours_to_full_charge:.1f}h, "
            f"efficiency={self.efficiency:.0%})"
        )
