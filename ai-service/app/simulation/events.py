"""Simulation event log entries. All values are simulation estimates on synthetic data."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimEvent:
    tick: int
    time_min: float
    event_type: str
    entity_id: int | None
    detail: str