"""Core domain models for the synthetic city. Field names follow the team
architecture doc so they map 1:1 to the backend JSON. All data is simulated."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class Capability(str, Enum):
    GENERAL = "general"
    TRAUMA = "trauma"
    CARDIAC = "cardiac"
    PEDIATRIC = "pediatric"


class AmbulanceStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    TO_INCIDENT = "TO_INCIDENT"
    AT_INCIDENT = "AT_INCIDENT"
    TO_HOSPITAL = "TO_HOSPITAL"
    UNAVAILABLE = "UNAVAILABLE"


class IncidentStatus(str, Enum):
    PENDING = "PENDING"
    ASSIGNED = "ASSIGNED"
    EN_ROUTE = "EN_ROUTE"
    ARRIVED = "ARRIVED"
    TRANSPORTING = "TRANSPORTING"
    RESOLVED = "RESOLVED"
    UNASSIGNED = "UNASSIGNED"  # not served by the episode deadline


@dataclass(frozen=True)
class Node:
    """An intersection. x, y are synthetic coordinates in km."""
    id: int
    x: float
    y: float
    label: str = ""


@dataclass
class Road:
    """A directed road segment from from_node to to_node."""
    id: int
    from_node: int
    to_node: int
    distance_km: float
    speed_limit_kmh: float = 50.0
    traffic_factor: float = 1.0  # 1.0 = free flow, 2.0 = twice as slow
    is_blocked: bool = False

    def __post_init__(self) -> None:
        if self.distance_km <= 0:
            raise ValueError("distance_km must be positive")
        if self.speed_limit_kmh <= 0:
            raise ValueError("speed_limit_kmh must be positive")
        if self.traffic_factor < 1.0:
            raise ValueError("traffic_factor must be >= 1.0")

    @property
    def free_flow_time_min(self) -> float:
        return self.distance_km / self.speed_limit_kmh * 60.0

    @property
    def travel_time_min(self) -> float:
        """Estimated travel time in minutes; infinite if the road is blocked."""
        if self.is_blocked:
            return math.inf
        return self.free_flow_time_min * self.traffic_factor


@dataclass
class Incident:
    id: int
    node_id: int
    severity: Severity
    created_at: int  # simulation tick
    required_capability: Capability = Capability.GENERAL
    status: IncidentStatus = IncidentStatus.PENDING
    assigned_ambulance_id: int | None = None

    def waiting_time(self, current_tick: int) -> int:
        return max(0, current_tick - self.created_at)


@dataclass
class Ambulance:
    id: int
    current_node_id: int
    status: AmbulanceStatus = AmbulanceStatus.AVAILABLE
    capability: Capability = Capability.GENERAL
    assigned_incident_id: int | None = None

    @property
    def is_available(self) -> bool:
        return self.status == AmbulanceStatus.AVAILABLE


@dataclass
class Hospital:
    id: int
    node_id: int
    name: str
    total_capacity: int
    occupied_capacity: int = 0
    supported_categories: frozenset[Capability] = field(
        default_factory=lambda: frozenset({Capability.GENERAL})
    )

    def __post_init__(self) -> None:
        if self.total_capacity < 0 or not (0 <= self.occupied_capacity <= self.total_capacity):
            raise ValueError("invalid hospital capacity")

    @property
    def available_capacity(self) -> int:
        return self.total_capacity - self.occupied_capacity

    def can_treat(self, capability: Capability) -> bool:
        return capability in self.supported_categories and self.available_capacity > 0