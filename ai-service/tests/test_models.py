import math

import pytest

from app.models import (
    Ambulance, AmbulanceStatus, Capability, Hospital, Incident, Road, Severity,
)


def test_road_travel_time_includes_traffic():
    road = Road(1, 1, 2, 2.0, 60.0, 1.5)  # 2 km at 60 km/h = 2 min, x1.5
    assert road.travel_time_min == pytest.approx(3.0)


def test_blocked_road_has_infinite_travel_time():
    road = Road(1, 1, 2, 2.0, 60.0)
    road.is_blocked = True
    assert road.travel_time_min == math.inf


def test_road_rejects_invalid_values():
    with pytest.raises(ValueError):
        Road(1, 1, 2, 0.0)
    with pytest.raises(ValueError):
        Road(1, 1, 2, 1.0, speed_limit_kmh=0)
    with pytest.raises(ValueError):
        Road(1, 1, 2, 1.0, traffic_factor=0.5)


def test_incident_waiting_time():
    inc = Incident(1, 3, Severity.HIGH, created_at=5)
    assert inc.waiting_time(12) == 7
    assert inc.waiting_time(2) == 0


def test_ambulance_availability():
    amb = Ambulance(1, 0)
    assert amb.is_available
    amb.status = AmbulanceStatus.TO_INCIDENT
    assert not amb.is_available


def test_hospital_can_treat_needs_capability_and_capacity():
    h = Hospital(1, 5, "Synthetic General", 2, 1, frozenset({Capability.GENERAL}))
    assert h.can_treat(Capability.GENERAL)
    assert not h.can_treat(Capability.TRAUMA)
    h.occupied_capacity = 2
    assert not h.can_treat(Capability.GENERAL)


def test_hospital_rejects_over_capacity():
    with pytest.raises(ValueError):
        Hospital(1, 5, "Bad", 3, 4)