import pytest

from app.algorithms.dispatch import apply_decisions, dispatch_baseline
from app.models import (
    Ambulance, AmbulanceStatus, Capability, Incident, IncidentStatus, Severity,
)
from app.simulation.synthetic_city import build_grid_city


def test_critical_served_before_low():
    inc = [Incident(1, 12, Severity.LOW, 0), Incident(2, 12, Severity.CRITICAL, 5)]
    amb = [Ambulance(1, 11), Ambulance(2, 0)]
    r = dispatch_baseline(build_grid_city(), inc, amb, 10)
    assert [(d.incident_id, d.ambulance_id) for d in r] == [(2, 1), (1, 2)]


def test_longer_waiting_served_first_at_equal_severity():
    inc = [Incident(1, 12, Severity.MEDIUM, 5), Incident(2, 12, Severity.MEDIUM, 0)]
    r = dispatch_baseline(build_grid_city(), inc, [Ambulance(1, 11)], 10)
    assert r[0].incident_id == 2 and r[0].ambulance_id == 1
    assert r[1].incident_id == 1 and r[1].ambulance_id is None


def test_nearest_ambulance_chosen():
    amb = [Ambulance(1, 0), Ambulance(2, 11)]
    r = dispatch_baseline(build_grid_city(), [Incident(1, 12, Severity.HIGH, 0)], amb, 1)
    assert r[0].ambulance_id == 2
    assert r[0].response_time_min == pytest.approx(60 / 70)


def test_tie_breaks_to_lowest_ambulance_id():
    amb = [Ambulance(2, 11), Ambulance(1, 11)]
    r = dispatch_baseline(build_grid_city(), [Incident(1, 12, Severity.HIGH, 0)], amb, 1)
    assert r[0].ambulance_id == 1


def test_no_double_assignment_within_run():
    inc = [Incident(1, 12, Severity.HIGH, 0), Incident(2, 13, Severity.HIGH, 0)]
    r = dispatch_baseline(build_grid_city(), inc, [Ambulance(1, 11)], 1)
    assigned = [d.ambulance_id for d in r if d.ambulance_id is not None]
    assert assigned == [1]
    assert "no feasible ambulance" in r[1].explanation


def test_capability_mismatch_rejected_and_logged():
    inc = [Incident(1, 12, Severity.HIGH, 0, required_capability=Capability.TRAUMA)]
    amb = [Ambulance(1, 11), Ambulance(2, 0, capability=Capability.TRAUMA)]
    r = dispatch_baseline(build_grid_city(), inc, amb, 1)
    assert r[0].ambulance_id == 2  # general ambulance is nearer but not capable
    assert r[0].candidates[0].ambulance_id == 1
    assert r[0].candidates[0].response_time_min is None
    assert r[0].candidates[0].note.startswith("rejected: capability")


def test_unreachable_ambulance_rejected():
    city = build_grid_city()
    for road in city.outgoing_roads(0):
        city.set_blocked(road.id, True)
    r = dispatch_baseline(city, [Incident(1, 24, Severity.HIGH, 0)], [Ambulance(1, 0)], 1)
    assert r[0].ambulance_id is None
    assert r[0].candidates[0].note == "rejected: no route with current closures"


def test_only_available_ambulances_considered():
    amb = [Ambulance(1, 11, status=AmbulanceStatus.TO_INCIDENT), Ambulance(2, 0)]
    r = dispatch_baseline(build_grid_city(), [Incident(1, 12, Severity.HIGH, 0)], amb, 1)
    assert r[0].ambulance_id == 2


def test_non_pending_incidents_ignored():
    inc = [Incident(1, 12, Severity.HIGH, 0, status=IncidentStatus.ASSIGNED)]
    assert dispatch_baseline(build_grid_city(), inc, [Ambulance(1, 11)], 1) == []


def test_dispatch_does_not_mutate_state():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11)]
    dispatch_baseline(build_grid_city(), inc, amb, 1)
    assert inc[0].status == IncidentStatus.PENDING
    assert amb[0].status == AmbulanceStatus.AVAILABLE


def test_apply_decisions_updates_state():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11)]
    apply_decisions(dispatch_baseline(build_grid_city(), inc, amb, 1), inc, amb)
    assert amb[0].status == AmbulanceStatus.TO_INCIDENT
    assert amb[0].assigned_incident_id == 1
    assert inc[0].status == IncidentStatus.ASSIGNED
    assert inc[0].assigned_ambulance_id == 1


def test_apply_rejects_double_assignment_without_partial_changes():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11)]
    d = dispatch_baseline(build_grid_city(), inc, amb, 1)[0]
    with pytest.raises(ValueError):
        apply_decisions([d, d], inc, amb)
    assert amb[0].status == AmbulanceStatus.AVAILABLE
    assert inc[0].status == IncidentStatus.PENDING


def test_candidates_record_all_available_alternatives():
    amb = [
        Ambulance(1, 0),
        Ambulance(2, 11),
        Ambulance(3, 5, status=AmbulanceStatus.TO_INCIDENT),
    ]
    r = dispatch_baseline(build_grid_city(), [Incident(1, 12, Severity.HIGH, 0)], amb, 1)
    assert [c.ambulance_id for c in r[0].candidates] == [1, 2]
    assert r[0].candidates[0].response_time_min == pytest.approx(2.4 + 2 * 60 / 70)
    assert r[0].candidates[1].response_time_min == pytest.approx(60 / 70)