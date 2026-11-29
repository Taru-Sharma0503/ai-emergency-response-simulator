import pytest

from app.algorithms.compare import compare_dispatch
from app.models import (
    Ambulance, AmbulanceStatus, Capability, Incident, IncidentStatus, Severity,
)
from app.simulation.synthetic_city import build_grid_city


def test_conflict_scenario_optimal_saves_weighted_time():
    inc = [Incident(1, 3, Severity.HIGH, 0), Incident(2, 1, Severity.HIGH, 0)]
    amb = [Ambulance(1, 2), Ambulance(2, 9)]
    c = compare_dispatch(build_grid_city(), inc, amb, 1)
    assert c.greedy.served == c.optimal.served == 2
    assert c.same_served_set
    assert c.differing_incident_ids == (1, 2)
    assert c.optimal.total_response_min == pytest.approx(3.6)
    assert c.optimal.weighted_response_min == pytest.approx(3 * 3.6)
    assert c.weighted_response_saving_min == pytest.approx(
        c.greedy.weighted_response_min - c.optimal.weighted_response_min)
    assert c.weighted_response_saving_min > 0


def test_identical_when_there_is_no_conflict():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11), Ambulance(2, 0)]
    c = compare_dispatch(build_grid_city(), inc, amb, 1)
    assert c.differing_incident_ids == ()
    assert c.weighted_response_saving_min == pytest.approx(0.0)
    assert c.greedy.total_distance_km == pytest.approx(c.optimal.total_distance_km)


def test_served_sets_can_differ():
    inc = [
        Incident(1, 12, Severity.CRITICAL, 0),
        Incident(2, 13, Severity.HIGH, 0, required_capability=Capability.TRAUMA),
    ]
    amb = [Ambulance(1, 11, capability=Capability.TRAUMA), Ambulance(2, 0)]
    c = compare_dispatch(build_grid_city(), inc, amb, 1)
    assert (c.greedy.served, c.optimal.served) == (1, 2)
    assert c.greedy.unserved_incident_ids == (2,)
    assert c.optimal.unserved_incident_ids == ()
    assert not c.same_served_set
    assert c.weighted_response_saving_min is None
    assert c.optimal.served_severity_weight == 7 and c.greedy.served_severity_weight == 4
    assert "not directly comparable" in c.explanation


def test_no_pending_incidents():
    inc = [Incident(1, 12, Severity.HIGH, 0, status=IncidentStatus.ASSIGNED)]
    c = compare_dispatch(build_grid_city(), inc, [Ambulance(1, 11)], 1)
    assert c.greedy.served == c.optimal.served == 0
    assert c.greedy.mean_response_min is None and c.optimal.max_response_min is None
    assert c.greedy.total_distance_km == 0.0
    assert c.differing_incident_ids == () and c.same_served_set
    assert "nothing to compare" in c.explanation


def test_summary_figures_match_the_decisions():
    inc = [Incident(1, 12, Severity.HIGH, 0), Incident(2, 24, Severity.LOW, 0)]
    amb = [Ambulance(1, 11), Ambulance(2, 0)]
    s = compare_dispatch(build_grid_city(), inc, amb, 1).optimal
    served = [d for d in s.decisions if d.ambulance_id is not None]
    etas = [d.response_time_min for d in served]
    assert s.total_response_min == pytest.approx(sum(etas))
    assert s.mean_response_min == pytest.approx(sum(etas) / len(etas))
    assert s.max_response_min == pytest.approx(max(etas))
    assert s.total_distance_km == pytest.approx(sum(d.route.distance_km for d in served))
    assert s.weighted_response_min == pytest.approx(
        sum({1: 3, 2: 1}[d.incident_id] * d.response_time_min for d in served))


def test_compare_does_not_mutate_state_and_is_deterministic():
    inc = [Incident(1, 3, Severity.HIGH, 0), Incident(2, 1, Severity.HIGH, 0)]
    amb = [Ambulance(1, 2), Ambulance(2, 9)]
    city = build_grid_city()
    a = compare_dispatch(city, inc, amb, 1)
    b = compare_dispatch(city, inc, amb, 1)
    assert a.explanation == b.explanation
    assert all(i.status == IncidentStatus.PENDING for i in inc)
    assert all(x.status == AmbulanceStatus.AVAILABLE for x in amb)