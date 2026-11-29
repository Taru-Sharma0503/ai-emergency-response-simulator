import random

import pytest

from app.algorithms.assignment import dispatch_optimal
from app.algorithms.dispatch import apply_decisions, dispatch_baseline
from app.models import (
    Ambulance, AmbulanceStatus, Capability, Incident, IncidentStatus, Severity,
)
from app.simulation.synthetic_city import build_grid_city


def test_optimal_beats_greedy_on_conflict_scenario():
    inc = [Incident(1, 3, Severity.HIGH, 0), Incident(2, 1, Severity.HIGH, 0)]
    amb = [Ambulance(1, 2), Ambulance(2, 9)]
    city = build_grid_city()
    greedy = dispatch_baseline(city, inc, amb, 1)
    optimal = dispatch_optimal(city, inc, amb, 1)
    assert [(d.incident_id, d.ambulance_id) for d in optimal] == [(1, 2), (2, 1)]
    opt_total = sum(d.response_time_min for d in optimal)
    assert opt_total == pytest.approx(3.6)
    assert opt_total < sum(d.response_time_min for d in greedy)


def test_single_incident_matches_baseline():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11), Ambulance(2, 0)]
    city = build_grid_city()
    g = dispatch_baseline(city, inc, amb, 1)[0]
    o = dispatch_optimal(city, inc, amb, 1)[0]
    assert o.ambulance_id == g.ambulance_id == 1
    assert o.response_time_min == pytest.approx(g.response_time_min)


def test_scarce_ambulance_goes_to_higher_severity():
    inc = [Incident(1, 12, Severity.LOW, 0), Incident(2, 24, Severity.CRITICAL, 0)]
    r = dispatch_optimal(build_grid_city(), inc, [Ambulance(1, 11)], 1)
    assert (r[0].incident_id, r[0].ambulance_id) == (2, 1)  # critical, even though far
    assert (r[1].incident_id, r[1].ambulance_id) == (1, None)
    assert "higher-priority" in r[1].explanation


def test_incident_without_feasible_ambulance_is_unserved():
    city = build_grid_city()
    for road in city.outgoing_roads(0):
        city.set_blocked(road.id, True)
    r = dispatch_optimal(city, [Incident(1, 24, Severity.HIGH, 0)], [Ambulance(1, 0)], 1)
    assert r[0].ambulance_id is None and r[0].route is None
    assert "no feasible ambulance" in r[0].explanation
    assert r[0].candidates[0].note == "rejected: no route with current closures"


def test_no_ambulances_means_all_unserved():
    inc = [Incident(1, 12, Severity.HIGH, 0), Incident(2, 13, Severity.LOW, 0)]
    r = dispatch_optimal(build_grid_city(), inc, [], 1)
    assert [d.ambulance_id for d in r] == [None, None]
    assert all(d.candidates == [] for d in r)
    assert all("no feasible ambulance" in d.explanation for d in r)


def test_no_pending_incidents_returns_empty():
    inc = [Incident(1, 12, Severity.HIGH, 0, status=IncidentStatus.ASSIGNED)]
    assert dispatch_optimal(build_grid_city(), inc, [Ambulance(1, 11)], 1) == []


def test_capability_is_respected():
    inc = [Incident(1, 12, Severity.HIGH, 0, required_capability=Capability.TRAUMA)]
    amb = [Ambulance(1, 11), Ambulance(2, 0, capability=Capability.TRAUMA)]
    r = dispatch_optimal(build_grid_city(), inc, amb, 1)
    assert r[0].ambulance_id == 2
    assert r[0].candidates[0].note.startswith("rejected: capability")


def test_no_double_booking_and_decisions_apply_cleanly():
    inc = [Incident(i, 11 + i, Severity.HIGH, 0) for i in (1, 2, 3)]
    amb = [Ambulance(1, 10), Ambulance(2, 15)]
    decisions = dispatch_optimal(build_grid_city(), inc, amb, 1)
    assigned = [d.ambulance_id for d in decisions if d.ambulance_id is not None]
    assert len(assigned) == len(set(assigned)) == 2
    apply_decisions(decisions, inc, amb)
    assert sum(i.status == IncidentStatus.ASSIGNED for i in inc) == 2
    assert sum(i.status == IncidentStatus.PENDING for i in inc) == 1
    assert all(a.status == AmbulanceStatus.TO_INCIDENT for a in amb)


def test_optimal_does_not_mutate_state():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11)]
    dispatch_optimal(build_grid_city(), inc, amb, 1)
    assert inc[0].status == IncidentStatus.PENDING
    assert amb[0].status == AmbulanceStatus.AVAILABLE


def test_deterministic():
    def run():
        inc = [Incident(1, 3, Severity.HIGH, 0), Incident(2, 1, Severity.HIGH, 0)]
        amb = [Ambulance(1, 2), Ambulance(2, 9)]
        return [(d.incident_id, d.ambulance_id) for d in
                dispatch_optimal(build_grid_city(), inc, amb, 1)]
    assert run() == run()


def test_never_worse_than_greedy_when_everyone_is_served():
    rng = random.Random(42)
    city = build_grid_city()
    for _ in range(30):
        inc = [Incident(i, rng.randrange(25), rng.choice(list(Severity)), 0) for i in (1, 2, 3)]
        amb = [Ambulance(i, rng.randrange(25)) for i in (1, 2, 3)]
        sev = {i.id: int(i.severity) for i in inc}
        greedy = dispatch_baseline(city, inc, amb, 1)
        optimal = dispatch_optimal(city, inc, amb, 1)
        assert all(d.ambulance_id is not None for d in greedy + optimal)
        w_greedy = sum(sev[d.incident_id] * d.response_time_min for d in greedy)
        w_optimal = sum(sev[d.incident_id] * d.response_time_min for d in optimal)
        assert w_optimal <= w_greedy + 1e-9


# --- Milestone 5 review additions -------------------------------------------------

def _pairs(decisions):
    return [(d.incident_id, d.ambulance_id) for d in decisions]


def test_unavailable_ambulances_are_ignored():
    amb = [
        Ambulance(1, 11, status=AmbulanceStatus.TO_INCIDENT),
        Ambulance(2, 12, status=AmbulanceStatus.UNAVAILABLE),
        Ambulance(3, 0),
    ]
    r = dispatch_optimal(build_grid_city(), [Incident(1, 12, Severity.HIGH, 0)], amb, 1)
    assert r[0].ambulance_id == 3  # the only AVAILABLE one, even though it is far away
    assert [c.ambulance_id for c in r[0].candidates] == [3]


def test_unreachable_incident_does_not_block_reachable_one():
    city = build_grid_city()
    for road in city.roads:
        if road.to_node == 24:  # nobody can drive into node 24
            city.set_blocked(road.id, True)
    inc = [Incident(1, 24, Severity.HIGH, 0), Incident(2, 13, Severity.LOW, 0)]
    r = dispatch_optimal(city, inc, [Ambulance(1, 11)], 1)
    assert _pairs(r) == [(1, None), (2, 1)]
    assert "no feasible ambulance" in r[0].explanation


def test_more_ambulances_than_incidents_leaves_extras_idle():
    inc = [Incident(1, 12, Severity.HIGH, 0), Incident(2, 24, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11), Ambulance(2, 0), Ambulance(3, 23), Ambulance(4, 5)]
    r = dispatch_optimal(build_grid_city(), inc, amb, 1)
    assert _pairs(r) == [(1, 1), (2, 3)]


def test_longest_waiting_is_served_first_at_equal_severity():
    # Incident 1 is far but has waited 100 ticks; incident 2 is near and has waited 10.
    inc = [Incident(1, 24, Severity.MEDIUM, 0), Incident(2, 12, Severity.MEDIUM, 90)]
    city, amb = build_grid_city(), [Ambulance(1, 13)]
    assert _pairs(dispatch_baseline(city, inc, amb, 100)) == [(1, 1), (2, None)]
    assert _pairs(dispatch_optimal(city, inc, amb, 100)) == [(1, 1), (2, None)]


def test_waiting_priority_matches_greedy_with_one_ambulance():
    rng = random.Random(11)
    city = build_grid_city()
    for _ in range(40):
        created = rng.sample(range(0, 50), 3)  # distinct waits
        inc = [Incident(i + 1, rng.randrange(25), Severity.MEDIUM, created[i]) for i in range(3)]
        amb = [Ambulance(1, rng.randrange(25))]
        assert _pairs(dispatch_optimal(city, inc, amb, 60)) == _pairs(
            dispatch_baseline(city, inc, amb, 60))


def test_severity_beats_waiting_time():
    inc = [Incident(1, 12, Severity.LOW, 0), Incident(2, 24, Severity.CRITICAL, 99)]
    r = dispatch_optimal(build_grid_city(), inc, [Ambulance(1, 11)], 100)
    assert _pairs(r) == [(2, 1), (1, None)]  # LOW waited 100 ticks, still loses to CRITICAL


def test_waiting_beats_travel_time():
    # The nearer incident would be cheaper to serve, but the other has waited longer.
    inc = [Incident(1, 12, Severity.HIGH, 9), Incident(2, 24, Severity.HIGH, 0)]
    r = dispatch_optimal(build_grid_city(), inc, [Ambulance(1, 11)], 10)
    assert _pairs(r) == [(2, 1), (1, None)]


def test_unserved_reason_strictly_higher_priority():
    inc = [Incident(1, 12, Severity.MEDIUM, 0), Incident(2, 12, Severity.MEDIUM, 5)]
    r = dispatch_optimal(build_grid_city(), inc, [Ambulance(1, 11)], 10)
    assert _pairs(r) == [(1, 1), (2, None)]
    assert "higher-priority incidents (1)" in r[1].explanation


def test_unserved_reason_equal_priority_tie():
    inc = [Incident(1, 12, Severity.MEDIUM, 0), Incident(2, 14, Severity.MEDIUM, 0)]
    r = dispatch_optimal(build_grid_city(), inc, [Ambulance(1, 11)], 10)
    assert _pairs(r) == [(1, 1), (2, None)]  # equal priority: the cheaper trip wins
    assert "equal or higher priority (1)" in r[1].explanation


def test_serves_more_than_greedy_when_capabilities_conflict():
    # Greedy gives the CRITICAL general call to the nearby trauma ambulance, which then
    # cannot serve the trauma call. The global optimum uses the general ambulance instead.
    inc = [
        Incident(1, 12, Severity.CRITICAL, 0),
        Incident(2, 13, Severity.HIGH, 0, required_capability=Capability.TRAUMA),
    ]
    amb = [Ambulance(1, 11, capability=Capability.TRAUMA), Ambulance(2, 0)]
    city = build_grid_city()
    greedy = dispatch_baseline(city, inc, amb, 1)
    optimal = dispatch_optimal(city, inc, amb, 1)
    assert _pairs(greedy) == [(1, 1), (2, None)]
    assert _pairs(optimal) == [(1, 2), (2, 1)]
    apply_decisions(optimal, inc, amb)  # commits without double booking


def test_never_serves_fewer_or_less_severe_than_greedy_under_scarcity():
    rng = random.Random(7)
    city = build_grid_city()
    caps = [Capability.GENERAL, Capability.TRAUMA]
    for _ in range(150):
        inc = [
            Incident(i, rng.randrange(25), rng.choice(list(Severity)), rng.randrange(20),
                     rng.choice([Capability.GENERAL] * 3 + [Capability.TRAUMA]))
            for i in range(1, rng.randint(2, 6) + 1)
        ]
        amb = [Ambulance(i, rng.randrange(25), capability=rng.choice(caps))
               for i in range(1, rng.randint(1, 4) + 1)]
        sev = {i.id: int(i.severity) for i in inc}
        g = dispatch_baseline(city, inc, amb, 30)
        o = dispatch_optimal(city, inc, amb, 30)
        assert sum(d.ambulance_id is not None for d in o) >= sum(d.ambulance_id is not None for d in g)
        assert (sum(sev[d.incident_id] for d in o if d.ambulance_id is not None)
                >= sum(sev[d.incident_id] for d in g if d.ambulance_id is not None))


def test_input_order_does_not_change_the_result():
    rng = random.Random(3)
    city = build_grid_city()
    for _ in range(60):
        # Few distinct nodes and waits on purpose, so ties are common.
        inc = [Incident(i, rng.choice([2, 12, 22]), rng.choice([Severity.HIGH, Severity.MEDIUM]),
                        rng.choice([0, 5])) for i in range(1, 5)]
        amb = [Ambulance(i, rng.choice([7, 11, 17])) for i in range(1, 4)]
        expected = _pairs(dispatch_optimal(city, inc, amb, 10))
        inc2, amb2 = inc[:], amb[:]
        rng.shuffle(inc2)
        rng.shuffle(amb2)
        assert _pairs(dispatch_optimal(city, inc2, amb2, 10)) == expected


def test_huge_waiting_times_stay_numerically_safe():
    sevs = [Severity.CRITICAL, Severity.CRITICAL, Severity.HIGH, Severity.HIGH,
            Severity.MEDIUM, Severity.LOW]
    inc = [Incident(i + 1, (i * 4) % 25, s, 0) for i, s in enumerate(sevs)]
    amb = [Ambulance(1, 0), Ambulance(2, 12), Ambulance(3, 24)]
    r = dispatch_optimal(build_grid_city(), inc, amb, 5_000_000)
    served = [d for d in r if d.ambulance_id is not None]
    assert len(served) == 3
    assert all(d.response_time_min < 100 for d in served)  # no infeasible pair ever chosen
    by_id = {i.id: int(i.severity) for i in inc}
    assert sorted(by_id[d.incident_id] for d in served) == [3, 4, 4]