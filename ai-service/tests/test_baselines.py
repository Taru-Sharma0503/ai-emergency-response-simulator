import random

import pytest

from app.algorithms.baselines import dispatch_nearest, dispatch_random
from app.algorithms.dispatch import apply_decisions
from app.models import (
    Ambulance, AmbulanceStatus, Capability, Incident, IncidentStatus, Severity,
)
from app.simulation.engine import Simulation, SimulationConfig
from app.simulation.scenario import default_fleet, default_hospitals
from app.simulation.synthetic_city import build_grid_city


def full_sim(seed=0, policy="baseline") -> Simulation:
    cfg = SimulationConfig(seed=seed, policy=policy)
    return Simulation(build_grid_city(), default_fleet(), default_hospitals(), cfg)


# ---- nearest-only -----------------------------------------------------------
def test_nearest_serves_first_come_first_served_ignoring_severity():
    inc = [Incident(1, 12, Severity.LOW, 0), Incident(2, 12, Severity.CRITICAL, 5)]
    r = dispatch_nearest(build_grid_city(), inc, [Ambulance(1, 11)], 10)
    assert [(d.incident_id, d.ambulance_id) for d in r] == [(1, 1), (2, None)]
    assert "nearest-only" in r[0].explanation


def test_nearest_picks_lowest_eta_and_breaks_ties_by_id():
    city = build_grid_city()
    r = dispatch_nearest(city, [Incident(1, 12, Severity.HIGH, 0)], [Ambulance(1, 0), Ambulance(2, 11)], 1)
    assert r[0].ambulance_id == 2 and r[0].response_time_min == pytest.approx(60 / 70)
    tie = dispatch_nearest(city, [Incident(1, 12, Severity.HIGH, 0)], [Ambulance(2, 11), Ambulance(1, 11)], 1)
    assert tie[0].ambulance_id == 1


def test_nearest_never_double_assigns():
    inc = [Incident(1, 12, Severity.HIGH, 0), Incident(2, 13, Severity.HIGH, 1)]
    r = dispatch_nearest(build_grid_city(), inc, [Ambulance(1, 11)], 2)
    assert [d.ambulance_id for d in r] == [1, None]
    assert "no feasible ambulance" in r[1].explanation


def test_nearest_filters_capability_availability_and_closures():
    city = build_grid_city()
    trauma = [Incident(1, 12, Severity.HIGH, 0, required_capability=Capability.TRAUMA)]
    amb = [Ambulance(1, 11), Ambulance(2, 0, capability=Capability.TRAUMA),
           Ambulance(3, 12, status=AmbulanceStatus.TO_INCIDENT, capability=Capability.TRAUMA)]
    r = dispatch_nearest(city, trauma, amb, 1)
    assert r[0].ambulance_id == 2
    assert [c.ambulance_id for c in r[0].candidates] == [1, 2]
    assert r[0].candidates[0].note.startswith("rejected: capability")

    for road in city.outgoing_roads(0):
        city.set_blocked(road.id, True)
    blocked = dispatch_nearest(city, [Incident(1, 24, Severity.HIGH, 0)], [Ambulance(1, 0)], 1)
    assert blocked[0].ambulance_id is None
    assert blocked[0].candidates[0].note == "rejected: no route with current closures"


def test_nearest_ignores_non_pending_and_mutates_nothing():
    inc = [Incident(1, 12, Severity.HIGH, 0, status=IncidentStatus.ASSIGNED),
           Incident(2, 13, Severity.HIGH, 0)]
    amb = [Ambulance(1, 11)]
    r = dispatch_nearest(build_grid_city(), inc, amb, 1)
    assert [d.incident_id for d in r] == [2]
    assert inc[1].status == IncidentStatus.PENDING and amb[0].is_available
    apply_decisions(r, inc, amb)
    assert amb[0].status == AmbulanceStatus.TO_INCIDENT


# ---- random -----------------------------------------------------------------
def test_random_is_reproducible_for_the_same_rng_seed():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 0), Ambulance(2, 4), Ambulance(3, 20)]
    a = dispatch_random(build_grid_city(), inc, amb, 1, random.Random(5))
    b = dispatch_random(build_grid_city(), inc, amb, 1, random.Random(5))
    assert a[0].ambulance_id == b[0].ambulance_id


def test_random_really_varies_across_seeds_and_picks_only_feasible():
    inc = [Incident(1, 12, Severity.HIGH, 0)]
    amb = [Ambulance(1, 0), Ambulance(2, 4), Ambulance(3, 20)]
    chosen = {dispatch_random(build_grid_city(), inc, amb, 1, random.Random(s))[0].ambulance_id
              for s in range(30)}
    assert chosen == {1, 2, 3}

    trauma = [Incident(1, 12, Severity.HIGH, 0, required_capability=Capability.TRAUMA)]
    amb = [Ambulance(1, 11), Ambulance(2, 0, capability=Capability.TRAUMA)]
    for s in range(20):
        r = dispatch_random(build_grid_city(), trauma, amb, 1, random.Random(s))
        assert r[0].ambulance_id == 2


def test_random_never_double_assigns_and_commits_cleanly():
    inc = [Incident(i, 10 + i, Severity.MEDIUM, i) for i in (1, 2, 3)]
    amb = [Ambulance(1, 0), Ambulance(2, 4), Ambulance(3, 20)]
    r = dispatch_random(build_grid_city(), inc, amb, 5, random.Random(1))
    assert sorted(d.ambulance_id for d in r) == [1, 2, 3]
    apply_decisions(r, inc, amb)
    assert all(not a.is_available for a in amb)


def test_random_unreachable_is_unserved():
    city = build_grid_city()
    for road in city.outgoing_roads(0):
        city.set_blocked(road.id, True)
    r = dispatch_random(city, [Incident(1, 24, Severity.HIGH, 0)], [Ambulance(1, 0)], 1, random.Random(0))
    assert r[0].ambulance_id is None and "random baseline" in r[0].explanation


# ---- inside the simulation -----------------------------------------------------
@pytest.mark.parametrize("policy", ["nearest", "random"])
def test_new_policies_keep_state_invariants(policy):
    sim = full_sim(seed=4, policy=policy)
    for _ in range(200):
        sim.step()
        assert {a.id for a in sim.ambulances if not a.is_available} == set(sim.missions)
        ids = [m.incident_id for m in sim.missions.values()]
        assert len(ids) == len(set(ids))
        assert all(0 <= h.occupied_capacity <= h.total_capacity for h in sim.hospitals)
    assert sim.status_counts().get("RESOLVED", 0) > 3


def test_all_four_policies_face_identical_incidents_and_traffic():
    def world(sim):
        return [(e.tick, e.event_type, e.entity_id, e.detail) for e in sim.events
                if e.event_type in ("incident_created", "traffic_changed")]

    worlds = []
    for policy in ("baseline", "optimal", "nearest", "random"):
        sim = full_sim(seed=6, policy=policy)
        sim.run(150)
        worlds.append(world(sim))
    assert all(w == worlds[0] for w in worlds) and len(worlds[0]) > 10


def test_random_policy_run_is_reproducible():
    a, b = full_sim(seed=8, policy="random"), full_sim(seed=8, policy="random")
    a.run(150)
    b.run(150)
    assert [(e.tick, e.event_type, e.entity_id) for e in a.events] == \
           [(e.tick, e.event_type, e.entity_id) for e in b.events]