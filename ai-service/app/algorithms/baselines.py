"""Weaker comparison policies, used to show what smarter dispatch actually buys.

Both serve incidents first-come-first-served (creation order) and ignore severity and
waiting time:
  - nearest: each incident gets the feasible ambulance with the lowest ETA
  - random:  each incident gets a uniformly random feasible ambulance

Like the other policies they mutate nothing; use dispatch.apply_decisions to commit.
All times are simulation estimates, not real-world guarantees.
"""
from __future__ import annotations

import random
from collections.abc import Callable

from app.algorithms.astar import PathResult, astar
from app.algorithms.dispatch import Candidate, DispatchDecision, can_respond
from app.models.city_graph import CityGraph
from app.models.entities import Ambulance, Incident, IncidentStatus

Chooser = Callable[[list[int], dict[int, PathResult]], int]


def _dispatch_fifo(
    city: CityGraph,
    incidents: list[Incident],
    ambulances: list[Ambulance],
    current_tick: int,
    label: str,
    choose: Chooser,
) -> list[DispatchDecision]:
    pending = sorted(
        (i for i in incidents if i.status == IncidentStatus.PENDING),
        key=lambda i: (i.created_at, i.id),
    )
    free = {a.id: a for a in ambulances if a.is_available}
    decisions: list[DispatchDecision] = []

    for inc in pending:
        candidates: list[Candidate] = []
        routes: dict[int, PathResult] = {}
        for amb_id in sorted(free):
            amb = free[amb_id]
            if not can_respond(amb, inc):
                candidates.append(Candidate(
                    amb_id, None,
                    f"rejected: capability {amb.capability.value} "
                    f"cannot serve {inc.required_capability.value}",
                ))
                continue
            route = astar(city, amb.current_node_id, inc.node_id)
            if not route.found:
                candidates.append(Candidate(amb_id, None, "rejected: no route with current closures"))
                continue
            routes[amb_id] = route
            candidates.append(Candidate(amb_id, route.cost_min, "feasible"))

        header = (
            f"Simulation estimate ({label}): incident {inc.id} "
            f"({inc.severity.name}, waited {inc.waiting_time(current_tick)} ticks)"
        )
        if not routes:
            decisions.append(DispatchDecision(
                inc.id, None, None, None, candidates,
                f"{header} -> no feasible ambulance among {len(candidates)} available.",
            ))
            continue

        chosen = choose(sorted(routes), routes)
        del free[chosen]  # prevents double assignment within this run
        decisions.append(DispatchDecision(
            inc.id, chosen, routes[chosen].cost_min, routes[chosen], candidates,
            f"{header} -> ambulance {chosen}, ETA {routes[chosen].cost_min:.2f} min.",
        ))
    return decisions


def dispatch_nearest(
    city: CityGraph, incidents: list[Incident], ambulances: list[Ambulance], current_tick: int,
) -> list[DispatchDecision]:
    """FIFO order, lowest-ETA feasible ambulance (ties: lowest ambulance id)."""
    def nearest(ids: list[int], routes: dict[int, PathResult]) -> int:
        return min(ids, key=lambda i: (routes[i].cost_min, i))

    return _dispatch_fifo(city, incidents, ambulances, current_tick, "nearest-only, FIFO", nearest)


def dispatch_random(
    city: CityGraph, incidents: list[Incident], ambulances: list[Ambulance],
    current_tick: int, rng: random.Random,
) -> list[DispatchDecision]:
    """FIFO order, uniformly random feasible ambulance drawn from `rng`."""
    def pick(ids: list[int], routes: dict[int, PathResult]) -> int:
        return rng.choice(ids)

    return _dispatch_fifo(city, incidents, ambulances, current_tick, "random baseline, FIFO", pick)