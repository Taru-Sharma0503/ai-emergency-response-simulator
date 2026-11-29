"""Baseline ambulance dispatch.

Policy: severity (high first) -> waiting time (longest first) -> id, then pick the
feasible available ambulance with the lowest estimated response time.
All times are simulation estimates, not real-world guarantees.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.algorithms.astar import PathResult, astar
from app.models.city_graph import CityGraph
from app.models.entities import (
    Ambulance, AmbulanceStatus, Capability, Incident, IncidentStatus,
)


@dataclass(frozen=True)
class Candidate:
    ambulance_id: int
    response_time_min: float | None  # None = rejected
    note: str


@dataclass
class DispatchDecision:
    incident_id: int
    ambulance_id: int | None  # None = no feasible ambulance
    response_time_min: float | None
    route: PathResult | None
    candidates: list[Candidate]
    explanation: str


def can_respond(ambulance: Ambulance, incident: Incident) -> bool:
    return (
        incident.required_capability == Capability.GENERAL
        or ambulance.capability == incident.required_capability
    )


def dispatch_baseline(
    city: CityGraph,
    incidents: list[Incident],
    ambulances: list[Ambulance],
    current_tick: int,
) -> list[DispatchDecision]:
    """Return one decision per pending incident, in priority order. Mutates nothing."""
    pending = sorted(
        (i for i in incidents if i.status == IncidentStatus.PENDING),
        key=lambda i: (-int(i.severity), -i.waiting_time(current_tick), i.id),
    )
    free = {a.id: a for a in ambulances if a.is_available}
    decisions: list[DispatchDecision] = []

    for inc in pending:
        candidates: list[Candidate] = []
        best: tuple[PathResult, int] | None = None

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
            candidates.append(Candidate(amb_id, route.cost_min, "feasible"))
            if best is None or route.cost_min < best[0].cost_min:  # strict: ties keep lowest id
                best = (route, amb_id)

        header = (
            f"Simulation estimate: incident {inc.id} "
            f"({inc.severity.name}, waited {inc.waiting_time(current_tick)} ticks)"
        )
        if best is None:
            decisions.append(DispatchDecision(
                inc.id, None, None, None, candidates,
                f"{header} -> no feasible ambulance among {len(candidates)} available.",
            ))
            continue

        route, amb_id = best
        del free[amb_id]  # prevents double assignment within this run
        feasible = sum(1 for c in candidates if c.response_time_min is not None)
        decisions.append(DispatchDecision(
            inc.id, amb_id, route.cost_min, route, candidates,
            f"{header} -> ambulance {amb_id}, ETA {route.cost_min:.2f} min "
            f"(best of {feasible} feasible candidates).",
        ))
    return decisions


def apply_decisions(
    decisions: list[DispatchDecision],
    incidents: list[Incident],
    ambulances: list[Ambulance],
) -> None:
    """Commit decisions to entity state. Validates everything before changing anything."""
    inc_by_id = {i.id: i for i in incidents}
    amb_by_id = {a.id: a for a in ambulances}
    used: set[int] = set()

    for d in decisions:
        if d.ambulance_id is None:
            continue
        if d.ambulance_id in used:
            raise ValueError(f"ambulance {d.ambulance_id} assigned twice")
        if not amb_by_id[d.ambulance_id].is_available:
            raise ValueError(f"ambulance {d.ambulance_id} is not available")
        if inc_by_id[d.incident_id].status != IncidentStatus.PENDING:
            raise ValueError(f"incident {d.incident_id} is not pending")
        used.add(d.ambulance_id)

    for d in decisions:
        if d.ambulance_id is None:
            continue
        amb, inc = amb_by_id[d.ambulance_id], inc_by_id[d.incident_id]
        amb.status = AmbulanceStatus.TO_INCIDENT
        amb.assigned_incident_id = inc.id
        inc.status = IncidentStatus.ASSIGNED
        inc.assigned_ambulance_id = amb.id