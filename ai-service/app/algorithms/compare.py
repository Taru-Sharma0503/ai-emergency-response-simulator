"""Side-by-side comparison of the greedy baseline and the Hungarian assignment.

Both policies run on the same snapshot (same A* routes, same feasibility rules, same
priority order) and neither mutates state, so the comparison is fair. The summary
fields are reused later by the evaluation metrics milestone.
All times are simulation estimates, not real-world guarantees.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.algorithms.assignment import dispatch_optimal
from app.algorithms.dispatch import DispatchDecision, dispatch_baseline
from app.models.city_graph import CityGraph
from app.models.entities import Ambulance, Incident, IncidentStatus


@dataclass
class PolicySummary:
    policy: str
    served: int
    unserved: int
    unserved_incident_ids: tuple[int, ...]
    served_severity_weight: int  # sum of severity (1-4) over served incidents
    total_response_min: float  # sum of ETAs over served incidents
    mean_response_min: float | None  # None when nothing was served
    max_response_min: float | None
    weighted_response_min: float  # sum of severity * ETA over served incidents
    total_distance_km: float  # sum of ambulance-to-incident route distances
    decisions: list[DispatchDecision]


@dataclass
class DispatchComparison:
    greedy: PolicySummary
    optimal: PolicySummary
    differing_incident_ids: tuple[int, ...]  # incidents given a different ambulance (or none)
    same_served_set: bool
    # greedy - optimal weighted response time; only meaningful (not None) when both
    # policies served exactly the same incidents.
    weighted_response_saving_min: float | None
    explanation: str


def summarize(
    policy: str, decisions: list[DispatchDecision], severity_by_incident: dict[int, int],
) -> PolicySummary:
    served = [d for d in decisions if d.ambulance_id is not None]
    unserved = sorted(d.incident_id for d in decisions if d.ambulance_id is None)
    etas = [d.response_time_min for d in served]
    return PolicySummary(
        policy=policy,
        served=len(served),
        unserved=len(unserved),
        unserved_incident_ids=tuple(unserved),
        served_severity_weight=sum(severity_by_incident[d.incident_id] for d in served),
        total_response_min=sum(etas),
        mean_response_min=(sum(etas) / len(etas)) if etas else None,
        max_response_min=max(etas) if etas else None,
        weighted_response_min=sum(
            severity_by_incident[d.incident_id] * d.response_time_min for d in served),
        total_distance_km=sum(d.route.distance_km for d in served),
        decisions=decisions,
    )


def compare_dispatch(
    city: CityGraph,
    incidents: list[Incident],
    ambulances: list[Ambulance],
    current_tick: int,
) -> DispatchComparison:
    """Run both policies on one snapshot and summarise the differences. Mutates nothing."""
    severity = {
        i.id: int(i.severity) for i in incidents if i.status == IncidentStatus.PENDING
    }
    greedy = summarize(
        "greedy", dispatch_baseline(city, incidents, ambulances, current_tick), severity)
    optimal = summarize(
        "hungarian", dispatch_optimal(city, incidents, ambulances, current_tick), severity)

    g_map = {d.incident_id: d.ambulance_id for d in greedy.decisions}
    o_map = {d.incident_id: d.ambulance_id for d in optimal.decisions}
    differing = tuple(sorted(i for i in g_map if g_map[i] != o_map[i]))
    same_set = set(greedy.unserved_incident_ids) == set(optimal.unserved_incident_ids)
    saving = (greedy.weighted_response_min - optimal.weighted_response_min) if same_set else None

    if not g_map:
        explanation = "Simulation estimate: no pending incidents; nothing to compare."
    else:
        explanation = (
            f"Simulation estimate: greedy served {greedy.served}/{len(g_map)}, "
            f"Hungarian served {optimal.served}/{len(g_map)}; "
            f"{len(differing)} incident(s) got a different ambulance."
        )
        if saving is not None:
            explanation += f" Severity-weighted response time saved: {saving:.2f} min."
        else:
            explanation += " The served sets differ, so weighted times are not directly comparable."
    return DispatchComparison(greedy, optimal, differing, same_set, saving, explanation)