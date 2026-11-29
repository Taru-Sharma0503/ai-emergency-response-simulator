"""Hospital selection: capability + simulated capacity filter, then minimum travel time.

All capacities and times are simulation estimates, not real-world guarantees.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.algorithms.astar import PathResult, astar
from app.models.city_graph import CityGraph
from app.models.entities import Capability, Hospital


@dataclass(frozen=True)
class HospitalCandidate:
    hospital_id: int
    travel_time_min: float | None  # None = rejected
    note: str


@dataclass
class HospitalDecision:
    hospital_id: int | None  # None = no feasible hospital
    travel_time_min: float | None
    route: PathResult | None
    candidates: list[HospitalCandidate]
    explanation: str


def select_hospital(
    city: CityGraph,
    from_node: int,
    required_capability: Capability,
    hospitals: list[Hospital],
    reserved: dict[int, int] | None = None,
) -> HospitalDecision:
    """Recommend a hospital. Mutates nothing.

    `reserved` maps hospital id -> beds already promised earlier in the same tick.
    """
    reserved = reserved or {}
    candidates: list[HospitalCandidate] = []
    best: tuple[PathResult, Hospital] | None = None

    for hospital in sorted(hospitals, key=lambda h: h.id):
        if required_capability not in hospital.supported_categories:
            candidates.append(HospitalCandidate(
                hospital.id, None, f"rejected: lacks {required_capability.value} capability"))
            continue
        if hospital.available_capacity - reserved.get(hospital.id, 0) <= 0:
            candidates.append(HospitalCandidate(
                hospital.id, None, "rejected: no available capacity"))
            continue
        route = astar(city, from_node, hospital.node_id)
        if not route.found:
            candidates.append(HospitalCandidate(
                hospital.id, None, "rejected: no route with current closures"))
            continue
        candidates.append(HospitalCandidate(hospital.id, route.cost_min, "feasible"))
        if best is None or route.cost_min < best[0].cost_min:  # strict: ties keep lowest id
            best = (route, hospital)

    header = f"Simulation estimate: from node {from_node} ({required_capability.value})"
    if best is None:
        return HospitalDecision(
            None, None, None, candidates,
            f"{header} -> no feasible hospital among {len(hospitals)}.",
        )

    route, hospital = best
    feasible = sum(1 for c in candidates if c.travel_time_min is not None)
    return HospitalDecision(
        hospital.id, route.cost_min, route, candidates,
        f"{header} -> hospital {hospital.id} '{hospital.name}', travel {route.cost_min:.2f} min "
        f"(best of {feasible} feasible of {len(hospitals)} hospitals).",
    )


def reserve_bed(decision: HospitalDecision, hospitals: list[Hospital]) -> None:
    """Commit a decision by occupying one bed. Raises if the hospital is full."""
    if decision.hospital_id is None:
        raise ValueError("decision has no hospital")
    hospital = next(h for h in hospitals if h.id == decision.hospital_id)
    if hospital.available_capacity <= 0:
        raise ValueError(f"hospital {hospital.id} has no available capacity")
    hospital.occupied_capacity += 1


def release_bed(hospital_id: int, hospitals: list[Hospital]) -> None:
    """Free one bed when a simulated patient is discharged."""
    hospital = next(h for h in hospitals if h.id == hospital_id)
    if hospital.occupied_capacity <= 0:
        raise ValueError(f"hospital {hospital_id} has no occupied beds")
    hospital.occupied_capacity -= 1