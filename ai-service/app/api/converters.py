"""Translate between API schemas and the algorithm layer."""
from __future__ import annotations

from app.algorithms.astar import PathResult
from app.algorithms.dispatch import DispatchDecision
from app.api.errors import ApiError
from app.api.schemas import CandidateOut, CityIn, DecisionOut, RouteOut, StepOut
from app.models.city_graph import CityGraph
from app.models.entities import Node, Road


def build_city(payload: CityIn) -> CityGraph:
    city = CityGraph()
    try:
        for n in payload.nodes:
            city.add_node(Node(n.id, n.x, n.y, n.label))
        for r in payload.roads:
            city.add_road(Road(
                r.id, r.from_node, r.to_node, r.distance, r.speed_limit,
                r.traffic_factor, r.is_blocked,
            ))
    except ValueError as exc:
        raise ApiError("invalid_city", str(exc)) from exc
    return city


def steps_out(result: PathResult) -> list[StepOut]:
    return [
        StepOut(road_id=s.road_id, from_node=s.from_node, to_node=s.to_node,
                distance=s.distance_km, time_min=s.minutes)
        for s in result.steps
    ]


def route_out(result: PathResult) -> RouteOut:
    return RouteOut(
        path=result.path, steps=steps_out(result),
        total_time_min=result.cost_min, total_distance=result.distance_km,
    )


def decision_out(decision: DispatchDecision) -> DecisionOut:
    route = decision.route
    return DecisionOut(
        incident_id=decision.incident_id,
        ambulance_id=decision.ambulance_id,
        response_time_min=decision.response_time_min,
        route=route_out(route) if route is not None and route.found else None,
        candidates=[
            CandidateOut(ambulance_id=c.ambulance_id,
                         response_time_min=c.response_time_min, note=c.note)
            for c in decision.candidates
        ],
        explanation=decision.explanation,
    )