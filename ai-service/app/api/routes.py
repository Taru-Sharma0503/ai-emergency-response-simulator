"""HTTP endpoints of the AI service. Stateless: every request carries the data it needs,
and the service only recommends; the backend owns and updates simulation state."""
from __future__ import annotations

from fastapi import APIRouter

from app.algorithms.assignment import dispatch_optimal
from app.algorithms.astar import astar
from app.algorithms.dispatch import dispatch_baseline
from app.api.converters import build_city, decision_out, steps_out
from app.api.errors import ApiError
from app.api.schemas import (
    DispatchRequest, DispatchResponse, HealthResponse, RoutePlanRequest, RoutePlanResponse,
)
from app.models.entities import Ambulance, Incident

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="ai-service")


@router.post("/route/plan", response_model=RoutePlanResponse)
def plan_route(req: RoutePlanRequest) -> RoutePlanResponse:
    city = build_city(req.city)
    try:
        result = astar(city, req.from_node, req.to_node)
    except ValueError as exc:
        raise ApiError("unknown_node", str(exc)) from exc
    return RoutePlanResponse(
        found=result.found,
        path=result.path,
        steps=steps_out(result),
        total_time_min=result.cost_min if result.found else None,
        total_distance=result.distance_km if result.found else None,
        nodes_expanded=result.nodes_expanded,
        explanation=result.explanation,
    )


@router.post("/dispatch/assign", response_model=DispatchResponse)
def assign_dispatch(req: DispatchRequest) -> DispatchResponse:
    city = build_city(req.city)
    node_ids = {n.id for n in req.city.nodes}

    for label, ids in (("ambulance", [a.id for a in req.ambulances]),
                       ("incident", [i.id for i in req.incidents])):
        if len(ids) != len(set(ids)):
            raise ApiError("duplicate_id", f"duplicate {label} ids in request")
    for a in req.ambulances:
        if a.current_node_id not in node_ids:
            raise ApiError("unknown_node", f"ambulance {a.id} is at unknown node {a.current_node_id}")
    for i in req.incidents:
        if i.node_id not in node_ids:
            raise ApiError("unknown_node", f"incident {i.id} is at unknown node {i.node_id}")

    ambulances = [
        Ambulance(a.id, a.current_node_id, a.status, a.capability) for a in req.ambulances
    ]
    incidents = [
        Incident(i.id, i.node_id, i.severity, i.created_at, i.required_capability, i.status)
        for i in req.incidents
    ]
    policy = dispatch_baseline if req.policy == "baseline" else dispatch_optimal
    decisions = policy(city, incidents, ambulances, req.current_tick)
    return DispatchResponse(
        policy=req.policy,
        current_tick=req.current_tick,
        decisions=[decision_out(d) for d in decisions],
    )