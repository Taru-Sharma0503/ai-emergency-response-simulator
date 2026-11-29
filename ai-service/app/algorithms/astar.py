"""A* shortest-time pathfinding on the synthetic city graph.

All costs are simulation estimates in minutes, not real-world guarantees.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from app.models.city_graph import CityGraph
from app.models.entities import Road


@dataclass(frozen=True)
class RouteStep:
    road_id: int
    from_node: int
    to_node: int
    distance_km: float
    minutes: float


@dataclass
class PathResult:
    found: bool
    start: int
    goal: int
    path: list[int]
    steps: list[RouteStep]
    cost_min: float
    distance_km: float
    nodes_expanded: int
    explanation: str


def astar(city: CityGraph, start: int, goal: int) -> PathResult:
    for node_id in (start, goal):
        try:
            city.node(node_id)
        except KeyError:
            raise ValueError(f"unknown node id {node_id}") from None

    rate = city.min_minutes_per_km()  # lower bound on minutes per km

    def h(node_id: int) -> float:
        return city.euclidean_km(node_id, goal) * rate

    g: dict[int, float] = {start: 0.0}
    came_from: dict[int, Road] = {}
    closed: set[int] = set()
    open_heap: list[tuple[float, float, int]] = [(h(start), h(start), start)]
    expanded = 0

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue  # stale heap entry
        closed.add(current)
        expanded += 1

        if current == goal:
            return _build_found(city, start, goal, came_from, g[goal], expanded)

        for road in city.outgoing_roads(current):  # blocked roads excluded
            nxt = road.to_node
            if nxt in closed:
                continue
            tentative = g[current] + road.travel_time_min
            if tentative < g.get(nxt, math.inf):
                g[nxt] = tentative
                came_from[nxt] = road
                hn = h(nxt)
                heapq.heappush(open_heap, (tentative + hn, hn, nxt))

    blocked = sum(1 for r in city.roads if r.is_blocked)
    return PathResult(
        found=False, start=start, goal=goal, path=[], steps=[],
        cost_min=math.inf, distance_km=math.inf, nodes_expanded=expanded,
        explanation=(
            f"Simulation estimate: no route from {start} to {goal} with current closures "
            f"({blocked} blocked roads). Expanded {expanded} nodes."
        ),
    )


def _build_found(
    city: CityGraph, start: int, goal: int,
    came_from: dict[int, Road], cost: float, expanded: int,
) -> PathResult:
    roads: list[Road] = []
    node = goal
    while node != start:
        road = came_from[node]
        roads.append(road)
        node = road.from_node
    roads.reverse()

    steps = [
        RouteStep(r.id, r.from_node, r.to_node, r.distance_km, r.travel_time_min)
        for r in roads
    ]
    path = [start] + [r.to_node for r in roads]
    distance = sum(s.distance_km for s in steps)
    blocked = sum(1 for r in city.roads if r.is_blocked)
    explanation = (
        f"Simulation estimate: route {' -> '.join(map(str, path))}: "
        f"{len(steps)} roads, {cost:.2f} min, {distance:.2f} km. "
        f"Expanded {expanded} nodes; {blocked} blocked roads avoided."
    )
    return PathResult(True, start, goal, path, steps, cost, distance, expanded, explanation)