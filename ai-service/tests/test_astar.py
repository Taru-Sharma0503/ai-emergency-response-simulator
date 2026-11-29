import itertools

import networkx as nx
import pytest

from app.algorithms.astar import astar
from app.simulation.synthetic_city import build_grid_city


def test_start_equals_goal():
    r = astar(build_grid_city(), 7, 7)
    assert r.found and r.path == [7] and r.steps == []
    assert r.cost_min == 0.0 and r.distance_km == 0.0


def test_reachable_route_has_optimal_cost():
    r = astar(build_grid_city(), 0, 24)
    assert r.found
    assert r.path[0] == 0 and r.path[-1] == 24
    assert len(r.steps) == 8
    assert r.distance_km == pytest.approx(8.0)
    # best case uses 4 local roads (1.2 min) and 4 arterial roads (60/70 min)
    assert r.cost_min == pytest.approx(4 * 1.2 + 4 * 60 / 70)


def test_unknown_node_raises():
    with pytest.raises(ValueError):
        astar(build_grid_city(), 0, 999)


def test_unreachable_goal_returns_no_route():
    city = build_grid_city()
    for road in city.outgoing_roads(0):
        city.set_blocked(road.id, True)
    r = astar(city, 0, 24)
    assert not r.found
    assert r.path == [] and r.cost_min == float("inf")
    assert "no route" in r.explanation


def test_blocked_road_changes_route():
    city = build_grid_city()
    assert astar(city, 0, 1).path == [0, 1]
    city.set_blocked(city.road_between(0, 1).id, True)
    r = astar(city, 0, 1)
    assert r.path == [0, 5, 6, 1]
    assert r.cost_min == pytest.approx(3.6)


def test_traffic_change_reroutes():
    city = build_grid_city()
    city.set_traffic_factor(city.road_between(0, 1).id, 5.0)  # direct = 6.0 min
    r = astar(city, 0, 1)
    assert r.path == [0, 5, 6, 1]
    assert r.cost_min == pytest.approx(3.6)


def test_matches_dijkstra_on_all_pairs_with_traffic_and_closures():
    city = build_grid_city()
    city.set_blocked(city.road_between(0, 1).id, True)
    city.set_blocked(city.road_between(12, 13).id, True)
    city.set_traffic_factor(city.road_between(6, 7).id, 3.0)
    city.set_traffic_factor(city.road_between(11, 12).id, 2.0)

    ref = nx.DiGraph()
    for road in city.roads:
        if not road.is_blocked:
            ref.add_edge(road.from_node, road.to_node, w=road.travel_time_min)

    for s, t in itertools.product(range(25), repeat=2):
        expected = nx.shortest_path_length(ref, s, t, weight="w")
        assert astar(city, s, t).cost_min == pytest.approx(expected), (s, t)


def test_steps_are_consistent_with_totals():
    r = astar(build_grid_city(), 3, 21)
    assert sum(s.minutes for s in r.steps) == pytest.approx(r.cost_min)
    assert [s.from_node for s in r.steps] == r.path[:-1]
    assert [s.to_node for s in r.steps] == r.path[1:]
    assert r.explanation.startswith("Simulation estimate")


def test_result_is_deterministic():
    a = astar(build_grid_city(), 0, 24)
    b = astar(build_grid_city(), 0, 24)
    assert a.path == b.path and a.nodes_expanded == b.nodes_expanded