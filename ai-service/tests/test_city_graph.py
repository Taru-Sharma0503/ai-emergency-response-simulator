import pytest

from app.models.city_graph import CityGraph
from app.models.entities import Node, Road
from app.simulation.synthetic_city import build_grid_city


def test_grid_has_expected_size():
    city = build_grid_city()
    assert len(city.nodes) == 25
    assert len(city.roads) == 80


def test_grid_is_strongly_connected():
    assert build_grid_city().is_strongly_connected()


def test_arterial_is_faster_than_local_road():
    city = build_grid_city()
    local = city.road_between(0, 1).travel_time_min
    arterial = city.road_between(10, 11).travel_time_min
    assert local == pytest.approx(1.2)
    assert arterial == pytest.approx(60 / 70)
    assert arterial < local


def test_blocked_roads_hidden_from_outgoing():
    city = build_grid_city()
    road = city.road_between(0, 1)
    city.set_blocked(road.id, True)
    assert [r.to_node for r in city.outgoing_roads(0)] == [5]
    assert [r.to_node for r in city.outgoing_roads(0, include_blocked=True)] == [1, 5]


def test_blocking_one_road_keeps_graph_connected():
    city = build_grid_city()
    city.set_blocked(city.road_between(0, 1).id, True)
    assert city.is_strongly_connected()


def test_isolating_a_node_breaks_connectivity():
    city = build_grid_city()
    for r in city.outgoing_roads(0):
        city.set_blocked(r.id, True)
    assert not city.is_strongly_connected()


def test_duplicates_rejected():
    city = build_grid_city()
    with pytest.raises(ValueError):
        city.add_node(Node(0, 0.0, 0.0))
    with pytest.raises(ValueError):
        city.add_road(Road(0, 2, 3, 1.0))      # duplicate road id
    with pytest.raises(ValueError):
        city.add_road(Road(999, 0, 1, 1.0))    # edge 0->1 already exists


def test_road_shorter_than_straight_line_rejected():
    city = build_grid_city()
    with pytest.raises(ValueError):
        city.add_road(Road(999, 0, 12, 1.0))   # straight line is ~2.83 km


def test_outgoing_roads_sorted_by_target():
    city = build_grid_city()
    assert [r.to_node for r in city.outgoing_roads(6)] == [1, 5, 7, 11]


def test_traffic_factor_updates_travel_time():
    city = build_grid_city()
    road = city.road_between(0, 1)
    city.set_traffic_factor(road.id, 2.0)
    assert road.travel_time_min == pytest.approx(2.4)
    with pytest.raises(ValueError):
        city.set_traffic_factor(road.id, 0.9)


def test_min_minutes_per_km_uses_fastest_road():
    assert build_grid_city().min_minutes_per_km() == pytest.approx(60 / 70)