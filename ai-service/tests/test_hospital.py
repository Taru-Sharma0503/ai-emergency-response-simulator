import pytest

from app.algorithms.hospital import release_bed, reserve_bed, select_hospital
from app.models import Capability, Hospital
from app.simulation.synthetic_city import build_grid_city


def test_nearest_feasible_hospital_chosen():
    hs = [Hospital(1, 24, "Far", 5), Hospital(2, 11, "Near", 5)]
    d = select_hospital(build_grid_city(), 12, Capability.GENERAL, hs)
    assert d.hospital_id == 2
    assert d.travel_time_min == pytest.approx(60 / 70)


def test_capability_filter():
    hs = [
        Hospital(1, 11, "General only", 5),
        Hospital(2, 24, "Trauma", 5, 0, frozenset({Capability.GENERAL, Capability.TRAUMA})),
    ]
    d = select_hospital(build_grid_city(), 12, Capability.TRAUMA, hs)
    assert d.hospital_id == 2  # nearer hospital lacks trauma
    assert d.candidates[0].note == "rejected: lacks trauma capability"


def test_full_hospital_skipped():
    hs = [Hospital(1, 11, "Full", 2, 2), Hospital(2, 24, "Open", 5)]
    d = select_hospital(build_grid_city(), 12, Capability.GENERAL, hs)
    assert d.hospital_id == 2
    assert d.candidates[0].note == "rejected: no available capacity"


def test_tie_breaks_to_lowest_id_and_candidates_sorted():
    hs = [Hospital(2, 11, "B", 5), Hospital(1, 11, "A", 5)]
    d = select_hospital(build_grid_city(), 12, Capability.GENERAL, hs)
    assert d.hospital_id == 1
    assert [c.hospital_id for c in d.candidates] == [1, 2]


def test_unreachable_hospital_rejected():
    city = build_grid_city()
    for road in city.outgoing_roads(0):
        city.set_blocked(road.id, True)
    d = select_hospital(city, 0, Capability.GENERAL, [Hospital(1, 24, "H", 5)])
    assert d.hospital_id is None and d.route is None
    assert d.candidates[0].note == "rejected: no route with current closures"
    assert "no feasible hospital" in d.explanation


def test_blocked_road_increases_travel_time():
    city = build_grid_city()
    city.set_blocked(city.road_between(12, 11).id, True)
    d = select_hospital(city, 12, Capability.GENERAL, [Hospital(1, 11, "Near", 5)])
    assert d.travel_time_min == pytest.approx(60 / 70 + 1.2 + 1.2)


def test_reserved_beds_are_respected():
    hs = [Hospital(1, 11, "A", 3, 2), Hospital(2, 24, "B", 5)]  # A has 1 free bed
    city = build_grid_city()
    assert select_hospital(city, 12, Capability.GENERAL, hs).hospital_id == 1
    assert select_hospital(city, 12, Capability.GENERAL, hs, reserved={1: 1}).hospital_id == 2


def test_last_bed_cannot_be_claimed_twice():
    hs = [Hospital(1, 11, "A", 1, 0), Hospital(2, 24, "B", 5)]
    city = build_grid_city()
    d1 = select_hospital(city, 12, Capability.GENERAL, hs)
    assert d1.hospital_id == 1
    reserve_bed(d1, hs)
    d2 = select_hospital(city, 12, Capability.GENERAL, hs)
    assert d2.hospital_id == 2
    with pytest.raises(ValueError):
        reserve_bed(d1, hs)  # A is now full
    assert hs[0].occupied_capacity == 1


def test_select_does_not_mutate_state():
    hs = [Hospital(1, 11, "A", 3, 1)]
    select_hospital(build_grid_city(), 12, Capability.GENERAL, hs)
    assert hs[0].occupied_capacity == 1


def test_release_bed():
    hs = [Hospital(1, 11, "A", 2, 1)]
    release_bed(1, hs)
    assert hs[0].occupied_capacity == 0
    with pytest.raises(ValueError):
        release_bed(1, hs)


def test_reserve_requires_a_hospital():
    hs = [Hospital(1, 11, "Full", 1, 1)]
    d = select_hospital(build_grid_city(), 12, Capability.GENERAL, hs)
    assert d.hospital_id is None
    with pytest.raises(ValueError):
        reserve_bed(d, hs)


def test_explanation_and_candidates_logged():
    hs = [Hospital(1, 24, "Far", 5), Hospital(2, 11, "Near", 5)]
    d = select_hospital(build_grid_city(), 12, Capability.GENERAL, hs)
    assert d.explanation.startswith("Simulation estimate")
    assert "hospital 2 'Near'" in d.explanation
    assert len(d.candidates) == 2