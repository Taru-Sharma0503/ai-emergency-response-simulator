"""Deterministic synthetic city generator. No random data, no real geography."""
from __future__ import annotations

from app.models.city_graph import CityGraph
from app.models.entities import Node, Road


def build_grid_city(
    rows: int = 5,
    cols: int = 5,
    spacing_km: float = 1.0,
    base_speed_kmh: float = 50.0,
    arterial_speed_kmh: float = 70.0,
) -> CityGraph:
    """Grid city. The middle row and middle column are faster arterial roads."""
    city = CityGraph()
    for r in range(rows):
        for c in range(cols):
            city.add_node(Node(r * cols + c, c * spacing_km, r * spacing_km, f"({r},{c})"))

    road_id = 0
    arterial_row, arterial_col = rows // 2, cols // 2

    def link(a: int, b: int, speed: float) -> None:
        nonlocal road_id
        for u, v in ((a, b), (b, a)):  # two-way street = two directed roads
            city.add_road(Road(road_id, u, v, spacing_km, speed))
            road_id += 1

    for r in range(rows):
        for c in range(cols):
            here = r * cols + c
            if c + 1 < cols:  # horizontal link
                link(here, here + 1, arterial_speed_kmh if r == arterial_row else base_speed_kmh)
            if r + 1 < rows:  # vertical link
                link(here, here + cols, arterial_speed_kmh if c == arterial_col else base_speed_kmh)
    return city