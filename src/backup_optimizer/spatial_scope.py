from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, pi
from typing import Iterable

from .data_loader import GridRow


Point = tuple[float, float]


@dataclass(frozen=True)
class BufferedHullScope:
    grids: tuple[GridRow, ...]
    hull_lonlat: tuple[Point, ...]
    source_grid_count: int
    source_cell_count: int
    table3_grid_count: int
    buffer_m: float
    projection_origin: Point


def _cross(origin: Point, left: Point, right: Point) -> float:
    return (
        (left[0] - origin[0]) * (right[1] - origin[1])
        - (left[1] - origin[1]) * (right[0] - origin[0])
    )


def _convex_hull(points: Iterable[Point]) -> tuple[Point, ...]:
    unique = sorted(set(points))
    if len(unique) <= 1:
        return tuple(unique)

    lower: list[Point] = []
    for point in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: list[Point] = []
    for point in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return tuple(lower[:-1] + upper[:-1])


def _inside_convex_polygon(point: Point, polygon: tuple[Point, ...]) -> bool:
    if len(polygon) < 3:
        return False
    sign = 0
    for index, left in enumerate(polygon):
        right = polygon[(index + 1) % len(polygon)]
        value = _cross(left, right, point)
        if abs(value) <= 1e-9:
            continue
        current = 1 if value > 0 else -1
        if sign and current != sign:
            return False
        sign = current
    return True


def _segment_distance(point: Point, start: Point, end: Point) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return hypot(point[0] - start[0], point[1] - start[1])
    fraction = (
        (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
    ) / length_sq
    fraction = min(max(fraction, 0.0), 1.0)
    nearest = (start[0] + fraction * dx, start[1] + fraction * dy)
    return hypot(point[0] - nearest[0], point[1] - nearest[1])


def build_buffered_hull_scope(
    rows: Iterable[GridRow],
    optimization_cells: set[str],
    buffer_m: float = 100.0,
) -> BufferedHullScope:
    if buffer_m < 0:
        raise ValueError("buffer_m must be non-negative")

    representatives: dict[tuple[int, int], GridRow] = {}
    source_coordinates: dict[tuple[int, int], Point] = {}
    seen_cells: set[str] = set()
    for row in rows:
        grid = (row.grid_x, row.grid_y)
        representatives.setdefault(grid, row)
        if row.cell in optimization_cells:
            source_coordinates.setdefault(grid, (row.longitude, row.latitude))
            seen_cells.add(row.cell)

    if not source_coordinates:
        raise ValueError("No Table3 grids are associated with optimization base cells.")

    lon0 = sum(point[0] for point in source_coordinates.values()) / len(
        source_coordinates
    )
    lat0 = sum(point[1] for point in source_coordinates.values()) / len(
        source_coordinates
    )
    meters_per_lon = 111_320.0 * cos(lat0 * pi / 180.0)
    meters_per_lat = 110_540.0

    def project(point: Point) -> Point:
        return (
            (point[0] - lon0) * meters_per_lon,
            (point[1] - lat0) * meters_per_lat,
        )

    def unproject(point: Point) -> Point:
        return (
            lon0 + point[0] / meters_per_lon,
            lat0 + point[1] / meters_per_lat,
        )

    projected_source = tuple(project(point) for point in source_coordinates.values())
    hull = _convex_hull(projected_source)
    if len(hull) < 3:
        raise ValueError("Optimization-grid points do not form a two-dimensional hull.")

    def within_buffer(row: GridRow) -> bool:
        point = project((row.longitude, row.latitude))
        if _inside_convex_polygon(point, hull):
            return True
        return any(
            _segment_distance(point, hull[index], hull[(index + 1) % len(hull)])
            <= buffer_m + 1e-9
            for index in range(len(hull))
        )

    selected = tuple(
        row
        for _, row in sorted(representatives.items())
        if within_buffer(row)
    )
    return BufferedHullScope(
        grids=selected,
        hull_lonlat=tuple(unproject(point) for point in hull),
        source_grid_count=len(source_coordinates),
        source_cell_count=len(seen_cells),
        table3_grid_count=len(representatives),
        buffer_m=buffer_m,
        projection_origin=(lon0, lat0),
    )
