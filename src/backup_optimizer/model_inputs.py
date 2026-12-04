from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import os
import time
from uuid import uuid4

from .data_loader import (
    DATA_FILES, UNIFIED_DATASET_VERSION, GridRow, RelationRow, load_csv,
    load_relations, iter_grid_rows, load_power_rows, load_external_shutdown_rows,
    load_traffic_prb_rows, load_rru_power_rows, verify_unified_dataset, file_sha256,
)
from .spatial_scope import build_buffered_hull_scope


@dataclass(frozen=True)
class ModelInputPaths:
    optimization_range: Path
    table5_opt: Path
    manifest: Path
    dataset_version: str = "historical"


def _replace_file(temporary: Path, path: Path) -> None:
    for attempt in range(100):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.02)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    )
    try:
        with temporary.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        _replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(text, encoding="utf-8")
        _replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _suffix(cell: str) -> str:
    return cell.rsplit("-", 1)[1]


def _cell_centroids(grid_rows: list[GridRow]) -> dict[str, tuple[float, float]]:
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for row in grid_rows:
        values = totals[row.cell]
        values[0] += row.longitude
        values[1] += row.latitude
        values[2] += 1.0
    return {
        cell: (values[0] / values[2], values[1] / values[2])
        for cell, values in totals.items()
    }


def _distance_m(
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    lon1, lat1 = first
    lon2, lat2 = second
    mean_lat = math.radians((lat1 + lat2) / 2.0)
    dx = (lon2 - lon1) * 111_320.0 * math.cos(mean_lat)
    dy = (lat2 - lat1) * 110_540.0
    return math.hypot(dx, dy)


def _nearest_donor(
    target: str,
    candidates: list[str],
    centroids: dict[str, tuple[float, float]],
) -> tuple[str, float]:
    if target not in centroids:
        raise ValueError(f"Missing Table3 position for target cell {target}")
    positioned = [cell for cell in candidates if cell in centroids]
    if not positioned:
        raise ValueError(f"No positioned Table5 donor is available for {target}")
    source = min(
        positioned,
        key=lambda cell: (_distance_m(centroids[target], centroids[cell]), cell),
    )
    return source, _distance_m(centroids[target], centroids[source])


def _copy_coefficients_for_opt(
    data_dir: Path,
    opt_relations: list[RelationRow],
    grid_rows: list[GridRow],
) -> tuple[list[list[object]], dict[str, int]]:
    """为优化范围内的小区生成可追溯的 Table 5 系数视图。

    小区缺少系数时，优先选用原表中后缀相同且地理距离最近的有坐标小区。
    没有相同后缀时，暂用原表中距离最近的有坐标小区，并记录来源。
    """
    _, raw_rows, _ = load_csv(data_dir / DATA_FILES["traffic_prb"])
    raw: dict[str, tuple[float, float]] = {}
    by_suffix: dict[str, list[str]] = defaultdict(list)
    for row in raw_rows:
        cell = row[0].strip()
        raw[cell] = (float(row[1]), float(row[2]))
        by_suffix[_suffix(cell)].append(cell)

    centroids = _cell_centroids(grid_rows)
    relation_by_cell = {
        row.cell: row
        for row in opt_relations
        if row.is_base_cell == 1 and row.cell in centroids
    }
    opt_cells = sorted(relation_by_cell)
    counts = {
        "original": 0,
        "copied_same_suffix_nearest": 0,
        "copied_nearest_any_suffix": 0,
    }
    output: list[list[object]] = []

    for cell in opt_cells:
        relation = relation_by_cell[cell]
        if cell in raw:
            source_cell = cell
            source = "original"
            detail = "table_5"
        else:
            candidates = by_suffix.get(_suffix(cell), [])
            if candidates:
                source_cell, distance_m = _nearest_donor(cell, candidates, centroids)
                source = "copied_same_suffix_nearest"
            else:
                source_cell, distance_m = _nearest_donor(cell, list(raw), centroids)
                source = "copied_nearest_any_suffix"
            detail = f"copied_from:{source_cell};distance_m:{distance_m:.3f}"

        slope, raw_intercept = raw[source_cell]
        intercept = abs(raw_intercept)
        if raw_intercept < 0:
            detail += f";intercept_abs_from:{raw_intercept:.15g}"
        counts[source] += 1

        output.append(
            [
                cell,
                f"{slope:.15g}",
                f"{intercept:.15g}",
                source,
                detail,
                "opt",
                relation.power,
                relation.group,
                relation.hardware,
            ]
        )
    return output, counts


REGION_BUFFER_METERS = 100.0


def _unique_by(rows: list, attribute: str, table: str) -> dict:
    output = {getattr(row, attribute): row for row in rows}
    if len(output) != len(rows):
        raise ValueError(f"Duplicate {attribute} identifiers in {table}")
    return output


def _prepare_unified_inputs(
    data_dir: Path,
    project_root: Path,
    source_manifest: dict,
) -> ModelInputPaths:
    """沿用已验收的 Table 3 范围及原始 Table 5、Table 6 数据。"""
    relations = load_relations(data_dir)
    relation_by_cell = _unique_by(relations, "cell", "Table1 opt/out")
    opt = {row.cell: row for row in relations if row.source == "opt" and row.is_base_cell == 1}
    out = {row.cell: row for row in relations if row.source == "out" and row.is_base_cell == 1}
    powers = _unique_by(load_power_rows(data_dir), "power", "Table2")
    shutdown = _unique_by(load_external_shutdown_rows(data_dir), "cell", "Table4")
    table5 = _unique_by(load_traffic_prb_rows(data_dir), "cell", "Table5")
    table6 = _unique_by(load_rru_power_rows(data_dir), "hardware", "Table6")
    grids: dict[tuple[int, int], GridRow] = {}
    grid_cells: set[str] = set()
    traffic_values: list[float] = []
    table3_row_count = 0
    for row in iter_grid_rows(data_dir):
        table3_row_count += 1
        if row.cell not in opt and row.cell not in out:
            raise ValueError(f"Unified Table3 has a cell outside effective Table1: {row.cell}")
        key = (row.grid_x, row.grid_y)
        previous = grids.setdefault(key, row)
        if (row.longitude, row.latitude) != (previous.longitude, previous.latitude):
            raise ValueError(f"Inconsistent coordinates for unified grid {key}")
        grid_cells.add(row.cell)
        traffic_values.append(row.traffic_gb)
    if grid_cells != set(opt) | set(out):
        raise ValueError("Unified effective Table1 cells and Table3 cells must match exactly")
    if set(table5) != set(opt):
        raise ValueError("Unified Table5 must match all effective opt cells; coefficient completion is disabled")
    if set(shutdown) != set(out):
        raise ValueError("Unified Table4 must match all effective external cells")
    if any(row.slope < 0 or row.intercept < 0 for row in table5.values()):
        raise ValueError("Accepted unified Table5 coefficients must be nonnegative; no absolute-value repair is allowed")

    hardware_cells: dict[str, set[str]] = defaultdict(set)
    hardware_ownership: dict[str, tuple] = {}
    for row in opt.values():
        hardware_cells[row.hardware].add(row.cell)
        ownership = (row.power, row.group, row.energy_modes)
        if hardware_ownership.setdefault(row.hardware, ownership) != ownership:
            raise ValueError(f"Inconsistent unified Table1 ownership or support flags for {row.hardware}")
    if set(table6) != set(hardware_cells):
        raise ValueError("Unified Table6 must exactly match effective optimization hardware")
    for hardware, cells in hardware_cells.items():
        model = table6[hardware]
        if set(model.cells) != cells or any(slope is None for slope in model.load_slopes):
            raise ValueError(f"Unified Table6 slot ownership/slopes mismatch for {hardware}; donor repair is disabled")
        flags = hardware_ownership[hardware][2]
        if any(flag and value is None for flag, value in zip(flags, model.energy_power_kw)):
            raise ValueError(f"Missing power for a supported mode of {hardware}")
    if set(powers) != {row.power for row in opt.values()}:
        raise ValueError("Unified Table2 must exactly match optimization power identifiers")

    counts = {
        "optimization_cells": len(opt),
        "external_cells": len(out),
        "hardware": len(table6),
        "optimization_powers": len(powers),
        "coverage_grid_count": len(grids),
        "required_good_grid_count": math.ceil(0.85 * len(grids)),
    }
    expected = dict(optimization_cells=202, external_cells=149, hardware=173,
                    optimization_powers=25, coverage_grid_count=914, required_good_grid_count=777)
    if counts != expected or any(source_manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unified dataset dimensions differ from the accepted instance: {counts}")
    row_counts = {
        DATA_FILES["relation_opt"]: sum(row.source == "opt" for row in relations),
        DATA_FILES["relation_out"]: sum(row.source == "out" for row in relations),
        DATA_FILES["power"]: len(powers),
        DATA_FILES["grid"]: table3_row_count,
        DATA_FILES["external_shutdown"]: len(shutdown),
        DATA_FILES["traffic_prb"]: len(table5),
        DATA_FILES["rru_power"]: len(table6),
    }
    for entry in source_manifest["files"]:
        if row_counts[entry["file"]] != entry["audited_data_rows"]:
            raise ValueError(f"Unified row count mismatch for {entry['file']}")

    output_dir = project_root / "prepared_data" / UNIFIED_DATASET_VERSION / "model_inputs"
    range_path = output_dir / "optimization_range.csv"
    _write_csv(
        range_path,
        ["GridX", "GridY", "Longitude", "Latitude"],
        [[x, y, repr(row.longitude), repr(row.latitude)] for (x, y), row in sorted(grids.items())],
    )
    table5_path = data_dir / DATA_FILES["traffic_prb"]
    manifest = {
        "dataset_version": UNIFIED_DATASET_VERSION,
        "source_manifest": str((data_dir.parent / "manifest.json").resolve()),
        "source_archive_sha256": source_manifest["archive_sha256"],
        "source_files": source_manifest["files"],
        "integrity_verified": True,
        **counts,
        "range_grid_count": len(grids),
        "table3_unique_grid_count": len(grids),
        "table3_row_count": table3_row_count,
        "total_initial_traffic": math.fsum(traffic_values),
        "optimization_range_rule": "all unique (GridX, GridY) in the accepted unified Table3; no spatial expansion or filtering",
        "optimization_range_buffer_m": None,
        "optimization_range_sha256": file_sha256(range_path),
        "effective_opt_rule": "Table1 opt is_base_cell=1; all 202 accepted cells occur in unified Table3",
        "excluded_opt_base_missing_table3_count": 0,
        "table5_rule": "use unified raw Table5 values directly; no imputation, nearest donor, or sign transformation",
        "table5_path": str(table5_path.resolve()),
        "table5_sources": {"original": len(table5), "copied_same_suffix_nearest": 0, "copied_nearest_any_suffix": 0},
        "opt_table5_row_count": len(table5),
        "table6_rule": "match numbered slope and cell headers; require exact Table1 ownership; no donor repair",
        "table1_initial_load": "absent and unused by authoritative model",
        "table3_azimuth": "absent and unused by authoritative model",
        "raw_table5_unchanged": True,
        "raw_table6_unchanged": True,
    }
    manifest_path = output_dir / "manifest.json"
    _write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return ModelInputPaths(range_path, table5_path, manifest_path, UNIFIED_DATASET_VERSION)


def prepare_model_inputs(
    data_dir: Path,
    project_root: Path,
    buffer_m: float = REGION_BUFFER_METERS,
) -> ModelInputPaths:
    source_manifest = verify_unified_dataset(data_dir)
    if source_manifest is not None:
        return _prepare_unified_inputs(data_dir, project_root, source_manifest)

    # 只有显式指定历史数据时才走旧版预处理。
    # 输出按版本存放，防止旧命令覆盖验收输入。
    output_dir = project_root / "prepared_data" / "historical" / data_dir.name / "model_inputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    relations = load_relations(data_dir, include_out=False)
    grid_rows = list(iter_grid_rows(data_dir))
    optimization_cells = {
        row.cell
        for row in relations
        if row.source == "opt" and row.is_base_cell == 1
    }
    scope = build_buffered_hull_scope(
        grid_rows,
        optimization_cells,
        buffer_m=buffer_m,
    )
    range_rows = [
        [row.grid_x, row.grid_y, f"{row.longitude:.12g}", f"{row.latitude:.12g}"]
        for row in scope.grids
    ]
    range_path = output_dir / "optimization_range.csv"
    _write_csv(range_path, ["GridX", "GridY", "Longitude", "Latitude"], range_rows)
    hull_path = output_dir / "optimization_hull_vertices.csv"
    _write_csv(
        hull_path,
        ["vertex_order", "Longitude", "Latitude"],
        [
            [index, f"{point[0]:.12g}", f"{point[1]:.12g}"]
            for index, point in enumerate(scope.hull_lonlat)
        ],
    )
    table5_rows, counts = _copy_coefficients_for_opt(data_dir, relations, grid_rows)
    table5_path = output_dir / "table_5_opt_model.csv"
    _write_csv(
        table5_path,
        [
            "cell",
            "slope",
            "intercept",
            "coefficient_source",
            "source_detail",
            "relation_source",
            "power",
            "group",
            "hardware",
        ],
        table5_rows,
    )

    manifest = {
        "dataset_version": "historical",
        "optimization_range_rule": "all Table3 grid centers inside the convex hull of opt base-cell-associated grids, buffered outward by 100 meters",
        "optimization_range_buffer_m": scope.buffer_m,
        "optimization_source_base_cell_count": scope.source_cell_count,
        "optimization_source_grid_count": scope.source_grid_count,
        "table3_unique_grid_count": scope.table3_grid_count,
        "optimization_hull_vertex_count": len(scope.hull_lonlat),
        "local_projection_origin": {
            "Longitude": scope.projection_origin[0],
            "Latitude": scope.projection_origin[1],
        },
        "effective_opt_rule": "Table1 opt base cells that appear in Table3; Table1 wins except meeting-rule demotion when absent from Table3",
        "excluded_opt_base_missing_table3_count": len(optimization_cells) - scope.source_cell_count,
        "table5_rule": "effective opt cells only; copy geographically nearest original Table5 row with same cell suffix; nearest original positioned row is provisional fallback when no suffix donor exists; negative intercepts use absolute value",
        "raw_table5_unchanged": True,
        "table5_output_rows_with_absolute_intercept": sum("intercept_abs_from:" in row[4] for row in table5_rows),
        "range_grid_count": len(range_rows),
        "opt_table5_row_count": len(table5_rows),
        "table5_sources": counts,
    }
    manifest_path = output_dir / "manifest.json"
    _write_text(
        manifest_path,
        json.dumps(manifest, ensure_ascii=True, indent=2) + "\n",
    )
    return ModelInputPaths(range_path, table5_path, manifest_path)
