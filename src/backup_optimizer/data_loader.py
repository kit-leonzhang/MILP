from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import unicodedata
from typing import Iterable, Iterator, Sequence


DATA_FILES = {
    "relation_opt": "table_1_new_opt.csv",
    "relation_out": "table_1_new_out.csv",
    "power": "table_2.csv",
    "grid": "table_3.csv",
    "external_shutdown": "table_4.csv",
    "traffic_prb": "table_5.csv",
    "rru_power": "table_6.csv",
}

ENCODINGS = ("utf-8-sig", "gbk", "utf-8")
UNIFIED_DATASET_VERSION = "unified_2026-09-07"
UNIFIED_ARCHIVE_SHA256 = "85476B42BAB9F18DF6D2CF811C5CCD8F01AB474998BC184736A0C8A6C249311A"


@dataclass(frozen=True)
class RelationRow:
    source: str
    is_base_cell: int
    energy_modes: tuple[int, int, int, int]
    cell: str
    power: str
    group: str
    hardware: str
    # 历史字段，统一数据和验收模型均不使用。None 表示缺失。
    initial_load: float | None


@dataclass(frozen=True)
class PowerRow:
    power: str
    static_kw: float
    initial_kwh: float


@dataclass(frozen=True)
class GridRow:
    grid_x: int
    grid_y: int
    longitude: float
    latitude: float
    cell: str
    rsrp: float
    azimuth: float | None
    traffic_gb: float


@dataclass(frozen=True)
class ExternalShutdownRow:
    cell: str
    time_h: float


@dataclass(frozen=True)
class TrafficPrbRow:
    cell: str
    slope: float
    intercept: float


@dataclass(frozen=True)
class RruPowerRow:
    hardware: str
    energy_power_kw: tuple[float | None, float | None, float | None, float | None]
    load_slopes: tuple[float | None, ...]
    intercept_kw: float
    cells: tuple[str, ...]


def detect_encoding(path: Path) -> str:
    for encoding in ENCODINGS:
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                handle.read(4096)
            return encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, f"Cannot decode {path}")


def read_rows(path: Path) -> tuple[list[str], Iterator[list[str]], str]:
    encoding = detect_encoding(path)
    handle = path.open("r", encoding=encoding, newline="")
    reader = csv.reader(handle)
    header = next(reader)

    def iterator() -> Iterator[list[str]]:
        try:
            yield from reader
        finally:
            handle.close()

    return header, iterator(), encoding


def load_csv(path: Path) -> tuple[list[str], list[list[str]], str]:
    header, rows_iter, encoding = read_rows(path)
    return header, list(rows_iter), encoding


def parse_float(value: str, default: float | None = None) -> float | None:
    text = value.strip()
    if text in ("", "/", "None", "nan", "NaN"):
        return default
    result = float(text)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return result


def parse_int(value: str, default: int = 0) -> int:
    text = value.strip()
    if not text:
        return default
    result = float(text)
    if not math.isfinite(result) or not result.is_integer():
        raise ValueError(f"Expected an integer, got {value!r}")
    return int(result)


def _header_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().lower()


def _named_rows(path: Path) -> tuple[dict[str, int], Iterator[list[str]]]:
    header, rows, _ = read_rows(path)
    names = {_header_key(name): index for index, name in enumerate(header)}
    if len(names) != len(header) or "" in names:
        rows.close()
        raise ValueError(f"Empty or duplicate header in {path}: {header}")

    def checked() -> Iterator[list[str]]:
        try:
            for line, row in enumerate(rows, start=2):
                if not row or all(not value.strip() for value in row):
                    continue
                if len(row) != len(header):
                    raise ValueError(f"{path}:{line}: expected {len(header)} columns, got {len(row)}")
                yield row
        finally:
            rows.close()

    return names, checked()


def _column(names: dict[str, int], *aliases: str, optional: bool = False) -> int | None:
    matches = {names[_header_key(alias)] for alias in aliases if _header_key(alias) in names}
    if len(matches) > 1:
        raise ValueError(f"Ambiguous columns for {aliases}: {names}")
    if matches:
        return matches.pop()
    if optional:
        return None
    raise ValueError(f"Missing required column {aliases[0]!r}; available columns: {list(names)}")


def _number(row: list[str], index: int, *, nonnegative: bool = False) -> float:
    value = parse_float(row[index])
    if value is None or (nonnegative and value < 0):
        raise ValueError(f"Invalid numeric value {row[index]!r} at column {index + 1}")
    return value


def _identifier(row: list[str], index: int) -> str:
    value = row[index].strip()
    if not value:
        raise ValueError(f"Empty identifier at column {index + 1}")
    return value


def load_relations(data_dir: Path, include_out: bool = True) -> list[RelationRow]:
    names = [("opt", DATA_FILES["relation_opt"])]
    if include_out:
        names.append(("out", DATA_FILES["relation_out"]))
    records: list[RelationRow] = []
    for source, filename in names:
        names, rows = _named_rows(data_dir / filename)
        base = _column(names, "是否基础层小区", "is_base_cell")
        modes = [_column(names, f"节能方式{i}", f"energy_mode{i}") for i in range(1, 5)]
        cell = _column(names, "基础覆盖区域", "cell")
        power = _column(names, "电源", "power")
        group = _column(names, "发射硬件组别", "group")
        hardware = _column(names, "发射硬件", "hardware")
        initial = _column(names, "初始负荷", "initial_load", optional=True)
        for row in rows:
            flags = tuple(parse_int(row[i]) for i in modes)
            base_flag = parse_int(row[base])
            if base_flag not in (0, 1) or any(flag not in (0, 1) for flag in flags):
                raise ValueError(f"Expected binary Table1 flags for {row[cell]}")
            records.append(
                RelationRow(
                    source=source,
                    is_base_cell=base_flag,
                    energy_modes=flags,
                    cell=_identifier(row, cell),
                    power=_identifier(row, power),
                    group=_identifier(row, group),
                    hardware=_identifier(row, hardware),
                    initial_load=None if initial is None else _number(row, initial),
                )
            )
    return records


def load_power_rows(data_dir: Path) -> list[PowerRow]:
    names, rows = _named_rows(data_dir / DATA_FILES["power"])
    power = _column(names, "电源", "power")
    static = _column(names, "电源静态基础功耗(kw)", "static_kw")
    initial = _column(names, "电源初始电量(kwh)", "initial_kwh")
    return [PowerRow(_identifier(r, power), _number(r, static, nonnegative=True),
                     _number(r, initial, nonnegative=True)) for r in rows]


def iter_grid_rows(data_dir: Path) -> Iterator[GridRow]:
    names, rows = _named_rows(data_dir / DATA_FILES["grid"])
    grid_x = _column(names, "GridX")
    grid_y = _column(names, "GridY")
    longitude = _column(names, "Longitude")
    latitude = _column(names, "Latitude")
    cell = _column(names, "基础覆盖区域", "cell")
    rsrp = _column(names, "基础覆盖区域信号强度", "rsrp")
    azimuth = _column(names, "方向角", "方位角", "azimuth", optional=True)
    traffic = _column(names, "基础覆盖区域数据量", "traffic_gb")
    for r in rows:
        yield GridRow(
            grid_x=parse_int(r[grid_x]),
            grid_y=parse_int(r[grid_y]),
            longitude=_number(r, longitude),
            latitude=_number(r, latitude),
            cell=_identifier(r, cell),
            rsrp=_number(r, rsrp),
            azimuth=None if azimuth is None else _number(r, azimuth),
            traffic_gb=_number(r, traffic, nonnegative=True),
        )


def load_external_shutdown_rows(data_dir: Path) -> list[ExternalShutdownRow]:
    names, rows = _named_rows(data_dir / DATA_FILES["external_shutdown"])
    cell = _column(names, "外部基础覆盖区域", "cell")
    shutdown = _column(names, "Time(h)", "time_h")
    return [ExternalShutdownRow(_identifier(r, cell), _number(r, shutdown, nonnegative=True)) for r in rows]


def load_traffic_prb_rows(data_dir: Path) -> list[TrafficPrbRow]:
    return load_traffic_prb_file(data_dir / DATA_FILES["traffic_prb"])


def load_traffic_prb_file(path: Path) -> list[TrafficPrbRow]:
    names, rows = _named_rows(path)
    cell = _column(names, "基础覆盖区域", "cell")
    slope = _column(names, "数据量斜率", "slope")
    intercept = _column(names, "截距", "intercept")
    return [TrafficPrbRow(_identifier(r, cell), _number(r, slope), _number(r, intercept)) for r in rows]


def load_rru_power_rows(data_dir: Path) -> list[RruPowerRow]:
    names, rows = _named_rows(data_dir / DATA_FILES["rru_power"])
    hardware = _column(names, "发射硬件", "hardware")
    energy_columns = [_column(names, f"节能方式{i}", f"energy_mode{i}") for i in range(1, 5)]
    intercept = _column(names, "负荷截距", "intercept_kw")
    slope_slots = {int(match[1]): index for name, index in names.items()
                   if (match := re.fullmatch(r"负荷斜率(\d+)", name))}
    cell_slots = {int(match[1]): index for name, index in names.items()
                  if (match := re.fullmatch(r"小区编号(\d+)", name))}
    if not slope_slots or slope_slots.keys() != cell_slots.keys():
        raise ValueError(f"Table6 slope/cell headers must have matching slot numbers: {names}")
    records: list[RruPowerRow] = []
    for row in rows:
        energy = tuple(parse_float(row[i]) for i in energy_columns)
        if any(value is not None and value < 0 for value in energy):
            raise ValueError(f"Negative fixed mode power for {row[hardware]}")
        slopes: list[float | None] = []
        cells: list[str] = []
        for slot in sorted(slope_slots):
            slope = parse_float(row[slope_slots[slot]])
            cell = row[cell_slots[slot]].strip()
            if not cell:
                if slope is None:
                    continue
                    # 旧表可能在无小区编号的槽位里填了数值。先保留位置，统一数据准备阶段会拒绝无名槽位。
            if cell and cell in cells:
                raise ValueError(f"Duplicate Table6 cell {cell} on {row[hardware]}")
            slopes.append(slope)
            cells.append(cell)
        records.append(
            RruPowerRow(
                hardware=_identifier(row, hardware),
                energy_power_kw=energy,
                load_slopes=tuple(slopes),
                intercept_kw=_number(row, intercept, nonnegative=True),
                cells=tuple(cells),
            )
        )
    return records


def unique(values: Iterable[str]) -> set[str]:
    return {value for value in values if value}


def data_dir_from_project_root(project_root: Path) -> Path:
    return project_root / "data" / UNIFIED_DATASET_VERSION / "raw"


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest().upper()


def verify_unified_dataset(data_dir: Path) -> dict | None:
    """准备统一输入前，先核对已验收的归档及原始文件。

    历史输入目录需要显式指定。默认统一输入缺失时直接报错。
    """
    manifest_path = data_dir.parent / "manifest.json"
    is_unified_path = data_dir.parent.name == UNIFIED_DATASET_VERSION
    if not manifest_path.exists():
        if is_unified_path:
            raise ValueError(f"Missing unified dataset manifest: {manifest_path}")
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("version") != UNIFIED_DATASET_VERSION:
        if is_unified_path:
            raise ValueError(f"Unexpected unified dataset version: {manifest.get('version')}")
        return None
    if manifest.get("archive_sha256", "").upper() != UNIFIED_ARCHIVE_SHA256:
        raise ValueError("Unified manifest does not identify the accepted archive SHA256")
    archive = data_dir.parent / "source.zip"
    if file_sha256(archive) != UNIFIED_ARCHIVE_SHA256:
        raise ValueError(f"Unified archive SHA256 mismatch: {archive}")
    entries = {entry["file"]: entry for entry in manifest["files"]}
    if set(entries) != set(DATA_FILES.values()) or len(entries) != len(manifest["files"]):
        raise ValueError("Unified manifest must identify each of the seven accepted tables exactly once")
    for filename, entry in entries.items():
        path = data_dir / filename
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"].upper():
            raise ValueError(f"Unified raw file integrity mismatch: {path}")
    return manifest
