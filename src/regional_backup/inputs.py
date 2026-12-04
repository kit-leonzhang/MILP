"""读取六个固定输入文件，标定电源并初始化可恢复的真实业务。

Table 1 的流量单位为 GB，初始 PRB 与 Table 5 的输出均为比例。Table 3
提供空间采样与信号关系。初始化迁移结束后，冻结栅格总需求和基础小区接收权重。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from operator import itemgetter
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import time

from backup_optimizer.data_loader import RruPowerRow
from backup_optimizer.model_engine import HardwareSpec, MODE_INDEX_TO_STATE, Scenario
from backup_optimizer.model_inputs import ModelInputPaths

INPUT_FILES = ('table_1.csv', 'table_3.csv', 'table_5.csv', 'table_6.csv',
               'optimization_range.csv', 'config.json')
SAMPLE_COLUMNS = ('GridX', 'GridY', '基础覆盖区域', 'Longitude', 'Latitude',
                  '基础覆盖区域数据量', '基础覆盖区域信号强度')
DATASET_VERSION = 'meeting_real_traffic_2026-11-18'
RULE_VERSION = 'real-traffic-restorable-single-group-sleep-2026-11-26'
Grid = tuple[int, int]


@dataclass
class InputTables:
    """已读取的输入及哈希，后续计算不再打开任何文件。"""
    folder: Path
    config: dict
    cells: dict[str, dict]
    samples: list[tuple[str, ...]]
    regressions: dict[str, dict]
    hardware_power: dict[str, dict]
    range_rows: list[dict]
    file_hashes: dict[str, dict]


@dataclass(slots=True)
class SpatialRelation:
    """小区在某个Grid的采样、信号及按比例分配的真实业务。"""
    cell: str
    grid: Grid
    signal_dbm: float
    sampled_gb: float
    table3_line: int
    real_gb: float = 0.


def _number(value: str, label: str, *, nonnegative=False) -> float:
    number = float(value)
    if not math.isfinite(number) or (nonnegative and number < 0):
        raise ValueError(f'{label}必须为有限数值' + ('且非负' if nonnegative else ''))
    return number


def _csv_text(content: bytes, label: str) -> str:
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'无法识别CSV编码：{label}')


def _parse_csv(content: bytes, label: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(_csv_text(content, label)))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f'CSV列名为空或重复：{label}')
    rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'CSV为空或列数不一致：{label}')
    return rows


def _parse_samples(content: bytes) -> list[tuple[str, ...]]:
    """按固定字段顺序提取空间采样列，避免为每条记录创建字典。"""
    reader = csv.reader(io.StringIO(_csv_text(content, 'Table3')))
    header = next(reader, [])
    if not header or len(header) != len(set(header)):
        raise ValueError('CSV列名为空或重复：Table3')
    if not set(SAMPLE_COLUMNS).issubset(header):
        raise ValueError('Table3缺少必需的空间采样列')
    column_positions = [header.index(column) for column in SAMPLE_COLUMNS]
    select_columns = itemgetter(*column_positions)
    rows = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError('CSV为空或列数不一致：Table3')
        rows.append(select_columns(row))
    if not rows:
        raise ValueError('CSV为空或列数不一致：Table3')
    return rows


def _index(rows: list[dict], key: str, label: str) -> dict[str, dict]:
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows) or '' in indexed:
        raise ValueError(f'{label}编号为空或重复')
    return indexed


def read_input_folder(input_folder: Path) -> InputTables:
    """读取指定目录中的六个输入文件，同时计算各文件的哈希值。"""
    folder = Path(input_folder).resolve()
    missing = [name for name in INPUT_FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f'统一输入目录缺少文件：{missing}')
    contents = {name: (folder / name).read_bytes() for name in INPUT_FILES}
    hashes = {name: {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
              for name, content in contents.items()}
    return InputTables(
        folder=folder,
        config=json.loads(contents['config.json'].decode('utf-8-sig')),
        cells=_index(_parse_csv(contents['table_1.csv'], 'Table1'), '基础覆盖区域', 'Table1小区'),
        samples=_parse_samples(contents['table_3.csv']),
        regressions=_index(_parse_csv(contents['table_5.csv'], 'Table5'), '基础覆盖区域', 'Table5小区'),
        hardware_power=_index(_parse_csv(contents['table_6.csv'], 'Table6'), '发射硬件', 'Table6 RRU'),
        range_rows=_parse_csv(contents['optimization_range.csv'], 'optimization_range'),
        file_hashes=hashes,
    )


def validate_inputs(tables: InputTables) -> None:
    """核验冻结规则、实测 PRB 单位和各小区的标记。"""
    expected = {'standard': 'meeting_20261105_new_load', 'external_cells': 'absent',
                'zero_sample_spatial_policy': 'uniform', 'power_prb_clip_ratio': 1,
                'static_work_ratio': .25, 'calibration_hours': 4,
                'coverage_fraction': .85, 'minimum_working_sources': 6,
                'weights': 'frozen_post_initial_migration',
                'zero_online_weight': 'strongest_signal_strictly_above_minus100_exact_ties_share'}
    for option, expected_value in expected.items():
        if tables.config.get(option) != expected_value:
            raise ValueError(f'不支持的配置：{option}={tables.config.get(option)!r}')
    for cell_name, cell_row in tables.cells.items():
        initial_prb = _number(cell_row['avg_prb_utilization'], f'{cell_name}初始PRB', nonnegative=True)
        if initial_prb > 1:
            raise ValueError(f'{cell_name}初始PRB必须是0到1的比例')
        _number(cell_row['avg_traffic_gb'], f'{cell_name}真实GB', nonnegative=True)
        if cell_row['是否基础层小区'] not in {'0', '1'}:
            raise ValueError(f'{cell_name}基础层标记无效')
        if any(cell_row[f'节能方式{mode}'] not in {'0', '1'} for mode in range(1, 5)):
            raise ValueError(f'{cell_name}节能方式标记无效')


def select_spatial_scope(tables: InputTables) -> dict:
    """取731个Grid与内部Table1的交集，排除没有任何范围内关系的小区。"""
    coordinates = {}
    for range_row in tables.range_rows:
        grid = (int(range_row['GridX']), int(range_row['GridY']))
        if grid in coordinates:
            raise ValueError(f'重复的优化Grid：{grid}')
        coordinates[grid] = (_number(range_row['Longitude'], 'Grid经度'),
                             _number(range_row['Latitude'], 'Grid纬度'))
    if len(coordinates) != 731:
        raise ValueError(f'优化范围必须有731个Grid，实际为{len(coordinates)}')
    by_grid = {grid: {} for grid in sorted(coordinates)}
    by_cell = defaultdict(list)
    negative_samples = []
    external_count = outside_count = 0
    grid_tokens = {}
    coordinate_tokens = {}
    for table3_line, (x, y, cell_name, longitude_text, latitude_text, traffic_text, signal) in enumerate(tables.samples, 2):
        token = (x, y)
        grid = grid_tokens.get(token)
        if grid is None:
            grid = (int(x), int(y))
            grid_tokens[token] = grid
        if grid not in coordinates:
            outside_count += 1
            continue
        if cell_name not in tables.cells:
            external_count += 1
            continue
        if cell_name in by_grid[grid]:
            raise ValueError(f'Table3存在重复Grid/小区关系：{grid}/{cell_name}')
        coordinate_token = (longitude_text, latitude_text)
        if coordinate_tokens.get(grid) != coordinate_token:
            longitude = _number(longitude_text, 'Table3经度')
            latitude = _number(latitude_text, 'Table3纬度')
            if abs(longitude - coordinates[grid][0]) > 1e-9 or abs(latitude - coordinates[grid][1]) > 1e-9:
                raise ValueError(f'Table3与范围文件坐标不一致：{grid}')
            coordinate_tokens[grid] = coordinate_token
        sampled_gb = _number(traffic_text, 'Table3采样GB')
        if sampled_gb < 0:
            negative_samples.append({'cell': cell_name, 'GridX': grid[0], 'GridY': grid[1],
                                     'table3_line': table3_line, 'original_sample_gb': sampled_gb})
        relation = SpatialRelation(cell_name, grid,
                                   _number(signal, 'Table3 RSRP'),
                                   abs(sampled_gb), table3_line)
        by_grid[grid][cell_name] = relation
        by_cell[cell_name].append(relation)
    scoped = {cell_name: row for cell_name, row in tables.cells.items() if cell_name in by_cell}
    excluded = [{'cell': cell_name, 'hardware': row['发射硬件'], 'source': row['电源'],
                 'base_cell': int(row['是否基础层小区']), 'initial_traffic_gb': float(row['avg_traffic_gb']),
                 'initial_prb_ratio': float(row['avg_prb_utilization']),
                 'reason': 'no_Table3_relation_inside_optimization_range'}
                for cell_name, row in tables.cells.items() if cell_name not in scoped]
    bases = frozenset(cell_name for cell_name, row in scoped.items() if row['是否基础层小区'] == '1')
    if not bases:
        raise ValueError('优化范围中没有可服务的基础小区')
    return {'grids': tuple(sorted(coordinates)), 'cells': scoped, 'base_cells': bases,
            'donor_cells': frozenset(scoped) - bases, 'by_grid': by_grid, 'by_cell': by_cell,
            'excluded_cells': excluded, 'negative_samples': negative_samples,
            'ignored_external_rows': external_count, 'ignored_outside_grid_rows': outside_count}


def distribute_real_traffic(scope: dict) -> dict:
    """按同一小区采样比例分配实测GB；零采样仅在已有关系中均分。"""
    zero_samples, errors = [], []
    for cell_name, relations in scope['by_cell'].items():
        sampled_total = math.fsum(relation.sampled_gb for relation in relations)
        true_total = float(scope['cells'][cell_name]['avg_traffic_gb'])
        if sampled_total == 0 and true_total > 0:
            zero_samples.append({'cell': cell_name, 'traffic_gb': true_total, 'grids': len(relations),
                                 'policy': 'uniform_over_existing_relations'})
        for relation in relations:
            fraction = relation.sampled_gb / sampled_total if sampled_total > 0 else 1 / len(relations)
            relation.real_gb = true_total * fraction
        errors.append(abs(math.fsum(relation.real_gb for relation in relations) - true_total))
    return {'zero_sample_cells': zero_samples, 'max_cell_spatial_error_gb': max(errors)}


def migrate_nonbase_once(scope: dict) -> dict:
    """一次迁移非基础业务，冻结总需求与权重；没有接收者的业务保留待恢复。"""
    holdings, suspended, totals, signals = {}, {}, {}, {}
    incoming, outgoing = defaultdict(float), defaultdict(float)
    for grid, relations in scope['by_grid'].items():
        receivers = {cell_name: relation for cell_name, relation in relations.items()
                     if cell_name in scope['base_cells']}
        signals[grid] = {cell_name: relation.signal_dbm for cell_name, relation in receivers.items()}
        grid_total = math.fsum(relation.real_gb for relation in relations.values())
        receiver_total = math.fsum(relation.real_gb for relation in receivers.values())
        allocated = {}
        if receiver_total > 0:
            allocated = {cell_name: grid_total * relation.real_gb / receiver_total
                         for cell_name, relation in receivers.items()}
        else:
            qualifying = [cell_name for cell_name, relation in receivers.items() if relation.signal_dbm > -100.]
            if qualifying:
                strongest = max(signals[grid][cell_name] for cell_name in qualifying)
                winners = [cell_name for cell_name in qualifying if signals[grid][cell_name] == strongest]
                allocated = {cell_name: grid_total / len(winners) for cell_name in winners}
        holdings[grid] = {cell_name: amount for cell_name, amount in allocated.items() if amount > 0}
        totals[grid] = grid_total
        if not allocated and grid_total > 0:
            suspended[grid] = grid_total
        for cell_name, relation in relations.items():
            if cell_name in scope['donor_cells']:
                outgoing[cell_name] += relation.real_gb
            else:
                incoming[cell_name] += allocated.get(cell_name, 0.) - relation.real_gb
    initial_total = math.fsum(float(row['avg_traffic_gb']) for row in scope['cells'].values())
    served_total = math.fsum(math.fsum(values.values()) for values in holdings.values())
    pending_total = math.fsum(suspended.values())
    error = abs(served_total + pending_total - initial_total)
    if error > 1e-8:
        raise ValueError(f'初始化流量不守恒：{error}GB')
    return {'holdings': holdings, 'weights': {grid: dict(values) for grid, values in holdings.items()},
            'suspended': suspended, 'totals': totals, 'signals': signals, 'incoming': incoming,
            'outgoing': outgoing, 'initial_total_gb': initial_total, 'served_total_gb': served_total,
            'pending_total_gb': pending_total, 'conservation_error_gb': error}


def calibrate_power(tables: InputTables, scope: dict) -> dict:
    """用迁移前的实测 PRB 标定各 RRU 全开功率，另记拟合和实测的偏差。"""
    by_hardware = defaultdict(list)
    for cell_name, cell_row in scope['cells'].items():
        by_hardware[cell_row['发射硬件']].append(cell_name)
    specs, models, coefficients, cell_owner = {}, {}, {}, {}
    source_hardware, group_hardware = defaultdict(list), defaultdict(list)
    source_work, calibration, negative_slopes = defaultdict(Decimal), [], []
    for hardware_name, cell_names in sorted(by_hardware.items()):
        metadata = {(scope['cells'][cell_name]['电源'], scope['cells'][cell_name]['发射硬件组别'],
                     *(int(scope['cells'][cell_name][f'节能方式{mode}']) for mode in range(1, 5)))
                    for cell_name in cell_names}
        if len(metadata) != 1 or hardware_name not in tables.hardware_power:
            raise ValueError(f'RRU映射冲突或缺Table6模型：{hardware_name}')
        source_name, group_name, *mode_flags = next(iter(metadata))
        model_row = tables.hardware_power[hardware_name]
        work_intercept = Decimal(model_row['负荷截距'])
        if not work_intercept.is_finite() or work_intercept < 0:
            raise ValueError(f'RRU工作截距无效：{hardware_name}')
        cell_slopes = {}
        for slot in range(1, 5):
            slot_cell = model_row.get(f'小区编号{slot}', '').strip()
            if not slot_cell:
                continue
            slope = Decimal(model_row[f'负荷斜率{slot}'])
            if not slope.is_finite() or slot_cell in cell_slopes:
                raise ValueError(f'功耗斜率无效或槽位重复：{hardware_name}/{slot_cell}')
            if slope < 0:
                negative_slopes.append({'hardware': hardware_name, 'cell': slot_cell,
                                        'original_slope_kw': str(slope), 'adopted_slope_kw': str(abs(slope))})
            cell_slopes[slot_cell] = abs(slope)
        reference_work = work_intercept
        for cell_name in cell_names:
            if cell_name not in cell_slopes or cell_name not in tables.regressions:
                raise ValueError(f'缺少功耗斜率或Table5系数：{hardware_name}/{cell_name}')
            cell_row = scope['cells'][cell_name]
            slope = _number(tables.regressions[cell_name]['数据量斜率'], f'{cell_name}Table5斜率')
            intercept = _number(tables.regressions[cell_name]['截距'], f'{cell_name}Table5截距')
            if slope <= 0:
                raise ValueError(f'Table5斜率必须为正：{cell_name}')
            coefficients[cell_name] = (slope, intercept)
            measured_prb = Decimal(cell_row['avg_prb_utilization'])
            true_traffic = float(cell_row['avg_traffic_gb'])
            load_power = cell_slopes[cell_name] * min(Decimal(1), max(Decimal(0), measured_prb))
            reference_work += load_power
            fitted_prb = slope * true_traffic + intercept
            calibration.append({'cell': cell_name, 'hardware': hardware_name, 'source': source_name,
                                'base_cell': int(cell_row['是否基础层小区']), 'initial_traffic_gb': true_traffic,
                                'initial_prb_ratio': float(measured_prb), 'fitted_initial_prb_ratio': fitted_prb,
                                'residual_percentage_points': 100 * (fitted_prb - float(measured_prb)),
                                'load_power_kw': str(load_power), 'power_slope_kw': str(cell_slopes[cell_name])})
        dynamic_cells = tuple(sorted(set(cell_names) & scope['base_cells']))
        if not dynamic_cells:
            raise ValueError(f'范围内RRU没有基础服务小区：{hardware_name}')
        state_powers = []
        for mode, supported in enumerate(mode_flags, 1):
            value = model_row.get(f'节能方式{mode}', '').strip()
            state_power = _number(value, f'{hardware_name}模式{mode}功耗', nonnegative=True) if value else None
            if supported and state_power is None:
                raise ValueError(f'缺少支持模式的功耗：{hardware_name}/{mode}')
            state_powers.append(state_power)
        selected_sleep = next((MODE_INDEX_TO_STATE[index] for index in range(3) if mode_flags[index]), None)
        specs[hardware_name] = HardwareSpec(hardware_name, group_name, source_name, dynamic_cells,
                                            tuple(mode_flags), selected_sleep)
        models[hardware_name] = RruPowerRow(hardware_name, tuple(state_powers),
                                           tuple(float(cell_slopes[cell_name]) for cell_name in dynamic_cells),
                                           float(work_intercept), dynamic_cells)
        source_work[source_name] += reference_work
        source_hardware[source_name].append(hardware_name)
        group_hardware[group_name].append(hardware_name)
        cell_owner.update({cell_name: hardware_name for cell_name in dynamic_cells})
    return {'specs': specs, 'models': models, 'coefficients': coefficients, 'cell_owner': cell_owner,
            'source_hardware': dict(source_hardware), 'group_hardware': dict(group_hardware),
            'source_work_kw': dict(source_work), 'calibration_rows': calibration, 'negative_slopes': negative_slopes}


def summarize_initial_cells(scope: dict, initial: dict, power: dict) -> list[dict]:
    """并列列出Table1实测值与初始化迁移后拟合值，避免混淆两种PRB口径。"""
    by_cell = defaultdict(list)
    for holdings in initial['holdings'].values():
        for cell_name, amount in holdings.items():
            by_cell[cell_name].append(amount)
    rows = []
    for calibration_row in power['calibration_rows']:
        cell_name = calibration_row['cell']
        true_total = math.fsum(by_cell[cell_name])
        slope, intercept = power['coefficients'][cell_name]
        post_prb = slope * true_total + intercept if cell_name in scope['base_cells'] else None
        rows.append({**calibration_row,
                     'original_table3_sample_gb': math.fsum(relation.sampled_gb for relation in scope['by_cell'][cell_name]),
                     'spatial_grid_records': len(scope['by_cell'][cell_name]),
                     'incoming_nonbase_gb': initial['incoming'][cell_name],
                     'outgoing_nonbase_gb': initial['outgoing'][cell_name], 'post_init_traffic_gb': true_total,
                     'post_init_prb_ratio': post_prb,
                     'post_init_raw_prb_percent': 100 * post_prb if post_prb is not None else None,
                     'post_init_power_prb_percent': min(100., max(0., 100 * post_prb)) if post_prb is not None else None})
    return rows


def load_inputs(input_folder: Path, *, prb_limit_percent: float | None = None,
                coverage_threshold_dbm: float = -100., min_working_rrus: int = 1,
                min_active_cells: int = 1, project_root: Path | None = None) -> tuple[Scenario, dict]:
    """读取输入并派生可恢复业务的场景，附带数据来源和计算口径。"""
    started = time.perf_counter()
    if not math.isfinite(coverage_threshold_dbm):
        raise ValueError('覆盖信号门槛必须为有限数值')
    if prb_limit_percent is not None and (not math.isfinite(prb_limit_percent) or prb_limit_percent <= 0):
        raise ValueError('PRB容量必须为正的百分数或None')
    if any(type(value) is not int or value < 1 for value in (min_working_rrus, min_active_cells)):
        raise ValueError('工作RRU与工作小区下限必须为正整数')
    tables = read_input_folder(input_folder)
    validate_inputs(tables)
    scope = select_spatial_scope(tables)
    spatial_audit = distribute_real_traffic(scope)
    initial = migrate_nonbase_once(scope)
    power = calibrate_power(tables, scope)
    if spatial_audit['max_cell_spatial_error_gb'] > 1e-8:
        raise ValueError('Table1真实流量空间分配不守恒')
    good_masks = defaultdict(int)
    for grid_index, grid in enumerate(scope['grids']):
        for cell_name, signal in initial['signals'][grid].items():
            if signal >= coverage_threshold_dbm:
                good_masks[cell_name] |= 1 << grid_index
    total_work = sum(power['source_work_kw'].values(), Decimal(0))
    # 全开参考功率为 P kW，静态功率为 P/4，初始电量为四小时的合计耗电 5P kWh。
    calibrated_energy = {name: float(work * 5) for name, work in power['source_work_kw'].items()}
    scenario = Scenario(
        project_root=Path(project_root).resolve() if project_root is not None else tables.folder.parent,
        data_dir=tables.folder, input_paths=ModelInputPaths(tables.folder / 'optimization_range.csv',
        tables.folder / 'table_5.csv', tables.folder / 'config.json', DATASET_VERSION),
        rsrp_threshold=coverage_threshold_dbm, optimization_grids=scope['grids'],
        grid_rsrp=initial['signals'], cell_good_grid_masks=dict(good_masks),
        initial_grid_traffic=initial['holdings'], total_initial_traffic=initial['initial_total_gb'],
        ignored_initial_traffic=0., opt_cells=scope['base_cells'], out_cells=frozenset(),
        cell_to_hardware=power['cell_owner'], hardware_specs=power['specs'],
        group_to_hardware={name: tuple(members) for name, members in power['group_hardware'].items()},
        power_to_hardware={name: tuple(members) for name, members in power['source_hardware'].items()},
        power_initial_kwh=calibrated_energy.copy(),
        power_static_kw={name: float(work / 4) for name, work in power['source_work_kw'].items()},
        shutdown_time_h={}, table5_coefficients={cell_name: (100 * power['coefficients'][cell_name][0],
        100 * power['coefficients'][cell_name][1]) for cell_name in scope['base_cells']},
        hardware_power_models=power['models'], warnings=(), release_weak_holdings=False,
        migration_weight_basis='original', migration_rsrp_threshold=-math.inf,
        initial_suspended_by_grid=initial['suspended'], prb_capacity_percent=prb_limit_percent,
        min_active_rrus_per_working_power=min_working_rrus, min_active_cells_per_working_rru=min_active_cells,
        original_grid_traffic=initial['weights'], redistribute_on_active_change=True,
        migration_zero_weight_rule='strongest_signal', migration_zero_weight_min_rsrp=-100.,
        frozen_grid_totals=initial['totals'], unserved_traffic_policy='retain',
        calibrated_initial_kwh=calibrated_energy, group_sleep_policy='single_interval')
    audit = {'dataset_version': DATASET_VERSION, 'rule_version': RULE_VERSION,
             'input_folder': str(tables.folder), 'input_files': tables.file_hashes,
               'loss_policy': 'retry', 'group_sleep_policy': scenario.group_sleep_policy,
               'coverage_threshold_dbm': coverage_threshold_dbm,
             'prb_capacity_percent': prb_limit_percent, 'grid_count': len(scope['grids']),
             'all_table1_cells': len(tables.cells), 'scoped_cells': len(scope['cells']),
             'base_cells': len(scope['base_cells']), 'nonbase_cells': len(scope['donor_cells']),
             'hardware': len(power['specs']), 'sources': len(power['source_work_kw']), 'external_cells': 0,
             'excluded_cells': scope['excluded_cells'], 'excluded_no_grid_cells': len(scope['excluded_cells']),
             'excluded_no_grid_traffic_gb': math.fsum(row['initial_traffic_gb'] for row in scope['excluded_cells']),
             'zero_sample_cells': spatial_audit['zero_sample_cells'],
             'zero_sample_cell_count': len(spatial_audit['zero_sample_cells']),
             'zero_sample_traffic_gb': math.fsum(row['traffic_gb'] for row in spatial_audit['zero_sample_cells']),
             'negative_table3_samples_abs': scope['negative_samples'],
             'negative_table6_slopes_abs': power['negative_slopes'],
             'ignored_external_table3_rows': scope['ignored_external_rows'],
             'ignored_outside_grid_rows': scope['ignored_outside_grid_rows'],
             'traffic': {'scoped_initial_real_gb': initial['initial_total_gb'],
                         'post_init_served_gb': initial['served_total_gb'],
                         'initial_suspended_gb': initial['pending_total_gb'], 'initial_dropped_gb': 0.,
                         'effective_initial_gb': initial['initial_total_gb'],
                         'max_cell_spatial_error_gb': spatial_audit['max_cell_spatial_error_gb'],
                         'initial_conservation_error_gb': initial['conservation_error_gb']},
             'power_totals': {'work_kw': float(total_work), 'static_kw': float(total_work / 4),
                              'initial_energy_kwh': float(total_work * 5), 'calibration_hours': 4,
                              'basis': 'scoped_pre_migration_measured_Table1_PRB'},
             'initial_cell_rows': summarize_initial_cells(scope, initial, power),
             'load_seconds': time.perf_counter() - started}
    return scenario, audit


load_input_folder = load_inputs
