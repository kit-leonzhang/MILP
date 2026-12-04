"""在同一地区网络上构造可复现的输入扰动场景。

扰动施加在四小时标定之后，只改变可用电量和真实需求。
几何、信号关系、设备功耗系数、静态功耗与服务限制沿用原场景，
用于测试同一地理范围内的迁移能力。
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math

from backup_optimizer.model_engine import Scenario

# 场景名对应流量倍数、统一电量倍数、非均匀电量种子和是否作为留出场景。
# 随机种子独立于失效站点。
_CASE_SPECS = {
    'nominal': (1.00, 1.00, None, False),
    'energy_uniform_90': (1.00, .90, None, False),
    'energy_heterogeneous': (1.00, 1.00, 2026111901, False),
    'traffic_110': (1.10, 1.00, None, False),
    'holdout_combined': (1.15, 1.00, 2026111929, True),
}


def _energy_factors(sources, uniform_factor, seed):
    """用稳定的哈希为各电源生成可复现的倍率。"""
    if seed is None:
        return {source: uniform_factor for source in sorted(sources)}
    factors = {}
    for source in sorted(sources):
        token = f'regional-backup-stress-v1:{seed}:{source}'.encode('utf-8')
        fraction = int.from_bytes(hashlib.sha256(token).digest()[:8], 'big') / (2**64 - 1)
        factors[source] = uniform_factor * (.85 + .15 * fraction)
    return factors


def _scaled_grid_values(values, multiplier):
    if values is None:
        return None
    return {grid: {cell: flow * multiplier for cell, flow in cells.items()}
            for grid, cells in values.items()}


def _check_mass(scenario):
    """核对栅格需求守恒，拒绝不一致的扰动输入。"""
    if scenario.frozen_grid_totals is None or scenario.unserved_traffic_policy != 'retain':
        raise ValueError('Stress cases require frozen Grid totals and recoverable demand')
    if set(scenario.frozen_grid_totals) != set(scenario.optimization_grids):
        raise ValueError('Frozen demand must cover the fixed optimization Grid set')
    for grid, frozen in scenario.frozen_grid_totals.items():
        initial = math.fsum(scenario.initial_grid_traffic.get(grid, {}).values())
        initial += scenario.initial_suspended_by_grid.get(grid, 0.)
        if not math.isclose(initial, frozen, abs_tol=1e-8, rel_tol=1e-12):
            raise ValueError(f'Initial holdings and frozen Grid demand disagree: {grid}')
    total = math.fsum(scenario.frozen_grid_totals.values())
    if not math.isclose(total, scenario.total_initial_traffic, abs_tol=1e-8, rel_tol=1e-12):
        raise ValueError('Frozen Grid demand and scenario total disagree')


def build_stress_cases(scenario: Scenario, *, include_holdout=True) -> dict[str, Scenario]:
    """返回标称场景、三个开发场景和一个可选的留出场景。

    流量扰动同步缩放已分配业务、冻结接收权重、待承载业务和栅格总需求，
    保留原比例与零值。实际 GB 仍用 Table 5 换算 PRB，电量标定沿用原场景。
    扰动的选择独立于各电源的名称、时长和原方案角色。
    """
    _check_mass(scenario)
    cases = {}
    for name, (traffic, uniform_energy, seed, holdout) in _CASE_SPECS.items():
        if holdout and not include_holdout:
            continue
        factors = _energy_factors(scenario.power_initial_kwh, uniform_energy, seed)
        changed = replace(
            scenario,
            power_initial_kwh={source: energy * factors[source]
                               for source, energy in scenario.power_initial_kwh.items()},
            initial_grid_traffic=_scaled_grid_values(scenario.initial_grid_traffic, traffic),
            original_grid_traffic=_scaled_grid_values(scenario.original_grid_traffic, traffic),
            initial_suspended_by_grid={grid: amount * traffic
                                       for grid, amount in scenario.initial_suspended_by_grid.items()},
            frozen_grid_totals={grid: amount * traffic
                                for grid, amount in scenario.frozen_grid_totals.items()},
            total_initial_traffic=scenario.total_initial_traffic * traffic,
            ignored_initial_traffic=scenario.ignored_initial_traffic * traffic,
        )
        _check_mass(changed)
        cases[name] = changed
    return cases


def _fingerprint(scenario):
    """计算场景实际参数的哈希，包含 CSV 未直接记录的扰动。"""
    nested = lambda values: None if values is None else [
        [*grid, sorted(cells.items())] for grid, cells in sorted(values.items())]
    payload = {
        'grids': scenario.optimization_grids,
        'cells': [sorted(scenario.opt_cells), sorted(scenario.out_cells)],
        'coverage_masks': sorted(scenario.cell_good_grid_masks.items()),
        'total_gb': [scenario.total_initial_traffic, scenario.ignored_initial_traffic],
        'signal': nested(scenario.grid_rsrp),
        'initial': nested(scenario.initial_grid_traffic),
        'weights': nested(scenario.original_grid_traffic),
        'frozen_totals': [[*grid, value] for grid, value in sorted(scenario.frozen_grid_totals.items())],
        'pending': [[*grid, value] for grid, value in sorted(scenario.initial_suspended_by_grid.items())],
        'energy': scenario.power_initial_kwh, 'static_power': scenario.power_static_kw,
        'prb_coefficients': scenario.table5_coefficients,
        'hardware': [[name, spec.power, spec.group, spec.cells, spec.energy_modes,
                      spec.selected_sleep_state] for name, spec in sorted(scenario.hardware_specs.items())],
        'hardware_power': [[name, power.cells, power.load_slopes, power.intercept_kw,
                            power.energy_power_kw] for name, power in sorted(scenario.hardware_power_models.items())],
        'rules': [scenario.rsrp_threshold, scenario.prb_capacity_percent,
                  scenario.min_active_rrus_per_working_power, scenario.min_active_cells_per_working_rru,
                  scenario.redistribute_on_active_change, scenario.migration_weight_basis,
                  str(scenario.migration_rsrp_threshold), scenario.release_weak_holdings,
                  scenario.migration_zero_weight_rule, scenario.migration_zero_weight_min_rsrp,
                  scenario.unserved_traffic_policy],
    }
    content = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def stress_case_manifest(base_scenario: Scenario, cases: dict[str, Scenario]) -> dict:
    """记录每项扰动以及可复现的实际输入指纹。"""
    records = {}
    for name, changed in cases.items():
        traffic, uniform_energy, seed, holdout = _CASE_SPECS[name]
        records[name] = {
            'holdout': holdout, 'traffic_multiplier': traffic,
            'heterogeneous_energy_seed': seed,
            'energy_factors': _energy_factors(base_scenario.power_initial_kwh, uniform_energy, seed),
            'total_available_energy_kwh': math.fsum(changed.power_initial_kwh.values()),
            'total_real_demand_gb': changed.total_initial_traffic,
            'effective_scenario_sha256': _fingerprint(changed),
        }
    return {
        'protocol': 'regional-backup-stress-v1', 'base_scenario_sha256': _fingerprint(base_scenario),
        'geography': 'same fixed Grid set, cell/signal relations and hardware',
        'calibration': 'original battery/static/power calibration frozen; energy or traffic shock applied afterward',
        'interpretation': 'Tests robustness within this geography; not evidence of transfer to a new topology',
        'holdout_rule': 'Do not use holdout results to select or tune a method', 'cases': records,
    }
