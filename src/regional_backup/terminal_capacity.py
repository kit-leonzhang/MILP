"""区分末段服务失败是由负载分配还是电源耗尽引起。

移除竞争接收者时，仍在线的小区所分到的业务量不会降低。
所用松弛从所有有电 RRU 均在线开始。此时已经过载的设备可从所有可行子集中排除。
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH, FrozenFlowEvaluator


def capacity_closure(
    evaluator: FrozenFlowEvaluator,
    powered_sources,
    *,
    require_always_working: bool = True,
    numerical_slack_percent: float = 1e-7,
    run_to_fixed_point: bool = False,
    include_rounds: bool = True,
) -> dict:
    """为一个固定供电集合判断末段容量是否必然不可行。

    保留某个接收小区并移除其他小区时，该小区的栅格业务份额不会降低。
    正权重小区的分母只会减少，零权重小区则可能在正权重清空后进入补位，
    或在最强信号组中维持或增加份额。非负 PRB 斜率保持这一顺序。

    筛查后余下的设备集合包含所有可行集合。组同步、唤醒时刻和检查点之后
    的电量约束仍需结合完整轨迹核验。
    """
    arrays = evaluator.arrays
    cap = evaluator.scenario.prb_capacity_percent
    slopes = arrays.prb_slope_percent_per_gb
    weights = arrays.entry_weight_gb
    if cap is None or not math.isfinite(cap):
        raise ValueError("capacity closure requires a finite PRB limit")
    if not math.isfinite(numerical_slack_percent) or numerical_slack_percent < 1e-9:
        raise ValueError("closure slack must cover the evaluator's PRB tolerance")
    if (np.any(~np.isfinite(weights) | (weights < 0.))
            or np.any(~np.isfinite(slopes) | (slopes < 0.))
            or np.any(~np.isfinite(arrays.grid_total_gb) | (arrays.grid_total_gb < 0.))):
        raise ValueError("capacity closure requires nonnegative finite demand, weights and PRB slopes")
    powered = np.asarray(powered_sources, dtype=bool)
    if powered.shape != (len(evaluator.source_names),):
        raise ValueError("expected a mask in evaluator source order")

    always_working = np.array([
        not any(evaluator.scenario.hardware_specs[name].energy_modes)
        for name in evaluator.hardware_names
    ])
    working = powered[arrays.hardware_source]
    cell_names = sorted(evaluator.scenario.opt_cells)
    steps = []
    reason = None
    certificate_round = None
    step = 0
    while True:
        active = working[arrays.cell_hardware]
        profile = evaluator.flow.profile(active)
        coverage = int(np.count_nonzero(profile.covered_grids))
        sites = int(np.unique(arrays.hardware_source[working]).size)
        overloaded = np.flatnonzero(active & (profile.raw_prb_percent > cap + numerical_slack_percent))
        removed = np.unique(arrays.cell_hardware[overloaded])
        blocked = removed[always_working[removed]]
        if include_rounds:
            steps.append({
                'possible_rrus': int(working.sum()),
                'coverage_upper_bound': coverage,
                'working_source_upper_bound': sites,
                'overloaded_cells': [
                    {'cell': cell_names[c], 'rru': evaluator.hardware_names[arrays.cell_hardware[c]],
                     'prb_percent': float(profile.raw_prb_percent[c])}
                    for c in overloaded
                ],
                'required_off_but_no_sleep_mode': [evaluator.hardware_names[index] for index in blocked],
            })
        if reason is None:
            if coverage < evaluator.coverage_required:
                reason = 'coverage_upper_bound_below_requirement'
            elif sites < evaluator.minimum_sources:
                reason = 'working_source_upper_bound_below_requirement'
            elif blocked.size and require_always_working:
                reason = 'required_off_but_no_sleep_mode'
            if reason is not None:
                certificate_round = step
        if not removed.size or (reason is not None and not run_to_fixed_point):
            break
        working[removed] = False
        step += 1

    return {
        'infeasible': reason is not None,
        'reason': reason or 'capacity_relaxation_not_excluded',
        'certificate_round': certificate_round,
        'coverage_required': evaluator.coverage_required,
        'working_sources_required': evaluator.minimum_sources,
        'prb_limit_percent': cap,
        'numerical_slack_percent': numerical_slack_percent,
        'forced_work_modes_enforced': require_always_working,
        'powered_sources': [name for name, alive in zip(evaluator.source_names, powered) if alive],
        'remaining_possible_rrus': [name for name, active in zip(evaluator.hardware_names, working) if active],
        'rounds': steps,
    }


def _restoration_case(evaluator, alive, restored):
    availability = alive.copy()
    availability[list(restored)] = True
    certificate = capacity_closure(evaluator, availability)
    final_round = certificate['rounds'][-1]
    return {
        'restored_sources': [evaluator.source_names[index] for index in restored],
        'infeasible': certificate['infeasible'],
        'reason': certificate['reason'],
        'certificate_round': certificate['certificate_round'],
        'coverage_upper_bound': final_round['coverage_upper_bound'],
        'required_off_but_no_sleep_mode': final_round['required_off_but_no_sleep_mode'],
    }


def diagnose_terminal_capacity(evaluator: FrozenFlowEvaluator, schedule) -> dict:
    """回放首次失效，测试刚耗尽电源的不同子集。"""
    frames = evaluator.diagnostic_frames(schedule)
    if len(frames) < 2 or frames[-1]['row'].alive:
        raise ValueError("expected a failed checkpoint after at least one feasible minute")
    previous, failed = frames[-2:]
    alive = failed['remaining'] > BATTERY_EPSILON_KWH
    arrays = evaluator.arrays
    cell_names = sorted(evaluator.scenario.opt_cells)
    failed_flow = evaluator.flow.profile(failed['active'])
    prb = failed_flow.raw_prb_percent
    cap = evaluator.scenario.prb_capacity_percent
    if cap is None:
        raise ValueError("terminal PRB diagnosis requires a finite PRB limit")
    overloaded = np.flatnonzero(failed['active'] & (prb > cap + 1e-9))
    newly_dead = np.flatnonzero((previous['remaining'] > BATTERY_EPSILON_KWH) & ~alive)
    shortfall = np.maximum(0., previous['rates'] / 60 - previous['remaining'] + BATTERY_EPSILON_KWH)
    # 同时耗尽的电源很多时，只试单个和两个电源的组合，以控制验收开销。
    complete = len(newly_dead) <= 10
    limit = len(newly_dead) if complete else 2
    restoration_cases = [_restoration_case(evaluator, alive, restored)
                         for size in range(limit + 1)
                         for restored in combinations(newly_dead, size)]
    single_restore_cases = []
    for source in np.flatnonzero(~alive):
        case = _restoration_case(evaluator, alive, (source,))
        case['original_depletion_minute'] = next(
            row['row'].time_min for row in frames if row['remaining'][source] <= BATTERY_EPSILON_KWH)
        single_restore_cases.append(case)
    return {
        'failure_minute': failed['row'].time_min,
        'actual_failed_snapshot': {
            'working_rrus': int(np.count_nonzero((failed['states'] == 0) & alive[arrays.hardware_source])),
            'coverage': int(np.count_nonzero(failed_flow.covered_grids)),
            'unserved_gb': failed_flow.unserved_gb,
            'overloaded_cells': [
                {'cell': cell_names[c], 'rru': evaluator.hardware_names[arrays.cell_hardware[c]],
                 'prb_percent': float(prb[c])}
                for c in overloaded
            ],
        },
        'newly_depleted_sources': {
            evaluator.source_names[index]: {
                'previous_minute_kwh': float(previous['remaining'][index]),
                'previous_minute_kw': float(previous['rates'][index]),
                'one_more_minute_deficit_kwh': float(shortfall[index]),
            }
            for index in newly_dead
        },
        'closure_ignoring_sleep_and_group_limits': capacity_closure(
            evaluator, alive, require_always_working=False, run_to_fixed_point=True),
        'all_subsets_of_newly_depleted_enumerated': complete,
        'restore_newly_depleted_sources': restoration_cases,
        'restore_each_previously_depleted_source': single_restore_cases,
    }
