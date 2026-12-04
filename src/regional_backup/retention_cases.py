"""依据覆盖条件和功耗下界生成末段供电集合候选。"""
from __future__ import annotations

from itertools import combinations
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .terminal_capacity import capacity_closure


def battery_power_floor(evaluator):
    """计算电源仍有电时每分钟功耗的下界。"""
    data = evaluator.arrays
    modes = np.asarray([evaluator.scenario.hardware_specs[name].energy_modes
                        for name in evaluator.hardware_names], dtype=bool)
    sleep = np.where(modes, data.nonwork_power_kw, np.inf).min(axis=1)
    full = evaluator.flow.profile(np.ones(data.cell_count, dtype=bool))
    radio_floor = np.minimum(full.hardware_work_kw, sleep)
    return data.static_power_kw + np.bincount(data.hardware_source, weights=radio_floor,
                                              minlength=len(evaluator.source_names))


def enumerate_retention_cases(evaluator, frames, deadline, *, width=4, limit=16, advance=1,
                              require_always_working=True):
    """为目标分钟筛选并排序无法再删减的候选供电集合。

    后续搜索只在筛出的集合附近开展。给定供电集合通过容量筛查是必要条件，
    轨迹的可达性和合法性还需完整回放确认。
    """
    data = evaluator.arrays
    ages = np.full(len(evaluator.source_names), len(frames), dtype=int)
    for minute, frame in enumerate(frames):
        empty = frame['remaining'] <= BATTERY_EPSILON_KWH
        ages[empty & (ages == len(frames))] = minute
    target = frames[-1]['row'].time_min + advance - 1
    powered = ages == len(frames)
    latest = tuple(np.flatnonzero(ages == len(frames) - 1))
    floor = battery_power_floor(evaluator)
    capacity = np.maximum(data.initial_energy_kwh, 1e-8)
    headroom = capacity - floor * target / 60.
    candidates = np.flatnonzero(~powered & (headroom > BATTERY_EPSILON_KWH))
    scale = np.maximum(headroom / capacity, 1e-8)
    # 按最低功耗估算延后耗尽所需电量，再除以可用余量。
    # 这样既考虑本来就很晚耗尽的电源，也考虑余量较大的早期替补。
    net = np.maximum(1., target + 1 - ages) * floor / (60. * capacity)
    cost = net / np.maximum(.02, scale)
    ordered = sorted(map(int, candidates), key=lambda index: (cost[index], index))
    possible = []
    explored = 0
    excluded_by_subsets = 0
    seen = {}

    def network_allowed(sources):
        nonlocal explored
        token = tuple(sorted(sources))
        if token not in seen:
            available = powered.copy()
            available[list(token)] = True
            explored += 1
            seen[token] = not capacity_closure(evaluator, available,
                                               require_always_working=require_always_working,
                                               include_rounds=False)['infeasible']
        return seen[token]

    if network_allowed(()):
        possible.append(())
    else:
        for size in range(1, min(width, len(ordered)) + 1):
            for members in combinations(ordered, size):
                if perf_counter() >= deadline:
                    break
                if any(set(known).issubset(members) for known in possible):
                    excluded_by_subsets += 1
                    continue
                if network_allowed(members):
                    possible.append(tuple(sorted(members)))
            if perf_counter() >= deadline:
                break

    ordered_sets = sorted(possible, key=lambda members: (float(cost[list(members)].sum()),
                                                         len(members), members))[:limit]
    if latest and all(headroom[site] > BATTERY_EPSILON_KWH for site in latest) and latest not in ordered_sets:
        ordered_sets.append(latest)
    stats = dict(target_minute=target, capacity_tests=explored, union_cases_pruned=excluded_by_subsets,
                 forced_work_modes_enforced=require_always_working,
                 width=width, cutoff_reached=perf_counter() >= deadline,
                 minimum_capacity_compatible_sets=[
                     dict(sites=[evaluator.source_names[site] for site in members],
                          normalized_reserve_cost=float(cost[list(members)].sum()),
                          floor_margin_kwh={evaluator.source_names[site]: float(headroom[site])
                                            for site in members})
                     for members in ordered_sets],
                 floor_excluded=[evaluator.source_names[site] for site in np.flatnonzero(
                     ~powered & (headroom <= BATTERY_EPSILON_KWH))])
    return ordered_sets, stats
