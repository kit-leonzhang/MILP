"""对可能通过下一次容量筛查的小规模电源集合重建调度。"""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import _retention_sets
from .search import SearchResult, split_group_policies
from .terminal_exchange import _rebuild_block, _standby_groups


def _helper_candidates(evaluator, protected, frame):
    """按与被保护电源重叠的栅格业务量排序有电的邻站。"""
    data = evaluator.arrays
    cell_sources = data.hardware_source[data.cell_hardware]
    mask = np.isin(cell_sources[data.entry_cell], protected)
    pressure = np.bincount(data.entry_grid, weights=data.entry_weight_gb * mask, minlength=data.grid_count)
    # 接替站需能分担被保护电源的部分业务，并有剩余电量承担附加载荷。
    weight = data.entry_weight_gb * pressure[data.entry_grid]
    overlap = np.bincount(cell_sources[data.entry_cell], weights=weight,
                          minlength=len(evaluator.source_names))
    energy = frame['remaining']
    score = overlap * np.sqrt(np.maximum(0., energy))
    score[list(protected)] = 0.
    return [int(site) for site in np.argsort(-score, kind='stable')
            if energy[site] > BATTERY_EPSILON_KWH and score[site] > 0.]


def repair_capacity_retention(evaluator, schedule, *, seconds=3., max_cases=4) -> SearchResult:
    """通过容量筛查选择恢复候选，再求各候选的 RRU 启动时刻。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if type(max_cases) is not int or max_cases < 1:
        raise ValueError('Case count must be a positive integer')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    best_schedule = schedule
    stats = dict(attempts=[], improvements=[], candidate_evaluations=0)
    if not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None or not seconds:
        return SearchResult(best_schedule, initial, best, stats)

    frames = evaluator.diagnostic_frames(schedule)
    cases = _retention_sets(evaluator, frames, min(deadline, started + .2 * seconds))[:max_cases]
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    trial_cases = list(cases)
    for sites in cases:
        for helper in _helper_candidates(evaluator, sites, frames[-1])[:2]:
            trial_cases.append(tuple(sorted((*sites, helper))))

    policies = split_group_policies(schedule, evaluator.scenario)
    for index, selected in enumerate(dict.fromkeys(trial_cases)):
        now = perf_counter()
        if now >= deadline or best.first_failure_minute is None:
            break
        max_seconds = max(.30, (deadline - now) / max(1, len(trial_cases) - index))
        groups = _standby_groups(evaluator, policies, set(selected), positions)
        result = _rebuild_block(evaluator, policies, groups, min(deadline, now + max_seconds), stats)
        if result is None:
            continue
        node, plan = result
        trial = dict(sources=[evaluator.source_names[site] for site in selected],
                     candidate_minute=node.result.last_feasible_minute, elapsed_seconds=perf_counter() - now)
        stats['attempts'].append(trial)
        if node.result.last_feasible_minute > best.last_feasible_minute:
            best, best_schedule = node.result, plan
            stats['improvements'].append(trial)
    stats['total_wall_seconds'] = perf_counter() - started
    return SearchResult(best_schedule, initial, best, stats)
