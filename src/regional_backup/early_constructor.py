"""在安排后续唤醒时刻前，先改进第 0 分钟的设备配置。"""
from __future__ import annotations

from itertools import combinations
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule
from .cold_milp import _switch_groups
from .evaluation import BATTERY_EPSILON_KWH, FrozenFlowEvaluator
from .search import SearchResult
from .validation import STATE_CODES, STATE_NAMES


def _encode(evaluator, states):
    changes = {name: STATE_NAMES[code] for name, code in zip(evaluator.hardware_names, states)
               if code}
    return Schedule({0: changes})


def _rank(evaluator, result):
    profile = evaluator.flow.profile(result.active_cells)
    capacity = evaluator.scenario.prb_capacity_percent
    excess = 0. if capacity is None else max(
        0., profile.raw_prb_percent[result.active_cells].max(initial=0.) - capacity)
    powered_sources = np.count_nonzero(result.remaining_energy_kwh > BATTERY_EPSILON_KWH)
    return (result.last_feasible_minute, -round(float(excess), 8),
            int(powered_sources), round(float(result.remaining_energy_kwh.sum()), 9))


def _flip(states, group):
    changed = list(states)
    new_code = group.off_state if all(states[index] == 0 for index in group.hardware) else 0
    for index in group.hardware:
        changed[index] = new_code
    return tuple(changed)


def polish_static(evaluator: FrozenFlowEvaluator, schedule: Schedule, *, seconds: float = 1.,
                  max_sweeps: int = 4, pair_shortlist: int = 12,
                  _visited: set[tuple[int, ...]] | None = None) -> SearchResult:
    """用精确回放评估第 0 分钟的单项切换及少量双项组合。

    服务时长相同时，优先减少失效截面的超负荷，
    再为下一步的唤醒修复尽量保留可用电源和电量。
    """
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if max_sweeps < 0 or pair_shortlist < 0:
        raise ValueError('Sweep and shortlist lengths must be nonnegative')
    started = perf_counter()
    deadline = started + seconds
    snapshots = schedule.snapshots()
    if any(snapshots.keys() - {0}):
        raise ValueError('Static polishing only accepts a time-zero configuration')
    initial_states = snapshots.get(0, {})
    states = tuple(STATE_CODES[initial_states.get(name, 'work')] for name in evaluator.hardware_names)
    initial = best = evaluator.evaluate(schedule)
    best_rank = _rank(evaluator, best)
    selected = schedule
    groups = tuple(group for group in _switch_groups(evaluator) if group.off_state)
    visits = set() if _visited is None else _visited
    visits.add(states)
    singles = pairs = 0
    trace = []

    def replay(candidate):
        if candidate in visits or perf_counter() >= deadline:
            return None
        visits.add(candidate)
        proposal = _encode(evaluator, candidate)
        result = evaluator.evaluate(proposal)
        return _rank(evaluator, result), candidate, proposal, result

    for _ in range(max_sweeps):
        if perf_counter() >= deadline or best.first_failure_minute is None:
            break
        trials = []
        for index, group in enumerate(groups):
            if perf_counter() >= deadline:
                break
            outcome = replay(_flip(states, group))
            if outcome is not None:
                singles += 1
                trials.append((outcome, (index,)))
        if not trials:
            break
        trials.sort(key=lambda item: item[0][0], reverse=True)
        outcome, used = trials[0]
        if outcome[0] <= best_rank:
            important = [indices[0] for _, indices in trials[:pair_shortlist]]
            for left, right in combinations(important, 2):
                if perf_counter() >= deadline:
                    break
                candidate = replay(_flip(_flip(states, groups[left]), groups[right]))
                if candidate is None:
                    continue
                pairs += 1
                if candidate[0] > outcome[0]:
                    outcome, used = candidate, (left, right)
        if outcome[0] <= best_rank:
            break
        best_rank, states, selected, best = outcome
        changed = [[evaluator.hardware_names[index] for index in groups[group].hardware]
                   for group in used]
        trace.append(dict(changed_groups=changed, feasible_minute=best.last_feasible_minute,
                          failure_peak_excess_percent=-best_rank[1], powered_sources=best_rank[2],
                          remaining_kwh=best_rank[3], elapsed_seconds=perf_counter() - started))

    return SearchResult(selected, initial, best,
                        dict(method='static_switch_polishing', candidate_evaluations=singles + pairs,
                             single_candidates=singles, paired_candidates=pairs,
                             sweeps=trace, elapsed_seconds=perf_counter() - started))


def polish_static_portfolio(evaluator: FrozenFlowEvaluator, schedules: list[Schedule], *,
                            seconds: float, max_sweeps: int = 4) -> list[SearchResult]:
    """在多条起始方案之间共享访问记录，避免重复回放相同配置。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    deadline = perf_counter() + seconds
    visited = set()
    polished = []
    for index, schedule in enumerate(schedules):
        remaining = deadline - perf_counter()
        if remaining <= 0.:
            break
        polished.append(polish_static(evaluator, schedule, seconds=remaining / (len(schedules) - index),
                                      max_sweeps=max_sweeps, _visited=visited))
    return polished
