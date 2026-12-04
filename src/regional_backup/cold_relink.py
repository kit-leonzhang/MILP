"""重组同一次冷启动产生的配置，交换合法的 RRU 动作。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .evaluation import FrozenFlowEvaluator
from .search import SearchResult, combine_group_policies, split_group_policies


@dataclass(frozen=True)
class PathNode:
    changed: int
    score: tuple


def _path_score(evaluator, result):
    profile = evaluator.flow.profile(result.active_cells)
    missing_coverage = max(0, evaluator.coverage_required - np.count_nonzero(profile.covered_grids))
    cap = evaluator.scenario.prb_capacity_percent
    overload = 0. if cap is None else np.maximum(0., profile.raw_prb_percent[result.active_cells] - cap).sum()
    return (-result.last_feasible_minute, missing_coverage, round(float(overload), 9),
            -round(float(result.remaining_energy_kwh.sum()), 9))


def _policy_transfers(evaluator, parent, guide):
    """生成单项替换，以及同一电源下的多项同步切换。"""
    source_blocks = {}
    singles = []
    for index, (current, other) in enumerate(zip(parent, guide)):
        if current == other:
            continue
        bit = 1 << index
        singles.append(bit)
        sites = tuple(sorted({evaluator.scenario.hardware_specs[h].power for h in current.hardware}))
        source_blocks[sites] = source_blocks.get(sites, 0) | bit
    return tuple(dict.fromkeys((*source_blocks.values(), *singles)))


def relink_schedules(evaluator: FrozenFlowEvaluator, parent, guide, *,
                     seconds=4., width=8, accept_plateau=False) -> SearchResult:
    """组合本次运行中的两条方案，同时保持调度规则可行。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(width) is not int or width < 1:
        raise ValueError('Beam width must be a positive integer')

    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(parent)
    best_schedule = parent
    stats = dict(candidate_evaluations=0, layers=0, improvements=[])
    parent_policies = split_group_policies(parent, evaluator.scenario)
    guide_policies = split_group_policies(guide, evaluator.scenario)
    transfers = _policy_transfers(evaluator, parent_policies, guide_policies)
    best_rank = _path_score(evaluator, initial)
    beam = [PathNode(0, best_rank)]
    seen = {0}
    # 搜索过程中允许经过较短的方案，同时单独保留已经找到的最长可行方案。
    while beam and transfers and perf_counter() < deadline:
        extended = []
        for node in beam:
            for addition in transfers:
                if perf_counter() >= deadline:
                    break
                changed = node.changed | addition
                if changed in seen:
                    continue
                seen.add(changed)
                policies = tuple(other if changed & (1 << i) else existing
                                 for i, (existing, other) in enumerate(zip(parent_policies, guide_policies)))
                schedule = combine_group_policies(policies)
                result = evaluator.evaluate(schedule)
                stats['candidate_evaluations'] += 1
                score = _path_score(evaluator, result)
                extended.append(PathNode(changed, score))
                if (result.last_feasible_minute > best.last_feasible_minute
                        or (accept_plateau and score < best_rank)):
                    best, best_schedule = result, schedule
                    best_rank = score
                    sites = sorted({evaluator.scenario.hardware_specs[h].power
                                    for index, policy in enumerate(policies) if changed & (1 << index)
                                    for h in policy.hardware})
                    stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                      changed_groups=changed.bit_count(), sites=sites))
        beam = sorted(extended, key=lambda node: node.score)[:width]
        stats['layers'] += 1
    stats.update(total_wall_seconds=perf_counter() - started,
                 best_feasible_minutes=best.last_feasible_minute)
    return SearchResult(best_schedule, initial, best, stats)
