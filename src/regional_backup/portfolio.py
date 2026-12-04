"""在共同的墙钟时间预算内依次执行多种修复。"""
from __future__ import annotations

import math
from time import perf_counter

from .joint_repair import repair_schedule
from .search import SearchResult, improve_schedule
from .target_repair import repair_target


def optimize_schedule(evaluator, parent, *, seconds=10.0):
    """尝试唤醒接收设备、调整时刻，以及电源和接收设备联动修复。

    各修复步骤从事件回放确认的当前最佳方案出发。切换修复方法时，服务时长相同就保留原方案，
    因为总余电增加时，下一个关键电源的余电仍可能减少。最终结果由独立的逐分钟回放核验。
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Search seconds must be finite and nonnegative')

    started = perf_counter()
    initial = evaluator.evaluate(parent)
    search_started = perf_counter()
    deadline = search_started + seconds
    incumbent, best = parent, initial
    stages = []

    if evaluator.scenario.prb_capacity_percent is None:
        strategy = [('retime', .55), ('joint', .85), ('retime', 1.)]
    else:
        # 先快速尝试仅调整接收设备，解决末段容量突变并保留前段。
        # 大部分时间留给多设备联动修复。
        strategy = [('terminal_receiver', .18), ('retime', .38),
                    ('joint', .85), ('prefix_receiver', 1.)]

    for method, deadline_fraction in strategy:
        budget = min(deadline, search_started + seconds * deadline_fraction) - perf_counter()
        if budget <= 0 or best.first_failure_minute is None:
            continue
        before = best.last_feasible_minute
        phase_start = perf_counter()
        if method == 'retime':
            trial = improve_schedule(evaluator, incumbent, seconds=budget)
            candidate, evaluation = trial.schedule, trial.best_result
            candidate_count = trial.stats['evaluated_candidates']
        elif method == 'joint':
            trial = repair_schedule(evaluator, incumbent, seconds=budget)
            candidate, evaluation = trial.schedule, trial.best_result
            candidate_count = trial.stats['candidate_evaluations']
        else:
            lookback = 0 if method == 'terminal_receiver' else 40
            trial = repair_target(evaluator, incumbent, seconds=budget, lookback_minutes=lookback)
            candidate, evaluation = trial.schedule, trial.evaluation
            candidate_count = trial.evaluated_candidates
        if evaluation.last_feasible_minute > before:
            incumbent, best = candidate, evaluation
        stages.append(dict(method=method, initial_minute=before,
                           final_minute=best.last_feasible_minute, evaluated_candidates=candidate_count,
                           planned_budget_seconds=budget, stage_seconds=perf_counter() - phase_start))

    stats = dict(method='sequential_repair_portfolio', stages=stages,
                 requested_search_seconds=seconds, initial_evaluation_seconds=search_started - started,
                 search_wall_seconds=perf_counter() - search_started,
                 total_wall_seconds=perf_counter() - started,
                 evaluated_candidates=sum(stage['evaluated_candidates'] for stage in stages),
                 initial_feasible_minutes=initial.last_feasible_minute,
                 best_feasible_minutes=best.last_feasible_minute)
    return SearchResult(incumbent, initial, best, stats)
