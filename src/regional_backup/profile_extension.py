"""从本次运行的最佳调度出发，扩大各阶段的候选范围。"""
from __future__ import annotations

import math
from time import perf_counter

from .joint_repair import repair_schedule
from .profile_parallel import repair_parallel_profiles
from .profile_pricing import repair_priced_profiles
from .search import SearchResult


def extend_profile_search(evaluator, schedule, *, seconds=480., widths=(40, 55, 70)) -> SearchResult:
    """交替扩充分阶段配置和尝试独立的保电方案。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if not widths or any(type(width) is not int or width < 2 for width in widths):
        raise ValueError('At least one profile width of two or more is required')
    started = perf_counter()
    stop = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    attempts = []
    for width in widths:
        for kernel in (repair_priced_profiles, repair_parallel_profiles):
            remaining = stop - perf_counter()
            if remaining < 10. or best.first_failure_minute is None:
                break
            previous = best.last_feasible_minute
            if kernel is repair_priced_profiles:
                outcome = kernel(evaluator, plan, seconds=min(180., remaining), bank_width=width,
                                 max_cases=5, propagate=True, round_limit=3)
            else:
                outcome = kernel(evaluator, plan, seconds=min(85., remaining), bank_width=width,
                                 max_cases=4, workers=4)
            record = dict(method=kernel.__name__, previous_minute=previous,
                          candidate_minute=outcome.best_result.last_feasible_minute,
                          width=width, elapsed_seconds=perf_counter() - started, details=outcome.stats)
            attempts.append(record)
            if outcome.best_result.last_feasible_minute > previous:
                best, plan = outcome.best_result, outcome.schedule
                followup = repair_schedule(evaluator, plan, seconds=min(6., max(0., stop - perf_counter())),
                                           include_sleep=True, fast=True)
                if followup.best_result.last_feasible_minute > best.last_feasible_minute:
                    plan, best = followup.schedule, followup.best_result
                record['after_joint_repair'] = best.last_feasible_minute
        if stop - perf_counter() < 10. or best.first_failure_minute is None:
            break
    return SearchResult(plan, initial, best, dict(attempts=attempts,
                                                 elapsed_seconds=perf_counter() - started,
                                                 best_feasible_minutes=best.last_feasible_minute))
