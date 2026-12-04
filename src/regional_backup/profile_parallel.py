"""用独立求解线程并行优化各组分阶段调度。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from time import perf_counter

from .evaluation import FrozenFlowEvaluator
from .profile_dispatch import _phases, _retention_sets, _solve
from .search import SearchResult


def _run_case(highspy, evaluator, frames, retained, target, deadline, bank_width, coordinated, build_fraction):
    # 每个线程单独维护缓存。输入场景和原始诊断快照由各线程只读共享。
    case_evaluator = evaluator.fork()
    started = perf_counter()
    build_stop = started + max(0., build_fraction * (deadline - started))
    phases = _phases(case_evaluator, frames, retained, bank_width, build_stop, coordinated)
    record = dict(retained_sources=[evaluator.source_names[index] for index in retained],
                  build_seconds=perf_counter() - started, trials=[])
    if not phases:
        record['status'] = 'no_feasible_phase_bank'
        return None, record
    winner = None
    for relaxed in (False, True):
        now = perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) * (1. if relaxed else .55)
        next_target = target if winner is None else winner[0] + 1
        proposal, info = _solve(highspy, case_evaluator, phases, next_target, stop,
                                relax_depletion_boundary=relaxed)
        record['trials'].append(info)
        if proposal is None:
            continue
        try:
            trial = case_evaluator.evaluate(proposal)
        except ValueError as error:
            info['replay_error'] = str(error)
            continue
        attained = trial.last_feasible_minute
        info['replay_minute'] = attained
        if attained >= next_target:
            winner = attained, proposal
    return winner, record


def repair_parallel_profiles(evaluator: FrozenFlowEvaluator, schedule, *, seconds=40.,
                             bank_width=45, max_cases=4, workers=4, coordinated=False,
                             build_fraction=.28) -> SearchResult:
    """并行筛选多种能保留足够供电站点的方案。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if any(type(value) is not int or value < 1 for value in (bank_width, max_cases, workers)):
        raise ValueError('Positive integer bank width, case count and worker count are required')
    if not math.isfinite(build_fraction) or not 0. < build_fraction < 1.:
        raise ValueError('Build fraction must be in (0, 1)')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[], workers=workers, bank_width=bank_width,
                 coordinated_banks=coordinated)
    if seconds <= 0. or not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    cases = _retention_sets(evaluator, frames, deadline)[:max_cases]
    if cases:
        # 按提交顺序处理每组结果，保持候选顺序稳定。
        with ThreadPoolExecutor(max_workers=min(workers, len(cases))) as pool:
            futures = [pool.submit(_run_case, highspy, evaluator, frames, retained,
                                   initial.last_feasible_minute + 1, deadline, bank_width, coordinated,
                                   build_fraction)
                       for retained in cases]
            for future in futures:
                candidate, details = future.result()
                stats['attempts'].append(details)
                if candidate is None or candidate[0] <= best.last_feasible_minute:
                    continue
                proposal = candidate[1]
                exact = evaluator.evaluate(proposal)
                if exact.last_feasible_minute != candidate[0]:
                    raise AssertionError('Independent worker and main event evaluation disagree')
                best, plan = exact, proposal
                stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                  retained_sources=details['retained_sources']))
    stats['total_wall_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
