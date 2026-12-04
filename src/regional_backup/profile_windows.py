"""逐步扩大时长窗口，在每个窗口内选择合法的阶段配置。"""
from __future__ import annotations

from time import perf_counter
import math

import numpy as np

from .profile_dispatch import _phases, _solve
from .profile_quick import _flexible_source_cases
from .retention_cases import enumerate_retention_cases
from .search import SearchResult


def _dwell_window(phases, previous_end, movement):
    anchors = np.asarray([phase.start for phase in phases], dtype=float)
    anchor_width = np.diff(np.r_[anchors, previous_end + 1])
    model_width = np.asarray([phase.duration_limit for phase in phases], dtype=float)
    allowance = np.ceil(np.maximum(1., np.sqrt(anchor_width)) * movement)
    bounds = np.maximum(1., anchor_width - allowance), np.minimum(model_width, anchor_width + allowance)
    return bounds


def repair_profile_windows(evaluator, schedule, *, seconds=80., case_count=8, width=52):
    """先试配置变化，有需要时再放宽调度时刻的移动范围。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if any(type(value) is not int or value < 1 for value in (case_count, width)):
        raise ValueError('Case and bank sizes must be positive integers')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    attempt = []
    stats = dict(attempts=attempt, improvements=[])
    if not seconds or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    base_cases = _flexible_source_cases(evaluator, frames, started + min(.5, .04 * seconds))
    more_cases, catalog = enumerate_retention_cases(evaluator, frames, started + min(2., .07 * seconds),
                                                     width=4, limit=case_count)
    stats['retention_catalog'] = catalog
    cases = tuple(dict.fromkeys((*base_cases[:3], *more_cases, *base_cases)))[:case_count]
    accelerated = getattr(evaluator.flow, '_batch_kernel', None) is not None
    for index, sources in enumerate(cases):
        tick = perf_counter()
        if tick >= deadline:
            break
        stop = tick + (deadline - tick) / (len(cases) - index)
        bank_stop = min(stop, tick + .30 * (stop - tick))
        phases = _phases(evaluator, frames, sources, width, bank_stop, False,
                         bulk=accelerated, bank_workers=4 if accelerated else 1)
        entry = dict(retained=[evaluator.source_names[s] for s in sources],
                     bank_seconds=perf_counter() - tick, window_trials=[])
        attempt.append(entry)
        if not phases:
            entry['status'] = 'incomplete_bank'
            continue
        trials = ((.4, True), (.9, True), (1.8, True), (.9, False), (2.8, False))
        for trial_index, (movement, strict) in enumerate(trials):
            now = perf_counter()
            if now >= stop:
                break
            window = _dwell_window(phases, len(frames) - 1, movement)
            proposal, solver = _solve(highspy, evaluator, phases, best.last_feasible_minute + 1,
                                      now + (stop - now) / (len(trials) - trial_index),
                                      relax_depletion_boundary=not strict, stop_at_first=True,
                                      dwell_bounds=window)
            solver.update(movement_scale=movement)
            entry['window_trials'].append(solver)
            if proposal is None:
                continue
            try:
                checked = evaluator.evaluate(proposal)
            except ValueError as error:
                solver['replay_error'] = str(error)
                continue
            solver['replay_minute'] = checked.last_feasible_minute
            if checked.last_feasible_minute > best.last_feasible_minute:
                plan, best = proposal, checked
                stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                  retained=entry['retained'],
                                                  movement_scale=movement))
                break
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
