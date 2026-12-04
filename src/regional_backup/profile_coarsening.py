"""当相邻配置可以合法接续时，尝试删去短暂的过渡阶段。"""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
import math
from time import perf_counter

import numpy as np

from .profile_dispatch import _phases, _solve
from .profile_paths import _screen_paths
from .profile_pricing import _energy_prices
from .profile_quick import _flexible_source_cases
from .retention_cases import enumerate_retention_cases
from .search import SearchResult


def _omission_sets(phases, horizon, retained):
    cuts = [phase.start for phase in phases] + [horizon + 1]
    dwell = np.diff(cuts)
    if len(phases) <= 2:
        return [((), phases)]
    short = max(2., float(np.quantile(dwell[1:-1], .45)))
    queue = [index for index in range(1, len(phases) - 1) if dwell[index] <= short]

    def cost(index):
        phase = phases[index]
        draw = min(float(row.rates[list(retained)].sum()) for row in phase.profiles)
        # 优先考虑短且耗电多的阶段，同时保留分布在不同时间的候选。
        return (dwell[index], -draw, index)

    ordered = sorted(queue, key=cost)[:10]
    proposals = [(), *((index,) for index in ordered), *combinations(ordered[:7], 2)]
    tests = []
    for removed in proposals:
        merged = []
        for index, phase in enumerate(phases):
            if index in removed:
                merged[-1] = replace(merged[-1], duration_limit=merged[-1].duration_limit + int(dwell[index]))
            else:
                merged.append(phase)
        tests.append((removed, tuple(merged)))
    return tests


def repair_coarsened_profiles(evaluator, schedule, *, seconds=110., case_count=6, width=44):
    """按电量裕度给阶段删减方案排序，再用精确回放确认效果。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if any(type(value) is not int or value < 1 for value in (case_count, width)):
        raise ValueError('Positive case and profile counts are required')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(cases=[], improvements=[])
    if not seconds or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})
    frames = evaluator.diagnostic_frames(schedule)
    recent = _flexible_source_cases(evaluator, frames, started + min(.8, .08 * seconds))
    wider, catalog = enumerate_retention_cases(evaluator, frames, started + min(3., .12 * seconds),
                                               width=4, limit=case_count)
    stats['retention_catalog'] = catalog
    cases = tuple(dict.fromkeys((*recent[:3], *wider, *recent)))[:case_count]
    accelerated = getattr(evaluator.flow, '_batch_kernel', None) is not None
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) / (len(cases) - index)
        phases = _phases(evaluator, frames, retained, width, now + .25 * (stop - now), False,
                         bulk=accelerated, bank_workers=4 if accelerated else 1)
        record = dict(retained=[evaluator.source_names[source] for source in retained], trials=[])
        stats['cases'].append(record)
        if not phases:
            record['status'] = 'incomplete_bank'
            continue
        target = best.last_feasible_minute + 1
        rankings = []
        for removed, modified in _omission_sets(phases, len(frames) - 1, retained):
            now = perf_counter()
            if now > stop - .7:
                break
            profile = _energy_prices(highspy, evaluator, modified, target, min(stop, now + .25))
            if profile is not None:
                rankings.append((profile[2], removed, modified))
        candidates = sorted(rankings, key=lambda row: (row[0], len(row[1]), row[1]))[:6]
        record['ranked_phase_shapes'] = len(rankings)
        if not any(not removed for _, removed, _ in candidates):
            candidates.insert(0, next((row for row in rankings if not row[1]), (None, (), phases)))
        for option, (deficit, removed, shortened) in enumerate(candidates):
            now = perf_counter()
            if stop - now < .4:
                break
            case_stop = now + (stop - now) / (len(candidates) - option)
            result, detail = _screen_paths(highspy, evaluator, shortened, target,
                                           now + .54 * (case_stop - now), strict=False,
                                           max_paths=190, signed_prices=True, round_durations=True,
                                           stop_at_first=False, integer_seconds=.44)
            trial = dict(omitted_phase_starts=[phases[key].start for key in removed],
                         screening_slack=deficit, path=detail)
            record['trials'].append(trial)
            if result is not None:
                plan, best = result
            elif case_stop - perf_counter() > .35:
                proposal, detail = _solve(highspy, evaluator, shortened, target, case_stop,
                                          relax_depletion_boundary=True, stop_at_first=True)
                trial['integer'] = detail
                if proposal is not None:
                    try:
                        replayed = evaluator.evaluate(proposal)
                    except ValueError as error:
                        detail['replay_error'] = str(error)
                    else:
                        detail['replay_minute'] = replayed.last_feasible_minute
                        if replayed.last_feasible_minute >= target:
                            plan, best = proposal, replayed
            if best.last_feasible_minute >= target:
                stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                  omitted=trial['omitted_phase_starts']))
                break
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
