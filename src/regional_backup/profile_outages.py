"""构造阶段配置图，允许候选路径改变电源掉电次序。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import Phase, _groups, _profile_bank
from .profile_paths import _screen_paths
from .profile_quick import _checkpoints, _flexible_source_cases, _small_bank, _support_groups
from .retention_cases import enumerate_retention_cases
from .search import SearchResult


def _availability_options(frames, checkpoints, retained, span, index):
    start = checkpoints[index]
    actual = frames[start]['remaining'] > BATTERY_EPSILON_KWH
    actual[list(retained)] = True
    available = {actual.tobytes(): actual}
    if index == 0 or span == 0:
        return tuple(available.values())

    def add(powered):
        powered[list(retained)] = True
        available.setdefault(powered.tobytes(), powered)

    before = max(0, index - span)
    after = min(len(checkpoints), index + span + 1)
    # 允许附近的掉电时刻移过控制指令边界。
    # 同一阶段可试不同的供电状态，但沿同一条路径，已经掉电的电源不能复电。
    for neighbor in range(before, after):
        if neighbor != index:
            add(frames[checkpoints[neighbor]]['remaining'] > BATTERY_EPSILON_KWH)
    previous = frames[checkpoints[index - 1]]['remaining'] > BATTERY_EPSILON_KWH
    if index + 1 < len(checkpoints):
        following = frames[checkpoints[index + 1]]['remaining'] > BATTERY_EPSILON_KWH
        for source in np.flatnonzero(actual & ~following):
            fewer = actual.copy()
            fewer[source] = False
            add(fewer)
    for source in np.flatnonzero(previous & ~actual):
        restored = actual.copy()
        restored[source] = True
        add(restored)
    return tuple(available.values())


def _phase_options(evaluator, frames, retained, deadline, *, span, profiles_per_mask,
                   workers, local_bank=False):
    checkpoints = tuple(_checkpoints(frames))
    terminal = len(frames) - 1
    groups = _groups(evaluator, frames)
    local = _support_groups(evaluator, groups, retained) if local_bank else ()
    jobs = {}
    phase_jobs = []
    for index, (start, end) in enumerate(zip(checkpoints, (*checkpoints[1:], terminal + 1))):
        commands = frames[start]['states']
        availability = _availability_options(frames, checkpoints, retained, span, index)
        keys = []
        for powered in availability:
            key = commands.tobytes(), powered.tobytes()
            jobs.setdefault(key, (commands, powered))
            keys.append(key)
        phase_jobs.append((start, end - start + max(8, terminal // 9), availability[0], keys))
    has_kernel = getattr(evaluator.flow, '_batch_kernel', None) is not None

    def build(worker, work):
        outcomes = {}
        for key, (commands, powered) in work:
            if perf_counter() >= deadline:
                break
            if local_bank:
                bank = _small_bank(worker, {'states': commands}, powered, groups, local,
                                   retained, profiles_per_mask, deadline)
            else:
                bank = _profile_bank(worker, commands, powered, groups, retained, deadline,
                                     profiles_per_mask, None, bulk=has_kernel)
            outcomes[key] = tuple(replace(profile, powered=powered) for profile in bank)
        return outcomes

    if has_kernel and workers > 1:
        batch = tuple(jobs.items())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(build, evaluator.fork(), batch[index::workers]) for index in range(workers)]
            evaluated = {key: bank for future in futures for key, bank in future.result().items()}
    else:
        evaluated = build(evaluator, jobs.items())
    if len(evaluated) != len(jobs):
        return ()
    phases = []
    for start, width, initial_mask, keys in phase_jobs:
        bank = tuple(row for key in keys for row in evaluated[key])
        if not bank:
            return ()
        phases.append(Phase(start, width, initial_mask, bank))
    return tuple(phases)


def repair_flexible_outages(evaluator, schedule, *, seconds=65., limit=6, span=1,
                            profiles_per_mask=25, use_wide_retention=True, local_bank=False,
                            strict_first=True, max_paths=384, bank_share=.56, continue_gains=0,
                            integer_seconds=.65):
    """在合法的阶段图中搜索，按每台电源的实际掉电时刻结算耗电。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if any(type(value) is not int or value < 1 for value in (limit, profiles_per_mask, max_paths)):
        raise ValueError('Positive case, neighborhood and bank sizes are required')
    if type(span) is not int or span < 0:
        raise ValueError('Availability span must be nonnegative')
    if not math.isfinite(bank_share) or not 0. < bank_share < 1.:
        raise ValueError('Bank budget share must be between zero and one')
    if type(continue_gains) is not int or continue_gains < 0:
        raise ValueError('Path improvement count must be nonnegative')
    if not math.isfinite(integer_seconds) or integer_seconds <= 0.:
        raise ValueError('Integer path time limit must be positive and finite')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[], availability_span=span, local_bank=local_bank,
                 strict_first=strict_first, max_paths=max_paths, bank_share=bank_share,
                 continue_gains=continue_gains, integer_seconds=integer_seconds)
    if seconds == 0. or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})
    frames = evaluator.diagnostic_frames(schedule)
    groups = _flexible_source_cases(evaluator, frames, started + min(.5, .08 * seconds))
    if use_wide_retention:
        wider, catalog = enumerate_retention_cases(evaluator, frames, started + min(3., .10 * seconds),
                                                  width=5, limit=limit)
        stats['retention_catalog'] = catalog
        # 交替尝试已经验证过的两站组合，以及本轮发现的更早、范围更广的组合。
        seen = set()
        ordered = []
        for index in range(max(len(groups), len(wider))):
            for collection in (groups, wider):
                if index < len(collection) and collection[index] not in seen:
                    seen.add(collection[index])
                    ordered.append(collection[index])
        groups = ordered
    cases = groups[:limit]
    for index, retained in enumerate(cases):
        tick = perf_counter()
        if tick >= deadline:
            break
        case_stop = tick + (deadline - tick) / (len(cases) - index)
        build_stop = tick + bank_share * (case_stop - tick)
        phases = _phase_options(evaluator, frames, retained, build_stop, span=span,
                                profiles_per_mask=profiles_per_mask, workers=4, local_bank=local_bank)
        record = dict(retained=[evaluator.source_names[site] for site in retained],
                      build_seconds=perf_counter() - tick, trials=[])
        stats['attempts'].append(record)
        if not phases:
            record['status'] = 'incomplete_bank'
            continue
        record['phase_count'] = len(phases)
        record['profile_count'] = sum(len(phase.profiles) for phase in phases)
        order = (True, False) if strict_first else (False, True)
        for trial_index, strict in enumerate(order):
            now = perf_counter()
            if now >= case_stop:
                break
            trial_stop = now + (.65 if trial_index == 0 else 1.) * (case_stop - now)
            outcome, info = _screen_paths(
                highspy, evaluator, phases, best.last_feasible_minute + 1, trial_stop,
                strict=strict, use_dual=True, stop_at_first=False, round_durations=True,
                max_paths=max_paths, integer_seconds=integer_seconds, signed_prices=True,
                continue_gains=continue_gains)
            record['trials'].append(info)
            if outcome is not None:
                plan, best = outcome
                stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                  retained=record['retained']))
                break
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
