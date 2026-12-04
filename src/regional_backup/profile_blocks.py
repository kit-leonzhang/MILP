"""枚举一小组相互影响的 RRU 配置。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import Phase, PowerProfile, _groups, _profile, _solve
from .profile_paths import _screen_paths
from .profile_pricing import _receiver_weights
from .profile_quick import _checkpoints, _flexible_source_cases
from .retention_cases import enumerate_retention_cases
from .search import SearchResult


def _volume(selected, groups):
    return sum(len(groups[index].members) for index in selected)


def _radio_block(evaluator, groups, receivers, retained, size, anchors, *, shift):
    data = evaluator.arrays
    retained_radios = np.isin(data.hardware_source, retained)
    group_target = np.asarray([retained_radios[row.members].any() for row in groups])
    hot_grids = receivers[:, group_target].sum(axis=1)
    overlap = hot_grids @ receivers
    scale = np.maximum(data.initial_energy_kwh, 1e-8)
    freq = np.mean([row['states'] == 0 for row in anchors], axis=0)
    energies = data.hardware_intercept_kw / scale[data.hardware_source]
    direct_cost = np.asarray([float((energies[group.members] * freq[group.members]).sum())
                              for group in groups])
    eligible = tuple(index for index, group in enumerate(groups) if group.off_modes)
    if shift:
        priority = sorted(eligible, key=lambda index: (-overlap[index],
                                                        -direct_cost[index], index))
    else:
        priority = sorted(eligible, key=lambda index: (-direct_cost[index] * group_target[index],
                                                        -overlap[index], index))
    chosen = []
    for source in retained:
        options = [index for index in priority if source in data.hardware_source[groups[index].members]]
        for index in options:
            if index in chosen:
                break
            if _volume((*chosen, index), groups) <= size:
                chosen.append(index)
                break
    # 纳入附近能接流的设备，分担要保电的电源的工作功耗。
    # 有足够设备时，优先选确实能调整状态的 RRU。
    for index in priority:
        if index not in chosen and _volume((*chosen, index), groups) <= size:
            chosen.append(index)
    return tuple(groups[index] for index in chosen)


def _choose_off_mode(group, base, prefer_carrier):
    actual = np.unique(base[group.members])
    if prefer_carrier and 4 in group.off_modes:
        return 4
    if len(actual) == 1 and actual[0] in group.off_modes:
        return int(actual[0])
    return group.off_modes[0]


def _bank(evaluator, base, powered, block, retained, keep, deadline, prefer_carrier):
    source = evaluator.arrays.hardware_source
    local = [group for group in block if powered[source[group.members]].any()]
    patterns = np.arange(1 << len(local), dtype=np.uint32)
    states = np.broadcast_to(base, (len(patterns), len(base))).copy()
    for column, group in enumerate(local):
        sleep = _choose_off_mode(group, base, prefer_carrier)
        states[:, group.members] = np.where(patterns & (1 << column), sleep, 0)[:, None]
    truth = getattr(evaluator.flow, 'snapshot_batch', None)
    mask_rates = None if truth is None else truth(states, powered, evaluator.coverage_required,
                                                    evaluator.minimum_sources, evaluator.scenario)
    if mask_rates is not None:
        possible, rates = mask_rates
        candidates = [PowerProfile(states[index], rates[index]) for index in np.flatnonzero(possible)]
    else:
        candidates = []
        for command in states:
            if perf_counter() >= deadline:
                break
            valid = _profile(evaluator, command, powered)
            if valid is not None:
                candidates.append(valid)
    actual = _profile(evaluator, base, powered)
    if actual is not None:
        candidates.append(actual)
    if not candidates:
        return ()
    energies = np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)
    normalized = np.stack([row.rates for row in candidates]) / energies
    scarcity = normalized[:, list(retained)].sum(axis=1)
    total = normalized.sum(axis=1)
    modified = np.count_nonzero(np.stack([row.states for row in candidates]) != base, axis=1)
    efficient = np.lexsort((modified, total, scarcity))
    chosen = {}
    if actual is not None:
        chosen[actual.states.tobytes()] = actual
    for index in efficient[:keep // 3]:
        row = candidates[index]
        chosen[row.states.tobytes()] = row
    for source_index in retained:
        for index in np.lexsort((modified, total, normalized[:, source_index]))[:max(2, keep // 12)]:
            row = candidates[index]
            chosen[row.states.tobytes()] = row
    for index in efficient:
        if len(chosen) >= keep:
            break
        row = candidates[index]
        chosen[row.states.tobytes()] = row
    return tuple(chosen.values())


def _build_phases(evaluator, frames, block, retained, keep, deadline, prefer_carrier):
    stages = []
    spans = _checkpoints(frames)
    target = len(frames) - 1
    enabled = getattr(evaluator.flow, '_batch_kernel', None) is not None
    for begin, stop in zip(spans, (*spans[1:], target + 1)):
        frame = frames[begin]
        live = frame['remaining'] > BATTERY_EPSILON_KWH
        live[list(retained)] = True
        stages.append((begin, stop - begin + max(8, target // 10), live, frame['states']))

    def build(worker, jobs):
        result = []
        for start, allowance, powered, actual in jobs:
            if perf_counter() >= deadline:
                break
            bank = _bank(worker, actual, powered, block, retained, keep, deadline, prefer_carrier)
            result.append(Phase(start, allowance, powered, bank))
        return result

    if enabled:
        count = min(4, len(stages))
        with ThreadPoolExecutor(max_workers=count) as pool:
            parallel = [pool.submit(build, evaluator.fork(), stages[i::count]) for i in range(count)]
            result = [stage for task in parallel for stage in task.result()]
        result.sort(key=lambda stage: stage.start)
    else:
        result = build(evaluator, stages)
    if len(result) != len(stages) or any(not phase.profiles for phase in result):
        return ()
    return tuple(result)


def repair_compact_blocks(evaluator, schedule, *, seconds=65., block_size=10, cases=5, keep=56):
    """枚举各阶段的设备组合，再求合法的阶段路径和驻留时长。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(block_size) is not int or not 2 <= block_size <= 12:
        raise ValueError('Expected a block of two to twelve radios')
    if any(type(count) is not int or count < 1 for count in (cases, keep)):
        raise ValueError('Positive case and profile counts are required')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[])
    if not seconds or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    frames_by_event = tuple(frames[minute] for minute in _checkpoints(frames))
    groups = _groups(evaluator, frames)
    receivers = _receiver_weights(evaluator, groups)
    local = _flexible_source_cases(evaluator, frames, started + min(.6, .08 * seconds))
    wide, catalog = enumerate_retention_cases(evaluator, frames, started + min(2., .10 * seconds),
                                              limit=cases, width=4)
    stats['retention_catalog'] = catalog
    restored_sets = tuple(dict.fromkeys((*local[:3], *wide, *local)))[:cases]
    jobs = [(retained, prefer_carrier) for retained in restored_sets for prefer_carrier in (True, False)]
    for index, (retained, prefer_carrier) in enumerate(jobs):
        now = perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) / (len(jobs) - index)
        block = _radio_block(evaluator, groups, receivers, retained, block_size,
                             frames_by_event, shift=prefer_carrier)
        if not block:
            continue
        phases = _build_phases(evaluator, frames, block, retained, keep,
                               now + .46 * (stop - now), prefer_carrier)
        info = dict(retained=[evaluator.source_names[source] for source in retained],
                    radios=[evaluator.hardware_names[radio] for group in block for radio in group.members],
                    prefer_carrier=prefer_carrier, build_seconds=perf_counter() - now)
        stats['attempts'].append(info)
        if not phases:
            info['status'] = 'incomplete_or_infeasible_phase'
            continue
        target = best.last_feasible_minute + 1
        t0 = perf_counter()
        proposed, path = _screen_paths(highspy, evaluator, phases, target,
                                       t0 + .53 * (stop - t0), strict=False, max_paths=180,
                                       signed_prices=True, round_durations=True, integer_seconds=.5,
                                       stop_at_first=False)
        info['paths'] = path
        if proposed is not None:
            plan, best = proposed
        else:
            candidate, solution = _solve(highspy, evaluator, phases, target, stop,
                                         relax_depletion_boundary=True, stop_at_first=True)
            info['integer'] = solution
            if candidate is not None:
                try:
                    replayed = evaluator.evaluate(candidate)
                except ValueError as error:
                    solution['replay_error'] = str(error)
                else:
                    if replayed.last_feasible_minute >= target:
                        plan, best = candidate, replayed
        if best.last_feasible_minute >= target:
            stats['improvements'].append(dict(through_minute=best.last_feasible_minute,
                                              selected_radios=info['radios']))
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
