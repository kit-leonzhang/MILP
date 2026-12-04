"""在冷启动短预算内，尝试小规模的电量保留模型。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import (Phase, _full_profile, _groups, _phase_checkpoints, _phases, _profile,
                               _retention_sets, _solve)
from .profile_pricing import _energy_prices
from .search import SearchResult


def _checkpoints(frames):
    return _phase_checkpoints(frames)


def _support_groups(evaluator, groups, retained):
    data = evaluator.arrays
    target_hardware = np.isin(data.hardware_source, retained)
    cell_group = np.zeros(data.hardware_count, dtype=int)
    for index, group in enumerate(groups):
        cell_group[group.members] = index
    target_entries = target_hardware[data.cell_hardware[data.entry_cell]]
    overlap = np.bincount(data.entry_grid, weights=data.entry_weight_gb * target_entries,
                          minlength=data.grid_count)
    scores = np.bincount(cell_group[data.cell_hardware[data.entry_cell]],
                         weights=overlap[data.entry_grid] * data.entry_weight_gb,
                         minlength=len(groups))
    protected = [index for index, group in enumerate(groups)
                 if target_hardware[group.members].any() and group.off_modes]
    other = [index for index in np.argsort(-scores, kind='stable')
             if index not in protected and groups[index].off_modes]
    return [groups[index] for index in (*protected, *other[:10])]


def _small_bank(evaluator, frame, powered, groups, local, retained, width, deadline):
    anchor = frame['states']
    first = _profile(evaluator, anchor, powered)
    full = _full_profile(evaluator, anchor, powered, groups)
    if first is None and full is None:
        return ()
    bases = [profile for profile in (first, full) if profile is not None]
    candidates = {profile.states.tobytes(): profile for profile in bases}

    def add(states):
        key = states.tobytes()
        if key not in candidates:
            profile = _profile(evaluator, states, powered)
            if profile is not None:
                candidates[key] = profile

    for base in bases:
        for group in local:
            if perf_counter() >= deadline:
                break
            for mode in (0, *group.off_modes):
                if (base.states[group.members] == mode).all():
                    continue
                states = base.states.copy()
                states[group.members] = mode
                add(states)

    scale = np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)

    def cost(candidate):
        ratios = candidate.rates / scale
        return (float(ratios[list(retained)].sum()), .25 * float(ratios.sum()),
                int(np.count_nonzero(candidate.states != anchor)))

    selected = {profile.states.tobytes(): profile for profile in bases}
    for profile in sorted(candidates.values(), key=cost):
        selected[profile.states.tobytes()] = profile
        if len(selected) >= width:
            break
    return tuple(selected.values())


def _quick_case(solver_module, evaluator, frames, checkpoints, retained, target, width, deadline):
    worker = evaluator.fork()
    groups = _groups(worker, frames)
    local = _support_groups(worker, groups, retained)
    build_stop = perf_counter() + .5 * max(0., deadline - perf_counter())
    phases = []
    banks = {}
    final = len(frames) - 1
    for start, end in zip(checkpoints, (*checkpoints[1:], final + 1)):
        if perf_counter() >= build_stop:
            return None, dict(status='profile_budget', phases_built=len(phases))
        frame = frames[start]
        powered = frame['remaining'] > BATTERY_EPSILON_KWH
        powered[list(retained)] = True
        key = frame['states'].tobytes(), powered.tobytes()
        if key not in banks:
            banks[key] = _small_bank(worker, frame, powered, groups, local, retained, width, build_stop)
        if not banks[key]:
            return None, dict(status='no_feasible_profile', phases_built=len(phases))
        # 以继承方案的驻留时长为参考，允许调整各个绝对时刻。
        phases.append(Phase(start, end - start + max(8, final // 12), powered, banks[key]))
    return _solve(solver_module, worker, phases, target, deadline, relax_depletion_boundary=True)


def repair_quick_profiles(evaluator, schedule, *, seconds=2., width=12, max_cases=3) -> SearchResult:
    """围绕失效时刻可接替的站点组合，尝试小规模配置库。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if type(width) is not int or width < 2 or type(max_cases) is not int or max_cases < 1:
        raise ValueError('Bank width >=2 and positive case count are required')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[], width=width)
    if not seconds or not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})
    frames = evaluator.diagnostic_frames(schedule)
    checkpoints = tuple(_checkpoints(frames))
    cases = _retention_sets(evaluator, frames, started + .15 * seconds)[:max_cases]
    if cases:
        with ThreadPoolExecutor(max_workers=len(cases)) as pool:
            futures = [pool.submit(_quick_case, highspy, evaluator, frames, checkpoints, retained,
                                   initial.last_feasible_minute + 1, width, deadline)
                       for retained in cases]
            for retained, future in zip(cases, futures):
                proposed, info = future.result()
                info['retained_sources'] = [evaluator.source_names[site] for site in retained]
                stats['attempts'].append(info)
                if proposed is None:
                    continue
                try:
                    result = evaluator.evaluate(proposed)
                except ValueError as error:
                    info['replay_error'] = str(error)
                    continue
                info['replay_minute'] = result.last_feasible_minute
                if result.last_feasible_minute > best.last_feasible_minute:
                    best, plan = result, proposed
                    stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                      retained_sources=info['retained_sources']))
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)


def _flexible_source_cases(evaluator, frames, deadline):
    cases = _retention_sets(evaluator, frames, deadline)
    data = evaluator.arrays
    flags = np.asarray([evaluator.scenario.hardware_specs[name].energy_modes
                        for name in evaluator.hardware_names], dtype=bool)
    standby = np.where(flags, data.nonwork_power_kw, np.inf).min(axis=1)
    fully_active = evaluator.flow.profile(np.ones(data.cell_count, dtype=bool))
    minimum = np.minimum(fully_active.hardware_work_kw, standby)
    floor = data.static_power_kw + np.bincount(data.hardware_source, weights=minimum,
                                               minlength=len(evaluator.source_names))
    target = frames[-1]['row'].time_min
    margin = 1. - target * floor / (60. * np.maximum(data.initial_energy_kwh, 1e-8))
    # 优先选择在乐观功耗下界下仍能保留较高电量比例的备选方案。
    return sorted(cases, key=lambda sites: (-min((margin[site] for site in sites), default=0.), len(sites), sites))


def _select_supported_profiles(phases, prices, allocations, width):
    compact = []
    for phase, dwell in zip(phases, allocations):
        entries = phase.profiles
        selected = set(range(min(2, len(entries))))
        selected.update(map(int, np.flatnonzero(dwell > 1e-6)))
        for index in sorted(range(len(entries)), key=lambda i: float(entries[i].rates @ prices)):
            if len(selected) >= width:
                break
            selected.add(index)
        compact.append(replace(phase, profiles=tuple(entries[index] for index in sorted(selected))))
    return tuple(compact)


def repair_fast_exact_profile(evaluator, schedule, *, seconds=3., candidate_width=45,
                              support_width=12, stop_at_first=True) -> SearchResult:
    """用低功耗终端组合与 LP 筛选的候选构建短时 MILP。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if any(type(width) is not int or width < 2 for width in (candidate_width, support_width)):
        raise ValueError('Candidate and support widths must be at least 2')
    started = perf_counter()
    deadline = started + seconds
    initial = evaluator.evaluate(schedule)
    stats = dict(method='fast_exact_profile', trials=[])
    if not seconds or not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(schedule, initial, initial, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(schedule, initial, initial, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    cases = _flexible_source_cases(evaluator, frames, started + .13 * seconds)
    if not cases:
        return SearchResult(schedule, initial, initial, {**stats, 'status': 'no_terminal_case'})
    retained = cases[0]
    stats['retained_sources'] = [evaluator.source_names[site] for site in retained]
    # 把构建预算全部用在这一组站，避免短时内并发构建多个配置库而竞争 GIL。
    phases = _phases(evaluator, frames, retained, candidate_width, started + .60 * seconds, False)
    if not phases:
        return SearchResult(schedule, initial, initial, {**stats, 'status': 'no_profile_path'})
    stats['build_seconds'] = perf_counter() - started
    target = initial.last_feasible_minute + 1
    prices = _energy_prices(highspy, evaluator, phases, target, min(deadline, perf_counter() + .2))
    sets = []
    if prices is not None:
        scarcity, allocation, deficit = prices
        stats['lp_deficit_ratio'] = deficit
        sets.append(_select_supported_profiles(phases, scarcity, allocation, support_width))
    sets.append(phases)
    best, plan = initial, schedule
    for index, bank in enumerate(sets):
        now = perf_counter()
        if now >= deadline:
            break
        proposal, info = _solve(highspy, evaluator, bank, best.last_feasible_minute + 1,
                                now + (deadline - now) / (len(sets) - index),
                                stop_at_first=stop_at_first)
        stats['trials'].append(info)
        if proposal is not None:
            try:
                result = evaluator.evaluate(proposal)
            except ValueError as error:
                info['replay_error'] = str(error)
                continue
            info['replay_minute'] = result.last_feasible_minute
            if result.last_feasible_minute > best.last_feasible_minute:
                best, plan = result, proposal
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
