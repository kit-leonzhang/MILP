"""复用本次冷启动搜索中已经精确评估过的设备配置。"""
from __future__ import annotations

from collections import defaultdict
import math
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import Phase, PowerProfile, _full_profile, _groups, _profile, _solve
from .profile_diving import _dive
from .profile_pricing import _energy_prices
from .profile_quick import _checkpoints, _flexible_source_cases, _select_supported_profiles
from .search import SearchResult


def _banks_from_replay(evaluator, groups):
    """收集不可变的状态向量和功率向量，排除混合深睡模式。"""
    deep_mode = np.zeros(len(evaluator.hardware_names), dtype=np.int8)
    for group in groups:
        eligible = [mode for mode in group.off_modes if mode < 4]
        if eligible:
            deep_mode[group.members] = eligible[0]
    pools = defaultdict(list)
    for (state_key, power_key), network in evaluator.snapshot_cache.items():
        if network.failure_reason:
            continue
        states = np.frombuffer(state_key, dtype=np.int8)
        in_deep_sleep = (states > 0) & (states < 4)
        if np.any(in_deep_sleep & (states != deep_mode)):
            continue
        pools[power_key].append(PowerProfile(states, network.rates_kw))
    return pools


def _rank_profiles(evaluator, profiles, reference, retained, width):
    if not profiles:
        return []
    scale = np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)
    states = np.stack([profile.states for profile in profiles])
    rates = np.stack([profile.rates for profile in profiles]) / scale
    distance = np.count_nonzero(states != reference, axis=1)
    result = {}

    def take(order, count):
        for index in order[:count]:
            profile = profiles[index]
            result[profile.states.tobytes()] = profile

    protected = rates[:, list(retained)].sum(axis=1)
    take(np.lexsort((protected, distance)), max(2, width // 4))
    take(np.lexsort((distance, rates.sum(axis=1), protected)), max(2, width // 3))
    for source in retained:
        take(np.lexsort((distance, rates[:, source])), max(2, width // max(6, 3 * len(retained))))
    take(np.lexsort((distance, rates.sum(axis=1))), width)
    return list(result.values())[:width]


def _reused_phases(evaluator, frames, groups, pools, retained, width, deadline):
    checkpoints = tuple(_checkpoints(frames))
    end_minute = len(frames) - 1
    phases = []
    for start, following in zip(checkpoints, (*checkpoints[1:], end_minute + 1)):
        if perf_counter() > deadline:
            return ()
        frame = frames[start]
        powered = frame['remaining'] > BATTERY_EPSILON_KWH
        powered[list(retained)] = True
        reference = frame['states']
        original = _profile(evaluator, reference, powered)
        optimistic = _full_profile(evaluator, reference, powered, groups)
        candidates = {}

        def add(profile):
            if profile is not None:
                candidates[profile.states.tobytes()] = profile

        add(original)
        add(optimistic)
        key = powered.tobytes()
        known = _rank_profiles(evaluator, pools.get(key, ()), reference, retained, width)
        for profile in known:
            add(profile)
        if len(candidates) < width // 2:
            # 从最接近的有电集合借用合法指令，只在有电集合实际变化时重算功率。
            relevant = sorted(pools, key=lambda entry: sum(a != b for a, b in zip(entry, key)))[:3]
            for other in relevant:
                guesses = _rank_profiles(evaluator, pools[other], reference, retained, width)
                for move in guesses:
                    if perf_counter() > deadline:
                        break
                    add(_profile(evaluator, move.states, powered))
                if len(candidates) >= width:
                    break
        if not candidates:
            return ()
        duration = following - start + max(8, end_minute // 10)
        phases.append(Phase(start, duration, powered, tuple(candidates.values())[:width]))
    return tuple(phases)


def repair_reused_profiles(evaluator, schedule, *, seconds=5., width=35, max_cases=3,
                           use_diving=True) -> SearchResult:
    """从本次搜索遇到的配置中选择整数分钟的调度轨迹。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if type(width) is not int or width < 2 or type(max_cases) is not int or max_cases < 1:
        raise ValueError('Bank width >=2 and positive case count are required')
    began = perf_counter()
    deadline = began + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[], snapshots_reused=0)
    if not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None or not seconds:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    groups = _groups(evaluator, frames)
    pools = _banks_from_replay(evaluator, groups)
    stats['snapshots_reused'] = sum(len(rows) for rows in pools.values())
    cases = _flexible_source_cases(evaluator, frames, began + .15 * seconds)[:max_cases]
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= deadline:
            break
        limit = now + (deadline - now) / (len(cases) - index)
        trial = dict(sources=[evaluator.source_names[source] for source in retained], model_trials=[])
        stats['attempts'].append(trial)
        phases = _reused_phases(evaluator, frames, groups, pools, retained, width, now + .40 * (limit - now))
        if not phases:
            trial['status'] = 'no_reused_profile_path'
            continue
        target = best.last_feasible_minute + 1
        prices = _energy_prices(highspy, evaluator, phases, target, min(limit, perf_counter() + .15))
        bank = phases
        if prices is not None:
            scarcity, allocation, deficit = prices
            trial['lp_deficit_ratio'] = deficit
            bank = _select_supported_profiles(phases, scarcity, allocation, max(8, width // 2))
        begin_solve = perf_counter()
        if begin_solve >= limit:
            break
        if use_diving:
            middle = begin_solve + .45 * (limit - begin_solve)
            proposal, info = _dive(highspy, evaluator, bank, target, middle, strict=False)
            trial['model_trials'].append(info)
        else:
            proposal = None
        if proposal is None and perf_counter() < limit:
            proposal, info = _solve(highspy, evaluator, phases, target, limit,
                                    relax_depletion_boundary=True, stop_at_first=True)
            trial['model_trials'].append(info)
        if proposal is None:
            continue
        try:
            replay = evaluator.evaluate(proposal)
        except ValueError as error:
            info['replay_error'] = str(error)
            continue
        info['replay_minute'] = replay.last_feasible_minute
        if replay.last_feasible_minute > best.last_feasible_minute:
            plan, best = proposal, replay
            stats['improvements'].append(dict(sources=trial['sources'], last_feasible_minute=best.last_feasible_minute))
    stats['elapsed_seconds'] = perf_counter() - began
    return SearchResult(plan, initial, best, stats)
