"""选择各阶段配置，并根据电量约束的对偶价格细化候选。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import PowerProfile, _groups, _phase_checkpoints, _profile
from .profile_outages import _phase_options
from .profile_paths import _duration_margin, _round_path_durations, _screen_paths
from .profile_quick import _flexible_source_cases, _support_groups
from .search import SearchResult


@dataclass(frozen=True)
class ProfileEdit:
    cost: float
    phases: tuple[int, ...]
    group_modes: tuple[tuple[int, int], ...]
    profiles: tuple[PowerProfile, ...]


def _borrow_profiles(evaluator, phases, own_frames, guide_frames):
    guide_minutes = np.asarray(_phase_checkpoints(guide_frames), dtype=int)
    guide_powered = np.stack([guide_frames[minute]['remaining'] > BATTERY_EPSILON_KWH
                              for minute in guide_minutes])
    guide_duration = max(1, len(guide_frames) - 1)
    own_duration = max(1, len(own_frames) - 1)
    result, added = [], 0
    for phase in phases:
        guide_time = phase.start * guide_duration / own_duration
        distance = np.count_nonzero(guide_powered != phase.powered, axis=1)
        cost = np.abs(guide_minutes - guide_time) + max(4., guide_duration / 35.) * distance
        nearby = np.argsort(cost, kind='stable')[:5]
        bank = {profile.states.tobytes(): profile for profile in phase.profiles}
        for index in nearby:
            states = guide_frames[guide_minutes[index]]['states']
            signature = states.tobytes()
            if signature in bank:
                continue
            profile = _profile(evaluator, states, phase.powered)
            if profile is not None:
                bank[signature] = replace(profile, powered=phase.powered)
                added += 1
        result.append(replace(phase, profiles=tuple(bank.values())))
    return tuple(result), added


def _legal_window(evaluator, states, members, start, end, mode):
    commands = states[:, members].copy()
    commands[start:end] = mode
    deep = (commands > 0) & (commands < 4)
    if len(members) > 1 and np.any(deep.any(axis=1) & ~(commands == commands[:, [0]]).all(axis=1)):
        return False
    return evaluator.boundary_validator._valid_modes(commands, deep, members)


def _mode_edits(evaluator, phases, durations, prices, groups, retained, deadline):
    data = evaluator.arrays
    profiles = [phase.profiles[0] for phase in phases]
    states = np.stack([profile.states for profile in profiles])
    rates = np.stack([profile.rates for profile in profiles])
    if prices.ndim == 1:
        prices = np.broadcast_to(prices, rates.shape)
    value = prices * durations[:, None] / 60.
    expensive = (np.abs(value) * rates).sum(axis=1)
    influential = np.argsort(-np.abs(value).sum(axis=0), kind='stable')[:4]
    priority = tuple(dict.fromkeys((
        *np.argsort(-expensive, kind='stable')[:11],
        *(int(np.argmax(np.abs(value[:, source]) * rates[:, source])) for source in influential))))
    influential_groups = {id(group) for group in _support_groups(evaluator, groups, retained)}
    offers, seen = [], set()
    screen_stop = perf_counter() + .77 * max(0., deadline - perf_counter())

    def proposal(changes, start, end):
        if perf_counter() >= screen_stop:
            return None
        key = start, end, tuple(sorted(changes))
        if key in seen:
            return None
        seen.add(key)
        for group, mode in changes:
            if not _legal_window(evaluator, states, groups[group].members, start, end, mode):
                return None
        plan, cost = [], 0.
        for index in range(start, end):
            profile = profiles[index]
            command = profile.states.copy()
            for group, mode in changes:
                command[groups[group].members] = mode
            if np.array_equal(command, profile.states):
                plan.append(profile)
                continue
            checked = evaluator._power_snapshot(command, phases[index].powered)
            if checked.failure_reason:
                return None
            plan.append(PowerProfile(command, checked.rates_kw, phases[index].powered))
            cost += float((checked.rates_kw - profile.rates) @ value[index])
        return ProfileEdit(cost, tuple(range(start, end)), tuple(changes), tuple(plan))

    for center in priority:
        if perf_counter() >= screen_stop:
            break
        powered = phases[center].powered
        importance = [float(np.max(np.abs(prices[center][data.hardware_source[group.members]])))
                      for group in groups]
        order = sorted(range(len(groups)),
                       key=lambda index: (id(groups[index]) not in influential_groups, -importance[index], index))[:45]
        for size in (1, 2, 3, 4):
            start = max(0, center - size // 2)
            end = min(len(phases), start + size)
            for index in order:
                if perf_counter() >= screen_stop:
                    break
                group = groups[index]
                members = group.members
                if not powered[data.hardware_source[members]].any():
                    continue
                for mode in (0, *group.off_modes):
                    if np.all(states[start:end, members] == mode):
                        continue
                    changed = proposal(((index, mode),), start, end)
                    if changed is not None:
                        offers.append(changed)
                        continue
                    if size == 1 and mode and np.any(states[start, members] == 0):
                        # 额外启用一台接收设备分流，原设备才有机会进入待机状态。
                        for receiver in order[:8]:
                            if receiver == index or (states[start, groups[receiver].members] == 0).all():
                                continue
                            paired = proposal(((index, mode), (receiver, 0)), start, end)
                            if paired is not None:
                                offers.append(paired)
    offers.sort(key=lambda option: (option.cost, option.phases, option.group_modes))
    weighted_phases = [(int(i), float(durations[i]), float(expensive[i])) for i in priority]
    return offers, weighted_phases, len(seen)


def _optimize_profile_windows(highspy, evaluator, phases, groups, retained, target, seconds):
    started = perf_counter()
    deadline = started + seconds
    answer, trace = _screen_paths(
        highspy, evaluator, phases, target, started + min(2.2, .2 * seconds),
        strict=True, stop_at_first=False, round_durations=True, signed_prices=True,
        integer_seconds=.065, max_paths=200, record_relaxation_candidate=True)
    if answer is not None:
        return answer, dict(initial_path_sufficed=True, elapsed_seconds=perf_counter() - started)
    candidate = trace.get('relaxation_candidate')
    if candidate is None or abs(float(sum(candidate[1][1])) - (target + 1)) > 1e-5:
        return None, {'status': 'no_timed_legal_path'}
    chosen, margin = candidate
    initial_margin = float(margin[0])
    path = tuple(replace(phase, profiles=(phase.profiles[index],)) for phase, index in zip(phases, chosen))
    using = (0,) * len(path)
    rounds = []
    for count in range(14):
        now = perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) / (14 - count)
        offers, weighted_phases, opportunities = _mode_edits(
            evaluator, path, margin[1], margin[2], groups, retained, now + .68 * (stop - now))
        winner, best_margin, checked = None, margin[0], 0
        for offer in offers[:90]:
            if perf_counter() >= stop:
                break
            rows = list(path)
            for index, profile in zip(offer.phases, offer.profiles):
                rows[index] = replace(rows[index], profiles=(profile,))
            estimate = _duration_margin(highspy, evaluator, rows, using, target,
                                        min(stop, perf_counter() + .035), strict=True, signed_prices=True)
            if estimate is None or abs(float(sum(estimate[1])) - (target + 1)) > 1e-5:
                continue
            checked += 1
            if estimate[0] < best_margin:
                best_margin, winner = estimate[0], (tuple(rows), estimate)
            if estimate[0] > 1e-8:
                continue
            trajectory = [phase.profiles[0] for phase in rows]
            proposed, info = _round_path_durations(
                highspy, evaluator, rows, trajectory, estimate[1], target,
                min(stop, perf_counter() + .115), strict=True, stop_at_first=False)
            if proposed is None:
                continue
            try:
                verified = evaluator.evaluate(proposed)
            except ValueError:
                continue
            if verified.last_feasible_minute >= target:
                changes = [dict(radios=[evaluator.hardware_names[i] for i in groups[group].members],
                                mode=mode) for group, mode in offer.group_modes]
                return (proposed, verified), dict(
                    elapsed_seconds=perf_counter() - started, initial_margin=initial_margin, rounds=rounds,
                    accepted_phases=offer.phases, changes=changes, margin=estimate[0], durations=info)
        rounds.append(dict(weighted_phases=weighted_phases, tested_modes=opportunities, feasible_modes=len(offers),
                           optimized_durations=checked, old_margin=margin[0], new_margin=best_margin))
        if winner is None:
            break
        path, margin = winner
    return None, dict(initial_margin=initial_margin, rounds=rounds, elapsed_seconds=perf_counter() - started)


def repair_phase_columns(evaluator, schedule, guide, *, seconds):
    """从本次运行的另一份调度借用配置，评估模式切换的代价。"""
    started = perf_counter()
    deadline = started + seconds
    initial = evaluator.evaluate(schedule)
    stats = {}
    if seconds < 1. or initial.first_failure_minute in (None, 0):
        return SearchResult(schedule, initial, initial, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(schedule, initial, initial, {'status': 'missing_highspy'})
    frames = evaluator.diagnostic_frames(schedule)
    cases = _flexible_source_cases(evaluator, frames, started + min(.3, .15 * seconds))
    if not cases:
        return SearchResult(schedule, initial, initial, {'status': 'no_terminal_case'})
    retained = cases[0]
    groups = _groups(evaluator, frames)
    raw = _phase_options(evaluator, frames, retained, min(deadline, perf_counter() + 2.5), span=0,
                         profiles_per_mask=35, workers=4)
    if not raw:
        return SearchResult(schedule, initial, initial, {'status': 'phase_bank_unfinished'})
    phases, added = _borrow_profiles(evaluator, raw, frames, evaluator.diagnostic_frames(guide))
    stats.update(retained_sources=[evaluator.source_names[source] for source in retained],
                 guide_profiles_added=added, base_profiles=sum(len(phase.profiles) for phase in raw))
    if deadline - perf_counter() < .2:
        return SearchResult(schedule, initial, initial, stats)
    answer, details = _optimize_profile_windows(
        highspy, evaluator, phases, groups, retained, initial.last_feasible_minute + 1,
        min(20., deadline - perf_counter()))
    stats.update(details)
    stats['elapsed_seconds'] = perf_counter() - started
    if answer is None:
        return SearchResult(schedule, initial, initial, stats)
    proposed, verified = answer
    return SearchResult(proposed, initial, verified, stats)

