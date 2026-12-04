"""初始 RRU 角色交换首次失效时，尝试增加替补接收设备。"""
from __future__ import annotations

from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .event_retime import retime_events
from .initial_roles import _initial_profiles, _radio_roles, _screen_swaps, _swap_changes
from .joint_repair import _wake
from .policy_schedule import PolicyComposer
from .profile_outages import repair_flexible_outages
from .profile_quick import _flexible_source_cases
from .search import SearchResult, split_group_policies


def _receivers(evaluator, failure, affected, roles, retained, goal):
    minute = failure.first_failure_minute
    if minute is None or minute == 0:
        return ()
    live = failure.remaining_energy_kwh > BATTERY_EPSILON_KWH
    states = failure.states
    receivers = []
    for role in roles:
        if role.index in affected or np.any(states[role.radios] == 0) or not live[list(role.sources)].all():
            continue
        replacement = _wake(role.policy, role.policy.hardware, minute)
        if replacement is not None:
            receivers.append((role, replacement))
    if not receivers:
        return ()
    changed = np.tile(states, (len(receivers), 1))
    for index, (role, _) in enumerate(receivers):
        changed[index, role.radios] = 0
    feasible, rates = _initial_profiles(evaluator, changed, live)
    old_rates = evaluator._power_snapshot(states, live).rates_kw
    available = np.maximum(failure.remaining_energy_kwh, .02 * evaluator.arrays.initial_energy_kwh)
    prices = 1. / np.maximum(available, 1e-8)
    prices[list(retained)] *= 1.8
    ranked = []
    for index in np.flatnonzero(feasible):
        role, replacement = receivers[index]
        sites = list(role.sources)
        need = rates[index, sites] * max(1, goal - minute) / 60.
        shortfalls = np.count_nonzero(failure.remaining_energy_kwh[sites] <= need)
        burden = float((rates[index] - old_rates) @ prices)
        ranked.append((shortfalls, burden, role.index, role, replacement))
    return [(row[-2], row[-1]) for row in sorted(ranked, key=lambda row: row[:3])[:9]]


def repair_role_bridges(evaluator, schedule, *, seconds, prefer_safe_relay=False):
    """根据各次接替失败的实际资源缺口，构造第二条冷启动分支。"""
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(method='reserve_role_bridges', branches=[], refinements=[])
    if seconds < 1. or initial.first_failure_minute in (None, 0):
        return SearchResult(plan, initial, best, stats)
    frames = evaluator.diagnostic_frames(schedule)
    cases = _flexible_source_cases(evaluator, frames, started + min(.16, .1 * seconds))
    if not cases:
        return SearchResult(plan, initial, best, stats)
    retained = cases[0]
    retained_indexes = list(retained)
    policies = split_group_policies(schedule, evaluator.scenario)
    roles = _radio_roles(evaluator, policies)
    composer = PolicyComposer(policies, evaluator.hardware_names, validator=evaluator.boundary_validator)
    banks, profiles = _screen_swaps(evaluator, frames, retained, roles, started + min(2., .1 * seconds))
    trial_stop = started + .45 * seconds
    evaluated = []

    def replay(description, edits):
        nonlocal plan, best
        if perf_counter() >= trial_stop:
            return None
        candidate = composer.compose(edits)
        try:
            outcome = evaluator.evaluate(candidate)
        except ValueError:
            return None
        remaining = outcome.remaining_energy_kwh[retained_indexes]
        endpoint = outcome.last_feasible_minute
        alive = int(np.count_nonzero(remaining > BATTERY_EPSILON_KWH))
        charge = float(remaining.sum())
        record = dict(description, endpoint=endpoint, remaining_cut_sources=alive, terminal_kwh=charge)
        evaluated.append(((-endpoint, -alive, -charge), len(evaluated), candidate, record))
        if endpoint > best.last_feasible_minute:
            plan, best = candidate.materialize(), outcome
        return outcome

    for index in range(max(map(len, banks), default=0)):
        if perf_counter() >= trial_stop:
            break
        for bank in banks:
            if index >= len(bank) or perf_counter() >= trial_stop:
                continue
            swap = bank[index]
            initial_edit = _swap_changes(swap, None)
            try:
                failed = evaluator.evaluate(composer.compose(initial_edit))
            except ValueError:
                continue
            minute = failed.first_failure_minute
            if minute is None or minute == 0:
                continue
            restores = _receivers(evaluator, failed, initial_edit, roles, retained,
                                  initial.first_failure_minute)
            for receiver, activation in restores:
                description = dict(donor=swap.donor.policy.hardware,
                                   first_receiver=swap.helper.policy.hardware if swap.helper else (),
                                   next_receiver=receiver.policy.hardware, next_receiver_minute=minute)
                first = replay(dict(description, donor_wake=None), {**initial_edit, receiver.index: activation})
                if (first is not None and first.first_failure_minute is not None
                        and first.first_failure_minute > minute
                        and np.all(first.remaining_energy_kwh[list(swap.donor.sources)] > BATTERY_EPSILON_KWH)):
                    wake = first.first_failure_minute
                    replay(dict(description, donor_wake=wake),
                           {**_swap_changes(swap, wake), receiver.index: activation})

    evaluated.sort(key=lambda row: row[:2])
    shortlist = {}
    for rank, _, candidate, description in evaluated:
        identity = description['donor'], description['next_receiver']
        if -rank[0] >= initial.last_feasible_minute - 5 and identity not in shortlist:
            shortlist[identity] = candidate, description
    stats.update(profiles_screened=profiles, relay_replays=len(evaluated),
                 terminal_sources=[evaluator.source_names[i] for i in retained])
    refined = []
    for candidate, description in tuple(shortlist.values())[:18]:
        if perf_counter() >= started + .60 * seconds:
            break
        timed = retime_events(evaluator, candidate.materialize(), seconds=min(.4, deadline - perf_counter()))
        result = timed.best_result
        description = dict(description, retimed=result.last_feasible_minute)
        if result.last_feasible_minute > best.last_feasible_minute:
            plan, best = timed.schedule, result
        if result.last_feasible_minute >= initial.last_feasible_minute - 2:
            remaining = result.remaining_energy_kwh[retained_indexes]
            rank = (-result.last_feasible_minute, -np.count_nonzero(remaining > BATTERY_EPSILON_KWH),
                    -float(remaining.sum()))
            refined.append((rank, len(refined), timed.schedule, description))
    if prefer_safe_relay:
        refined.sort(key=lambda row: (row[3]['endpoint'] < initial.last_feasible_minute, *row[:2]))
    else:
        refined.sort(key=lambda row: row[:2])
    tried = set()
    for _, _, candidate, description in refined:
        now = perf_counter()
        if now >= deadline - .4 or len(tried) >= 7:
            break
        identity = description['donor'], description['next_receiver']
        if identity in tried:
            continue
        tried.add(identity)
        checked = repair_flexible_outages(
            evaluator, candidate, seconds=min(2.6, deadline - now), span=0, limit=1,
            use_wide_retention=False, profiles_per_mask=30, strict_first=False,
            continue_gains=1, max_paths=95, bank_share=.70, integer_seconds=.18)
        endpoint = checked.best_result.last_feasible_minute
        stats['refinements'].append(dict(through=endpoint, branch=description, search=checked.stats))
        if endpoint > best.last_feasible_minute:
            plan, best = checked.schedule, checked.best_result
            stats['branches'].append(dict(through=endpoint, branch=description))
            if prefer_safe_relay and description['endpoint'] >= initial.last_feasible_minute:
                break
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)

