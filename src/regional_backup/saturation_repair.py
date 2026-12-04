"""功耗裁剪使单个动作难以节电时，搜索接收设备的联合动作。"""
from __future__ import annotations

from itertools import combinations
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import CARRIER_SHUTDOWN, WORK
from .evaluation import BATTERY_EPSILON_KWH
from .joint_repair import _overlay, _policy_state, _wake
from .policy_schedule import PolicyComposer
from .profile_dispatch import _phase_checkpoints
from .search import SearchResult, split_group_policies


def _pressure(evaluator, frame, critical):
    arrays = evaluator.arrays
    profile = evaluator.flow.profile(frame['active'])
    loads = profile.raw_prb_percent
    source = arrays.hardware_source[arrays.cell_hardware]
    # 原始 PRB 超过 100% 时，略微降载可能仍处于功耗饱和区。
    # 这类小区也要参与接替候选排序。
    stressed = np.isin(source, critical) & frame['active'] & (loads > 65.)
    if not stressed.any():
        return stressed, np.zeros(arrays.grid_count)
    entry = arrays.entry_cell
    weight = arrays.entry_weight_gb
    pressure = np.bincount(arrays.entry_grid,
                          weights=np.minimum(loads[entry] / 100., 2.) * stressed[entry] * weight,
                          minlength=arrays.grid_count)
    return stressed, pressure


def _donors(evaluator, frame, policies, groups, pressure, begin, end, limit):
    arrays = evaluator.arrays
    support = np.bincount(arrays.cell_hardware[arrays.entry_cell],
                          weights=arrays.entry_weight_gb * pressure[arrays.entry_grid],
                          minlength=arrays.hardware_count)
    energized = frame['remaining'] > BATTERY_EPSILON_KWH
    choices = []
    for group, members in enumerate(groups):
        if np.any(frame['states'][members] == 0) or not energized[arrays.hardware_source[members]].all():
            continue
        score = float(support[members].sum())
        if score <= 0.:
            continue
        policy = policies[group]
        modes = _policy_state(policy, begin)
        if all(mode == CARRIER_SHUTDOWN for mode in modes):
            edited = _overlay(policy, policy.hardware, WORK, begin, end)
        else:
            edited = _wake(policy, policy.hardware, begin)
        if edited is not None and edited != policy:
            choices.append((-score, group, members, edited))
    choices.sort(key=lambda choice: (choice[0], choice[1]))
    return choices[:limit]


def _combined_offers(evaluator, frame, candidate_groups, critical, stressed, duration, deadline):
    active_before = evaluator.flow.profile(frame['active']).raw_prb_percent
    capacity = evaluator.scenario.prb_capacity_percent
    energy_scale = np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)
    available = frame['remaining'] > BATTERY_EPSILON_KWH
    offers = []
    n = min(len(candidate_groups), 9)
    for width in (1, 2, 3):
        for indices in combinations(range(n), width):
            if perf_counter() >= deadline:
                return sorted(offers, key=lambda item: item[0])
            states = frame['states'].copy()
            edits = {}
            for index in indices:
                _, group, members, policy = candidate_groups[index]
                states[members] = 0
                edits[group] = policy
            checked = evaluator._power_snapshot(states, available)
            if checked.failure_reason:
                continue
            after = evaluator.flow.profile(checked.active_cells).raw_prb_percent
            change = (frame['rates'] - checked.rates_kw) * duration / (60. * energy_scale)
            relieved = np.maximum(0., active_before[stressed] - after[stressed]).sum()
            crossed = int(np.count_nonzero((active_before[stressed] >= 100.) & (after[stressed] < 100.)))
            # 用未裁剪负载排序，分数相同时再看实际节电量及其他电池的利用程度。
            ranked = (-float(change[critical].sum()), -crossed, -float(relieved),
                      float(np.maximum(-change, 0.).sum()), float(checked.peak_prb_percent / capacity))
            offers.append((ranked, edits, crossed, float(relieved)))
    return sorted(offers, key=lambda item: item[0])


def repair_saturation_donors(evaluator, schedule, *, seconds=45., phase_limit=16, beam_width=5):
    """联合唤醒覆盖重叠的合法设备组，并完整回放调度。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if any(type(value) is not int or value < 1 for value in (phase_limit, beam_width)):
        raise ValueError('Positive phase and beam limits are required')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(offers=0, replays=0, improvements=[])
    if not seconds or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    frames = evaluator.diagnostic_frames(schedule)
    if len(frames) < 2:
        return SearchResult(plan, initial, best, stats)
    before = frames[-2]['remaining'] > BATTERY_EPSILON_KWH
    after = frames[-1]['remaining'] > BATTERY_EPSILON_KWH
    critical = np.flatnonzero(before & ~after)
    if not critical.size:
        return SearchResult(plan, initial, best, stats)
    policies = split_group_policies(schedule, evaluator.scenario)
    composer = PolicyComposer(policies, evaluator.hardware_names)
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    groups = tuple(np.asarray([positions[radio] for radio in policy.hardware]) for policy in policies)
    checkpoints = _phase_checkpoints(frames)
    phases = []
    for begin, end in zip(checkpoints, checkpoints[1:]):
        stressed, pressure = _pressure(evaluator, frames[begin], critical)
        if stressed.any():
            priority = -float(pressure.sum()) * np.sqrt(end - begin)
            phases.append((priority, begin, end, stressed, pressure))

    feasible_edits = []
    for _, begin, end, stressed, pressure in sorted(phases, key=lambda p: p[:3])[:phase_limit]:
        if perf_counter() >= deadline:
            break
        current = frames[begin]
        donors = _donors(evaluator, current, policies, groups, pressure, begin, end, 9)
        offers = _combined_offers(evaluator, current, donors, critical, stressed, end - begin, deadline)
        stats['offers'] += len(offers)
        feasible_edits.extend((rank, changes, begin, end, crossed, relief) for rank, changes, crossed, relief
                              in offers[:beam_width])
    chosen = sorted(feasible_edits, key=lambda row: (row[0], row[2]))
    shortlist = chosen[:3 * beam_width]
    candidates = [(edits, [row]) for row in shortlist for edits in (row[1],)]
    for left, right in combinations(shortlist, 2):
        if left[1].keys().isdisjoint(right[1]):
            candidates.append(({**left[1], **right[1]}, [left, right]))
    for edits, components in candidates:
        if perf_counter() >= deadline:
            break
        candidate = composer.compose(edits)
        stats['replays'] += 1
        try:
            checked = evaluator.evaluate(candidate)
        except ValueError:
            continue
        if checked.last_feasible_minute > best.last_feasible_minute:
            plan, best = candidate.materialize(), checked
            stats['improvements'].append(dict(
                minute=best.last_feasible_minute,
                group_ids=[policies[index].name for index in edits],
                observed_intervals=[(row[2], row[3]) for row in components],
                raw_prb_relief=sum(row[5] for row in components),
                saturated_cells_crossing=sum(row[4] for row in components)))
    stats.update(elapsed_seconds=perf_counter() - started,
                 first_failure_sources=[evaluator.source_names[i] for i in critical])
    return SearchResult(plan, initial, best, stats)
