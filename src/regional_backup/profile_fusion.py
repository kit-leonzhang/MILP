"""在冷启动搜索分支之间共享节能的站点配置。"""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
import math
from time import perf_counter

import numpy as np

from .profile_dispatch import PowerProfile, _groups, _phases, _profile, _solve
from .profile_paths import _screen_paths
from .profile_pricing import _energy_prices
from .profile_quick import _checkpoints, _flexible_source_cases
from .retention_cases import enumerate_retention_cases
from .search import SearchResult


def _phase_guide_states(guides, relative_start):
    for frames, boundaries in guides:
        anchor = round(relative_start * (len(frames) - 1))
        position = int(np.searchsorted(boundaries, anchor, side='right')) - 1
        for index in range(max(0, position - 1), min(len(boundaries), position + 2)):
            yield frames[boundaries[index]]['states']


def _donor_states(evaluator, phase, guides, fraction, prices, atomic_groups):
    by_source = evaluator.arrays.hardware_source
    base = phase.profiles[0].states
    priced = sorted(np.flatnonzero(phase.powered), key=lambda source: (-prices[source], source))
    active_choices = priced[:min(8, len(priced))]
    visited = {profile.states.tobytes() for profile in phase.profiles}
    for other in _phase_guide_states(guides, fraction):
        different = np.unique(by_source[(base != other) & phase.powered[by_source]])
        if not different.size:
            continue
        primary = tuple(source for source in active_choices if source in different)
        configurations = [(source,) for source in different]
        configurations.extend(combinations(primary[:5], 2))
        configurations.extend([primary, tuple(different)])
        for sites in configurations:
            if not sites:
                continue
            edited = base.copy()
            touched = np.unique(atomic_groups[np.isin(by_source, sites)])
            selected = np.isin(atomic_groups, touched)
            edited[selected] = other[selected]
            key = edited.tobytes()
            if key not in visited:
                visited.add(key)
                yield edited


def _expand_fusion(evaluator, phase, guides, fraction, prices, width, deadline, atomic_groups):
    proposals = []
    for command in _donor_states(evaluator, phase, guides, fraction, prices, atomic_groups):
        if perf_counter() >= deadline:
            break
        proposals.append(command)
    if not proposals:
        return phase
    batch = getattr(evaluator.flow, 'snapshot_batch', None)
    checked = None if batch is None else batch(proposals, phase.powered, evaluator.coverage_required,
                                                evaluator.minimum_sources, evaluator.scenario)
    if checked is None:
        candidates = [candidate for states in proposals
                      if (candidate := _profile(evaluator, states, phase.powered)) is not None]
    else:
        allowed, rates = checked
        candidates = [PowerProfile(proposals[index], rates[index]) for index in np.flatnonzero(allowed)]
    ranks = {id(row): float(row.rates @ prices) for row in candidates}
    by_price = sorted(candidates, key=lambda row: ranks[id(row)])
    selected = {row.states.tobytes(): row for row in by_price[:width // 2]}
    for source in np.argsort(-prices, kind='stable')[:6]:
        for row in sorted(candidates, key=lambda row: (row.rates[source], ranks[id(row)]))[:2]:
            selected[row.states.tobytes()] = row
    for row in by_price:
        if len(selected) >= width:
            break
        selected[row.states.tobytes()] = row
    return replace(phase, profiles=(*phase.profiles, *selected.values()))


def repair_fused_profiles(evaluator, schedule, other_schedules, *, seconds=125., max_cases=8,
                           width=43):
    """用内存中多条冷启动调度构造分阶段候选。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(max_cases) is not int or max_cases < 1 or type(width) is not int or width < 2:
        raise ValueError('Positive case count and bank width >=2 are required')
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
    guides = []
    for other in other_schedules:
        trajectory = evaluator.diagnostic_frames(other)
        if len(trajectory) >= 2:
            guides.append((trajectory, _checkpoints(trajectory)))
    if not guides:
        return SearchResult(plan, initial, best, stats)
    atomic_groups = np.empty(len(evaluator.hardware_names), dtype=int)
    for index, group in enumerate(_groups(evaluator, frames)):
        atomic_groups[group.members] = index

    late = _flexible_source_cases(evaluator, frames, started + min(.6, .05 * seconds))
    early, catalog = enumerate_retention_cases(evaluator, frames, started + min(2., .1 * seconds),
                                               width=4, limit=max_cases)
    stats['retention_catalog'] = catalog
    cases = tuple(dict.fromkeys((*late[:3], *early, *late)))[:max_cases]
    use_bulk = getattr(evaluator.flow, '_batch_kernel', None) is not None
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) / (len(cases) - index)
        phases = _phases(evaluator, frames, retained, width, now + .27 * (stop - now), False,
                         bulk=use_bulk, bank_workers=4 if use_bulk else 1)
        note = dict(restored_sites=[evaluator.source_names[i] for i in retained],
                    bank_seconds=perf_counter() - now, trials=[])
        stats['attempts'].append(note)
        if not phases:
            note['status'] = 'incomplete_bank'
            continue
        target = best.last_feasible_minute + 1
        price_info = _energy_prices(highspy, evaluator, phases, target, min(stop, perf_counter() + 1.))
        if price_info is None:
            continue
        prices, _, deficit = price_info
        note['original_deficit'] = deficit
        pricing_stop = min(stop, perf_counter() + .33 * (stop - perf_counter()))
        expanded = tuple(_expand_fusion(evaluator, phase, guides, phase.start / max(1, len(frames) - 1),
                                        prices, width // 2, pricing_stop, atomic_groups)
                         for phase in phases)
        note['additional_profiles'] = sum(len(new.profiles) - len(old.profiles)
                                          for old, new in zip(phases, expanded))
        for trial_index, strict in enumerate((True, False)):
            tick = perf_counter()
            if stop - tick < .4:
                break
            short_stop = tick + (.25 if trial_index == 0 else .40) * (stop - tick)
            outcome, trace = _screen_paths(
                highspy, evaluator, expanded, target, short_stop, strict=strict, max_paths=300,
                signed_prices=True, round_durations=True, integer_seconds=.7, stop_at_first=False)
            note['trials'].append(trace)
            if outcome is not None:
                plan, best = outcome
                break
        else:
            if stop - perf_counter() > .3:
                proposed, trace = _solve(highspy, evaluator, expanded, target, stop,
                                          relax_depletion_boundary=True, stop_at_first=True)
                note['trials'].append(trace)
                if proposed is not None:
                    try:
                        exact = evaluator.evaluate(proposed)
                    except ValueError as error:
                        trace['replay_error'] = str(error)
                    else:
                        if exact.last_feasible_minute >= target:
                            plan, best = proposed, exact
        if best.last_feasible_minute >= target:
            stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                              retained=note['restored_sites']))
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
