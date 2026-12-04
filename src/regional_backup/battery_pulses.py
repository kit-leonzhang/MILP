"""在早期合法切换载波状态，为服务末段保留电量。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .joint_repair import _carrier_pulse
from .policy_schedule import PolicyComposer
from .profile_dispatch import _phase_checkpoints
from .search import GroupPolicy, SearchResult, split_group_policies


@dataclass(frozen=True)
class PulseOffer:
    policy_index: int
    policy: GroupPolicy
    begin: int
    end: int
    source: int
    projected_gain: float


def _residual(evaluator, frames, sites):
    if len(frames) < 2:
        return np.ones(len(sites))
    preceding = frames[-2]
    energy = preceding['remaining'][sites]
    power = preceding['rates'][sites] / 60.
    floor = evaluator.arrays.static_power_kw[sites] / 60.
    required = np.maximum(floor, power)
    return (required - energy) / np.maximum(evaluator.arrays.initial_energy_kwh[sites], 1e-8)


def _key(evaluator, result, frames, sites):
    deficit = np.maximum(_residual(evaluator, frames, sites), 0.)
    dead = (frames[-1]['remaining'][sites] <= BATTERY_EPSILON_KWH).sum()
    return (-result.last_feasible_minute, int(dead), float(deficit.max(initial=0.)),
            float(deficit.sum()))


def _pulse_offers(evaluator, frames, policies, group_lookup, sites, deadline):
    data = evaluator.arrays
    checkpoints = _phase_checkpoints(frames)
    allowed = np.array([evaluator.scenario.hardware_specs[name].energy_modes[3]
                        for name in evaluator.hardware_names], dtype=bool)
    radio_options = np.flatnonzero(allowed & np.isin(data.hardware_source, sites))
    energy_need = {site: max(BATTERY_EPSILON_KWH, frames[-2]['rates'][site] / 60.
                            - frames[-2]['remaining'][site]) for site in sites}
    options = []
    for left, right in zip(checkpoints, checkpoints[1:]):
        if perf_counter() >= deadline:
            break
        if right - left < 3:
            continue
        frame = frames[left]
        powered = frame['remaining'] > BATTERY_EPSILON_KWH
        for radio in radio_options:
            if perf_counter() >= deadline:
                break
            group = group_lookup[radio]
            source = data.hardware_source[radio]
            if not powered[source] or frame['states'][radio] != 0:
                continue
            changed = frame['states'].copy()
            changed[radio] = 4
            checked = evaluator._power_snapshot(changed, powered)
            if checked.failure_reason:
                continue
            saved = frame['rates'][source] - checked.rates_kw[source]
            if saved <= 1e-9:
                continue
            span = right - left - 1
            needed = max(1, math.ceil(60. * energy_need[source] / saved))
            lengths = tuple(dict.fromkeys((min(span, needed), min(span, needed * 2), span)))
            for length in lengths:
                for begin in dict.fromkeys((left, right - length - 1)):
                    end = begin + length
                    edited = _carrier_pulse(policies[group], evaluator.hardware_names[radio], begin, end)
                    if edited is not None:
                        gain = (frame['rates'][sites] - checked.rates_kw[sites]).sum() * length / 60.
                        options.append(PulseOffer(group, edited, begin, end, int(source), float(gain)))
    orders = sorted(options, key=lambda item: (-item.projected_gain, item.end - item.begin,
                                               item.begin, item.policy_index))
    chosen = {}
    for site in sites:
        for offer in [row for row in orders if row.source == site][:5]:
            chosen[(offer.policy_index, offer.policy.boundaries)] = offer
    for offer in orders[:15]:
        chosen[(offer.policy_index, offer.policy.boundaries)] = offer
    return tuple(chosen.values())


def repair_reserve_pulses(evaluator, schedule, *, seconds=55., passes=8):
    """在服务时长相同时保留余电更高的方案，继续试探下一个整分钟。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(passes) is not int or passes < 1:
        raise ValueError('Pass count must be a positive integer')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    traces = []
    stats = dict(attempts=traces, best_verified_minute=best.last_feasible_minute)
    if not seconds or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    current_plan, current = plan, best
    frames = evaluator.diagnostic_frames(plan)
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    if len(frames) < 2:
        return SearchResult(plan, initial, best, stats)
    before = frames[-2]['remaining'] > BATTERY_EPSILON_KWH
    after = frames[-1]['remaining'] > BATTERY_EPSILON_KWH
    sites = np.flatnonzero(before & ~after)
    if not sites.size:
        return SearchResult(plan, initial, best, stats)
    stats['initial_cutoff_sources'] = [evaluator.source_names[source] for source in sites]
    for _ in range(passes):
        if perf_counter() >= deadline or current.first_failure_minute is None:
            break
        previous = _key(evaluator, current, frames, sites)
        winner = None
        policies = split_group_policies(current_plan, evaluator.scenario)
        lookup = {positions[name]: index for index, policy in enumerate(policies)
                  for name in policy.hardware}
        composer = PolicyComposer(policies, evaluator.hardware_names)
        offers = _pulse_offers(evaluator, frames, policies, lookup, sites,
                               min(deadline, perf_counter() + 2.))
        edits = [(offer,) for offer in offers]
        for left, right in combinations(offers, 2):
            if left.source != right.source and left.policy_index != right.policy_index:
                edits.append((left, right))
        entry = dict(source_names=[evaluator.source_names[source] for source in sites],
                     proposed=len(edits), exact_replays=0, before=previous)
        traces.append(entry)
        for selected in edits:
            if perf_counter() >= deadline:
                break
            attempt = composer.compose({offer.policy_index: offer.policy for offer in selected})
            entry['exact_replays'] += 1
            try:
                result = evaluator.evaluate(attempt)
            except ValueError:
                continue
            if result.last_feasible_minute < current.last_feasible_minute:
                continue
            diagnostic = evaluator.diagnostic_frames(attempt)
            score = _key(evaluator, result, diagnostic, sites)
            if score < previous:
                winner = attempt, result, diagnostic, selected
                previous = score
        if winner is None:
            break
        attempt, current, frames, selected = winner
        current_plan = attempt.materialize()
        entry.update(after=previous, pulses=[(offer.begin, offer.end) for offer in selected])
        if current.last_feasible_minute > best.last_feasible_minute:
            best, plan = current, current_plan
            break
    stats.update(elapsed_seconds=perf_counter() - started, best_verified_minute=best.last_feasible_minute)
    return SearchResult(plan, initial, best, stats)
