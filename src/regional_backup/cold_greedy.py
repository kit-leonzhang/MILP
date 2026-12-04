"""从全开状态构造一份可供后续修复的初始调度。

先用贪心方法尝试耗电较低的合法待机状态，再用完整回放判断方案能否延长服务。
在后续耗尽时刻，可尝试唤醒仍有电的待机设备。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule
from .evaluation import BATTERY_EPSILON_KWH, FrozenFlowEvaluator
from .search import SearchResult
from .validation import STATE_NAMES


@dataclass(frozen=True)
class StandbyChoice:
    hardware: tuple[int, ...]
    mode: int


@dataclass(frozen=True)
class StandbyRanking:
    """一次性展开设备组索引，供批量计算节电量。"""

    choices: list[StandbyChoice]
    hardware: np.ndarray
    sources: np.ndarray
    off_kw: np.ndarray
    offsets: np.ndarray
    group_sizes: np.ndarray

    @classmethod
    def prepare(cls, evaluator, choices):
        hardware = np.array([member for choice in choices for member in choice.hardware], dtype=int)
        modes = np.array([choice.mode - 1 for choice in choices for _ in choice.hardware], dtype=int)
        sizes = np.array([len(choice.hardware) for choice in choices], dtype=int)
        data = evaluator.arrays
        return cls(choices, hardware, data.hardware_source[hardware], data.nonwork_power_kw[hardware, modes],
                   np.cumsum(sizes) - sizes, sizes)


def _standby_choices(evaluator):
    """生成各组允许的同步休眠和单台设备允许的载波关断。"""
    scenario = evaluator.scenario
    flags = np.array([scenario.hardware_specs[name].energy_modes for name in evaluator.hardware_names])
    hardware_index = {name: index for index, name in enumerate(evaluator.hardware_names)}
    powers = evaluator.arrays.nonwork_power_kw
    choices = []
    for names in scenario.group_to_hardware.values():
        group = tuple(hardware_index[name] for name in names)
        modes = [mode for mode in (1, 2, 3) if flags[list(group), mode - 1].all()]
        if modes:
            lowest = min(modes, key=lambda mode: powers[list(group), mode - 1].sum())
            choices.append(StandbyChoice(group, lowest))
        for member in group:
            if flags[member, 3] and (len(group) > 1 or not modes
                                    or powers[member, 3] < powers[member, lowest - 1]):
                choices.append(StandbyChoice((member,), 4))
    return choices


def _schedule(evaluator, states):
    snapshot = {name: STATE_NAMES[int(state)] for name, state in
                zip(evaluator.hardware_names, states) if state != 0}
    return Schedule({0: snapshot})


def _rank_choices(evaluator, states, ranking, target):
    """先按直接节电量排序，再对重新分流后的截面做精确评分。"""
    data = evaluator.arrays
    working, profile, rates = _profile(evaluator, states)
    normalized_energy = np.maximum(data.initial_energy_kwh, BATTERY_EPSILON_KWH)
    lifetimes = normalized_energy / np.maximum(rates, 1e-12) * 60.
    lifetime_deficit = np.maximum(0.05, 1 - lifetimes / target)
    eligible = np.logical_and.reduceat(working[ranking.hardware], ranking.offsets)
    saving = np.add.reduceat(profile.hardware_work_kw[ranking.hardware] - ranking.off_kw, ranking.offsets)
    source_priority = lifetime_deficit[ranking.sources] / normalized_energy[ranking.sources]
    priority = np.add.reduceat(source_priority, ranking.offsets) / ranking.group_sizes
    indices = np.flatnonzero(eligible & (saving > 0.))
    ranked = indices[np.argsort(-(saving * priority)[indices], kind='stable')]
    return [ranking.choices[i] for i in ranked]


def _profile(evaluator, states):
    data = evaluator.arrays
    alive = data.initial_energy_kwh > BATTERY_EPSILON_KWH
    hardware_live = alive[data.hardware_source]
    working = (states == 0) & hardware_live
    profile = evaluator.flow.profile(working[data.cell_hardware])
    power = profile.hardware_work_kw.copy()
    standby = np.flatnonzero(states > 0)
    power[standby] = data.nonwork_power_kw[standby, states[standby] - 1]
    power[~hardware_live] = 0
    rates = data.static_power_kw + np.bincount(
        data.hardware_source, weights=power, minlength=len(alive))
    rates[~alive] = 0
    return working, profile, rates


def _standby_score(evaluator, states, target, headroom):
    """给预计能维持电源可用性的配置较高评分。"""
    data = evaluator.arrays
    working, profile, rates = _profile(evaluator, states)
    active = working[data.cell_hardware]
    if evaluator._failure_reason(profile, working, active):
        return None
    peak = float(profile.raw_prb_percent[active].max(initial=0.))
    cap = evaluator.scenario.prb_capacity_percent
    if cap is not None and peak > cap * headroom:
        return None
    projected_remaining = data.initial_energy_kwh - target / 60. * rates
    initial = np.maximum(data.initial_energy_kwh, BATTERY_EPSILON_KWH)
    deficit = np.maximum(0., -projected_remaining / initial)
    return float(np.square(deficit).sum() + .10 * (rates / initial).sum())


def _better(candidate, baseline):
    return candidate.last_feasible_minute > baseline.last_feasible_minute


def _wake_score(evaluator, working):
    data = evaluator.arrays
    active = working[data.cell_hardware]
    profile = evaluator.flow.profile(active)
    source_counts = np.bincount(data.hardware_source, weights=working,
                                minlength=len(evaluator.source_names))
    coverage_short = max(0, evaluator.coverage_required - np.count_nonzero(profile.covered_grids))
    sources_short = max(0, evaluator.minimum_sources - np.count_nonzero(source_counts))
    small_sources = np.count_nonzero((source_counts > 0) & (
        source_counts < evaluator.scenario.min_active_rrus_per_working_power))
    small_devices = np.count_nonzero(working & (
        data.hardware_cell_count < evaluator.scenario.min_active_cells_per_working_rru))
    cap = evaluator.scenario.prb_capacity_percent
    overload = np.zeros(0) if cap is None else np.maximum(profile.raw_prb_percent[active] - cap - 1e-9, 0.)
    return coverage_short, sources_short, small_sources, small_devices, float(overload.max(initial=0.)), float(overload.sum())


def _reopen_reserve(evaluator, choices, schedule, failed, deadline):
    """在连续的电池耗尽时刻尝试唤醒有电的备用设备。

    保留失效前的指令，在失效分钟贪心选择一个或多个组，同时恢复覆盖和容量。
    完整回放确认新动作是否延长服务。
    """
    data = evaluator.arrays
    snapshots = schedule.snapshots()
    evaluated = 0
    profiles = 0
    while failed.first_failure_minute is not None and perf_counter() < deadline:
        alive = failed.remaining_energy_kwh[data.hardware_source] > BATTERY_EPSILON_KWH
        states = failed.states.copy()
        working = (states == 0) & alive
        score = _wake_score(evaluator, working)
        # 这个构造器只允许结束一次初始待机，同组休眠设备同时唤醒。
        available = [list(choice.hardware) for choice in choices
                     if ((states[list(choice.hardware)] == choice.mode).all()
                         and alive[list(choice.hardware)].all())]
        while any(score) and available and perf_counter() < deadline:
            winner, best_score = None, score
            for members in available:
                if perf_counter() >= deadline:
                    break
                trial = working.copy()
                trial[members] = True
                new_score = _wake_score(evaluator, trial)
                profiles += 1
                if new_score < best_score:
                    winner, best_score = members, new_score
            if winner is None:
                break
            states[winner] = 0
            working[winner] = True
            available.remove(winner)
            score = best_score
        if any(score) or perf_counter() >= deadline:
            break
        snapshots[failed.first_failure_minute] = _schedule(evaluator, states).snapshots()[0]
        candidate = Schedule(snapshots)
        result = evaluator.evaluate(candidate)
        evaluated += 1
        if not _better(result, failed):
            break
        schedule, failed = candidate, result
    return schedule, failed, evaluated, profiles


def construct_greedy(evaluator: FrozenFlowEvaluator, *, seconds: float = 10.) -> SearchResult:
    """在给定预算内，从全开状态搜索合法初始调度。"""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Search seconds must be finite and nonnegative')

    started = perf_counter()
    deadline = started + seconds
    data = evaluator.arrays
    states = np.zeros(data.hardware_count, dtype=np.int8)
    parent = _schedule(evaluator, states)
    initial = evaluator.evaluate(parent)
    plan, best = parent, initial
    choices = _standby_choices(evaluator)
    ranking = StandbyRanking.prepare(evaluator, choices)
    evaluated = 0
    improvements = []

    # 按预测余电考虑单次关断。有些电源同时耗尽，单次关断未必能立刻延长服务，
    # 但和其他动作组合后仍可能形成有价值的初始方案。
    standby_deadline = started + .75 * seconds
    target = min(evaluator.horizon_minutes, max(1, math.ceil(initial.last_feasible_minute * 1.55)))
    configurations = 0
    seeds = []
    for headroom in (.85, 1., .70):
        if perf_counter() >= standby_deadline or initial.first_failure_minute is None:
            break
        states = np.zeros(data.hardware_count, dtype=np.int8)
        score = _standby_score(evaluator, states, target, headroom)
        if score is None:
            continue
        changes = 0
        while perf_counter() < standby_deadline:
            ranked = _rank_choices(evaluator, states, ranking, target)
            new_states = None
            new_score = score - 1e-12
            checked = 0
            for choice in ranked:
                if checked >= 8 or perf_counter() >= standby_deadline:
                    break
                trial = states.copy()
                trial[list(choice.hardware)] = choice.mode
                trial_score = _standby_score(evaluator, trial, target, headroom)
                configurations += 1
                if trial_score is None:
                    continue
                checked += 1
                if trial_score < new_score:
                    new_states, new_score = trial, trial_score
            if new_states is None:
                break
            states, score = new_states, new_score
            changes += 1
            if changes % 3 == 0 and perf_counter() < standby_deadline:
                candidate = _schedule(evaluator, states)
                candidate_result = evaluator.evaluate(candidate)
                evaluated += 1
                if candidate_result.last_feasible_minute > initial.last_feasible_minute:
                    seeds.append((candidate, candidate_result))
                if _better(candidate_result, best):
                    plan, best = candidate, candidate_result
                    improvements.append(dict(minute=best.last_feasible_minute,
                                             elapsed_seconds=perf_counter() - started,
                                             stage='initial_standby'))

    for seed, base in sorted(seeds, key=lambda pair: -pair[1].last_feasible_minute):
        if perf_counter() >= deadline or best.first_failure_minute is None:
            break
        candidate, result, attempts, profiles = _reopen_reserve(evaluator, choices, seed, base, deadline)
        evaluated += attempts
        configurations += profiles
        if _better(result, best):
            plan, best = candidate, result
            improvements.append(dict(minute=best.last_feasible_minute,
                                     elapsed_seconds=perf_counter() - started, stage='reserve_wake'))

    stats = dict(method='greedy_standby_and_wake', requested_search_seconds=seconds,
                 total_wall_seconds=perf_counter() - started, evaluated_candidates=evaluated,
                 scored_configurations=configurations,
                 initial_feasible_minutes=initial.last_feasible_minute,
                 best_feasible_minutes=best.last_feasible_minute, improvements=improvements)
    return SearchResult(plan, initial, best, stats)
