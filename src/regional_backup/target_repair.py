"""围绕首次失效时刻尝试唤醒可接流的设备组。

先尝试重启一到两个仍有电的接收组，可以提前结束初始休眠，也可以缩短载波关断。
所有候选都按与原方案相同的规则完整回放，确认改进后才替换原方案。
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from backup_optimizer.model_engine import Schedule, SLEEP_STATES, WORK
from .evaluation import BATTERY_EPSILON_KWH
from .search import GroupPolicy, combine_group_policies, split_group_policies
from .verification import verify_schedule

if TYPE_CHECKING:
    from .evaluation import EvaluationResult, FrozenFlowEvaluator


@dataclass(frozen=True)
class Receiver:
    """在目标时刻处于可提前结束的非工作区间内的设备组。"""

    policy_index: int
    policy: GroupPolicy
    boundary_index: int
    members: tuple[int, ...]
    cells: np.ndarray


@dataclass
class TargetRepairResult:
    schedule: Schedule
    evaluation: EvaluationResult
    parent_evaluation: EvaluationResult
    elapsed_seconds: float
    evaluated_candidates: int
    accepted_moves: int
    trace: list[dict]
    invalid_candidates: int
    static_profiles: int
    stop_reason: str


def _available_receivers(evaluator, policies, failed):
    hardware_index = {name: index for index, name in enumerate(evaluator.hardware_names)}
    data = evaluator.arrays
    alive = failed.remaining_energy_kwh > BATTERY_EPSILON_KWH
    for index, policy in enumerate(policies):
        boundary = max(i for i, (minute, _) in enumerate(policy.boundaries)
                       if minute <= failed.first_failure_minute)
        _, states = policy.boundaries[boundary]
        if all(state == WORK for state in states):
            continue
        if boundary > 0 and any(state in SLEEP_STATES for state in states):
            # 本搜索分支将运行中进入的方式 1–3 作为末段休眠，不打断该区间。
            continue
        members = tuple(hardware_index[name] for name in policy.hardware)
        if not alive[data.hardware_source[list(members)]].all():
            continue
        yield Receiver(index, policy, boundary, members, np.isin(data.cell_hardware, members))


def _source_rates(evaluator, profile, states, battery_alive):
    """只计算当前截面的站点功率，供候选筛选使用。"""
    data = evaluator.arrays
    hardware_kw = profile.hardware_work_kw.copy()
    nonwork = np.flatnonzero(states)
    hardware_kw[nonwork] = data.nonwork_power_kw[nonwork, states[nonwork] - 1]
    hardware_kw[~battery_alive[data.hardware_source]] = 0.
    source_kw = data.static_power_kw + np.bincount(
        data.hardware_source, weights=hardware_kw, minlength=len(evaluator.source_names))
    return np.where(battery_alive, source_kw, 0.)


def _snapshot_score(evaluator, profile, active, working):
    """按字典序比较固定截面的服务缺口和 PRB 超限。"""
    data = evaluator.arrays
    counts = np.bincount(data.hardware_source, weights=working,
                         minlength=len(evaluator.source_names))
    coverage_deficit = max(0, evaluator.coverage_required - np.count_nonzero(profile.covered_grids))
    source_deficit = max(0, evaluator.minimum_sources - np.count_nonzero(counts))
    minimum_rrus = evaluator.scenario.min_active_rrus_per_working_power
    small_sources = np.count_nonzero((counts > 0) & (counts < minimum_rrus))
    small_devices = np.count_nonzero(
        working & (data.hardware_cell_count < evaluator.scenario.min_active_cells_per_working_rru))
    cap = evaluator.scenario.prb_capacity_percent
    excess = np.zeros(0)
    if cap is not None:
        excess = np.maximum(profile.raw_prb_percent[active] - (cap + 1e-9), 0.)
    return (coverage_deficit, source_deficit, small_sources, small_devices,
            float(excess.max(initial=0.)), float(excess.sum()))


def _rank_receivers(evaluator, failed, previous, receivers, deadline, counts):
    """比较唤醒对当前 PRB 超限和关键站点功耗的影响。"""
    data = evaluator.arrays
    battery_alive = failed.remaining_energy_kwh > BATTERY_EPSILON_KWH
    working = (failed.states == 0) & battery_alive[data.hardware_source]
    current = evaluator.flow.profile(failed.active_cells)
    critical_grids = ~current.covered_grids
    cap = evaluator.scenario.prb_capacity_percent
    if cap is not None:
        overloaded = failed.active_cells & (current.raw_prb_percent > cap + 1e-9)
        critical_grids[data.entry_grid[overloaded[data.entry_cell]]] = True
    if previous is not None:
        prior_alive = previous["remaining"] > BATTERY_EPSILON_KWH
        # 优先考虑刚掉电的电源。若瓶颈由指令触发，再考虑一分钟内可能耗尽的电源。
        critical_sources = prior_alive & ~battery_alive
        if not critical_sources.any():
            critical_sources = prior_alive & (previous["remaining"] <= previous["rates"] / 60)
    ranked = []
    for receiver in receivers:
        if perf_counter() >= deadline:
            break
        active = failed.active_cells | receiver.cells
        working_after = working.copy()
        working_after[list(receiver.members)] = True
        after = evaluator.flow.profile(active)
        counts["static_profiles"] += 1
        violations = _snapshot_score(evaluator, after, active, working_after)
        relevant_entries = receiver.cells[data.entry_cell] & (
            (data.entry_weight_gb > 0.) | data.entry_good_signal)
        related_grids = np.unique(data.entry_grid[relevant_entries])
        overlap = float(data.grid_total_gb[related_grids[critical_grids[related_grids]]].sum())
        savings = 0.
        if previous is not None and critical_sources.any():
            anchor_can_move = receiver.policy.boundaries[receiver.boundary_index][0] < failed.first_failure_minute
            if anchor_can_move:
                prior_active = previous["active"] | receiver.cells
                prior_states = previous["states"].copy()
                prior_states[list(receiver.members)] = 0
                prior_profile = evaluator.flow.profile(prior_active)
                counts["static_profiles"] += 1
                changes = previous["rates"] - _source_rates(evaluator, prior_profile, prior_states, prior_alive)
                savings = float(changes[critical_sources].sum())
        ranked.append((receiver, violations, savings, overlap))
    return ranked, working


def _wake_schedule(policies, edits):
    modified = list(policies)
    for receiver, wake_time in edits:
        policy, boundary = receiver.policy, receiver.boundary_index
        old_start = policy.boundaries[boundary][0]
        replacement = [(old_start, policy.boundaries[boundary][1])] if old_start < wake_time else []
        replacement.append((wake_time, (WORK,) * len(policy.hardware)))
        boundaries = (*policy.boundaries[:boundary], *replacement, *policy.boundaries[boundary + 1:])
        modified[receiver.policy_index] = GroupPolicy(policy.name, policy.hardware, boundaries)
    return combine_group_policies(tuple(modified))


def _wake_times(receiver, target, offsets):
    interval_start = receiver.policy.boundaries[receiver.boundary_index][0]
    return tuple(dict.fromkeys(max(interval_start, target - offset) for offset in offsets))


def _restore_with_reserves(evaluator, failed, receivers, deadline, counts):
    """一个组接替不了耗尽电源时，尝试组合唤醒多个组。"""
    active = failed.active_cells.copy()
    powered = failed.remaining_energy_kwh > BATTERY_EPSILON_KWH
    working = (failed.states == 0) & powered[evaluator.arrays.hardware_source]
    remaining = list(receivers)
    chosen = []
    for _ in range(min(len(remaining), 12)):
        options = []
        for receiver in remaining:
            if perf_counter() >= deadline:
                return ()
            next_active = active | receiver.cells
            next_working = working.copy()
            next_working[list(receiver.members)] = True
            profile = evaluator.flow.profile(next_active)
            counts['static_profiles'] += 1
            shortage = _snapshot_score(evaluator, profile, next_active, next_working)
            options.append((shortage, receiver.policy_index, receiver, next_active, next_working))
        shortage, _, receiver, active, working = min(options, key=lambda option: option[:2])
        chosen.append(receiver)
        if not any(shortage):
            return tuple(chosen)
        remaining = [item for item in remaining if item.policy_index != receiver.policy_index]
    return ()


def repair_target(
    evaluator: FrozenFlowEvaluator,
    parent: Schedule,
    *,
    seconds: float = 10.,
    lookback_minutes: int = 40,
    max_receivers: int = 12,
    coordinated: bool = False,
) -> TargetRepairResult:
    """以首次失效时刻为目标，尝试唤醒一个或两个设备组。

    不向前回溯时，前段不变，可用失效截面快速筛掉无效组合。
    允许回溯时，提前唤醒可能帮附近的超负荷或关键电源分担流量，
    因此需要看完整回放，避免误删能延后掉电的动作。
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("seconds must be finite and nonnegative")
    if type(lookback_minutes) is not int or lookback_minutes < 0:
        raise ValueError("lookback_minutes must be a nonnegative integer")
    if type(max_receivers) is not int or max_receivers < 1:
        raise ValueError("max_receivers must be a positive integer")
    started = perf_counter()
    parent_evaluation = evaluator.evaluate(parent)
    deadline = (started if coordinated else perf_counter()) + seconds
    incumbent, best = parent, parent_evaluation
    counts = dict(evaluated_candidates=0, invalid_candidates=0, static_profiles=0)
    trace = []
    stop_reason = "deadline"
    while perf_counter() < deadline:
        target = best.first_failure_minute
        if target is None:
            stop_reason = "horizon_reached"
            break
        policies = split_group_policies(incumbent, evaluator.scenario)
        receivers = tuple(_available_receivers(evaluator, policies, best))
        if not receivers:
            stop_reason = "no_interruptible_receivers"
            break
        previous = None
        if lookback_minutes and target > 0:
            if coordinated:
                frames = evaluator.diagnostic_frames(incumbent)
            else:
                frames = verify_schedule(evaluator.scenario, incumbent, target, compare_scalar=False)["frames"]
            if len(frames) > 1:
                previous = frames[-2]
        ranked, working = _rank_receivers(evaluator, best, previous, receivers, deadline, counts)
        by_relief = sorted(ranked, key=lambda row: (row[1], -row[2], -row[3], row[0].policy.name))
        by_savings = sorted((row for row in ranked if row[2] > 0.), key=lambda row: (-row[2], row[1], -row[3]))
        if lookback_minutes and max_receivers > 1:
            important = by_relief[: (max_receivers + 1) // 2] + by_savings[: max_receivers // 2] + by_relief
        else:
            important = by_relief
        selected = {}
        for receiver, *_ in important:
            selected.setdefault(receiver.policy_index, receiver)
        receiver_order = list(selected.values())[:max_receivers]
        groups = [(receiver,) for receiver in receiver_order]
        groups += list(combinations(receiver_order, 2))
        if coordinated:
            reserve_set = _restore_with_reserves(evaluator, best, receivers, deadline, counts)
            if reserve_set:
                groups.insert(0, reserve_set)
            # 多组唤醒可能提前分走即将耗尽的站点的负载。
            # 前段每个截面的耗电和 PRB 交给回放核对。
            if len(receivers) > 2:
                groups.insert(1, receivers)
        offsets = tuple(sorted({0, min(1, lookback_minutes), min(3, lookback_minutes),
                                lookback_minutes // 4, lookback_minutes // 2,
                                3 * lookback_minutes // 4, lookback_minutes}))
        accepted = False
        for combo in groups:
            if perf_counter() >= deadline:
                break
            if not lookback_minutes:
                active = best.active_cells.copy()
                working_after = working.copy()
                for receiver in combo:
                    active |= receiver.cells
                    working_after[list(receiver.members)] = True
                profile = evaluator.flow.profile(active)
                counts["static_profiles"] += 1
                if any(_snapshot_score(evaluator, profile, active, working_after)):
                    continue
            wake_options = [(receiver, _wake_times(receiver, target, offsets)) for receiver in combo]
            common_offsets = [tuple((receiver, times[min(index, len(times) - 1)])
                                    for receiver, times in wake_options) for index in range(len(offsets))]
            if lookback_minutes and len(combo) == 2:
                (first, first_times), (second, second_times) = wake_options
                common_offsets.extend((((first, first_times[0]), (second, second_times[-1])),
                                       ((first, first_times[-1]), (second, second_times[0]))))
            seen = set()
            for edits in common_offsets:
                if perf_counter() >= deadline:
                    break
                key = tuple(wake_time for _, wake_time in edits)
                if key in seen:
                    continue
                seen.add(key)
                candidate = _wake_schedule(policies, edits)
                counts["evaluated_candidates"] += 1
                try:
                    result = evaluator.evaluate(candidate)
                except ValueError:
                    counts["invalid_candidates"] += 1
                    continue
                if result.last_feasible_minute > best.last_feasible_minute:
                    trace.append(dict(from_minute=best.last_feasible_minute,
                                      to_minute=result.last_feasible_minute,
                                      elapsed_seconds=perf_counter() - started,
                                      moves=[dict(group=r.policy.name, work_from_minute=t) for r, t in edits]))
                    incumbent, best, accepted = candidate, result, True
                    break
            if accepted:
                break
        if not accepted:
            stop_reason = "deadline" if perf_counter() >= deadline else "no_improvement_in_neighborhood"
            break
    return TargetRepairResult(incumbent, best, parent_evaluation, perf_counter() - started,
                              counts["evaluated_candidates"], len(trace), trace,
                              counts["invalid_candidates"], counts["static_profiles"], stop_reason)
