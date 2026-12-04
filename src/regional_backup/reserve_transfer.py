"""提前唤醒备用设备，转移临近耗尽电源承担的业务。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import WORK
from .evaluation import BATTERY_EPSILON_KWH, EvaluationResult, FrozenFlowEvaluator
from .joint_repair import _snapshot_measure
from .search import GroupPolicy, SearchResult, combine_group_policies, split_group_policies


@dataclass(frozen=True)
class ReserveStart:
    group: int
    minute: int
    policy: GroupPolicy
    estimated_gain_kwh: np.ndarray


def _forecast_starts(evaluator, policies, frames, critical, deadline):
    """在父方案的恒定状态区间内累计功率变化带来的电量差。

    估算时只加入新唤醒动作，其余有电和工作集合沿用父方案。
    实际耗尽时刻及可行性由完整回放确认。
    """
    data = evaluator.arrays
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    target = len(frames) - 1
    boundaries = [0, *(t for t in range(1, target) if (
        not np.array_equal(frames[t]['active'], frames[t - 1]['active'])
        or not np.array_equal(frames[t]['states'], frames[t - 1]['states'])
    )), target]

    for index, policy in enumerate(policies):
        if perf_counter() >= deadline:
            return
        initial = policy.boundaries[0][1]
        if WORK in initial or len(set(initial)) != 1:
            continue
        all_work = (WORK,) * len(initial)
        if len(policy.boundaries) > 2 or (len(policy.boundaries) == 2 and policy.boundaries[1][1] != all_work):
            continue
        old_wake = min(target, policy.boundaries[1][0]) if len(policy.boundaries) == 2 else target
        members = [positions[name] for name in policy.hardware]
        owner = data.hardware_source[members]
        saved = np.zeros(len(evaluator.source_names))
        points = [*[t for t in boundaries if t < old_wake], old_wake]
        for begin, end in reversed(list(zip(points[:-1], points[1:]))):
            if perf_counter() >= deadline:
                return
            frame = frames[begin]
            alive = frame['remaining'] > BATTERY_EPSILON_KWH
            if not alive[owner].all():
                continue
            states = frame['states'].copy()
            states[members] = 0
            power, violations = _snapshot_measure(evaluator, states, alive)
            saved += (frame['rates'] - power) * (end - begin) / 60.
            if any(violations) or np.max(saved[critical]) <= 1e-5:
                continue
            transitions = ((0, initial), (begin, all_work)) if begin else ((0, all_work),)
            yield ReserveStart(index, begin, replace(policy, boundaries=transitions), saved.copy())


def _pick_starts(offers, critical):
    """按关键电源分别筛选候选，保留得分接近的动作。"""
    starts = {}
    for source in critical:
        ranked = sorted(offers, key=lambda offer: -offer.estimated_gain_kwh[source])
        for offer in ranked[:24]:
            if offer.estimated_gain_kwh[source] > 0.:
                starts[offer.group, offer.minute] = offer
    return tuple(starts.values())


def repair_reserve_transfer(evaluator: FrozenFlowEvaluator, schedule, *, seconds=6., max_edits=4) -> SearchResult:
    """在有限的候选集合中组合分别生成的提前唤醒动作。

    完整回放时长相同时，优先保留推迟近期耗尽电源掉电的方案。
    这类方案可能为后续容量或电源保留修复留出更多可用电量。
    """
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(max_edits) is not int or max_edits < 1:
        raise ValueError('max_edits must be a positive integer')

    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    best_schedule = schedule
    best_offers = ()
    counts = {'candidate_evaluations': 0, 'forecast_offers': 0, 'retained_offers': 0}
    target = initial.first_failure_minute
    critical = np.empty(0, dtype=int)
    if target and perf_counter() < deadline:
        frames = evaluator.diagnostic_frames(schedule)
        earlier = frames[max(0, target - max(12, target // 14))]['remaining']
        critical = np.flatnonzero((earlier > BATTERY_EPSILON_KWH)
                                 & (initial.remaining_energy_kwh <= BATTERY_EPSILON_KWH))
    if critical.size:
        policies = split_group_policies(schedule, evaluator.scenario)
        offers = tuple(_forecast_starts(evaluator, policies, frames, critical, deadline))
        starts = _pick_starts(offers, critical)
        counts.update(forecast_offers=len(offers), retained_offers=len(starts))

        def score(result: EvaluationResult):
            energy = result.remaining_energy_kwh[critical]
            return (result.last_feasible_minute, int(np.count_nonzero(energy > BATTERY_EPSILON_KWH)),
                    round(float(energy.sum()), 12))

        seen = set()

        def evaluate(edits):
            nonlocal best, best_offers, best_schedule
            key = tuple(sorted((offer.group, offer.minute) for offer in edits))
            if key in seen or perf_counter() >= deadline:
                return None
            seen.add(key)
            candidate_policies = list(policies)
            for offer in edits:
                candidate_policies[offer.group] = offer.policy
            proposed = combine_group_policies(tuple(candidate_policies))
            result = evaluator.evaluate(proposed)
            counts['candidate_evaluations'] += 1
            ranking = score(result)
            if ranking > score(best):
                best, best_schedule, best_offers = result, proposed, edits
            return ranking, edits

        singles = [row for offer in starts if (row := evaluate((offer,))) is not None]
        beam = sorted(singles, key=lambda row: row[0], reverse=True)[:24]
        useful = [row for row in singles if row[0][0] >= target - 3]
        selected = {(edits[0].group, edits[0].minute) for _, edits in beam}
        for source in critical:
            lane = sorted(useful, key=lambda row: -row[1][0].estimated_gain_kwh[source])
            selected.update((edits[0].group, edits[0].minute) for _, edits in lane[:8])
        extensions = [edits[0] for _, edits in singles if (edits[0].group, edits[0].minute) in selected]

        for _ in range(max_edits - 1):
            if perf_counter() >= deadline or not beam:
                break
            candidates = []
            for _, edits in beam[:18]:
                used = {offer.group for offer in edits}
                for offer in extensions:
                    if perf_counter() >= deadline:
                        break
                    if offer.group not in used:
                        row = evaluate((*edits, offer))
                        if row is not None:
                            candidates.append(row)
            beam = sorted(candidates, key=lambda row: row[0], reverse=True)[:24]

    causal = [dict(group=offer.policy.name, work_from_minute=offer.minute,
                   estimated_change_kwh={evaluator.source_names[source]: round(float(gain), 8)
                                         for source, gain in enumerate(offer.estimated_gain_kwh)
                                         if abs(gain) > 1e-5}) for offer in best_offers]
    counts.update(elapsed_seconds=perf_counter() - started, edits=causal,
                  critical_source_energy={evaluator.source_names[source]: float(best.remaining_energy_kwh[source])
                                          for source in critical},
                  best_feasible_minutes=best.last_feasible_minute)
    return SearchResult(best_schedule, initial, best, counts)
