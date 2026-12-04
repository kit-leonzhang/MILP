"""移动单组 RRU 的既有切换时刻，并回放候选方案。

此搜索用于局部改进与诊断对照。每次只移动一个现有切换边界，
依次试探预设的时间偏移。当初始方案始终全开时，搜索空间为空。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Any, TYPE_CHECKING

from backup_optimizer.model_engine import Schedule, WORK

if TYPE_CHECKING:
    from .evaluation import FrozenFlowEvaluator, EvaluationResult


SWITCH_OFFSETS_MINUTES = (-1, 1, -5, 5, -15, 15, -30, 30)
ENERGY_TIE_TOLERANCE_KWH = 1e-8


@dataclass(frozen=True)
class GroupPolicy:
    """记录同组 RRU 的顺序及每个切换边界后的状态向量。"""

    name: str
    hardware: tuple[str, ...]
    boundaries: tuple[tuple[int, tuple[str, ...]], ...]


@dataclass
class SearchResult:
    schedule: Schedule
    initial_result: EvaluationResult
    best_result: EvaluationResult
    stats: dict[str, Any]
    constructed_schedule: Schedule | None = None


def split_group_policies(schedule: Schedule, scenario) -> tuple[GroupPolicy, ...]:
    """按组拆分完整调度，并保留原始快照的含义。

    调度对象使用 ``work`` 等状态名。评估器内部可另用整数编码。
    """
    snapshots = schedule.snapshots()
    times = sorted(set(snapshots) | {0})
    policies = []
    seen_hardware = set()
    for name, members in sorted(scenario.group_to_hardware.items()):
        hardware = tuple(sorted(members))
        if not hardware or seen_hardware.intersection(hardware):
            raise ValueError('Hardware groups must be nonempty and disjoint')
        seen_hardware.update(hardware)
        boundaries = []
        previous = None
        for minute in times:
            # 显式快照内，未列出的 RRU 在当刻默认为 WORK。
            if minute == 0 and minute not in snapshots:
                states = tuple(schedule.state_at(0, h) for h in hardware)
            else:
                raw = snapshots[minute]
                states = tuple(raw.get(h, WORK) for h in hardware)
            if states != previous:
                boundaries.append((minute, states))
                previous = states
        policies.append(GroupPolicy(name, hardware, tuple(boundaries)))
    if seen_hardware != set(scenario.hardware_specs):
        raise ValueError('Hardware groups must cover exactly the scenario RRUs')
    return tuple(policies)


def combine_group_policies(policies: tuple[GroupPolicy, ...]) -> Schedule:
    """把各组动作合并为完整快照，同一分钟的动作一起更新。"""
    actions: dict[int, dict[str, str]] = {}
    for policy in policies:
        for minute, states in policy.boundaries:
            actions.setdefault(minute, {}).update(zip(policy.hardware, states))
    current = {}
    snapshots = {}
    for minute, updates in sorted(actions.items()):
        current.update(updates)
        snapshots[minute] = current.copy()
    return Schedule(snapshots)


def _schedule_key(schedule: Schedule, hardware: tuple[str, ...]) -> tuple:
    """去掉状态未变的快照，生成用于候选去重的键。"""
    key = []
    previous = None
    for minute, raw in sorted(schedule.snapshots().items()):
        states = tuple(raw.get(h, WORK) for h in hardware)
        if states != previous:
            key.append((minute, states))
            previous = states
    return tuple(key)


def _prioritized_groups(policies, evaluator, result) -> list[int]:
    """根据余电优先试探已经或即将耗尽的站点。"""
    remaining_by_source = dict(zip(evaluator.source_names, result.remaining_energy_kwh))
    initial_by_source = evaluator.scenario.power_initial_kwh
    checkpoint = (result.first_failure_minute if result.first_failure_minute is not None
                  else result.last_feasible_minute)

    def priority(index):
        policy = policies[index]
        sources = {evaluator.scenario.hardware_specs[h].power for h in policy.hardware}
        if len(sources) != 1:
            raise ValueError('A synchronized hardware group must have one source')
        source = next(iter(sources))
        remaining = max(0.0, float(remaining_by_source[source]))
        initial = max(float(initial_by_source[source]), 1e-12)
        distance = min((abs(t - checkpoint) for t, _ in policy.boundaries[1:]),
                       default=math.inf)
        return (remaining > 1e-9, remaining / initial, distance, policy.name)

    return sorted(range(len(policies)), key=priority)


def _retiming_moves(policies, group_order, checkpoint):
    for group_index in group_order:
        policy = policies[group_index]
        boundaries = sorted(range(1, len(policy.boundaries)),
                            key=lambda i: (abs(policy.boundaries[i][0] - checkpoint),
                                           policy.boundaries[i][0]))
        for boundary_index in boundaries:
            minute = policy.boundaries[boundary_index][0]
            for offset in SWITCH_OFFSETS_MINUTES:
                yield group_index, boundary_index, minute + offset


def _move_boundary(policies, group_index, boundary_index, minute):
    policy = policies[group_index]
    boundaries = list(policy.boundaries)
    boundaries[boundary_index] = (minute, boundaries[boundary_index][1])
    changed = GroupPolicy(policy.name, policy.hardware, tuple(boundaries))
    return (*policies[:group_index], changed, *policies[group_index + 1:])


def _is_improvement(candidate, incumbent) -> tuple[bool, str]:
    """优先比较服务时长，在相同结束检查点比较剩余电量。"""
    if candidate.last_feasible_minute > incumbent.last_feasible_minute:
        return True, 'duration'
    same_checkpoint = (candidate.last_feasible_minute == incumbent.last_feasible_minute
                       and candidate.first_failure_minute == incumbent.first_failure_minute)
    if same_checkpoint:
        candidate_energy = sum(map(float, candidate.remaining_energy_kwh))
        incumbent_energy = sum(map(float, incumbent.remaining_energy_kwh))
        if candidate_energy > incumbent_energy + ENERGY_TIE_TOLERANCE_KWH:
            return True, 'same_checkpoint_energy'
    return False, ''


def improve_schedule(evaluator: FrozenFlowEvaluator, initial_schedule: Schedule, *,
                     seconds: float = 10.0, max_candidates: int | None = None,
                     seed: int = 20261119) -> SearchResult:
    """遍历单组切换时刻的邻域，遇到首个改善即接纳。

    ``seconds`` 限制初次评估后的搜索预算。加载、初次评估和独立验收单独计时。
    ``max_candidates`` 限制调用评估器的次数，包含被拒绝的候选。
    已开始的评估会跑完。候选顺序是确定的，``seed`` 只用于与其他基准接口对齐。
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Search seconds must be finite and nonnegative')
    if max_candidates is not None and (type(max_candidates) is not int or max_candidates < 0):
        raise ValueError('max_candidates must be a nonnegative integer or None')
    started = perf_counter()
    initial_result = evaluator.evaluate(initial_schedule)
    initial_seconds = perf_counter() - started
    best_schedule = initial_schedule
    best_result = initial_result
    hardware = tuple(evaluator.hardware_names)
    visited = {_schedule_key(initial_schedule, hardware)}
    search_started = perf_counter()
    deadline = search_started + seconds
    stats = dict(neighborhood='single_group_boundary_retiming',
                 strategy='deterministic_first_improvement', seed=int(seed),
                 seed_used_for_randomness=False, requested_search_seconds=seconds,
                 max_candidates=max_candidates, attempted_candidates=0,
                 evaluated_candidates=0, valid_candidates=0, invalid_candidates=0,
                 structurally_invalid_candidates=0, evaluation_invalid_candidates=0,
                 duplicate_candidates=0, accepted_candidates=0, duration_improvements=0,
                 same_checkpoint_energy_improvements=0, rounds_started=0,
                 proposal_construction_seconds=0.0, candidate_evaluation_seconds=0.0,
                 initial_evaluation_seconds=initial_seconds)
    stop_reason = 'local_neighborhood_exhausted'

    while True:
        if perf_counter() >= deadline:
            stop_reason = 'search_budget'
            break
        if max_candidates is not None and stats['evaluated_candidates'] >= max_candidates:
            stop_reason = 'candidate_limit'
            break
        policies = split_group_policies(best_schedule, evaluator.scenario)
        if not any(len(policy.boundaries) > 1 for policy in policies):
            stop_reason = 'no_switch_boundaries'
            break
        group_order = _prioritized_groups(policies, evaluator, best_result)
        checkpoint = (best_result.first_failure_minute if best_result.first_failure_minute is not None
                      else best_result.last_feasible_minute)
        stats['rounds_started'] += 1
        improved = False
        for group_index, boundary_index, minute in _retiming_moves(policies, group_order, checkpoint):
            if perf_counter() >= deadline:
                stop_reason = 'search_budget'
                break
            if max_candidates is not None and stats['evaluated_candidates'] >= max_candidates:
                stop_reason = 'candidate_limit'
                break
            stats['attempted_candidates'] += 1
            policy = policies[group_index]
            previous_minute = policy.boundaries[boundary_index - 1][0]
            next_minute = (policy.boundaries[boundary_index + 1][0]
                           if boundary_index + 1 < len(policy.boundaries) else math.inf)
            if not (previous_minute < minute < next_minute
                    and 0 < minute <= evaluator.horizon_minutes):
                stats['structurally_invalid_candidates'] += 1
                stats['invalid_candidates'] += 1
                continue
            proposal_started = perf_counter()
            changed_policies = _move_boundary(policies, group_index, boundary_index, minute)
            candidate_schedule = combine_group_policies(changed_policies)
            key = _schedule_key(candidate_schedule, hardware)
            stats['proposal_construction_seconds'] += perf_counter() - proposal_started
            if key in visited:
                stats['duplicate_candidates'] += 1
                continue
            visited.add(key)
            stats['evaluated_candidates'] += 1
            evaluation_started = perf_counter()
            try:
                candidate_result = evaluator.evaluate(candidate_schedule)
            except ValueError:
                stats['evaluation_invalid_candidates'] += 1
                stats['invalid_candidates'] += 1
                continue
            finally:
                stats['candidate_evaluation_seconds'] += perf_counter() - evaluation_started
            stats['valid_candidates'] += 1
            accepted, cause = _is_improvement(candidate_result, best_result)
            if accepted:
                best_schedule = candidate_schedule
                best_result = candidate_result
                stats['accepted_candidates'] += 1
                stats['duration_improvements' if cause == 'duration'
                      else 'same_checkpoint_energy_improvements'] += 1
                improved = True
                break
        if stop_reason in {'search_budget', 'candidate_limit'}:
            break
        if not improved:
            stop_reason = 'local_neighborhood_exhausted'
            break

    stats.update(stop_reason=stop_reason, search_wall_seconds=perf_counter() - search_started,
                 total_wall_seconds=perf_counter() - started,
                 initial_feasible_minutes=initial_result.last_feasible_minute,
                 best_feasible_minutes=best_result.last_feasible_minute,
                 visited_schedules=len(visited), optimality_proven=False)
    return SearchResult(best_schedule, initial_result, best_result, stats)
