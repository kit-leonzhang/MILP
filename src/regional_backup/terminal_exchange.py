"""重新安排引起末段流量拥堵的掉电站点的动作。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule, WORK

from .evaluation import BATTERY_EPSILON_KWH, EvaluationResult, FrozenFlowEvaluator
from .policy_schedule import PolicyComposer
from .search import GroupPolicy, SearchResult, split_group_policies
from .validation import STATE_NAMES


@dataclass(frozen=True)
class StandbyGroup:
    index: int
    sources: tuple[int, ...]
    cells: np.ndarray
    policy: GroupPolicy


@dataclass
class BeamNode:
    policies: tuple[GroupPolicy, ...]
    reserves: tuple[int, ...]
    result: EvaluationResult
    score: tuple


def _snapshot_score(evaluator, active):
    profile = evaluator.flow.profile(active)
    coverage_deficit = max(0, evaluator.coverage_required - np.count_nonzero(profile.covered_grids))
    capacity = evaluator.scenario.prb_capacity_percent
    excess = np.zeros(0) if capacity is None else np.maximum(0., profile.raw_prb_percent[active] - capacity)
    return coverage_deficit, float(excess.max(initial=0.)), float(excess.sum())


def _score(evaluator, result, snapshot_score=None):
    values = (_snapshot_score(evaluator, result.active_cells) if snapshot_score is None
              else snapshot_score(result.active_cells))
    deficit, peak, total = values
    energy = -float(result.remaining_energy_kwh.sum())
    return -result.last_feasible_minute, deficit, round(peak, 9), round(total, 9), round(energy, 9)


def _rank_feeder_sites(evaluator, result, snapshot_score=None):
    """优先考虑掉电前能够分担末段瓶颈的站点。"""
    data = evaluator.arrays
    cell_source = data.hardware_source[data.cell_hardware]
    powered = result.remaining_energy_kwh > BATTERY_EPSILON_KWH
    awake = powered[cell_source]

    def restored(source):
        active = awake | (cell_source == source)
        return (_snapshot_score(evaluator, active) if snapshot_score is None
                else snapshot_score(active))

    return sorted(np.flatnonzero(~powered), key=restored)


def _standby_groups(evaluator, policies, selected_sources, positions):
    data = evaluator.arrays
    groups = {}
    for index, policy in enumerate(policies):
        hardware = [positions[name] for name in policy.hardware]
        sources = tuple(sorted(set(data.hardware_source[hardware])))
        if not set(sources).issubset(selected_sources):
            continue
        modes = [mode for mode in range(1, 5) if all(
            evaluator.scenario.hardware_specs[name].energy_modes[mode - 1] for name in policy.hardware)]
        if not modes:
            continue
        mode = min(modes, key=lambda mode: data.nonwork_power_kw[hardware, mode - 1].sum())
        states = (STATE_NAMES[mode],) * len(hardware)
        standby = GroupPolicy(policy.name, policy.hardware, ((0, states),))
        groups[index] = StandbyGroup(index, sources, np.isin(data.cell_hardware, hardware), standby)
    return groups


def _wake_at(policy, minute):
    work = (minute, (WORK,) * len(policy.hardware))
    boundaries = (*policy.boundaries, work) if minute else (work,)
    return GroupPolicy(policy.name, policy.hardware, boundaries)


def _rebuild_block(evaluator, parent_policies, groups, deadline, stats, *, rank=None, beam_width=3,
                   composer=None, snapshot_score=None):
    """先让该组设备休眠，再随每次首次失效插入唤醒动作。"""
    if not groups or perf_counter() >= deadline:
        return None

    if snapshot_score is None:
        snapshot_score = lambda active: _snapshot_score(evaluator, active)
    scoring = rank or (lambda result: _score(evaluator, result, snapshot_score))
    if composer is None:
        composer = PolicyComposer(parent_policies, evaluator.hardware_names, validator=evaluator.boundary_validator)

    def evaluate(policies, reserves):
        schedule = composer.compose({index: policies[index] for index in groups})
        result = evaluator.evaluate(schedule)
        stats['candidate_evaluations'] += 1
        return BeamNode(policies, reserves, result, scoring(result)), schedule

    start = tuple(groups[index].policy if index in groups else policy
                  for index, policy in enumerate(parent_policies))
    initial, best_schedule = evaluate(start, tuple(groups))
    best = initial
    beam = [initial]
    seen = set()
    while beam and perf_counter() < deadline:
        extensions = []
        for node in beam:
            if perf_counter() >= deadline:
                break
            target = node.result.first_failure_minute
            if target is None:
                continue
            alive = node.result.remaining_energy_kwh > BATTERY_EPSILON_KWH
            available = [index for index in node.reserves if alive[list(groups[index].sources)].all()]
            anchors = tuple(dict.fromkeys((target, max(0, target - 15), 0)))
            for count, width in ((1, 8), (2, 5)):
                ranked = []
                for members in combinations(available, count):
                    if perf_counter() >= deadline:
                        break
                    active = node.result.active_cells.copy()
                    for index in members:
                        active |= groups[index].cells
                    ranked.append((snapshot_score(active), members))
                for _, members in sorted(ranked)[:width]:
                    for minute in anchors:
                        if perf_counter() >= deadline:
                            break
                        policies = list(node.policies)
                        for index in members:
                            policies[index] = _wake_at(policies[index], minute)
                        signature = tuple(policies[index] for index in groups)
                        if signature in seen:
                            continue
                        seen.add(signature)
                        reserves = tuple(index for index in available if index not in members)
                        candidate, schedule = evaluate(tuple(policies), reserves)
                        if candidate.score >= node.score:
                            continue
                        extensions.append(candidate)
                        if candidate.score < best.score:
                            best, best_schedule = candidate, schedule
                if any(candidate.score[0] < node.score[0] for candidate in extensions):
                    break
        beam = sorted(extensions, key=lambda node: node.score)[:beam_width]
    return best, best_schedule.materialize()


def repair_site_blocks(evaluator: FrozenFlowEvaluator, schedule: Schedule, *,
                       seconds: float = 10., first_gain_only: bool = False,
                       max_duration_gains: int | None = None) -> SearchResult:
    """联合搜索两个电源的动作，保留回放确认有改进的方案。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if max_duration_gains is not None and (type(max_duration_gains) is not int or max_duration_gains < 1):
        raise ValueError('Maximum duration gains must be a positive integer')
    gain_limit = 1 if first_gain_only else max_duration_gains
    started = perf_counter()
    deadline = started + seconds
    initial = result = evaluator.evaluate(schedule)
    score_by_mask = {}
    score_hits = 0

    def snapshot_score(active):
        nonlocal score_hits
        key = active.tobytes()
        cached = score_by_mask.get(key)
        if cached is not None:
            score_hits += 1
            return cached
        score = _snapshot_score(evaluator, active)
        if len(score_by_mask) < 4096:
            score_by_mask[key] = score
        return score

    current_score = _score(evaluator, result, snapshot_score)
    best_schedule = schedule
    stats = dict(candidate_evaluations=0, blocks_attempted=0, improving_steps=[])
    gains = 0
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    standby_templates = None
    while perf_counter() < deadline and result.first_failure_minute is not None:
        ranked = _rank_feeder_sites(evaluator, result, snapshot_score)[:6]
        blocks = [*combinations(ranked[:4], 2), *((site,) for site in ranked)]
        policies = split_group_policies(best_schedule, evaluator.scenario)
        if standby_templates is None:
            # 能否休眠以及最低待机功率由设备本身决定，可以复用。
            standby_templates = _standby_groups(
                evaluator, policies, set(range(len(evaluator.source_names))), positions)
        composer = PolicyComposer(policies, evaluator.hardware_names, validator=evaluator.boundary_validator)
        improved = False
        for block in blocks:
            if perf_counter() >= deadline:
                break
            selected = set(block)
            groups = {index: group for index, group in standby_templates.items()
                      if selected.issuperset(group.sources)}
            stats['blocks_attempted'] += 1
            rebuilt = _rebuild_block(evaluator, policies, groups, deadline, stats, composer=composer,
                                     snapshot_score=snapshot_score)
            if rebuilt is None:
                continue
            candidate, proposed = rebuilt
            if candidate.score < current_score:
                if candidate.result.last_feasible_minute > result.last_feasible_minute:
                    gains += 1
                best_schedule, result = proposed, candidate.result
                current_score = candidate.score
                stats['improving_steps'].append(dict(
                    sources=[evaluator.source_names[index] for index in block],
                    last_feasible_minute=result.last_feasible_minute,
                    elapsed_seconds=perf_counter() - started))
                improved = True
                break
        if not improved:
            break
        if gain_limit is not None and gains >= gain_limit:
            break
    stats.update(best_feasible_minutes=result.last_feasible_minute,
                 snapshot_score_reuses=score_hits, unique_snapshot_scores=len(score_by_mask),
                 total_wall_seconds=perf_counter() - started)
    return SearchResult(best_schedule, initial, result, stats)
