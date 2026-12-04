"""每个区段只算一次流量，用于排序多种提前启用备用设备的方案。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import WORK
from .evaluation import BATTERY_EPSILON_KWH
from .reserve_transfer import ReserveStart, repair_reserve_transfer
from .search import GroupPolicy, SearchResult, combine_group_policies, split_group_policies


@dataclass(frozen=True)
class EligibleReserve:
    group: int
    policy: GroupPolicy
    hardware: np.ndarray
    cells: np.ndarray
    wake_minute: int
    sleep_code: int


def _eligible_reserves(evaluator, policies, first, target):
    data = evaluator.arrays
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    choices = []
    for index, policy in enumerate(policies):
        initial = policy.boundaries[0][1]
        if WORK in initial or len(set(initial)) != 1 or len(policy.boundaries) > 2:
            continue
        if len(policy.boundaries) == 2 and policy.boundaries[-1][1] != (WORK,) * len(initial):
            continue
        members = np.asarray([positions[name] for name in policy.hardware])
        cells = np.flatnonzero(np.isin(data.cell_hardware, members))
        if not cells.size:
            continue
        wake = policy.boundaries[-1][0] if len(policy.boundaries) == 2 else target
        choices.append(EligibleReserve(index, policy, members, cells, wake, int(first['states'][members[0]])))
    return choices


def _forecast_starts(evaluator, policies, frames, critical, deadline):
    """用冻结的接收权重估算功耗变化。

    排序时固定原方案的耗尽顺序，暂略全零权重时按 RSRP 分配的变化。
    筛选后的调度仍须按原有流量、电量和服务规则完整回放。
    """
    data = evaluator.arrays
    site_count = len(evaluator.source_names)
    target = len(frames) - 1
    choices = _eligible_reserves(evaluator, policies, frames[0], target)
    if not choices:
        return
    cell_sources = data.hardware_source[data.cell_hardware]
    contribution_to_site = np.eye(site_count)[:, cell_sources]
    weights = np.zeros((data.grid_count, data.cell_count))
    np.add.at(weights, (data.entry_grid, data.entry_cell), data.entry_weight_gb)
    weighted_demand = weights * data.grid_total_gb[:, None]
    group_weights = np.stack([weights[:, item.cells].sum(axis=1) for item in choices], axis=1)
    sources = [data.hardware_source[item.hardware] for item in choices]
    fixed_saving = np.zeros((site_count, len(choices)))
    for index, item in enumerate(choices):
        off = data.nonwork_power_kw[item.hardware, item.sleep_code - 1]
        work_idle = data.hardware_intercept_kw[item.hardware]
        np.add.at(fixed_saving[:, index], sources[index], off - work_idle)

    boundaries = [0, *(minute for minute in range(1, target)
                       if (not np.array_equal(frames[minute]['states'], frames[minute - 1]['states'])
                           or not np.array_equal(frames[minute]['remaining'] > BATTERY_EPSILON_KWH,
                                                 frames[minute - 1]['remaining'] > BATTERY_EPSILON_KWH))),
                  target]
    saved_kwh = np.zeros((site_count, len(choices)))
    for begin, end in reversed(list(zip(boundaries[:-1], boundaries[1:]))):
        if perf_counter() >= deadline:
            return
        frame = frames[begin]
        alive = frame['remaining'] > BATTERY_EPSILON_KWH
        available = np.asarray([index for index, item in enumerate(choices)
                                if begin < item.wake_minute and alive[sources[index]].all()], dtype=int)
        if not available.size:
            continue
        active = np.flatnonzero(frame['active'])
        old_total = weights[:, active].sum(axis=1)
        new_total = old_total[:, None] + group_weights[:, available]
        old_inverse = np.divide(1., old_total, out=np.zeros_like(old_total), where=old_total > 0.)
        new_inverse = np.divide(1., new_total, out=np.zeros_like(new_total), where=new_total > 0.)
        traffic_reduction = weighted_demand[:, active].T @ (old_inverse[:, None] - new_inverse)
        original_profile = evaluator.flow.profile(frame['active'])
        old_prb = original_profile.raw_prb_percent[active, None]
        new_prb = old_prb - data.prb_slope_percent_per_gb[active, None] * traffic_reduction
        old_receiver_saving = (np.clip(old_prb, 0., 100.) - np.clip(new_prb, 0., 100.))
        old_receiver_saving *= data.cell_power_slope_kw[active, None] / 100.
        gain = contribution_to_site[:, active] @ old_receiver_saving + fixed_saving[:, available]

        new_cells_by_group = [choices[index].cells for index in available]
        new_cells = np.concatenate(new_cells_by_group)
        columns = np.repeat(np.arange(available.size), [part.size for part in new_cells_by_group])
        new_traffic = np.einsum('gc,gc->c', weighted_demand[:, new_cells], new_inverse[:, columns])
        new_prb = data.prb_intercept_percent[new_cells] + data.prb_slope_percent_per_gb[new_cells] * new_traffic
        new_receiver_draw = data.cell_power_slope_kw[new_cells] * np.clip(new_prb, 0., 100.) / 100.
        np.add.at(gain, (cell_sources[new_cells], columns), -new_receiver_draw)
        saved_kwh[:, available] += gain * (end - begin) / 60.
        useful = available[np.any(saved_kwh[np.ix_(critical, available)] > 1e-5, axis=0)]
        for index in useful:
            item = choices[index]
            wake = (begin, (WORK,) * len(item.policy.hardware))
            commands = (item.policy.boundaries[0], wake) if begin else (wake,)
            yield ReserveStart(item.group, begin, replace(item.policy, boundaries=commands),
                               saved_kwh[:, index].copy())


def _select_offers(offers, critical, per_source):
    chosen = {}
    for source in critical:
        added = 0
        group_counts = {}
        for offer in sorted(offers, key=lambda item: -item.estimated_gain_kwh[source]):
            if offer.estimated_gain_kwh[source] <= 0. or added == per_source:
                break
            if group_counts.get(offer.group, 0) >= 2:
                continue
            chosen[offer.group, offer.minute] = offer
            group_counts[offer.group] = group_counts.get(offer.group, 0) + 1
            added += 1
    return list(chosen.values())


def repair_fast_transfer(evaluator, schedule, *, seconds: float = .32, max_edits: int = 3,
                         per_source: int = 2, beam_width: int = 3) -> SearchResult:
    """为临近终点耗尽的每个站点保留少量提前接替的候选。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if any(type(value) is not int or value < 1 for value in (max_edits, per_source, beam_width)):
        raise ValueError('Offer, edit and beam limits must be positive integers')
    # 栅格与小区组合过大时改用备用搜索，避免分配稠密矩阵。
    if evaluator.arrays.grid_count * evaluator.arrays.cell_count > 2_000_000:
        return repair_reserve_transfer(evaluator, schedule, seconds=seconds, max_edits=max_edits)
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    selected = schedule
    best_edits = ()
    evaluated = 0
    counts = dict(forecast_offers=0, retained_offers=0)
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
        starts = _select_offers(offers, critical, per_source)
        counts.update(forecast_offers=len(offers), retained_offers=len(starts))
        seen = set()

        def rank(result):
            relevant = result.remaining_energy_kwh[critical]
            return (result.last_feasible_minute, np.count_nonzero(relevant > BATTERY_EPSILON_KWH),
                    round(float(relevant.sum()), 10))

        def replay(edits):
            nonlocal best, selected, best_edits, evaluated
            signature = tuple(sorted((offer.group, offer.minute) for offer in edits))
            if signature in seen or perf_counter() >= deadline:
                return None
            seen.add(signature)
            proposed = list(policies)
            for offer in edits:
                proposed[offer.group] = offer.policy
            proposal = combine_group_policies(tuple(proposed))
            result = evaluator.evaluate(proposal)
            evaluated += 1
            score = rank(result)
            if score > rank(best):
                best, selected, best_edits = result, proposal, edits
            return score, edits

        beam = [row for offer in starts if (row := replay((offer,))) is not None]
        for _ in range(max_edits - 1):
            if not beam or perf_counter() >= deadline:
                break
            expanded = []
            for _, edits in sorted(beam, key=lambda row: row[0], reverse=True)[:beam_width]:
                used = {offer.group for offer in edits}
                for offer in starts:
                    if perf_counter() >= deadline:
                        break
                    if offer.group not in used and (row := replay((*edits, offer))) is not None:
                        expanded.append(row)
            beam = expanded
    counts.update(candidate_evaluations=evaluated, elapsed_seconds=perf_counter() - started,
                  best_feasible_minutes=best.last_feasible_minute,
                  edits=[dict(group=offer.policy.name, work_from_minute=offer.minute,
                              estimated_gain_kwh={
                                  evaluator.source_names[index]: float(offer.estimated_gain_kwh[index])
                                  for index in critical if abs(offer.estimated_gain_kwh[index]) > 1e-5})
                         for offer in best_edits],
                  retained_energy_kwh={evaluator.source_names[index]: float(best.remaining_energy_kwh[index])
                                       for index in critical})
    return SearchResult(selected, initial, best, counts)
