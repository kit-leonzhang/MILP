"""用局部回放得到的敏感度生成合法的 RRU 动作组合。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import WORK

from .cold_milp import ModelRows
from .evaluation import BATTERY_EPSILON_KWH
from .joint_repair import _carrier_pulse, _overlay, _policy_state
from .profile_quick import _checkpoints, _flexible_source_cases
from .search import GroupPolicy, SearchResult, combine_group_policies, split_group_policies
from .validation import STATE_CODES, STATE_NAMES


@dataclass(frozen=True)
class PolicyEffect:
    group: int
    policy: GroupPolicy
    draw_by_source_kwh: np.ndarray
    prb_change: np.ndarray
    active_change: np.ndarray


def _candidate_groups(evaluator, policies, positions, protected, frames):
    data = evaluator.arrays
    cell_source = data.hardware_source[data.cell_hardware]
    target_entries = np.isin(cell_source[data.entry_cell], protected)
    related_grid = np.bincount(data.entry_grid, weights=data.entry_weight_gb * target_entries,
                               minlength=data.grid_count)
    support = np.bincount(data.cell_hardware[data.entry_cell],
                          weights=data.entry_weight_gb * related_grid[data.entry_grid],
                          minlength=data.hardware_count)
    energy = frames[max(0, len(frames) - 2)]['remaining']
    direct, helpers = [], []
    for index, policy in enumerate(policies):
        members = np.fromiter((positions[name] for name in policy.hardware), dtype=int)
        flags = [evaluator.scenario.hardware_specs[name].energy_modes for name in policy.hardware]
        modes = tuple(mode for mode in range(1, 5) if all(row[mode - 1] for row in flags))
        if not modes:
            continue
        sites = data.hardware_source[members]
        candidate = index, policy, members, modes
        if np.isin(sites, protected).any():
            direct.append(candidate)
        else:
            score = float(np.sum(support[members] * np.sqrt(np.maximum(energy[sites], 1e-8))))
            helpers.append((-score, index, candidate))
    return [*direct, *(entry[2] for entry in sorted(helpers)[:10])]


def _edits(policy, modes, anchors, failure):
    initial = policy.boundaries[0][1]
    all_work = (WORK,) * len(initial)
    if all(state != WORK for state in initial) and len(policy.boundaries) <= 2:
        old = policy.boundaries[1][0] if len(policy.boundaries) == 2 else failure + 1
        if len(policy.boundaries) == 2 and policy.boundaries[1][1] != all_work:
            return
        for minute in anchors:
            if minute != old:
                boundaries = ((0, initial), (minute, all_work)) if minute else ((0, all_work),)
                yield replace(policy, boundaries=boundaries)
        return
    if len(policy.boundaries) != 1 or initial != all_work:
        return
    for mode in modes:
        state = STATE_NAMES[mode]
        for minute in anchors[1:]:
            if minute <= failure:
                yield _overlay(policy, policy.hardware, state, 0, minute)
            if minute >= failure // 2:
                yield _overlay(policy, policy.hardware, state, minute, None)
    if 4 in modes and len(policy.hardware) == 1:
        for begin, end in zip(anchors, anchors[1:]):
            pulse = _carrier_pulse(policy, policy.hardware[0], begin, end)
            if pulse is not None:
                yield pulse


def _trajectory(evaluator, frames, anchors, retained, target):
    states, powered, active, prb, power = [], [], [], [], []
    for start in anchors:
        frame = frames[min(start, len(frames) - 1)]
        live = frame['remaining'] > BATTERY_EPSILON_KWH
        live[list(retained)] = True
        radios = frame['states']
        snapshot = evaluator._power_snapshot(radios, live)
        states.append(radios)
        powered.append(live)
        active.append(snapshot.active_cells)
        prb.append(evaluator.flow.profile(snapshot.active_cells).raw_prb_percent)
        power.append(snapshot.rates_kw)
    interval = np.diff((*anchors, target + 1)).astype(float)
    return tuple(np.stack(values) for values in (states, powered, active, prb, power)), interval


def _effects(evaluator, frames, policies, positions, retained, anchors, base, spans, deadline):
    states, powered, active, prb, rates = base
    opportunities = _candidate_groups(evaluator, policies, positions, retained, frames)
    shortage = np.maximum(0., prb - evaluator.scenario.prb_capacity_percent) * active
    normalizers = np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)
    effects = []
    for index, policy, members, modes in opportunities:
        candidates = []
        for edited in dict.fromkeys(_edits(policy, modes, anchors, len(frames) - 1)):
            if perf_counter() >= deadline:
                break
            if edited == policy:
                continue
            delta_load = np.zeros_like(prb)
            delta_work = np.zeros(active.shape, dtype=np.int8)
            delta_energy = np.zeros(len(evaluator.source_names))
            for phase, minute in enumerate(anchors):
                codes = np.array([STATE_CODES[state] for state in _policy_state(edited, minute)], dtype=np.int8)
                if (codes == states[phase, members]).all():
                    continue
                command = states[phase].copy()
                command[members] = codes
                network = evaluator._power_snapshot(command, powered[phase])
                profile = evaluator.flow.profile(network.active_cells)
                delta_energy += (network.rates_kw - rates[phase]) * spans[phase] / 60.
                delta_load[phase] = profile.raw_prb_percent - prb[phase]
                delta_work[phase] = network.active_cells.astype(np.int8) - active[phase].astype(np.int8)
            changed_load = (prb + delta_load) * (active + delta_work)
            excess = np.maximum(0., changed_load - evaluator.scenario.prb_capacity_percent)
            relief = float((shortage - excess).sum())
            energy = float((delta_energy[list(retained)] / normalizers[list(retained)]).sum())
            effect = PolicyEffect(index, edited, delta_energy, delta_load, delta_work)
            candidates.append((energy, -relief, effect))
        # 每组分别保留节能和改善容量的候选，两种作用分开评估。
        selected = {}
        for ordering in ((0, 1), (1, 0)):
            for _, _, effect in sorted(candidates, key=lambda entry: (entry[ordering[0]], entry[ordering[1]]))[:3]:
                selected[effect.policy] = effect
        effects.extend(selected.values())
    return effects


def _linear_model(evaluator, base, spans, effects, retained, maximum_edits):
    n = len(effects)
    columns = np.arange(n, dtype=np.int32)
    active, prb, rates = base[2:]
    rows = ModelRows()
    rows.add(columns, np.ones(n), upper=maximum_edits, lower=1.)
    by_group = {}
    for index, effect in enumerate(effects):
        by_group.setdefault(effect.group, []).append(index)
    for same_group in by_group.values():
        rows.add(same_group, np.ones(len(same_group)), upper=1.)
    delta_energy = np.stack([effect.draw_by_source_kwh for effect in effects])
    baseline_energy = (rates * spans[:, None]).sum(axis=0) / 60.
    powered = base[1]
    for site in np.flatnonzero(powered[-1]):
        upper = evaluator.arrays.initial_energy_kwh[site] - baseline_energy[site] + rates[-1, site] / 60.
        # 终端集合之外的站点可能提前耗尽，其实际耗电和耗尽时刻由完整回放处理。
        rows.add(columns, delta_energy[:, site], upper=upper + 1e-8)

    cap = evaluator.scenario.prb_capacity_percent
    db = np.stack([effect.prb_change for effect in effects], axis=-1)
    da = np.stack([effect.active_change for effect in effects], axis=-1)
    biggest = np.partition(np.maximum(0., db), max(0, n - maximum_edits), axis=-1)
    upper_possible = prb + biggest[..., max(0, n - maximum_edits):].sum(axis=-1)
    conditional = (active | (da > 0).any(axis=-1)) & (upper_possible > cap)
    for phase, cell in zip(*np.nonzero(conditional)):
        switch_penalty = upper_possible[phase, cell] - cap + 1.
        coefficients = db[phase, cell] + switch_penalty * da[phase, cell]
        terms = np.flatnonzero(np.abs(coefficients) > 1e-10)
        rows.add(terms, coefficients[terms], upper=cap - prb[phase, cell]
                 + switch_penalty * (1 - active[phase, cell]))
    normalized_energy = delta_energy[:, list(retained)] / np.maximum(
        1e-8, evaluator.arrays.initial_energy_kwh[list(retained)])
    cost = 1. + .05 * normalized_energy.sum(axis=1)
    return rows, cost


def repair_linearized_policies(evaluator, schedule, *, seconds=7., max_cases=2,
                                maximum_edits=8) -> SearchResult:
    """根据局部敏感度选择联动调整，再回放完整调度。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if any(type(value) is not int or value < 1 for value in (max_cases, maximum_edits)):
        raise ValueError('Positive integer limits on cases and edits are required')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[])
    if not seconds or not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    cases = _flexible_source_cases(evaluator, frames, started + .10 * seconds)[:max_cases]
    policies = split_group_policies(schedule, evaluator.scenario)
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    anchors = tuple(_checkpoints(frames))
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= deadline:
            break
        limit = now + (deadline - now) / (len(cases) - index)
        target = best.last_feasible_minute + 1
        if target > evaluator.horizon_minutes:
            break
        base, spans = _trajectory(evaluator, frames, anchors, retained, target)
        effects = _effects(evaluator, frames, policies, positions, retained, anchors, base, spans,
                           now + .58 * (limit - now))
        audit = dict(sources=[evaluator.source_names[source] for source in retained],
                     changes=len(effects), build_seconds=perf_counter() - now, trials=[])
        stats['attempts'].append(audit)
        if not effects or perf_counter() >= limit:
            continue
        rows, costs = _linear_model(evaluator, base, spans, effects, retained, maximum_edits)
        solver = highspy.Highs()
        solver.setOptionValue('output_flag', False)
        solver.setOptionValue('threads', 1)
        solver.setOptionValue('mip_max_improving_sols', 1)
        count = len(effects)
        integers = np.arange(count, dtype=np.int32)
        solver.addVars(count, np.zeros(count), np.ones(count))
        solver.changeColsCost(count, integers, costs)
        solver.changeColsIntegrality(count, integers, np.ones(count, dtype=np.uint8))
        rows.write(solver)
        for _ in range(6):
            step = perf_counter()
            if step >= limit:
                break
            solver.setOptionValue('time_limit', limit - step)
            solver.run()
            solution = solver.getSolution()
            attempt = dict(status=solver.modelStatusToString(solver.getModelStatus()),
                           solve_seconds=perf_counter() - step)
            audit['trials'].append(attempt)
            if not solution.value_valid:
                break
            chosen = np.asarray(solution.col_value) > .5
            modified = list(policies)
            for edit_index in np.flatnonzero(chosen):
                effect = effects[edit_index]
                modified[effect.group] = effect.policy
            candidate = combine_group_policies(tuple(modified))
            try:
                replay = evaluator.evaluate(candidate)
            except ValueError as error:
                attempt['replay_error'] = str(error)
            else:
                attempt['replayed_minute'] = replay.last_feasible_minute
                if replay.last_feasible_minute > best.last_feasible_minute:
                    plan, best = candidate, replay
                    stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                      edited_groups=[effects[i].policy.name for i in
                                                                     np.flatnonzero(chosen)]))
            cut = ModelRows()
            cut.add(integers, np.where(chosen, 1., -1.), upper=np.count_nonzero(chosen) - 1.)
            cut.write(solver)
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
