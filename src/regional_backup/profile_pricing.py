"""根据各站电量约束的紧张程度扩充分阶段配置库。"""
from __future__ import annotations

from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from .cold_milp import ModelRows
from .profile_dispatch import _groups, _pair_exchanges, _phases, _profile, _retention_sets, _solve
from .search import SearchResult


def _energy_prices(solver_module, evaluator, phases, target, deadline):
    """连续分配各段驻留时长，识别限制分配的站点电量约束。"""
    starts = np.cumsum([0, *(len(phase.profiles) for phase in phases)])
    total = int(starts[-1])
    capacities = np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)
    draws = np.stack([profile.rates for phase in phases for profile in phase.profiles]) / 60. / capacities
    rows = ModelRows()
    intervals = np.arange(total)
    rows.add(intervals, np.ones(total), lower=target + 1., upper=target + 1.)
    for index, phase in enumerate(phases):
        columns = np.arange(starts[index], starts[index + 1])
        rows.add(columns, np.ones(len(columns)), lower=1., upper=phase.duration_limit)
    resource_rows = len(rows.starts)
    for source in range(len(capacities)):
        # 整分钟检查点已扣除之前的耗电。这里放宽最后一分钟的校正，仅用于候选排序。
        allowance = 1. + draws[:, source].max(initial=0.)
        rows.add([*intervals, total], [*draws[:, source], -1.], upper=allowance)

    solver = solver_module.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    solver.addVars(total + 1, np.r_[np.zeros(total), -1.], np.full(total + 1, np.inf))
    solver.changeColsCost(total + 1, np.arange(total + 1, dtype=np.int32),
                          np.r_[1e-4 * draws.sum(axis=1), 1.])
    rows.write(solver)
    if perf_counter() >= deadline:
        return None
    solver.setOptionValue('time_limit', max(0., deadline - perf_counter()))
    solver.run()
    solution = solver.getSolution()
    if not solution.value_valid or not solution.dual_valid:
        return None
    dual = np.asarray(solution.row_dual)[resource_rows:]
    prices = np.maximum(0., -dual) / capacities
    prices += 1e-4 / capacities
    durations = np.asarray(solution.col_value)[:total]
    return prices, tuple(np.split(durations, starts[1:-1])), float(solution.col_value[total])


def _receiver_weights(evaluator, groups):
    data = evaluator.arrays
    owner = np.zeros(data.hardware_count, dtype=int)
    for index, group in enumerate(groups):
        owner[group.members] = index
    weights = np.zeros((data.grid_count, len(groups)))
    np.add.at(weights, (data.entry_grid, owner[data.cell_hardware[data.entry_cell]]), data.entry_weight_gb)
    return weights


def _expand_phase(evaluator, phase, groups, receiver_weights, prices, duration, deadline,
                  use_dual_prices):
    seen = {profile.states.tobytes() for profile in phase.profiles}
    additions = []
    data = evaluator.arrays
    weighted = prices * phase.powered
    required = np.flatnonzero(weighted >= .07 * weighted.max(initial=0.))
    ranking_prices = prices if use_dual_prices else 1. / np.maximum(data.initial_energy_kwh, 1e-8)

    def cost(profile):
        return float(profile.rates @ ranking_prices)

    def add(states):
        token = states.tobytes()
        if token in seen:
            return
        seen.add(token)
        candidate = _profile(evaluator, states, phase.powered)
        if candidate is not None:
            additions.append(candidate)

    cheap = min(range(len(phase.profiles)), key=lambda index: cost(phase.profiles[index]))
    used = int(np.argmax(duration))
    anchors = tuple(dict.fromkeys((used, cheap)))
    moves = [(group.members, mode) for group in groups
             if phase.powered[data.hardware_source[group.members]].any()
             for mode in (0, *group.off_modes)]
    for index in anchors:
        profile = phase.profiles[index]
        for members, mode in moves:
            if perf_counter() >= deadline:
                break
            if (profile.states[members] == mode).all():
                continue
            states = profile.states.copy()
            states[members] = mode
            add(states)
        if perf_counter() < deadline:
            _pair_exchanges(evaluator, profile, phase.powered, groups, required, receiver_weights, add, deadline)
    # 根据 LP 的价格保留候选，再为电量紧张的各站保留少量备选，避免漏掉合法接替动作。
    chosen = {candidate.states.tobytes(): candidate for candidate in sorted(additions, key=cost)[:8]}
    for source in required:
        for candidate in sorted(additions, key=lambda row: (row.rates[source], cost(row)))[:2]:
            chosen[candidate.states.tobytes()] = candidate
    return replace(phase, profiles=(*phase.profiles, *chosen.values()))


def _propagate_profiles(evaluator, phases, expanded, prices, deadline):
    """把有潜力的同组动作扩展到能够维持该状态的相邻阶段。"""
    results = [list(phase.profiles) for phase in expanded]
    seen = [{row.states.tobytes() for row in phase.profiles} for phase in expanded]
    for index, (original, enlarged) in enumerate(zip(phases, expanded)):
        if perf_counter() >= deadline:
            break
        reference = original.profiles[0].states
        added = enlarged.profiles[len(original.profiles):]
        for profile in sorted(added, key=lambda state: float(state.rates @ prices))[:3]:
            changed = np.flatnonzero(reference != profile.states)
            if not changed.size:
                continue
            for neighbor in range(max(0, index - 2), min(len(phases), index + 3)):
                if neighbor == index or perf_counter() >= deadline:
                    continue
                nearby = phases[neighbor]
                states = nearby.profiles[0].states.copy()
                states[changed] = profile.states[changed]
                token = states.tobytes()
                if token in seen[neighbor]:
                    continue
                seen[neighbor].add(token)
                candidate = _profile(evaluator, states, nearby.powered)
                if candidate is not None:
                    results[neighbor].append(candidate)
    return tuple(replace(phase, profiles=tuple(profiles)) for phase, profiles in zip(expanded, results))


def repair_priced_profiles(evaluator, schedule, *, seconds=90., bank_width=30, max_cases=5,
                           use_dual_prices=True, propagate=False, round_limit=2,
                           lookahead_fraction=0.) -> SearchResult:
    """用连续模型的资源价格构造候选，再重新优化整数调度。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if not math.isfinite(lookahead_fraction) or lookahead_fraction < 0.:
        raise ValueError('Lookahead fraction must be finite and nonnegative')
    if (any(type(value) is not int for value in (bank_width, max_cases, round_limit)) or
            bank_width < 2 or max_cases < 1 or round_limit < 1):
        raise ValueError('Expected bank width >=2 and positive case and round limits')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    best_schedule = schedule
    stats = dict(attempts=[], improvements=[], dual_price_ranking=use_dual_prices,
                 propagate_adjacent_phases=propagate, round_limit=round_limit,
                 price_lookahead_fraction=lookahead_fraction)
    if not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None or not seconds:
        return SearchResult(best_schedule, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(best_schedule, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    cases = _retention_sets(evaluator, frames, deadline)[:max_cases]
    groups = _groups(evaluator, frames)
    receiver_weights = _receiver_weights(evaluator, groups)
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= deadline:
            break
        case_deadline = now + (deadline - now) / (len(cases) - index)
        phases = _phases(evaluator, frames, retained, bank_width, now + .28 * (case_deadline - now), True)
        attempt = dict(sources=[evaluator.source_names[source] for source in retained], pricing=[])
        stats['attempts'].append(attempt)
        if not phases:
            attempt['status'] = 'no_phase_bank'
            continue
        for _ in range(round_limit):
            layer_start = perf_counter()
            if case_deadline - layer_start < .7:
                break
            next_minute = best.last_feasible_minute + 1
            price_at = min(evaluator.horizon_minutes, next_minute + round(next_minute * lookahead_fraction))
            pricing = _energy_prices(highspy, evaluator, phases, price_at,
                                     layer_start + min(1., .25 * (case_deadline - layer_start)))
            if pricing is None:
                break
            prices, durations, shortage = pricing
            expanded = []
            end_pricing = layer_start + .48 * (case_deadline - layer_start)
            for phase, duration in zip(phases, durations):
                expanded.append(_expand_phase(evaluator, phase, groups, receiver_weights, prices, duration,
                                              end_pricing, use_dual_prices))
            if propagate:
                expanded = _propagate_profiles(evaluator, phases, expanded, prices, end_pricing)
            additions = sum(len(new.profiles) - len(old.profiles) for new, old in zip(expanded, phases))
            phases = tuple(expanded)
            record = dict(continuous_max_deficit_ratio=shortage, price_target_minute=price_at,
                          exact_profiles_added=additions,
                          source_prices={name: float(price) for name, price in zip(evaluator.source_names, prices)
                                         if price >= .07 * prices.max()})
            attempt['pricing'].append(record)
            if not additions:
                break
            trial_stop = perf_counter() + .7 * max(0., case_deadline - perf_counter())
            proposed, solve = _solve(highspy, evaluator, phases, best.last_feasible_minute + 1, trial_stop,
                                     relax_depletion_boundary=True)
            record['integer_solve'] = solve
            if proposed is None:
                continue
            try:
                exact = evaluator.evaluate(proposed)
            except ValueError as error:
                record['replay_error'] = str(error)
                continue
            record['replay_minute'] = exact.last_feasible_minute
            if exact.last_feasible_minute > best.last_feasible_minute:
                best, best_schedule = exact, proposed
                stats['improvements'].append(dict(sources=attempt['sources'],
                                                  last_feasible_minute=best.last_feasible_minute))
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(best_schedule, initial, best, stats)
