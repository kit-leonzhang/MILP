"""先筛选合法的阶段配置路径，再求各阶段的整数驻留时长。"""
from __future__ import annotations

from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule
from .cold_milp import ModelRows
from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import Phase, _groups, _phases, _solve
from .profile_pricing import _energy_prices
from .profile_quick import _checkpoints, _flexible_source_cases, _small_bank, _support_groups
from .search import SearchResult
from .validation import STATE_NAMES


def _packed_flags(flags):
    """把每台设备的布尔标记压到一位，最后不足 64 位时补零。"""
    pad = (-flags.shape[1]) % 64
    values = np.packbits(np.pad(flags, ((0, 0), (0, pad))), axis=1)
    return values.view(np.uint64)


def _transition_masks(phases):
    """预计算相邻两阶段所有配置之间允许的状态转换。"""
    states = tuple(np.stack([row.states for row in phase.profiles]) for phase in phases)
    asleep = tuple(_packed_flags((value > 0) & (value < 4)) for value in states)
    carrier = tuple(_packed_flags(value == 4) for value in states)
    low_bit = tuple(_packed_flags((value & 1) != 0) for value in states)
    high_bit = tuple(_packed_flags((value & 2) != 0) for value in states)
    masks = []
    for index, (before, after) in enumerate(zip(asleep, asleep[1:])):
        before, after = before[:, None, :], after[None, :, :]
        low_changes = low_bit[index][:, None, :] ^ low_bit[index + 1][None, :, :]
        high_changes = high_bit[index][:, None, :] ^ high_bit[index + 1][None, :, :]
        # 组休眠与载波关断不能直接互换。连续处于组休眠时，休眠级别保持一致。
        sleep_to_carrier = before & carrier[index + 1][None, :, :]
        carrier_to_sleep = carrier[index][:, None, :] & after
        sleep_mode_changed = before & after & (low_changes | high_changes)
        blocked = sleep_to_carrier | carrier_to_sleep | sleep_mode_changed
        allowed = ~blocked.any(axis=2)
        left_phase, right_phase = phases[index:index + 2]
        if any(profile.powered is not None for profile in (*left_phase.profiles, *right_phase.profiles)):
            past = np.stack([left_phase.powered if row.powered is None else row.powered
                             for row in left_phase.profiles])
            later = np.stack([right_phase.powered if row.powered is None else row.powered
                              for row in right_phase.profiles])
            allowed &= ~(later[None, :, :] & ~past[:, None, :]).any(axis=2)
        masks.append((allowed, before & ~after, after & ~before))
    return tuple(masks), asleep[0]


def _edges(masks, deep_at_start):
    """根据起始配置是否休眠，限制组休眠窗口只能在首段或末段。"""
    edges = []
    for allowed, leaving, entering in masks:
        leaves_a_new_sleep = (leaving & ~deep_at_start).any(axis=2)
        reenters_an_initial_sleep = (entering & deep_at_start).any(axis=2)
        edges.append(allowed & ~leaves_a_new_sleep & ~reenters_an_initial_sleep)
    return tuple(edges)


def _cheapest_path(costs, links, first):
    """按阶段动态规划，找到指定起始配置通往末段的最低成本路径。"""
    path_cost = np.full(len(costs[0]), np.inf)
    path_cost[first] = costs[0][first]
    previous_choices = []
    for phase_cost, allowed in zip(costs[1:], links):
        # 行是上一阶段的配置，列是当前配置。非法连边的成本设为无穷。
        reachable_costs = np.where(allowed, path_cost[:, None], np.inf)
        cheapest_predecessor = reachable_costs.argmin(axis=0)
        path_cost = reachable_costs[cheapest_predecessor, np.arange(len(phase_cost))] + phase_cost
        previous_choices.append(cheapest_predecessor)
    last = int(path_cost.argmin())
    if not np.isfinite(path_cost[last]):
        return None
    path = [last]
    for predecessors in reversed(previous_choices):
        path.append(int(predecessors[path[-1]]))
    return tuple(reversed(path))


def _duration_margin(highspy, evaluator, phases, chosen, target, time_cap, *, strict,
                     signed_prices=False):
    """固定各阶段设备状态，以线性规划估算其最小归一化电量缺口。"""
    energy = np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)
    rates = np.stack([phase.profiles[column].rates for phase, column in zip(phases, chosen)])
    rates = rates / (60. * energy)
    live = np.stack([phase.powered for phase in phases])
    minutes = np.arange(len(phases), dtype=np.int32)
    slack = len(minutes)
    rows = ModelRows()
    rows.add(minutes, np.ones(slack), lower=target + 1., upper=target + 1.)
    resources = []
    for source in range(len(energy)):
        times = np.flatnonzero(live[:, source])
        if not times.size:
            continue
        last = int(times[-1])
        draw = rates[:last + 1, source]
        rows.add([*minutes[:last + 1], slack], [*draw, -1.], upper=1. + draw[-1] - 1e-9)
        upper_row = len(rows.starts) - 1
        lower_row = None
        if strict and last < slack - 1:
            rows.add([*minutes[:last + 1], slack], [*draw, 1.], lower=1.)
            lower_row = len(rows.starts) - 1
        resources.append((upper_row, lower_row, source, last))

    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    solver.setOptionValue('time_limit', max(0., time_cap - perf_counter()))
    solver.addVars(slack + 1, np.r_[np.ones(slack), -1.],
                   np.r_[[phase.duration_limit for phase in phases], np.inf])
    solver.changeColCost(slack, 1.)
    rows.write(solver)
    solver.run()
    solution = solver.getSolution()
    if not solution.value_valid:
        return None
    values = np.asarray(solution.col_value)
    prices = np.full(rates.shape if signed_prices else len(energy), 1e-4)
    if solution.dual_valid:
        dual = np.asarray(solution.row_dual)
        for upper_row, lower_row, source, last in resources:
            reserve_value = max(0., -dual[upper_row])
            if signed_prices:
                depletion_value = 0. if lower_row is None else max(0., dual[lower_row])
                prices[:last + 1, source] += reserve_value - depletion_value
                prices[last, source] -= reserve_value / values[last]
            else:
                prices[source] += reserve_value
    return float(values[slack]), values[:slack], prices / energy


def _round_path_durations(highspy, evaluator, phases, trajectory, center, target, deadline,
                          *, strict, stop_at_first):
    """固定配置路径，用整数模型把连续时长解转换为整分钟指令。"""
    n = len(phases)
    cols = np.arange(n, dtype=np.int32)
    rates = np.stack([profile.rates for profile in trajectory]) / 60.
    powered = np.stack([phase.powered for phase in phases])
    limits = np.asarray([phase.duration_limit for phase in phases], dtype=float)
    energy = evaluator.arrays.initial_energy_kwh
    rows = ModelRows()
    rows.add(cols, np.ones(n), lower=target + 1,
             upper=target + 1 if stop_at_first else evaluator.horizon_minutes + 1)
    for source in range(len(energy)):
        visits = np.flatnonzero(powered[:, source])
        if not visits.size:
            continue
        last = visits[-1]
        draw = rates[:last + 1, source]
        rows.add(cols[:last + 1], draw, upper=energy[source] + draw[-1] - BATTERY_EPSILON_KWH)
        if strict and last + 1 < n:
            rows.add(cols[:last + 1], draw, lower=energy[source] - BATTERY_EPSILON_KWH)

    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    if stop_at_first:
        solver.setOptionValue('mip_max_improving_sols', 1)
    solver.addVars(n, np.ones(n), limits)
    solver.changeColsIntegrality(n, cols, np.ones(n, dtype=np.uint8))
    solver.changeColsCost(n, cols, -np.ones(n))
    rows.write(solver)
    saved = None
    matches = []
    # 从连续解附近开始求解，到最后一轮才移除对连续解距离的限制。
    for radius in (0, 1, 3, None):
        tick = perf_counter()
        if tick >= deadline:
            break
        remaining = deadline - tick
        if radius is None:
            low = np.ones(n)
            high = limits
            cap = remaining
        else:
            low = np.maximum(1., np.floor(center + 1e-8) - radius)
            high = np.minimum(limits, np.ceil(center - 1e-8) + radius)
            cap = min(.09, .45 * remaining)
        if cap <= 0.:
            break
        solver.changeColsBounds(n, cols, low, high)
        solver.setOptionValue('time_limit', cap)
        solver.run()
        solution = solver.getSolution()
        status = solver.modelStatusToString(solver.getModelStatus())
        trial = dict(radius=radius, status=status, solve_seconds=perf_counter() - tick)
        matches.append(trial)
        if not solution.value_valid:
            continue
        durations = np.rint(solution.col_value).astype(int)
        if saved is None or durations.sum() > saved.sum():
            saved = durations
        if stop_at_first:
            break

    info = dict(phase_count=n, profile_count=n, assumed_death_lower_bound=strict,
                rounded_duration_trials=matches)
    if saved is None:
        return None, info
    commands = {}
    previous = None
    minute = 0
    for profile, dwell in zip(trajectory, saved):
        states = profile.states
        if previous is None or not np.array_equal(states, previous):
            commands[minute] = {name: STATE_NAMES[mode] for name, mode in zip(evaluator.hardware_names, states)
                                if mode}
        minute += int(dwell)
        previous = states
    info.update(proposed_last_minute=minute - 1, command_events=len(commands), durations=saved.tolist())
    return Schedule(commands), info


def _screen_paths(highspy, evaluator, phases, target, deadline, *, strict, max_paths=160,
                  use_dual=True, stop_at_first=True, round_durations=False, integer_seconds=None,
                  signed_prices=False, continue_gains=0, record_relaxation_candidate=False):
    """对不同能量价格生成配置路径，只把通过连续筛选的路径送去整数求解。"""
    started = perf_counter()
    masks, orientation = _transition_masks(phases)
    initial = _energy_prices(highspy, evaluator, phases, target, deadline)
    if initial is None:
        return None, dict(status='no_continuous_prices')
    dual, dwell, shortage = initial
    normalized = 1. / np.maximum(evaluator.arrays.initial_energy_kwh, 1e-8)
    if not use_dual:
        dual = normalized / len(normalized)
    durations = np.asarray([max(1., row.sum()) for row in dwell])
    group_cost = tuple(np.stack([p.rates for p in phase.profiles]) for phase in phases)
    anchors = sorted(range(len(phases[0].profiles)), key=lambda p: float(group_cost[0][p] @ dual))
    roots = tuple(dict.fromkeys([0, *anchors[:8], int(np.argmax(dwell[0]))]))
    links = {anchor: _edges(masks, orientation[anchor]) for anchor in roots}
    visits = [np.zeros(len(cost)) for cost in group_cost]
    price_bank = [dual, normalized / len(normalized)]
    best_energy_slack = float('inf')
    paths = set()
    attempts = []
    verified_endpoints = []
    rng = np.random.default_rng(0)
    best = None
    variable_power = any(row.powered is not None for phase in phases for row in phase.profiles)
    record = dict(strict_outages=strict, relaxation_slack=shortage, integer_attempts=attempts,
                  verified_endpoints=verified_endpoints)
    for ordinal in range(max_paths):
        if perf_counter() >= deadline:
            break
        root = roots[ordinal % len(roots)]
        prices = price_bank[(ordinal // len(roots)) % len(price_bank)]
        if ordinal >= 2 * len(roots):
            prices = prices * rng.uniform(.6, 1.6, len(evaluator.source_names))
        costs = []
        for phase, (time, rates, repeats) in enumerate(zip(durations, group_cost, visits)):
            phase_price = prices if prices.ndim == 1 else prices[phase]
            draws = (rates @ phase_price) * time / 60.
            spread = max(1e-5, float(np.ptp(draws)))
            # 对重复使用的配置加少量成本，以便枚举更多不同路径。
            costs.append(draws + .025 * spread * repeats)
        path = _cheapest_path(costs, links[root], root)
        if path is None:
            continue
        for chosen, repeats in zip(path, visits):
            repeats[chosen] += 1
        if path in paths:
            continue
        paths.add(path)
        selected = _selected_path(phases, path) if variable_power else None
        timing_path = (0,) * len(phases) if variable_power else path
        margin = _duration_margin(highspy, evaluator, selected or phases, timing_path, target, deadline,
                                  strict=strict, signed_prices=signed_prices)
        if margin is None:
            continue
        slack, adjusted, tight_prices = margin
        if slack < best_energy_slack - 1e-8:
            best_energy_slack = slack
            if record_relaxation_candidate:
                record['relaxation_candidate'] = path, margin
            durations = .65 * durations + .35 * adjusted
            if use_dual:
                price_bank.append(.5 * dual + .5 * tight_prices)
        if slack > 1e-8:
            continue
        integer_stop = deadline
        if integer_seconds is not None:
            integer_stop = min(deadline, perf_counter() + integer_seconds)
        if selected is None:
            selected = _selected_path(phases, path)
        if round_durations:
            trajectory = tuple(phase.profiles[0] for phase in selected)
            schedule, info = _round_path_durations(highspy, evaluator, selected, trajectory, adjusted,
                                                   target, integer_stop, strict=strict,
                                                   stop_at_first=stop_at_first)
        else:
            schedule, info = _solve(highspy, evaluator, selected, target, integer_stop,
                                    relax_depletion_boundary=not strict, stop_at_first=stop_at_first)
        attempts.append(info)
        if schedule is not None:
            try:
                exact = evaluator.evaluate(schedule)
            except ValueError as error:
                info['replay_error'] = str(error)
                continue
            info['replay_minute'] = exact.last_feasible_minute
            if exact.last_feasible_minute >= target:
                best = schedule, exact
                verified_endpoints.append(dict(minute=exact.last_feasible_minute,
                                               elapsed_seconds=perf_counter() - started))
                if len(verified_endpoints) > continue_gains or exact.first_failure_minute is None:
                    break
                target = exact.last_feasible_minute + 1
                best_energy_slack = float('inf')
    record.update(paths_examined=len(paths),
                  best_continuous_slack=best_energy_slack if math.isfinite(best_energy_slack) else None)
    return best, record


def _selected_path(phases, path):
    selected = []
    for phase, column in zip(phases, path):
        profile = phase.profiles[column]
        powered = phase.powered if profile.powered is None else profile.powered
        selected.append(replace(phase, powered=powered, profiles=(profile,)))
    return tuple(selected)


def _local_phases(evaluator, frames, retained, width, deadline):
    groups = _groups(evaluator, frames)
    local = _support_groups(evaluator, groups, retained)
    terminal = len(frames) - 1
    checkpoints = tuple(_checkpoints(frames))
    phases = []
    for start, end in zip(checkpoints, (*checkpoints[1:], terminal + 1)):
        if perf_counter() >= deadline:
            return ()
        powered = frames[start]['remaining'] > BATTERY_EPSILON_KWH
        powered[list(retained)] = True
        profiles = _small_bank(evaluator, frames[start], powered, groups, local, retained,
                               width, deadline)
        if not profiles:
            return ()
        phases.append(Phase(start, end - start + max(8, terminal // 10), powered, profiles))
    return tuple(phases)


def repair_profile_paths(evaluator, schedule, *, seconds=4., width=45, max_cases=3,
                         advance=1, use_dual=True, stop_at_first=True, local_bank=False,
                         bulk=False, bank_workers=1, round_durations=False, integer_seconds=None,
                         signed_prices=False, strict_first=True, continue_gains=0):
    """用能量价格筛选可行配置路径，再用回放确认整分钟时长的改进。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if integer_seconds is not None and (not math.isfinite(integer_seconds) or integer_seconds <= 0.):
        raise ValueError('Integer path time limit must be positive and finite')
    if type(continue_gains) is not int or continue_gains < 0:
        raise ValueError('Path improvement count must be nonnegative')
    if any(type(value) is not int or value < 1 for value in (width, max_cases, advance, bank_workers)) or width < 2:
        raise ValueError('Expected width >=2 and positive case and advance counts')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[], advance=advance, dual_ranking=use_dual,
                 local_bank=local_bank, bulk=bulk, bank_workers=bank_workers,
                 round_durations=round_durations, integer_seconds=integer_seconds,
                 signed_prices=signed_prices, strict_first=strict_first, continue_gains=continue_gains)
    if seconds <= 0. or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    cases = _flexible_source_cases(evaluator, frames, started + .10 * seconds)[:max_cases]
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) / max(1, len(cases) - index)
        bank_stop = now + .58 * (stop - now)
        if local_bank:
            bank_stop = min(bank_stop, now + min(.20, .37 * (stop - now)))
            phases = _local_phases(evaluator, frames, retained, width, bank_stop)
        else:
            phases = _phases(evaluator, frames, retained, width, bank_stop, False,
                             bulk=bulk and hasattr(evaluator.flow, 'snapshot_batch'),
                             bank_workers=bank_workers)
        entry = dict(sources=[evaluator.source_names[source] for source in retained],
                     bank_build_seconds=perf_counter() - now, trials=[])
        stats['attempts'].append(entry)
        if not phases:
            continue
        order = (True, False) if strict_first else (False, True)
        for index, strict in enumerate(order):
            now = perf_counter()
            if now >= stop:
                break
            first_share = .55 if strict_first else .76
            limit = now + (first_share if index == 0 else 1.) * (stop - now)
            target = min(evaluator.horizon_minutes, best.last_feasible_minute + advance)
            outcome, info = _screen_paths(highspy, evaluator, phases, target, limit, strict=strict,
                                          use_dual=use_dual, stop_at_first=stop_at_first,
                                          round_durations=round_durations, integer_seconds=integer_seconds,
                                          signed_prices=signed_prices, continue_gains=continue_gains)
            entry['trials'].append(info)
            if outcome is not None:
                plan, best = outcome
                stats['improvements'].append(dict(sources=entry['sources'],
                                                  last_feasible_minute=best.last_feasible_minute))
                break
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
