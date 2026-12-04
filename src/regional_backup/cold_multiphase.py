"""冷启动时直接生成多个阶段的电源和 RRU 配置序列。"""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .cold_milp import ModelRows, StaticConfigurations
from .search import SearchResult
from .validation import STATE_NAMES


def _products(rows, value, flag, product, maximum):
    rows.add((product, flag), (1., -maximum), upper=0.)
    rows.add((product, value), (1., -1.), upper=0.)
    rows.add((product, value, flag), (1., -1., -maximum), lower=-maximum)


def _phase_constraints(evaluator, configurations, rows, commanded, active, powered, working,
                       covered, ratio):
    data = evaluator.arrays
    for group_index, group in enumerate(configurations.groups):
        radios = list(group.hardware)
        site_ids = np.unique(data.hardware_source[radios])
        x, a = commanded[group_index], active[group_index]
        rows.add([a, x], [1., -1.], upper=0.)
        live = powered[site_ids]
        rows.add([a, x, *live], [1., -1., *(-np.ones(len(live)))], lower=-len(live))
        for site in site_ids:
            rows.add([a, powered[site]], [1., -1.], upper=0.)
            rows.add([a, working[site]], [1., -1.], upper=0.)
        if data.hardware_cell_count[radios].min() < evaluator.scenario.min_active_cells_per_working_rru:
            rows.add([a], [1.], upper=0.)

    for source, flag in enumerate(working):
        owner = configurations.group_by_hardware[data.hardware_source == source]
        counts = np.bincount(owner, minlength=len(active))
        groups = np.flatnonzero(counts)
        rows.add([flag, *active[groups]],
                 [-float(evaluator.scenario.min_active_rrus_per_working_power), *counts[groups]], lower=0.)
        rows.add([flag, powered[source]], [1., -1.], upper=0.)
    rows.add(working, np.ones(len(working)), lower=evaluator.minimum_sources)
    rows.add(covered, np.ones(len(covered)), lower=evaluator.coverage_required)
    for grid, flag in enumerate(covered):
        possible = np.flatnonzero(configurations.cover[grid])
        rows.add([flag, *active[possible]], [1., *(-np.ones(len(possible)))], upper=0.)
        weights = configurations.weights[grid]
        has_weight = np.flatnonzero(weights)
        if ratio and has_weight.size and data.grid_total_gb[grid] > 0.:
            floor = ratio * weights.sum()
            rows.add([flag, *active[has_weight]], [-floor, *weights[has_weight]], lower=0.)


def _model(evaluator, configurations, count, minimum_time, maximum_time, ratio, load_factor):
    data = evaluator.arrays
    groups, sites, cells = len(configurations.groups), len(evaluator.source_names), data.grid_count
    position = 0

    def allocate(shape):
        nonlocal position
        length = math.prod(shape)
        result = np.arange(position, position + length, dtype=np.int32).reshape(shape)
        position += length
        return result

    duration = allocate((count,))
    commanded, active = allocate((count, groups)), allocate((count, groups))
    powered, working = allocate((count, sites)), allocate((count, sites))
    cover = allocate((count, cells))
    work_time, live_time = allocate((count, groups)), allocate((count, sites))
    lower, upper, objective = np.zeros(position), np.ones(position), np.zeros(position)
    lower[duration], upper[duration], objective[duration] = 1., maximum_time, -1.
    upper[work_time] = upper[live_time] = maximum_time
    lower[powered[0, data.initial_energy_kwh > 1e-9]] = 1.
    upper[powered[0, data.initial_energy_kwh <= 1e-9]] = 0.
    fixed = [index for index, group in enumerate(configurations.groups) if not group.off_state]
    lower[commanded[:, fixed]] = 1.
    rows = ModelRows()
    rows.add(duration, np.ones(count), lower=minimum_time, upper=maximum_time)
    for phase in range(count):
        _phase_constraints(evaluator, configurations, rows, commanded[phase], active[phase],
                           powered[phase], working[phase], cover[phase], ratio)
        for flag, elapsed in zip(active[phase], work_time[phase]):
            _products(rows, duration[phase], flag, elapsed, maximum_time)
        for flag, elapsed in zip(powered[phase], live_time[phase]):
            _products(rows, duration[phase], flag, elapsed, maximum_time)
        if phase:
            for old, new in zip(powered[phase - 1], powered[phase]):
                rows.add((old, new), (-1., 1.), upper=0.)
            for group, option in enumerate(configurations.groups):
                if 0 < option.off_state < 4:
                    indexes, inverse = np.unique([commanded[phase, group], commanded[0, group],
                                                  commanded[phase - 1, group]], return_inverse=True)
                    rows.add(indexes, np.bincount(inverse, weights=(1., 1., -1.)),
                             lower=0., upper=1.)

    reference = data.prb_intercept_percent
    estimates = np.linspace(1., load_factor, count)
    estimated_work_kw = []
    for factor in estimates:
        estimate = reference + factor * (configurations.full_prb - reference)
        extra = data.cell_power_slope_kw * np.clip(estimate, 0., 100.) / 100.
        estimated_work_kw.append(data.hardware_intercept_kw + np.bincount(
            data.cell_hardware, weights=extra, minlength=data.hardware_count))
    for source in range(sites):
        radios = np.flatnonzero(data.hardware_source == source)
        owners = configurations.group_by_hardware[radios]
        used = np.unique(owners)
        standby = data.static_power_kw[source] + configurations.off_kw[radios].sum()
        battery = data.initial_energy_kwh[source] * 60.
        accumulated_cols, accumulated_rates = [], []
        for phase, live_draw in enumerate(estimated_work_kw):
            work_draw = np.bincount(owners, weights=live_draw[radios] - configurations.off_kw[radios],
                                    minlength=groups)[used]
            maximum_rate = standby + np.maximum(0., work_draw).sum()
            accumulated_cols.extend([live_time[phase, source], *work_time[phase, used]])
            accumulated_rates.extend([standby, *work_draw])
            rows.add(accumulated_cols, accumulated_rates, upper=battery + maximum_rate)
            if phase + 1 < count:
                rows.add([*accumulated_cols, powered[phase + 1, source]],
                         [*accumulated_rates, battery], lower=battery)
            objective[live_time[phase, source]] += 1e-3 * standby / max(1., battery)
            objective[work_time[phase, used]] += 1e-3 * work_draw / max(1., battery)
    integer = np.r_[duration, commanded.ravel(), powered.ravel()]
    return rows, lower, upper, objective, integer, duration, commanded, active


def construct_multiphase(evaluator, *, seconds=20., phase_count=3, retained_ratio=.30,
                         load_factor=1.8):
    """先用近似电量和覆盖筛选配置，再通过完整回放验证候选。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(phase_count) is not int or not 2 <= phase_count <= 6:
        raise ValueError('Two to six coarse phases are supported')
    if not math.isfinite(retained_ratio) or not 0 <= retained_ratio <= 1:
        raise ValueError('Retained weight must be a fraction')
    if not math.isfinite(load_factor) or load_factor <= 0.:
        raise ValueError('Estimated load factor must be positive and finite')
    started = perf_counter()
    deadline = started + seconds
    plan = Schedule({0: {}})
    initial = best = evaluator.evaluate(plan)
    stats = dict(phases=phase_count, retained_weight=retained_ratio, proposals=[], capacity_cuts=0)
    if not seconds or initial.first_failure_minute is None or evaluator.horizon_minutes + 1 < phase_count:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})
    configurations = StaticConfigurations(evaluator)
    anchor = max(phase_count, initial.last_feasible_minute)
    low = min(evaluator.horizon_minutes + 1, max(phase_count, round(anchor * 1.40)))
    high = min(evaluator.horizon_minutes + 1, max(low, round(anchor * 2.10)))
    rows, lower, upper, cost, integer, duration, commanded, active = _model(
        evaluator, configurations, phase_count, low, high, retained_ratio, load_factor)
    if deadline - perf_counter() < .03:
        return SearchResult(plan, initial, best, {**stats, 'status': 'model_build_budget'})
    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    solver.setOptionValue('mip_max_improving_sols', 1)
    solver.addVars(len(cost), lower, upper)
    solver.changeColsCost(len(cost), np.arange(len(cost), dtype=np.int32), cost)
    solver.changeColsIntegrality(len(integer), integer, np.ones(len(integer), dtype=np.uint8))
    rows.write(solver)
    cell_group = configurations.group_by_hardware[evaluator.arrays.cell_hardware]
    cap = evaluator.scenario.prb_capacity_percent
    known_cuts = set()
    for _ in range(9):
        available = deadline - perf_counter()
        if available < .03:
            break
        solver.setOptionValue('time_limit', max(0., available - .015))
        solver.run()
        packed = solver.getSolution()
        stats['status'] = solver.modelStatusToString(solver.getModelStatus())
        if not packed.value_valid:
            break
        values = np.asarray(packed.col_value)
        minutes = np.rint(values[duration]).astype(int)
        events, elapsed = {}, 0
        for interval, states in zip(minutes, values[commanded]):
            events[elapsed] = {
                evaluator.hardware_names[radio]: STATE_NAMES[group.off_state]
                for work, group in zip(states, configurations.groups) if work < .5 and group.off_state
                for radio in group.hardware
            }
            elapsed += int(interval)
        candidate = Schedule(events)
        try:
            outcome = evaluator.evaluate(candidate)
        except ValueError as error:
            stats['proposals'].append(dict(predicted_end=elapsed - 1, replay_error=str(error)))
        else:
            stats['proposals'].append(dict(predicted_end=elapsed - 1, actual=outcome.last_feasible_minute,
                                           dwell_minutes=minutes.tolist()))
            if outcome.last_feasible_minute > best.last_feasible_minute:
                best, plan = outcome, candidate
        cuts = ModelRows()
        if cap is not None:
            for phase, columns in enumerate(active):
                on = values[columns] > .5
                receivers = on[cell_group]
                prb = evaluator.flow.profile(receivers).raw_prb_percent
                dormant = tuple(np.flatnonzero(~on))
                for group in np.unique(cell_group[receivers & (prb > cap + 1e-9)]):
                    token = phase, int(group), dormant
                    if token in known_cuts:
                        continue
                    known_cuts.add(token)
                    # 若过载设备在这一阶段继续工作，至少要再唤醒一个当前离线的组来分流。
                    cuts.add([columns[group], *columns[list(dormant)]],
                             [1., *(-np.ones(len(dormant)))], upper=0.)
        if not cuts.starts:
            break
        cuts.write(solver)
        stats['capacity_cuts'] += len(cuts.starts)
    stats['seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
