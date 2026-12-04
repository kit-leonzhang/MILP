"""构造两组合法工作配置，联合求解切换分钟。"""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .cold_milp import ModelRows, StaticConfigurations
from .search import SearchResult
from .validation import STATE_NAMES


def _phase_rows(evaluator, configuration, ratio, work, sources, grids, rows):
    data = evaluator.arrays
    for index, group in enumerate(configuration.groups):
        rr = list(group.hardware)
        for source in np.unique(data.hardware_source[rr]):
            rows.add((work[index], sources[source]), (1., -1.), upper=0.,
                     lower=-np.inf if group.off_state else 0.)
        if data.hardware_cell_count[rr].min() < evaluator.scenario.min_active_cells_per_working_rru:
            rows.add([work[index]], [1.], upper=0.)
    for source, variable in enumerate(sources):
        owners = configuration.group_by_hardware[data.hardware_source == source]
        counts = np.bincount(owners, minlength=len(work))
        members = np.flatnonzero(counts)
        rows.add([variable, *work[members]],
                 [-float(evaluator.scenario.min_active_rrus_per_working_power), *counts[members]], lower=0.)
    rows.add(sources, np.ones(len(sources)), lower=evaluator.minimum_sources)
    rows.add(grids, np.ones(len(grids)), lower=evaluator.coverage_required)
    for grid, indicator in enumerate(grids):
        covering = np.flatnonzero(configuration.cover[grid])
        rows.add([indicator, *work[covering]], [1., *(-np.ones(covering.size))], upper=0.)
        weights = configuration.weights[grid]
        receivers = np.flatnonzero(weights > 0.)
        if ratio > 0. and receivers.size and data.grid_total_gb[grid] > 0.:
            floor = ratio * weights.sum()
            rows.add([indicator, *work[receivers]], [-floor, *weights[receivers]], lower=0.)


def _two_phase_model(evaluator, configuration, target, retained_weight, load_factor):
    """用近似流量推荐状态，精确建模时长与工作指示变量的乘积。"""
    data = evaluator.arrays
    size = len(configuration.groups)
    sites = len(evaluator.source_names)
    grids = data.grid_count
    work = np.arange(2 * size).reshape(2, size)
    on = (2 * size + np.arange(2 * sites)).reshape(2, sites)
    grid = (2 * (size + sites) + np.arange(2 * grids)).reshape(2, grids)
    handover = int(grid[-1, -1]) + 1
    work_minutes = (handover + 1 + np.arange(2 * size)).reshape(2, size)
    nvars = int(work_minutes[-1, -1]) + 1
    rows = ModelRows()
    for phase in (0, 1):
        _phase_rows(evaluator, configuration, retained_weight, work[phase], on[phase], grid[phase], rows)
        for binary, duration in zip(work[phase], work_minutes[phase]):
            rows.add((duration, binary), (1., -target), upper=0.)
            rows.add((duration, handover), (1., -1.), upper=0.)
            rows.add((duration, handover, binary), (1., -1., -target), lower=-target)

    base = data.prb_intercept_percent
    estimated_prb = base + load_factor * (configuration.full_prb - base)
    load_kw = data.cell_power_slope_kw * np.clip(estimated_prb, 0., 100.) / 100.
    active_kw = data.hardware_intercept_kw + np.bincount(data.cell_hardware, weights=load_kw,
                                                         minlength=data.hardware_count)
    objective = np.zeros(nvars)
    for site in range(sites):
        hardware = np.flatnonzero(data.hardware_source == site)
        owner = configuration.group_by_hardware[hardware]
        members = np.unique(owner)
        fixed = data.static_power_kw[site] + configuration.off_kw[hardware].sum()
        extra = np.bincount(owner, weights=active_kw[hardware] - configuration.off_kw[hardware],
                            minlength=size)[members]
        energy_minutes = 60. * data.initial_energy_kwh[site]
        big_m = max(0., target * (fixed + np.maximum(0., extra).sum()) - energy_minutes)
        rows.add([on[0, site], handover, *work_minutes[0, members]],
                 [big_m, fixed, *extra], upper=energy_minutes + big_m)
        rows.add([on[1, site], *work_minutes[0, members], *work[1, members], *work_minutes[1, members]],
                 [big_m, *extra, *(target * extra), *(-extra)],
                 upper=energy_minutes - target * fixed + big_m)
        objective[work_minutes[0, members]] += extra / max(1., energy_minutes)
        objective[work[1, members]] += target * extra / max(1., energy_minutes)
        objective[work_minutes[1, members]] -= extra / max(1., energy_minutes)
        objective[on[:, site]] = -.12

    lower, upper = np.zeros(nvars), np.ones(nvars)
    lower[handover], upper[handover] = 1., target - 1.
    upper[work_minutes.ravel()] = target
    integers = np.r_[work.ravel(), on.ravel(), handover].astype(np.int32)
    return rows, objective, lower, upper, integers, work, handover


def _decode(evaluator, configuration, selected):
    return {evaluator.hardware_names[index]: STATE_NAMES[group.off_state]
            for enabled, group in zip(selected, configuration.groups)
            if not enabled and group.off_state for index in group.hardware}


def construct_two_phase(evaluator, *, seconds=12., target_ratio=1.54, retained_weight=.27,
                        load_factor=1.55) -> SearchResult:
    """联合构造两阶段调度，返回精确回放后表现最佳的方案。"""
    if not math.isfinite(seconds) or seconds < 0. or not math.isfinite(target_ratio) or target_ratio <= 0.:
        raise ValueError('Nonnegative finite seconds and a positive target ratio are required')
    if not math.isfinite(retained_weight) or not 0. <= retained_weight <= 1. or not math.isfinite(load_factor) or load_factor < 0.:
        raise ValueError('A retained weight fraction and nonnegative load factor are required')
    started = perf_counter()
    deadline = started + seconds
    plan = Schedule({0: {}})
    initial = best = evaluator.evaluate(plan)
    stats = dict(candidate_evaluations=0, improvements=[])
    if not seconds or not initial.first_failure_minute or evaluator.horizon_minutes < 2:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    target = min(evaluator.horizon_minutes, max(2, round(target_ratio * initial.last_feasible_minute)))
    configuration = StaticConfigurations(evaluator)
    rows, objective, lower, upper, integers, work, handover = _two_phase_model(
        evaluator, configuration, target, retained_weight, load_factor)
    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    solver.setOptionValue('mip_max_improving_sols', 1)
    size = len(objective)
    solver.addVars(size, lower, upper)
    solver.changeColsCost(size, np.arange(size, dtype=np.int32), objective)
    solver.changeColsIntegrality(integers.size, integers, np.ones(integers.size, dtype=np.uint8))
    rows.write(solver)
    tick = perf_counter()
    if deadline - tick < .01:
        return SearchResult(plan, initial, best, {**stats, 'status': 'model_consumed_budget'})
    solver.setOptionValue('time_limit', .90 * (deadline - tick))
    solver.run()
    status = solver.modelStatusToString(solver.getModelStatus())
    stats.update(status=status, target_minute=target, model_seconds=tick - started,
                 solver_seconds=perf_counter() - tick)
    solution = solver.getSolution()
    if solution.value_valid:
        values = np.asarray(solution.col_value)
        switch = int(round(float(values[handover])))
        left, right = [_decode(evaluator, configuration, values[phase] > .5) for phase in work]
        # 从整数模型推荐的边界开始，按距离就近试探其他切换分钟，每个候选都精确回放。
        for minute in sorted(range(1, target), key=lambda boundary: (abs(boundary - switch), boundary)):
            if perf_counter() >= deadline:
                break
            candidate = Schedule({0: left, minute: right})
            exact = evaluator.evaluate(candidate)
            stats['candidate_evaluations'] += 1
            if exact.last_feasible_minute > best.last_feasible_minute:
                best, plan = exact, candidate
                stats['improvements'].append(dict(handover_minute=minute, last_feasible_minute=best.last_feasible_minute))
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
