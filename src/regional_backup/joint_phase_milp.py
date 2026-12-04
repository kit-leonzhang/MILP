"""在给定的掉电次序下，用局部 MILP 调整 RRU 配置和指令时刻。"""
from __future__ import annotations

from itertools import combinations, product
from time import perf_counter

import highspy
import numpy as np

from .cold_milp import ModelRows
from .policy_schedule import IndexedSchedule
from .profile_dispatch import _add_single_sleep_rows
from .verification import verify_continuous_depletion


def profile_bank(evaluator, frames, base, end_energy, width, cross_site, donors, paired_edits):
    """为两条控制指令之间的时间段建立配置候选库。

    每个候选都要通过段内各个掉电截面的覆盖和供电校验。
    候选按全段平均耗电和各关键站点的耗电排序。
    """
    data = evaluator.arrays
    validator = evaluator.boundary_validator
    capabilities = validator.capabilities
    initial_frame = frames[0][0]
    alive = initial_frame["alive"]
    groups = tuple(
        np.array([validator._index[name] for name in members])
        for members in evaluator.scenario.group_to_hardware.values()
    )
    active_groups = [g for g in groups if alive[data.hardware_source[g]].any()]
    start_options = []
    standby_options = []
    candidates = {base.tobytes(): base}

    def add_candidate(radios, state):
        edited = base.copy()
        edited[radios] = state
        candidates.setdefault(edited.tobytes(), edited)

    # 先试单组动作，再试一组唤醒、一组休眠的接替动作。
    for radios in active_groups:
        if np.any(base[radios] != 0):
            start_options.append(radios)
            add_candidate(radios, 0)
        if np.any(base[radios] == 0):
            if capabilities[radios, 4].all():
                standby_options.append((radios, 4))
                add_candidate(radios, 4)
            eligible = np.flatnonzero(capabilities[radios, 1:4].all(axis=0)) + 1
            if eligible.size:
                off_kw = data.nonwork_power_kw[np.ix_(radios, eligible - 1)].sum(axis=0)
                mode = int(eligible[off_kw.argmin()])
                standby_options.append((radios, mode))
                add_candidate(radios, mode)
    sources_by_start = {tuple(r): set(data.hardware_source[r]) for r in start_options}
    working = (base == 0) & alive[data.hardware_source]
    site_work_counts = np.bincount(data.hardware_source[working], minlength=len(alive))
    cross_site = cross_site and np.count_nonzero(site_work_counts) <= 8
    for activate, (suspend, mode) in product(start_options, standby_options):
        if np.array_equal(activate, suspend):
            continue
        start_sites = sources_by_start[tuple(activate)]
        suspend_sites = set(data.hardware_source[suspend])
        all_work_replaced = all(
            site_work_counts[site] == np.count_nonzero(working[suspend] & (data.hardware_source[suspend] == site))
            for site in suspend_sites
        )
        same_site = bool(start_sites.intersection(suspend_sites))
        replaces_site = cross_site and all_work_replaced and all(not site_work_counts[site] for site in start_sites)
        if not same_site and not replaces_site:
            continue
        edited = base.copy()
        edited[activate] = 0
        edited[suspend] = mode
        candidates.setdefault(edited.tobytes(), edited)

    # 也尝试借用其他可行调度的整段配置，或只借用一到两个站点的配置。
    minute = initial_frame["minute"]
    for donor in donors:
        for anchor in (max(0, minute - 15), minute, minute + 15):
            state = donor.state_at(anchor)
            modified_sources = np.unique(data.hardware_source[(base != state) & alive[data.hardware_source]])
            if not modified_sources.size:
                continue
            for count in (1, 2):
                for sites in combinations(modified_sources[:12], count):
                    selected = [group for group in active_groups
                                if np.any(np.isin(data.hardware_source[group], sites))]
                    radios = np.concatenate(selected)
                    add_candidate(radios, state[radios])
            candidates.setdefault(state.tobytes(), state)

    interval_minutes = np.array([right["minute"] - left["minute"] for left, right in frames])
    valid_states = []
    average_draws = []
    energy_per_minute = []

    def evaluate_candidate(candidate):
        snapshots = [evaluator._power_snapshot(candidate, frame["alive"]) for frame, _ in frames]
        if any(snapshot.failure_reason for snapshot in snapshots):
            return
        draw = np.stack([snapshot.rates_kw for snapshot in snapshots]) / 60.
        valid_states.append(candidate)
        energy_per_minute.append(draw)
        average_draws.append(interval_minutes @ draw / interval_minutes.sum())

    for candidate in candidates.values():
        evaluate_candidate(candidate)
    slack = np.maximum(end_energy, .02)
    prices = np.where(slack > .02, 1. / slack, 50.)
    critical = np.argsort(end_energy[alive])[:8]
    critical = np.flatnonzero(alive)[critical]

    def rank_candidates():
        draws = np.stack(average_draws)
        total = draws.sum(axis=1)
        metrics = [draws @ prices, total]
        metrics.extend(draws[:, site] + .02 * total for site in critical)
        return [np.argsort(metric, kind="stable") for metric in metrics]

    if paired_edits:
        # 从各项指标靠前的候选中挑两项。只有对同一 RRU 的修改一致时才合并。
        top_candidates = set()
        for order in rank_candidates():
            top_candidates.update(map(int, order[:4]))
        seen = set(candidates)
        for left, right in combinations(sorted(top_candidates), 2):
            left_state, right_state = valid_states[left], valid_states[right]
            left_changed = left_state != base
            right_changed = right_state != base
            if np.any(left_changed & right_changed & (left_state != right_state)):
                continue
            combined = np.where(right_changed, right_state, left_state)
            key = combined.tobytes()
            if key not in seen:
                seen.add(key)
                evaluate_candidate(combined)
    selected = {0: None}
    # 各项指标轮流选一条，避免候选库被单一评分占满。
    for rank in zip(*rank_candidates()):
        for index in rank:
            selected.setdefault(int(index), None)
            if len(selected) >= width:
                break
        if len(selected) >= width:
            break
    return [valid_states[i] for i in selected], np.stack([energy_per_minute[i] for i in selected])


def optimize_phase_profiles(evaluator, schedule, *, seconds, width, radius, minimum,
                            split_interval, cross_site, relax_outages, fix_prefix,
                            donors, paired_edits, latest_minute=816.):
    """在已观测的掉电次序下联合选择配置和指令时刻。

    求解器报告的上界只适用于本次配置候选和掉电次序。
    只有连续回放确认服务时长增加，才用新调度替换输入方案。
    """
    trace = []
    current = verify_continuous_depletion(evaluator, schedule, on_event=trace.append)
    commands = evaluator.boundary_validator.normalize(schedule)
    if split_interval:
        # 在足够长的区间中插入一条保持现状的指令，给配置搜索增加一个切换点。
        expanded = []
        for left, right in zip(trace, trace[1:]):
            expanded.append(left)
            begin, end = left["minute"], right["minute"]
            if not (end - begin >= split_interval and end > fix_prefix):
                continue
            middle = max(round((begin + end) / 2.), int(fix_prefix))
            if begin < middle < end:
                expanded.append({**left, "minute": float(middle)})
                commands[middle] = left["states"]
        trace = [*expanded, trace[-1]]
    # 按控制指令分块。每块内部可以包含多个掉电区间。
    times = np.array([event["minute"] for event in trace])
    controls = [i for i, time in enumerate(times[:-1]) if time in commands]
    block_ends = [*controls[1:], len(trace) - 1]
    block_profiles = []
    last_energy = trace[-1]["energy"]
    for first, last in zip(controls, block_ends):
        frames = list(zip(trace[first:last], trace[first + 1:last + 1]))
        if times[first] < fix_prefix:
            rates = np.stack([left["snapshot"].rates_kw for left, _ in frames]) / 60.
            block_profiles.append(([trace[first]["states"]], rates[None, :, :]))
        else:
            block_profiles.append(profile_bank(evaluator, frames, trace[first]["states"], last_energy,
                                               width, cross_site, donors, paired_edits))

    rows = ModelRows()
    count = len(trace)
    earliest_times = np.maximum(0., times - radius)
    latest_times = np.minimum(latest_minute, times + radius)
    fixed = times < fix_prefix
    earliest_times[fixed] = latest_times[fixed] = times[fixed]
    latest_times[0] = 0.
    earliest_times[-1] = max(minimum, float(times[-1]) - .001)
    # 先为每个配置分配一个二元选择变量，再分配事件时刻变量。
    # 只有对应控制指令的时刻需要取整数。
    time_offset = sum(len(states) for states, _ in block_profiles)
    integer_columns = [time_offset + i for i in controls]
    bounds_high = [1.] * time_offset + latest_times.tolist()
    bounds_low = [0.] * time_offset + earliest_times.tolist()
    next_selection_column = 0
    next_column = time_offset + count
    selection_offsets = [0]
    all_states = []
    for states, _ in block_profiles:
        columns = list(range(next_selection_column, next_selection_column + len(states)))
        integer_columns.extend(columns)
        rows.add(columns, [1.] * len(columns), lower=1., upper=1.)
        next_selection_column += len(states)
        selection_offsets.append(next_selection_column)
        all_states.extend(states)
    # 每个区间为各个候选配置分配驻留时长，只有被选中的配置可以有正时长。
    # 每分钟耗电量乘驻留时长，得到线性的逐站电量约束。
    energy_columns = [[] for _ in evaluator.source_names]
    energy_rates = [[] for _ in evaluator.source_names]
    outage_indices = [
        next((i for i, event in enumerate(trace) if not event["alive"][site]), count - 1)
        for site in range(len(evaluator.source_names))
    ]
    for first, last, start_column, (states, rates) in zip(controls, block_ends, selection_offsets, block_profiles):
        for i in range(first, last):
            limit = latest_times[i + 1] - earliest_times[i]
            duration_columns = np.arange(next_column, next_column + len(states))
            rows.add([*duration_columns, time_offset + i, time_offset + i + 1],
                     [*np.ones(len(states)), 1., -1.], lower=0., upper=0.)
            for k, column in enumerate(duration_columns):
                rows.add([column, start_column + k], [1., -limit], upper=0.)
            for site, until in enumerate(outage_indices):
                if i < until:
                    energy_columns[site].extend(duration_columns)
                    energy_rates[site].extend(rates[:, i - first, site])
            bounds_high.extend([limit] * len(duration_columns))
            bounds_low.extend([0.] * len(duration_columns))
            next_column += len(duration_columns)
    for site, initial in enumerate(evaluator.arrays.initial_energy_kwh):
        expires_before_end = outage_indices[site] < count - 1
        min_draw = initial if expires_before_end and not relax_outages else -np.inf
        max_draw = initial if expires_before_end else initial - 1e-8
        rows.add(energy_columns[site], energy_rates[site], lower=min_draw, upper=max_draw)
    for i in range(1, count):
        spacing = 1e-6 if i < count - 1 else 0.
        rows.add([time_offset + i - 1, time_offset + i], [-1., 1.], lower=spacing)

    objective = np.zeros(len(bounds_high))
    objective[time_offset + count - 1] = -1.
    states = np.stack(all_states)
    start_indices = np.asarray(selection_offsets)
    upper, objective = _add_single_sleep_rows(rows, np.array(bounds_high), objective, start_indices,
                                              states, (states > 0) & (states < 4))
    bounds_low.extend([0.] * (len(upper) - len(bounds_low)))
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("threads", 1)
    solver.setOptionValue("time_limit", seconds)
    solver.setOptionValue("mip_feasibility_tolerance", 1e-8)
    solver.addVars(len(upper), np.array(bounds_low), upper)
    solver.changeColsCost(len(upper), np.arange(len(upper), dtype=np.int32), objective)
    solver.changeColsIntegrality(len(integer_columns), np.array(integer_columns, dtype=np.int32),
                                 np.ones(len(integer_columns), dtype=np.uint8))
    rows.write(solver)
    hint = selection_offsets[:-1]
    hint_times = [time_offset + i for i in controls]
    solver.setSolution(len(hint) + len(hint_times), np.array([*hint, *hint_times], dtype=np.int32),
                       np.r_[np.ones(len(hint)), times[controls]])
    started = perf_counter()
    solver.run()
    info = solver.getInfo()
    status = {"wall_seconds": perf_counter() - started, "profiles": [len(states) for states, _ in block_profiles],
              "optional_early_outage": relax_outages,
              "status": solver.modelStatusToString(solver.getModelStatus()), "current": current,
              "node_count": int(info.mip_node_count)}
    if np.isfinite(info.mip_dual_bound):
        status["restricted_end_upper"] = -float(info.mip_dual_bound)
    result = solver.getSolution()
    if not result.value_valid:
        return schedule, status
    values = np.asarray(result.col_value)
    selected_columns = [
        first + int(np.argmax(values[first:last]))
        for first, last in zip(selection_offsets, selection_offsets[1:])
    ]
    names = evaluator.hardware_names
    candidate = IndexedSchedule([round(values[time_offset + t]) for t in controls],
                                states[np.asarray(selected_columns)], names, {name: i for i, name in enumerate(names)})
    # 用导出的指令重新计算真实掉电时刻，并核对设备状态转换规则。
    status["model_time"] = float(values[time_offset + count - 1])
    try:
        status["checked"] = verify_continuous_depletion(evaluator, candidate)
    except ValueError as exc:
        status["invalid_schedule"] = str(exc)
        return schedule, status
    if status["checked"]["first_failure_minute"] > current["first_failure_minute"]:
        return candidate, status
    return schedule, status
