"""在首次失效时刻附近，重新选择功率配置并优化时长。

每套配置保存设备状态、有电站点和冻结流量规则下的功耗。
模型为每个有序阶段选择配置与驻留时长，再用独立回放判断方案是否改善。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .cold_milp import ModelRows
from .evaluation import BATTERY_EPSILON_KWH
from .search import SearchResult
from .terminal_capacity import capacity_closure
from .validation import STATE_NAMES


@dataclass(frozen=True)
class PowerProfile:
    states: np.ndarray
    rates: np.ndarray
    powered: np.ndarray | None = None


@dataclass(frozen=True)
class Phase:
    start: int
    duration_limit: int
    powered: np.ndarray
    profiles: tuple[PowerProfile, ...]


@dataclass(frozen=True)
class HardwareGroup:
    members: np.ndarray
    off_modes: tuple[int, ...]


def _groups(evaluator, frames):
    data = evaluator.arrays
    indexes = {name: index for index, name in enumerate(evaluator.hardware_names)}
    snapshots = {id(frame['states']): frame['states'] for frame in frames}
    commanded = np.stack(tuple(snapshots.values()))
    used_deep = {mode: np.any(commanded == mode, axis=0) for mode in (1, 2, 3)}
    groups = []
    for names in evaluator.scenario.group_to_hardware.values():
        members = np.array([indexes[name] for name in names])
        flags = [evaluator.scenario.hardware_specs[name].energy_modes for name in names]
        deep = [mode for mode in (1, 2, 3) if all(row[mode - 1] for row in flags)]
        off_modes = []
        if deep:
            used = {mode for mode, used_radios in used_deep.items() if used_radios[members].any()}
            common = [mode for mode in deep if mode in used] if used else deep
            if common:
                off_modes.append(min(common, key=lambda mode: data.nonwork_power_kw[members, mode - 1].sum()))
        if all(row[3] for row in flags):
            off_modes.append(4)
        groups.append(HardwareGroup(members, tuple(off_modes)))
    return groups


def _retention_sets(evaluator, frames, deadline):
    """在关键时刻试算，筛掉缺少接续能力的供电站点组合。"""
    if len(frames) < 2:
        return []
    current = frames[-1]['remaining'] > BATTERY_EPSILON_KWH
    latest = np.flatnonzero((frames[-2]['remaining'] > BATTERY_EPSILON_KWH) & ~current)
    candidates = [tuple(latest)] if latest.size else [()]
    death = np.full(len(current), len(frames))
    for frame in reversed(frames):
        death[frame['remaining'] <= BATTERY_EPSILON_KWH] = frame['row'].time_min
    absent = sorted(np.flatnonzero(~current), key=lambda source: (-death[source], source))
    for width in (1, 2):
        for sources in combinations(absent, width):
            if perf_counter() >= deadline:
                return sorted(set(candidates), key=lambda pair: (len(pair), tuple(pair)))
            if any(set(previous).issubset(sources) for previous in candidates):
                continue
            retained = current.copy()
            retained[list(sources)] = True
            if not capacity_closure(evaluator, retained, include_rounds=False)['infeasible']:
                candidates.append(sources)
    return sorted(set(candidates), key=lambda sources: (sum(len(frames) - death[s] for s in sources),
                                                       len(sources), tuple(sources)))


def _profile(evaluator, states, powered):
    checked = evaluator._power_snapshot(states, powered)
    if checked.failure_reason:
        return None
    return PowerProfile(states, checked.rates_kw)


def _full_profile(evaluator, base, powered, groups):
    closure = capacity_closure(evaluator, powered, include_rounds=False)
    if closure['infeasible']:
        return None
    possible = set(closure['remaining_possible_rrus'])
    data = evaluator.arrays
    states = base.copy()
    for group in groups:
        members = group.members
        if not powered[data.hardware_source[members]].any():
            continue
        if all(evaluator.hardware_names[member] in possible or not powered[data.hardware_source[member]]
               for member in members):
            states[members] = 0
        elif group.off_modes:
            states[members] = group.off_modes[0]
        else:
            return None
    return _profile(evaluator, states, powered)


def _pair_exchanges(evaluator, original, powered, groups, required, receiver_weights, add, deadline):
    """单台 RRU 退出使 PRB 超限时，尝试多台设备协调接替。"""
    data = evaluator.arrays
    base = original.states
    cap = evaluator.scenario.prb_capacity_percent
    sleepers = np.array([bool(group.off_modes and np.any(base[group.members] != 0)
                              and powered[data.hardware_source[group.members]].all()) for group in groups])
    weighted = data.entry_weight_gb > 0.
    grid, cell, values = data.entry_grid[weighted], data.entry_cell[weighted], data.entry_weight_gb[weighted]
    for group in groups:
        if perf_counter() >= deadline:
            break
        members = group.members
        if (not group.off_modes or np.any(base[members] != 0.)
                or not np.isin(data.hardware_source[members], required).any()):
            continue
        for mode in group.off_modes:
            changed = base.copy()
            changed[members] = mode
            working = (changed == 0) & powered[data.hardware_source]
            active = working[data.cell_hardware]
            flow = evaluator.flow.profile(active)
            excess = np.where(active, np.maximum(0., flow.raw_prb_percent - cap), 0.)
            if not excess.any():
                continue
            pressure = np.bincount(grid, weights=values * excess[cell], minlength=data.grid_count)
            overlap = pressure @ receiver_weights
            helpers = np.flatnonzero(sleepers & (overlap > 0.))
            for index in helpers[np.argsort(-overlap[helpers], kind='stable')[:12]]:
                role_swap = changed.copy()
                role_swap[groups[index].members] = 0
                add(role_swap)


def _profile_bank(evaluator, base, powered, groups, required, deadline, bank_width, receiver_weights,
                  *, bulk=False):
    """生成少量局部状态组合，保留不同的动作和耗电特征。"""
    data = evaluator.arrays
    scale = np.maximum(data.initial_energy_kwh, 1e-8)
    retained_indexes = list(required)
    seen = set()
    candidates = []
    score_cache = {}

    def add(states):
        key = states.tobytes()
        if key in seen:
            return None
        seen.add(key)
        candidate = _profile(evaluator, states, powered)
        if candidate is not None:
            candidates.append(candidate)
        return candidate

    def add_neighbors(anchor, changes):
        pending = []
        if bulk and changes and perf_counter() < deadline:
            different = anchor.states[edit_columns] != edit_modes
            changed = np.bincount(edit_rows, weights=different, minlength=len(changes)) > 0
            states_by_edit = np.tile(anchor.states, (len(changes), 1))
            states_by_edit[edit_rows, edit_columns] = edit_modes
            # 保留逐个试探时的动作顺序，确保分数相同的候选排序稳定。
            for index in np.flatnonzero(changed):
                states = states_by_edit[index]
                token = states.tobytes()
                if token not in seen:
                    seen.add(token)
                    pending.append(states)
        elif not bulk:
            for members, mode in changes:
                if perf_counter() >= deadline:
                    break
                if (anchor.states[members] == mode).all():
                    continue
                states = anchor.states.copy()
                states[members] = mode
                add(states)
        if not pending:
            return
        bulk_result = evaluator.flow.snapshot_batch(pending, powered, evaluator.coverage_required,
                                                    evaluator.minimum_sources, evaluator.scenario)
        if bulk_result is None:
            for states in pending:
                seen.remove(states.tobytes())
                add(states)
        else:
            allowed, rates = bulk_result
            candidates.extend(PowerProfile(pending[index], rates[index]) for index in np.flatnonzero(allowed))

    original = add(base)
    full = _full_profile(evaluator, base, powered, groups)
    if full is not None:
        add(full.states)

    def score(candidate):
        key = id(candidate)
        cached = score_cache.get(key)
        if cached is None:
            cost = candidate.rates / scale
            cached = ((float(cost[retained_indexes].sum()), float(cost.sum()),
                       np.count_nonzero(candidate.states != base)), sum(cost))
            score_cache[key] = cached
        return cached[0]

    def total_score(candidate):
        profile_score = score(candidate)
        return score_cache[id(candidate)][1], profile_score

    changes = []
    for group in groups:
        members = group.members
        if not powered[data.hardware_source[members]].any():
            continue
        for mode in (0, *group.off_modes):
            changes.append((members, mode))
    if bulk and changes:
        lengths = [len(members) for members, _ in changes]
        edit_rows = np.repeat(np.arange(len(changes)), lengths)
        edit_columns = np.concatenate([members for members, _ in changes])
        edit_modes = np.repeat([mode for _, mode in changes], lengths)
    for anchor in [candidate for candidate in (original, full) if candidate is not None]:
        add_neighbors(anchor, changes)
        if perf_counter() >= deadline:
            return tuple(candidates[:bank_width])

    if original is not None and receiver_weights is not None and required:
        _pair_exchanges(evaluator, original, powered, groups, required, receiver_weights, add, deadline)

    if not candidates:
        return ()
    # 增加两组同时切换的候选，涵盖单独切换任一组都会产生很高功耗的接替方式。
    local_best = sorted(candidates, key=score)[:3]
    for anchor in local_best:
        add_neighbors(anchor, changes)

    chosen = {}

    def take(ranked, count):
        for candidate in ranked[:count]:
            chosen[candidate.states.tobytes()] = candidate

    take([candidate for candidate in (original, full) if candidate is not None], 2)
    take(sorted(candidates, key=score), max(2, bank_width // 3))
    for source in required:
        take(sorted(candidates, key=lambda row: (row.rates[source], score(row))),
             max(2, bank_width // max(5, len(required) * 2)))
    take(sorted(candidates, key=total_score), bank_width)
    return tuple(chosen.values())[:bank_width]


def _phase_checkpoints(frames):
    target = len(frames) - 1
    if target == 0:
        return (0,)
    states = np.stack([frame['states'] for frame in frames])
    powered = np.stack([frame['remaining'] for frame in frames]) > BATTERY_EPSILON_KWH
    changes = np.any(states[:-1] != states[1:], axis=1) | np.any(powered[:-1] != powered[1:], axis=1)
    changes[-1] = True
    return (0, *map(int, np.flatnonzero(changes) + 1))


def _phases(evaluator, frames, retained, bank_width, deadline, coordinated, *, bulk=False,
            bank_workers=1):
    target = len(frames) - 1
    checkpoints = _phase_checkpoints(frames)
    groups = _groups(evaluator, frames)
    receiver_weights = None
    if coordinated:
        data = evaluator.arrays
        owners = np.zeros(data.hardware_count, dtype=int)
        for index, group in enumerate(groups):
            owners[group.members] = index
        receiver_weights = np.zeros((data.grid_count, len(groups)))
        np.add.at(receiver_weights, (data.entry_grid, owners[data.cell_hardware[data.entry_cell]]),
                  data.entry_weight_gb)
    pending = {}
    checkpoints_and_masks = []
    for start, end in zip(checkpoints, (*checkpoints[1:], target + 1)):
        if perf_counter() >= deadline:
            return ()
        frame = frames[start]
        powered = frame['remaining'] > BATTERY_EPSILON_KWH
        powered[list(retained)] = True
        key = frame['states'].tobytes(), powered.tobytes()
        pending.setdefault(key, (frame['states'], powered))
        # 只限制各个阶段的持续时长，保留绝对时刻的调整空间。
        width = end - start + max(8, target // 10)
        checkpoints_and_masks.append((start, width, powered, key))

    def build(worker, jobs):
        result = {}
        for key, (command, powered) in jobs:
            if perf_counter() >= deadline:
                break
            result[key] = _profile_bank(worker, command, powered, groups, retained, deadline,
                                        bank_width, receiver_weights, bulk=bulk)
        return result

    if bank_workers > 1 and len(pending) > 1:
        jobs = tuple(pending.items())
        worker_count = min(bank_workers, len(jobs))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            branches = [pool.submit(build, evaluator.fork(), jobs[i::worker_count])
                        for i in range(worker_count)]
            caches = {key: profiles for branch in branches for key, profiles in branch.result().items()}
    else:
        caches = build(evaluator, pending.items())
    if len(caches) != len(pending) or not all(caches.values()):
        return ()
    return tuple(Phase(start, width, powered, caches[key])
                 for start, width, powered, key in checkpoints_and_masks)


def _model(evaluator, phases, first_target, *, relax_depletion_boundary=False, dwell_bounds=None):
    """针对给定的有电组合和功率配置构造整数模型。"""
    data = evaluator.arrays
    profile_count = sum(len(phase.profiles) for phase in phases)
    starts = np.cumsum([0, *(len(phase.profiles) for phase in phases)])
    duration_cols = np.arange(len(phases)) + 2 * profile_count
    count = profile_count * 2 + len(phases)
    upper = np.ones(count)
    objective = np.zeros(count)
    objective[duration_cols] = -1.
    lower_dwell = np.ones(len(phases))
    upper_dwell = np.asarray([phase.duration_limit for phase in phases], dtype=float)
    if dwell_bounds is not None:
        lower_dwell, upper_dwell = dwell_bounds
    upper[duration_cols] = upper_dwell
    rows = ModelRows()
    rows.add(duration_cols, np.ones(len(phases)), lower=first_target + 1,
             upper=evaluator.horizon_minutes + 1)
    for index, phase in enumerate(phases):
        choices = np.arange(starts[index], starts[index + 1])
        times = choices + profile_count
        upper[times] = upper_dwell[index]
        rows.add(choices, np.ones(choices.size), lower=1., upper=1.)
        rows.add([*times, duration_cols[index]], [*np.ones(times.size), -1.], lower=0., upper=0.)
        for x, y in zip(choices, times):
            rows.add((x, y), (-upper_dwell[index], 1.), upper=0.)
            if dwell_bounds is not None:
                rows.add((x, y), (-lower_dwell[index], 1.), lower=0.)

    # 每站必须有足够的能量支撑最后一段有电阶段的最后一个整分钟。
    # 累计耗电单调增长，因此此前的有电检查点也满足约束。
    alive = np.stack(tuple(phase.powered for phase in phases))
    rates = np.stack(tuple(profile.rates for phase in phases for profile in phase.profiles))
    for source in range(len(evaluator.source_names)):
        active = np.flatnonzero(alive[:, source])
        if not active.size:
            continue
        last = int(active[-1])
        ending = np.arange(starts[last], starts[last + 1])
        time_cols = np.arange(starts[last + 1]) + profile_count
        demand = rates[:starts[last + 1], source] / 60.
        energy = data.initial_energy_kwh[source] - BATTERY_EPSILON_KWH
        rows.add([*time_cols, *ending], [*demand, *(-rates[ending, source] / 60.)], upper=energy + 1e-8)
        if last + 1 < len(phases) and not relax_depletion_boundary:
            rows.add(time_cols, demand, lower=energy - 1e-8)

    states = np.stack(tuple(profile.states for phase in phases for profile in phase.profiles))
    sleep = (0 < states) & (states < 4)
    if evaluator.scenario.group_sleep_policy == 'single_interval':
        upper, objective = _add_single_sleep_rows(rows, upper, objective, starts, states, sleep)
    else:
        _add_legacy_sleep_rows(rows, starts, states, sleep)
    return rows, upper, objective, starts, duration_cols


def _add_single_sleep_rows(rows, upper, objective, starts, states, sleep):
    """统计进入休眠的次数，约束每台 RRU 最多一次连续休眠。"""
    next_column = len(upper)
    phase_choices = [np.arange(a, b) for a, b in zip(starts, starts[1:])]
    # 配置库中，同组同步设备使用相同的休眠状态序列。
    patterns = set()
    for hardware in range(states.shape[1]):
        commanded = np.where(sleep[:, hardware], states[:, hardware], 0)
        signature = commanded.tobytes()
        if not commanded.any() or signature in patterns:
            continue
        patterns.add(signature)
        entries = []
        for past, current in zip(phase_choices, phase_choices[1:]):
            starts_here = current[commanded[current] != 0]
            if not starts_here.size:
                continue
            was_asleep = past[commanded[past] != 0]
            entries.append(next_column)
            rows.add([*starts_here, *was_asleep, next_column],
                     [*np.ones(len(starts_here)), *(-np.ones(len(was_asleep))), -1.], upper=0.)
            for mode in (1, 2, 3):
                from_mode = past[commanded[past] == mode]
                to_other = starts_here[commanded[starts_here] != mode]
                if from_mode.size and to_other.size:
                    rows.add(np.r_[from_mode, to_other], np.ones(from_mode.size + to_other.size), upper=1.)
            next_column += 1
        first = phase_choices[0]
        initial = first[commanded[first] != 0]
        rows.add([*initial, *entries], np.ones(len(initial) + len(entries)), upper=1.)
    extra = next_column - len(upper)
    return np.r_[upper, np.ones(extra)], np.r_[objective, np.zeros(extra)]


def _add_legacy_sleep_rows(rows, starts, states, sleep):
    """历史版本仅允许前段或后段休眠，并通过 WORK 衔接。"""
    carrier = states == 4
    for hardware in range(states.shape[1]):
        deep = sleep[:, hardware]
        off = carrier[:, hardware]
        if not deep.any():
            continue
        start_sleep = np.flatnonzero(deep[:starts[1]])
        for index in range(len(starts) - 2):
            now = np.arange(starts[index], starts[index + 1])
            later = np.arange(starts[index + 1], starts[index + 2])
            d_now, d_later = now[deep[now]], later[deep[later]]
            first = np.concatenate((d_later, start_sleep, d_now))
            values = [*np.ones(len(d_later) + len(start_sleep)), *(-np.ones(len(d_now)))]
            columns, indices = np.unique(first, return_inverse=True)
            coefficients = np.bincount(indices, weights=values)
            rows.add(columns, coefficients, upper=1.)
            rows.add(columns, -coefficients, upper=0.)
            rows.add(np.r_[d_now, later[off[later]]], np.ones(d_now.size + np.count_nonzero(off[later])), upper=1.)
            rows.add(np.r_[now[off[now]], d_later], np.ones(d_later.size + np.count_nonzero(off[now])), upper=1.)


def _solve(highspy, evaluator, phases, target, deadline, *, relax_depletion_boundary=False,
           stop_at_first=False, dwell_bounds=None):
    rows, upper, objective, starts, duration_cols = _model(
        evaluator, phases, target, relax_depletion_boundary=relax_depletion_boundary,
        dwell_bounds=dwell_bounds)
    status = {'phase_count': len(phases), 'profile_count': int(starts[-1]),
              'assumed_death_lower_bound': not relax_depletion_boundary}
    if perf_counter() >= deadline:
        return None, {**status, 'status': 'budget_before_solve'}
    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    if stop_at_first:
        solver.setOptionValue('mip_max_improving_sols', 1)
    nvars = upper.size
    lower = np.zeros(nvars)
    lower[duration_cols] = 1. if dwell_bounds is None else dwell_bounds[0]
    solver.addVars(nvars, lower, upper)
    columns = np.arange(nvars, dtype=np.int32)
    integers = np.r_[columns[:starts[-1]], duration_cols].astype(np.int32)
    solver.changeColsCost(nvars, columns, objective)
    solver.changeColsIntegrality(integers.size, integers, np.ones(integers.size, dtype=np.uint8))
    rows.write(solver)
    remaining = deadline - perf_counter()
    if remaining <= 0.:
        return None, {**status, 'status': 'budget_before_solve'}
    solver.setOptionValue('time_limit', remaining)
    tick = perf_counter()
    solver.run()
    status.update(status=solver.modelStatusToString(solver.getModelStatus()),
                  solve_seconds=perf_counter() - tick,
                  mip_nodes=int(solver.getInfo().mip_node_count))
    solution = solver.getSolution()
    if not solution.value_valid:
        return None, status
    return _schedule_from_columns(evaluator, phases, starts, duration_cols,
                                  solution.col_value, status), status


def _schedule_from_columns(evaluator, phases, starts, duration_cols, values, status):
    values = np.asarray(values)
    duration = np.rint(values[duration_cols]).astype(int)
    boundary = 0
    commands = {}
    previous = None
    for index, phase in enumerate(phases):
        choice = int(np.argmax(values[starts[index]:starts[index + 1]]))
        states = phase.profiles[choice].states
        if previous is None or not np.array_equal(previous, states):
            commands[boundary] = {name: STATE_NAMES[state] for name, state in zip(evaluator.hardware_names, states)
                                  if state}
        previous = states
        boundary += int(duration[index])
    status.update(proposed_last_minute=boundary - 1, command_events=len(commands),
                  durations=duration.tolist())
    return Schedule(commands)


def repair_profile_dispatch(evaluator, schedule, *, seconds=30., bank_width=20,
                            max_cases=3, coordinated=True) -> SearchResult:
    """在首次失效时刻附近选择功率配置，并调整各阶段时长。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(bank_width) is not int or bank_width < 2 or type(max_cases) is not int or max_cases < 1:
        raise ValueError('Expected bank_width >= 2 and max_cases >= 1')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    best_schedule = schedule
    attempts = []
    stats = {'attempts': attempts, 'bank_width': bank_width, 'coordinated_banks': coordinated}
    if not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None or not seconds:
        return SearchResult(best_schedule, initial, best, stats)
    try:
        import highspy
    except ImportError:
        stats['status'] = 'missing_highspy'
        return SearchResult(best_schedule, initial, best, stats)

    frames = evaluator.diagnostic_frames(schedule)
    cases = _retention_sets(evaluator, frames, deadline)[:max_cases]
    for index, retained in enumerate(cases):
        if perf_counter() >= deadline:
            break
        now = perf_counter()
        limit = now + (deadline - now) / (len(cases) - index)
        phases = _phases(evaluator, frames, retained, bank_width, now + .48 * (limit - now), coordinated)
        audit = dict(retained_sources=[evaluator.source_names[source] for source in retained],
                     phase_build_seconds=perf_counter() - now, trials=[])
        attempts.append(audit)
        if not phases:
            audit['status'] = 'no_profile_path_banked'
            continue
        for relaxed in (False, True):
            now = perf_counter()
            if now >= limit:
                break
            solve_limit = now + (limit - now) * (1. if relaxed else .65)
            candidate, diagnosis = _solve(highspy, evaluator, phases, best.last_feasible_minute + 1,
                                          solve_limit, relax_depletion_boundary=relaxed)
            audit['trials'].append(diagnosis)
            if candidate is None:
                continue
            try:
                actual = evaluator.evaluate(candidate)
            except ValueError as error:
                diagnosis['replay_error'] = str(error)
                continue
            diagnosis['replayed_last_feasible_minute'] = actual.last_feasible_minute
            if actual.last_feasible_minute > best.last_feasible_minute:
                best_schedule, best = candidate, actual
                replay = evaluator.diagnostic_frames(candidate)
                old_failure = initial.first_failure_minute
                diagnosis['retention_at_previous_failure'] = [dict(
                    source=evaluator.source_names[source],
                    former_depletion_minute=next(
                        frame['row'].time_min for frame in frames
                        if frame['remaining'][source] <= BATTERY_EPSILON_KWH),
                    remaining_kwh_before=float(frames[old_failure]['remaining'][source]),
                    remaining_kwh_after=float(replay[old_failure]['remaining'][source]),
                    cumulative_consumption_kwh_before=float(sum(
                        frame['rates'][source] for frame in frames[:old_failure]) / 60.),
                    cumulative_consumption_kwh_after=float(sum(
                        frame['rates'][source] for frame in replay[:old_failure]) / 60.))
                    for source in retained]
                break
    stats.update(total_wall_seconds=perf_counter() - started,
                 best_feasible_minutes=best.last_feasible_minute)
    return SearchResult(best_schedule, initial, best, stats)

