"""用一个小型配置 MILP 生成从第 0 分钟开始的 RRU 调度。

模型按目标服务分钟筛选配置，使用近似的流量和能耗计算。
每条候选调度的可行时长由事件回放确认。
"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .search import SearchResult
from .validation import STATE_NAMES


@dataclass(frozen=True)
class SwitchGroup:
    hardware: tuple[int, ...]
    off_state: int


def _switch_groups(evaluator):
    """为每个同步组找出成员都支持且耗电量最低的节能模式。"""
    data = evaluator.arrays
    index = {name: i for i, name in enumerate(evaluator.hardware_names)}
    groups = []
    for members in evaluator.scenario.group_to_hardware.values():
        hardware = tuple(index[name] for name in members)
        flags = [evaluator.scenario.hardware_specs[name].energy_modes for name in members]
        modes = [mode for mode in range(4) if all(row[mode] for row in flags)]
        off_state = 0
        if modes:
            lowest_power_mode = min(modes, key=lambda mode: data.nonwork_power_kw[list(hardware), mode].sum())
            off_state = lowest_power_mode + 1
        groups.append(SwitchGroup(hardware, off_state))
    return groups


class ModelRows:
    """按 HiGHS 所需的压缩行格式收集线性约束。"""

    def __init__(self):
        self.starts = []
        self.columns = []
        self.values = []
        self.lower = []
        self.upper = []

    def add(self, columns, values, lower=-np.inf, upper=np.inf):
        """添加一行，列号和系数按相同顺序成对传入。"""
        self.starts.append(len(self.columns))
        self.columns.extend(columns)
        self.values.extend(values)
        self.lower.append(lower)
        self.upper.append(upper)

    def write(self, solver):
        solver.addRows(
            len(self.starts),
            np.asarray(self.lower),
            np.asarray(self.upper),
            len(self.columns),
            np.asarray(self.starts, dtype=np.int32),
            np.asarray(self.columns, dtype=np.int32),
            np.asarray(self.values, dtype=float),
        )


class StaticConfigurations:
    """计算 RRU 同步组的选择对覆盖、接收权重和耗电的影响。"""

    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.model_seconds = 0.
        self.highs_seconds = 0.
        self.groups = _switch_groups(evaluator)
        data = evaluator.arrays
        owners = np.empty(data.hardware_count, dtype=int)
        self.off_kw = np.zeros(data.hardware_count)
        for index, group in enumerate(self.groups):
            hardware = list(group.hardware)
            owners[hardware] = index
            if group.off_state:
                self.off_kw[hardware] = data.nonwork_power_kw[hardware, group.off_state - 1]
        entry_hardware = data.cell_hardware[data.entry_cell]
        entry_group = owners[entry_hardware]
        shape = (data.grid_count, len(self.groups))
        self.weights = np.zeros(shape)
        self.cover = np.zeros(shape, dtype=bool)
        np.add.at(self.weights, (data.entry_grid, entry_group), data.entry_weight_gb)
        good = data.entry_good_signal
        self.cover[data.entry_grid[good], entry_group[good]] = True
        self.group_by_hardware = owners
        self.full_prb = evaluator.flow.profile(np.ones(data.cell_count, dtype=bool)).raw_prb_percent

    def _build(self, target, kept_weight_ratio, load_factor):
        evaluator = self.evaluator
        data = evaluator.arrays
        group_count = len(self.groups)
        source_count = len(evaluator.source_names)
        # 变量依次对应同步组是否工作、电源是否计入工作数、栅格是否计入覆盖。
        source_columns = np.arange(group_count, group_count + source_count)
        first_grid_column = group_count + source_count
        grid_columns = np.arange(first_grid_column, first_grid_column + data.grid_count)
        objective = np.zeros(grid_columns[-1] + 1)
        rows = ModelRows()
        rows.add(grid_columns, np.ones(len(grid_columns)), lower=evaluator.coverage_required)
        rows.add(source_columns, np.ones(source_count), lower=evaluator.minimum_sources)

        for grid, grid_column in enumerate(grid_columns):
            covering = np.flatnonzero(self.cover[grid])
            rows.add([grid_column, *covering], [1., *(-np.ones(len(covering)))], upper=0.)
            weight = self.weights[grid]
            receivers = np.flatnonzero(weight)
            if kept_weight_ratio and data.grid_total_gb[grid] > 0. and receivers.size:
                # 给计入良好覆盖的栅格保留一定比例的接收权重，近似限制流量集中。
                # 精确回放另行处理零权重分配，以及未计入良好覆盖的栅格。
                required_weight = kept_weight_ratio * weight[receivers].sum()
                rows.add([grid_column, *receivers], [-1., *(weight[receivers] / required_weight)], lower=0.)

        # 和精确回放一样，只有耗电计算使用截断到 100% 的 PRB。
        prb_intercept = data.prb_intercept_percent
        proxy_prb = prb_intercept + load_factor * (self.full_prb - prb_intercept)
        proxy_load = data.cell_power_slope_kw * np.clip(proxy_prb, 0., 100.) / 100.
        proxy_work = data.hardware_intercept_kw + np.bincount(data.cell_hardware, weights=proxy_load,
                                                              minlength=data.hardware_count)
        for group_index, group in enumerate(self.groups):
            group_sources = np.unique(data.hardware_source[list(group.hardware)])
            for source_index in group_sources:
                rows.add([group_index, source_columns[source_index]], [1., -1.],
                         lower=-np.inf if group.off_state else 0., upper=0.)
            if min(data.hardware_cell_count[list(group.hardware)]) < evaluator.scenario.min_active_cells_per_working_rru:
                rows.add([group_index], [1.], upper=0.)

        for source, source_column in enumerate(source_columns):
            hardware = np.flatnonzero(data.hardware_source == source)
            owner = self.group_by_hardware[hardware]
            incremental_power = proxy_work[hardware] - self.off_kw[hardware]
            increase = np.bincount(owner, weights=incremental_power, minlength=group_count)
            counts = np.bincount(owner, minlength=group_count)
            involved = np.flatnonzero(counts)
            minimum = evaluator.scenario.min_active_rrus_per_working_power
            rows.add([source_column, *involved], [-float(minimum), *counts[involved]], lower=0.)

            # 计入目标时刻的电源要从第 0 分钟起承担静态耗电及所带 RRU 的耗电。
            available_kw = data.initial_energy_kwh[source] * 60. / target
            headroom_kw = available_kw - data.static_power_kw[source] - self.off_kw[hardware].sum()
            big_m = max(0., np.maximum(increase, 0.).sum() - headroom_kw)
            rows.add([source_column, *involved], [big_m, *increase[involved]], upper=headroom_kw + big_m)
            objective[involved] += increase[involved] / max(available_kw, 1e-9)
            objective[source_column] = -.20
        return rows, objective, group_count + source_count

    def propose(self, highspy, target, kept_weight_ratio, load_factor, deadline):
        started = perf_counter()
        rows, objective, n_integer = self._build(target, kept_weight_ratio, load_factor)
        if perf_counter() >= deadline:
            self.model_seconds += perf_counter() - started
            return None, 'budget'
        solver = highspy.Highs()
        solver.setOptionValue('output_flag', False)
        solver.setOptionValue('threads', 1)
        solver.setOptionValue('mip_max_improving_sols', 1)
        count = len(objective)
        solver.addVars(count, np.zeros(count), np.ones(count))
        columns = np.arange(count, dtype=np.int32)
        solver.changeColsCost(count, columns, objective)
        integrality = np.full(n_integer, int(highspy.HighsVarType.kInteger), dtype=np.uint8)
        solver.changeColsIntegrality(n_integer, columns[:n_integer], integrality)
        rows.write(solver)
        solve_started = perf_counter()
        self.model_seconds += solve_started - started
        remaining = deadline - solve_started
        if remaining <= 0.:
            return None, 'budget'
        solver.setOptionValue('time_limit', remaining)
        solver.run()
        self.highs_seconds += perf_counter() - solve_started
        status = solver.modelStatusToString(solver.getModelStatus())
        solution = solver.getSolution()
        if not solution.value_valid:
            return None, status
        selected = np.asarray(solution.col_value[:len(self.groups)]) > .5
        changes = {}
        for work, group in zip(selected, self.groups):
            if not work and group.off_state:
                for hardware in group.hardware:
                    changes[self.evaluator.hardware_names[hardware]] = STATE_NAMES[group.off_state]
        # 默认所有 RRU 工作。第 0 分钟只记录需要同步切入节能模式的设备。
        return Schedule({0: changes}), status

    def repair_neighbors(self, schedule, failed, limit=8):
        """为触发 PRB 超限的高负荷栅格试加可接收的 RRU。"""
        evaluator = self.evaluator
        data = evaluator.arrays
        capacity = evaluator.scenario.prb_capacity_percent
        if capacity is None or 'prb_capacity_exceeded' not in failed.failure_reason:
            return
        active = failed.active_cells
        profile = evaluator.flow.profile(active)
        excess = np.maximum(profile.raw_prb_percent - capacity, 0.) * active
        if not np.any(excess):
            return

        # 将小区超限的负荷分摊到它能服务的栅格。有正权重时沿用回放的分配分母。
        online_weight = np.bincount(data.entry_grid,
                                    weights=data.entry_weight_gb * active[data.entry_cell],
                                    minlength=data.grid_count)
        entry_pressure = (data.entry_weight_gb + (online_weight[data.entry_grid] == 0.)) * excess[data.entry_cell]
        grid_pressure = np.bincount(data.entry_grid, weights=entry_pressure, minlength=data.grid_count)
        denominator = online_weight[:, None] + self.weights
        contest = np.divide(self.weights, denominator, where=denominator > 0., out=np.zeros_like(self.weights))
        contest += self.cover * (denominator == 0.)
        priorities = grid_pressure @ contest
        states = schedule.snapshots()[0]
        energized = failed.remaining_energy_kwh[data.hardware_source] > 1e-8
        tested = 0
        for index in np.argsort(-priorities, kind='stable'):
            group = self.groups[index]
            names = [evaluator.hardware_names[hardware] for hardware in group.hardware]
            if priorities[index] <= 0. or tested >= limit:
                break
            if not all(name in states for name in names) or not np.all(energized[list(group.hardware)]):
                continue
            yield Schedule({0: {name: state for name, state in states.items() if name not in names}})
            tested += 1

        # 附近有设备能接流时，也可以关停瓶颈 RRU。覆盖和供电要求由回放检查。
        overloaded = np.argsort(-excess, kind='stable')
        seen_groups = set()
        for cell in overloaded:
            if excess[cell] <= 0. or tested >= limit + 2:
                break
            index = self.group_by_hardware[data.cell_hardware[cell]]
            group = self.groups[index]
            if index in seen_groups or not group.off_state:
                continue
            seen_groups.add(index)
            names = [evaluator.hardware_names[hardware] for hardware in group.hardware]
            changes = {name: STATE_NAMES[group.off_state] for name in names}
            yield Schedule({0: {**states, **changes}})
            tested += 1


def _parallel_proposals(configurations, highspy, proposals, construction_deadline, probe_seconds, workers):
    """并行求解彼此独立的近似模型，按提交顺序返回结果。"""
    def solve(job):
        target, ratio, factor = job
        model = copy(configurations)
        model.model_seconds = model.highs_seconds = 0.
        stop = min(construction_deadline, perf_counter() + probe_seconds)
        proposal, status = model.propose(highspy, target, ratio, factor, stop)
        return proposal, status, model.model_seconds, model.highs_seconds

    with ThreadPoolExecutor(max_workers=min(workers, len(proposals))) as pool:
        outcomes = list(pool.map(solve, proposals))
    configurations.model_seconds += sum(outcome[2] for outcome in outcomes)
    configurations.highs_seconds += sum(outcome[3] for outcome in outcomes)
    return [(proposal, status) for proposal, status, _, _ in outcomes]


def construct_milp(evaluator, *, seconds: float, probe_workers: int = 1,
                   probe_cap: float | None = None) -> SearchResult:
    """根据全开基准时长生成目标分钟，依次尝试不同的第 0 分钟配置。"""
    if type(probe_workers) is not int or probe_workers < 1:
        raise ValueError('Probe workers must be a positive integer')
    if probe_cap is not None and (not math.isfinite(probe_cap) or probe_cap <= 0):
        raise ValueError('Probe cap must be positive and finite')
    start = perf_counter()
    deadline = start + max(0., seconds)
    schedule = Schedule({0: {}})
    initial = best = evaluator.evaluate(schedule)
    attempts = []
    trials = []
    stats = {'method': 'static_configuration_milp', 'attempts': attempts, 'repair_replays': 0, 'candidates': []}
    try:
        import highspy
    except ImportError:
        stats['solver'] = 'highspy unavailable'
    else:
        if perf_counter() < deadline:
            configurations = StaticConfigurations(evaluator)
            baseline = max(1, initial.last_feasible_minute)
            # 三个数依次是目标时长倍率、保留的接收权重比例、负荷放大系数。
            # 候选同时覆盖较保守的功耗假设和覆盖更充裕的配置。
            variants = ((1.41, .26, 1.88), (1.55, .22, 1.35), (1.50, .26, 1.88),
                        (1.30, .50, 1.30), (1.42, .45, 1.30))
            if evaluator.scenario.prb_capacity_percent is None:
                variants = tuple((target, 0., factor) for target, _, factor in variants)
            construction_deadline = start + .92 * seconds
            probe_seconds = max(.65, .19 * seconds)
            if probe_cap is not None:
                probe_seconds = min(probe_seconds, probe_cap)
            jobs = []
            for target_ratio, ratio, factor in variants:
                target = min(evaluator.horizon_minutes, max(1, round(baseline * target_ratio)))
                jobs.append((target, ratio, factor))

            def serial_proposals():
                for target, ratio, factor in jobs:
                    now = perf_counter()
                    if now >= construction_deadline or best.last_feasible_minute == evaluator.horizon_minutes:
                        break
                    stop = min(construction_deadline, now + probe_seconds)
                    yield configurations.propose(highspy, target, ratio, factor, stop)

            probe_started = perf_counter()
            if probe_workers == 1:
                proposals = serial_proposals()
            elif best.last_feasible_minute == evaluator.horizon_minutes:
                proposals = ()
            else:
                proposals = _parallel_proposals(configurations, highspy, jobs, construction_deadline,
                                                probe_seconds, probe_workers)
            for (target, weight_ratio, _), (proposal, status) in zip(jobs, proposals):
                trial = {'target_minute': target, 'kept_weight_ratio': weight_ratio, 'status': status}
                attempts.append(trial)
                if proposal is not None:
                    result = evaluator.evaluate(proposal)
                    trials.append((proposal, result))
                    trial.update(last_feasible_minute=result.last_feasible_minute,
                                 failure_reason=result.failure_reason)
                    if result.last_feasible_minute > best.last_feasible_minute:
                        schedule, best = proposal, result
            stats.update(probe_workers=probe_workers, probe_wall_seconds=perf_counter() - probe_started,
                         probe_time_limit_seconds=probe_seconds,
                         highs_seconds_are_cumulative=probe_workers > 1)

            # 用精确回放校验接收配置的局部修改，给下一阶段保留多个候选。
            proposals = sorted(trials, key=lambda item: -item[1].last_feasible_minute)[:2]
            visited = {tuple(sorted(plan.snapshots()[0].items())) for plan, _ in trials}
            for seed, result in proposals:
                for _ in range(3):
                    improved = False
                    for neighbor in configurations.repair_neighbors(seed, result):
                        if perf_counter() >= deadline:
                            break
                        signature = tuple(sorted(neighbor.snapshots()[0].items()))
                        if signature in visited:
                            continue
                        visited.add(signature)
                        replay = evaluator.evaluate(neighbor)
                        stats['repair_replays'] += 1
                        if replay.last_feasible_minute > result.last_feasible_minute:
                            seed, result = neighbor, replay
                            trials.append((seed, result))
                            improved = True
                            if replay.last_feasible_minute > best.last_feasible_minute:
                                schedule, best = seed, result
                    if not improved or perf_counter() >= deadline:
                        break
            stats.update(model_seconds=configurations.model_seconds, highs_seconds=configurations.highs_seconds)
    candidates = stats['candidates']
    for plan, result in sorted(trials, key=lambda item: -item[1].last_feasible_minute):
        states = plan.snapshots()[0]
        if result.last_feasible_minute > 0 and all(previous['initial_states'] != states for previous in candidates):
            candidates.append({'initial_states': states, 'last_feasible_minute': result.last_feasible_minute,
                               'failure_reason': result.failure_reason})
        if len(candidates) >= 5:
            break
    stats['elapsed_seconds'] = perf_counter() - start
    return SearchResult(schedule, initial, best, stats)
