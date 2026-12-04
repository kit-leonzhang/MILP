"""用电源和 PRB 检查发现的违例强化静态初始配置模型。"""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .cold_milp import ModelRows, StaticConfigurations
from .evaluation import BATTERY_EPSILON_KWH, FrozenFlowEvaluator
from .search import SearchResult
from .validation import STATE_NAMES


class StationaryCuts:
    """乐观地加入潜在接收者，推导规模较小的必要约束。"""

    def __init__(self, evaluator, configuration):
        self.evaluator = evaluator
        self.configuration = configuration
        data = evaluator.arrays
        self.cell_group = configuration.group_by_hardware[data.cell_hardware]
        self.source_groups = [np.unique(configuration.group_by_hardware[data.hardware_source == site])
                              for site in range(len(evaluator.source_names))]
        # 按共同覆盖的正权重栅格排序接替设备，验证割约束时还会计算最强信号补位。
        full_weight = configuration.weights.sum(axis=1)
        source_weights = np.divide(configuration.weights, full_weight[:, None],
                                   where=full_weight[:, None] > 0.,
                                   out=np.zeros_like(configuration.weights))
        cell_weights = np.zeros((data.cell_count, data.grid_count))
        np.add.at(cell_weights, (data.entry_cell, data.entry_grid), data.entry_weight_gb)
        cell_weights *= np.divide(data.grid_total_gb, full_weight, where=full_weight > 0.,
                                  out=np.zeros_like(full_weight))
        self.support = cell_weights @ source_weights

    def profile(self, selected):
        return self.evaluator.flow.profile(selected[self.cell_group])

    def _must_add(self, selected, candidates, stays_bad):
        """返回一组关停的设备组，其中至少一组必须启动。"""
        left, right = 0, len(candidates) + 1
        while right - left > 1:
            middle = (left + right) // 2
            optimistic = selected.copy()
            optimistic[candidates[:middle]] = True
            if stays_bad(optimistic):
                left = middle
            else:
                right = middle
        return candidates[left:]

    def propose_cuts(self, selected, target, rows, seen):
        """保留每条约束对应的违例小区或电源的本地工作选择。"""
        evaluator = self.evaluator
        data = evaluator.arrays
        profile = self.profile(selected)
        limit = evaluator.scenario.prb_capacity_percent
        off = np.flatnonzero(~selected)
        added = {'prb': 0, 'energy': 0}

        def add(work, needed, kind):
            signature = (tuple(sorted(map(int, work))), tuple(sorted(map(int, needed))))
            if signature not in seen:
                on, off_choices = signature
                rows.add([*on, *off_choices], [-1.] * len(on) + [1.] * len(off_choices), lower=1. - len(on))
                seen.add(signature)
                added[kind] += 1

        if limit is not None:
            overloaded = np.flatnonzero(selected[self.cell_group] & (profile.raw_prb_percent > limit + 1e-8))
            for cell in overloaded:
                candidates = off[np.argsort(self.support[cell, off], kind='stable')]
                support_groups = self._must_add(selected, candidates,
                                                lambda mask: self.profile(mask).raw_prb_percent[cell] > limit + 1e-8)
                add((self.cell_group[cell],), support_groups, 'prb')

        for source, local_groups in enumerate(self.source_groups):
            on = local_groups[selected[local_groups]]
            if not on.size:
                continue
            site_rrus = data.hardware_source == source
            site_working = site_rrus & selected[self.configuration.group_by_hardware]
            nonwork = self.configuration.off_kw[site_rrus & ~site_working].sum()
            allowed = max(0., data.initial_energy_kwh[source] - BATTERY_EPSILON_KWH) * 60. / target
            base_kw = data.static_power_kw[source] + nonwork

            def beyond_energy(mask):
                return base_kw + self.profile(mask).hardware_work_kw[site_working].sum() > allowed + 1e-8

            if not beyond_energy(selected):
                continue
            local_off = local_groups[~selected[local_groups]]
            external_off = off[~np.isin(off, local_groups)]
            affected = site_working[data.cell_hardware]
            support = self.support[affected].sum(axis=0)
            candidates = external_off[np.argsort(support[external_off], kind='stable')]
            needed = self._must_add(selected, candidates, beyond_energy)
            add(on, np.r_[local_off, needed], 'energy')
        return added


def _schedule(evaluator, configuration, selected):
    return Schedule({0: {evaluator.hardware_names[index]: STATE_NAMES[group.off_state]
                         for enabled, group in zip(selected, configuration.groups)
                         if not enabled and group.off_state for index in group.hardware}})


def construct_capacity_refined(evaluator: FrozenFlowEvaluator, *, seconds=20., target_ratio=1.55) -> SearchResult:
    """根据目标分钟的 PRB 和电源违例加入割约束，构造冷启动候选。"""
    if not math.isfinite(seconds) or seconds < 0. or not math.isfinite(target_ratio) or target_ratio <= 0.:
        raise ValueError('Seconds and target ratio must be finite, with a positive target ratio')
    started = perf_counter()
    deadline = started + seconds
    plan = Schedule({0: {}})
    initial = best = evaluator.evaluate(plan)
    stats = dict(method='stationary_capacity_refinement', iterations=[], improvements=[])
    if seconds <= 0. or initial.first_failure_minute is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'HiGHS unavailable'})

    data = evaluator.arrays
    if np.any(data.entry_weight_gb < 0.) or np.any(data.prb_slope_percent_per_gb < 0.) or np.any(data.cell_power_slope_kw < 0.):
        raise ValueError('Stationary cuts require nonnegative weights, PRB slopes, and power slopes')
    target = min(evaluator.horizon_minutes, max(1, round(initial.last_feasible_minute * target_ratio)))
    configuration = StaticConfigurations(evaluator)
    cuts = StationaryCuts(evaluator, configuration)
    rows, objective, n_integer = configuration._build(target, 0., 1.)
    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    solver.setOptionValue('mip_max_improving_sols', 1)
    solver.addVars(len(objective), np.zeros(len(objective)), np.ones(len(objective)))
    columns = np.arange(len(objective), dtype=np.int32)
    solver.changeColsCost(len(columns), columns, objective)
    solver.changeColsIntegrality(n_integer, columns[:n_integer], np.ones(n_integer, dtype=np.uint8))
    rows.write(solver)
    seen = set()
    stats['target_minute'] = target
    while perf_counter() < deadline:
        solver.setOptionValue('time_limit', min(2., max(0., deadline - perf_counter())))
        solver.run()
        solution = solver.getSolution()
        status = solver.modelStatusToString(solver.getModelStatus())
        if not solution.value_valid:
            stats['status'] = status
            break
        selected = np.asarray(solution.col_value[:len(configuration.groups)]) > .5
        proposal = _schedule(evaluator, configuration, selected)
        result = evaluator.evaluate(proposal)
        if result.last_feasible_minute > best.last_feasible_minute:
            plan, best = proposal, result
            stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                              elapsed_seconds=perf_counter() - started))
        rows = ModelRows()
        violations = cuts.propose_cuts(selected, target, rows, seen)
        stats['iterations'].append(dict(status=status, replay_minute=result.last_feasible_minute, **violations))
        if not rows.starts:
            break
        rows.write(solver)
    stats.update(elapsed_seconds=perf_counter() - started, best_feasible_minutes=best.last_feasible_minute)
    return SearchResult(plan, initial, best, stats)
