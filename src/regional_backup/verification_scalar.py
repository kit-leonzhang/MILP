"""用标量运算独立逐分钟复算，预先索引各栅格的接收小区。"""
from __future__ import annotations

from collections import defaultdict
import math

from backup_optimizer.model_engine import (
    GridKey, Scenario, Schedule, SimulationConfig, SimulationResult, TimelineRow, WORK,
    all_work_schedule, simulate, _active_cells, _failure_reason, _good_grids,
    _power_rates, _state_snapshot, _validate_schedule,
)


class FrozenScalarReceivers:
    """为每个栅格准备正权重接收者及按信号排序的候补接收者。"""

    @classmethod
    def for_scenario(cls, scenario, traffic_by_grid, suspended_by_grid):
        frozen = scenario.frozen_grid_totals
        if (frozen is None or not scenario.redistribute_on_active_change
                or scenario.unserved_traffic_policy != 'retain'
                or scenario.migration_weight_basis != 'original'
                or scenario.migration_zero_weight_rule != 'strongest_signal'):
            return None
        grids = set(scenario.optimization_grids) | set(traffic_by_grid) | set(suspended_by_grid)
        fallback = scenario.migration_zero_weight_min_rsrp
        if grids != set(frozen) or set(frozen) != set(scenario.optimization_grids):
            return None
        if any(not math.isfinite(gb) or gb < 0. for gb in frozen.values()):
            return None
        if fallback is not None and not math.isfinite(fallback):
            return None
        original = scenario.original_grid_traffic
        if original is None:
            original = scenario.initial_grid_traffic
        if any(not math.isfinite(weight) or weight < 0. for values in original.values() for weight in values.values()):
            return None
        return cls(scenario, grids, frozen, original)

    def __init__(self, scenario, grids, frozen, original):
        self.initial_online = scenario.opt_cells | scenario.out_cells
        self.grid_order_source = scenario.optimization_grids
        self.entries = {}
        threshold = scenario.migration_rsrp_threshold
        if threshold is None:
            threshold = scenario.rsrp_threshold
        fallback_floor = scenario.migration_zero_weight_min_rsrp
        for grid in grids:
            signals = scenario.grid_rsrp.get(grid, {})
            weights = original.get(grid, {})
            weighted_receivers = []
            cells_by_signal = defaultdict(list)
            for cell, signal in signals.items():
                if not signal >= threshold:
                    continue
                weight = weights.get(cell, 0.)
                if weight > 0.:
                    weighted_receivers.append((cell, weight))
                if fallback_floor is None or signal > fallback_floor:
                    cells_by_signal[signal].append(cell)
            strongest_first = sorted(cells_by_signal, reverse=True)
            tied_groups = tuple(tuple(cells_by_signal[signal]) for signal in strongest_first)
            self.entries[grid] = (frozen[grid], frozenset(signals), tuple(weighted_receivers), tied_groups)

    def update(self, traffic_by_grid, suspended_by_grid, active, previous):
        """重新分配在线小区发生变化的栅格，再汇总全部业务。"""
        previous_online = self.initial_online if previous is None else previous
        changed = active.symmetric_difference(previous_online)
        traffic = defaultdict(float)
        suspended = 0.
        grids = set(self.grid_order_source) | set(traffic_by_grid) | set(suspended_by_grid)
        for grid in grids:
            demand, neighbors, weighted_receivers, tied_groups = self.entries[grid]
            if not neighbors.isdisjoint(changed):
                holdings = {}
                available = demand
                if available > 0.:
                    weighted_online = [(cell, weight) for cell, weight in weighted_receivers
                                       if cell in active]
                    if weighted_online:
                        weight_sum = sum(weight for _, weight in weighted_online)
                        holdings = {cell: available * weight / weight_sum for cell, weight in weighted_online}
                        available = 0.
                    else:
                        # 只使用信号最强的在线组，同信号的接收者均分。
                        for tied in tied_groups:
                            winners = [cell for cell in tied if cell in active]
                            if not winners:
                                continue
                            share = available / len(winners)
                            holdings = dict.fromkeys(winners, share)
                            available = 0.
                            break
                # 过滤按权重分摊时因浮点下溢得到的零值。
                traffic_by_grid[grid] = {cell: gb for cell, gb in holdings.items() if gb > 0.}
                suspended_by_grid[grid] = available
            suspended += suspended_by_grid.get(grid, 0.)
            for cell, gb in traffic_by_grid.get(grid, {}).items():
                traffic[cell] += gb
        return dict(traffic), suspended, sum(traffic.values()) + suspended


def simulate_indexed(
    scenario: Scenario,
    schedule: Schedule | None = None,
    config: SimulationConfig | None = None,
) -> SimulationResult:
    """逐分钟检查覆盖、工作电源数和电量，在线状态不变时复用中间结果。"""
    config = config or SimulationConfig(rsrp_threshold=scenario.rsrp_threshold)
    prb_capacity = scenario.prb_capacity_percent
    if prb_capacity is not None and (not math.isfinite(prb_capacity) or prb_capacity <= 0):
        raise ValueError('PRB capacity must be finite and positive')
    minimum_working_counts = (scenario.min_active_rrus_per_working_power,
                              scenario.min_active_cells_per_working_rru)
    if any(type(count) is not int or count < 1 for count in minimum_working_counts):
        raise ValueError('Minimum active RRU/cell counts must be positive integers')
    if config.dt_minutes <= 0 or 60 % config.dt_minutes != 0:
        raise ValueError("dt_minutes must be a positive divisor of 60 for the baseline.")
    schedule = schedule or all_work_schedule()
    traffic_by_grid = {grid: dict(values) for grid, values in scenario.initial_grid_traffic.items()}
    suspended_by_grid: dict[GridKey, float] = defaultdict(float, scenario.initial_suspended_by_grid)
    prepared_receivers = FrozenScalarReceivers.for_scenario(scenario, traffic_by_grid, suspended_by_grid)
    if prepared_receivers is None:
        return simulate(scenario, schedule, config)
    steps = int(round(config.horizon_hours * 60 / config.dt_minutes))
    times = [step * config.dt_minutes for step in range(steps + 1)]
    _validate_schedule(scenario, schedule, times)
    remaining_kwh = dict(scenario.power_initial_kwh)
    power_depletion_min: dict[str, float] = {}
    timeline: list[TimelineRow] = []
    alive = True
    failure_time_h = config.horizon_hours
    dt_hours = config.dt_minutes / 60.0
    previous_active_cells: set[str] | None = None
    traffic_by_cell: dict[str, float] = {}
    suspended = 0.0
    total_current = scenario.total_initial_traffic
    previous_total = total_current
    good = 0
    boundaries = iter(sorted(schedule.snapshots()))
    next_boundary = next(boundaries, math.inf)
    states: dict[str, str] = {}
    previously_energized: frozenset[str] | None = None
    rates: dict[str, float] = {}
    external_boundaries = iter(sorted(shutdown for cell in scenario.out_cells
                                      if (shutdown := scenario.shutdown_time_h.get(cell)) is not None
                                      and math.isfinite(shutdown)))
    next_external_shutdown = next(external_boundaries, math.inf)
    total_grids = len(scenario.optimization_grids)
    coverage_rate = 0.
    working_powers = 0
    reason = ''

    for index, time_min in enumerate(times):
        command_changed = index == 0 or time_min >= next_boundary
        if command_changed:
            states = _state_snapshot(scenario, schedule, time_min)
            while next_boundary <= time_min:
                next_boundary = next(boundaries, math.inf)
        energized = frozenset(power for power, remaining in remaining_kwh.items() if remaining > 1e-9)
        external_changed = time_min / 60.0 >= next_external_shutdown
        if external_changed:
            while time_min / 60.0 >= next_external_shutdown:
                next_external_shutdown = next(external_boundaries, math.inf)
        network_changed = command_changed or external_changed or energized != previously_energized
        # 只有设备指令、有电集合或外部小区状态变化时，重算流量和服务条件。
        if network_changed:
            active_cells = _active_cells(scenario, states, remaining_kwh, time_min)
            if active_cells != previous_active_cells:
                traffic_by_cell, suspended, total_current = prepared_receivers.update(
                    traffic_by_grid, suspended_by_grid, active_cells, previous_active_cells)
                good = _good_grids(scenario, active_cells)
                previous_active_cells = set(active_cells)
            coverage_rate = good / total_grids if total_grids else 0.0
            counts = {power: sum(states[h] == WORK for h in hardware)
                      for power, hardware in scenario.power_to_hardware.items() if power in energized}
            working_powers = sum(count > 0 for count in counts.values())
            reason = _failure_reason(coverage_rate, working_powers, config)
            if any(0 < count < scenario.min_active_rrus_per_working_power for count in counts.values()):
                reason = '+'.join(filter(None, (reason, 'working_rrus_below_minimum')))
            if any(states[h] == WORK and spec.power in energized
                   and len(spec.cells) < scenario.min_active_cells_per_working_rru
                   for h, spec in scenario.hardware_specs.items()):
                reason = '+'.join(filter(None, (reason, 'working_cells_below_minimum')))
            if prb_capacity is not None:
                over = any(scenario.table5_coefficients[c][0] * traffic_by_cell.get(c, 0.0)
                           + scenario.table5_coefficients[c][1] > prb_capacity + 1e-9
                           for c in active_cells & scenario.opt_cells)
                if over:
                    reason = '+'.join(filter(None, (reason, 'prb_capacity_exceeded')))
        if scenario.unserved_traffic_policy == 'drop':
            if total_current > previous_total + 1e-8:
                raise RuntimeError(f'Traffic increased after permanent loss at minute {time_min}: {total_current}')
        elif abs(total_current - scenario.total_initial_traffic) > 1e-8:
            raise RuntimeError(f'Traffic conservation failed at minute {time_min}: {total_current}')
        previous_total = total_current
        depleted = sum(value <= 1e-9 for value in remaining_kwh.values())
        min_remaining = min(remaining_kwh.values()) if remaining_kwh else 0.0
        row_alive = alive and not reason
        if not row_alive and alive:
            failure_time_h = time_min / 60.0
        alive = row_alive
        timeline.append(
            TimelineRow(
                step=index,
                time_min=time_min,
                time_h=time_min / 60.0,
                coverage_rate=coverage_rate,
                good_grids=good,
                total_grids=total_grids,
                working_powers=working_powers,
                suspended_traffic=suspended,
                total_current_traffic=total_current,
                depleted_powers=depleted,
                min_remaining_kwh=min_remaining,
                alive=row_alive,
                failure_reason=reason,
            )
        )
        if not row_alive or index == len(times) - 1:
            break
        if network_changed:
            rates = _power_rates(scenario, states, remaining_kwh, traffic_by_cell)
            previously_energized = energized
        for power, remaining in list(remaining_kwh.items()):
            rate = rates.get(power, 0.0)
            interval_use = rate * dt_hours
            if (
                power not in power_depletion_min
                and remaining > 1e-9
                and rate > 1e-12
                and interval_use >= remaining - 1e-12
            ):
                power_depletion_min[power] = time_min + 60.0 * remaining / rate
            remaining_kwh[power] = max(0.0, remaining - interval_use)

    return SimulationResult(
        config=config,
        scenario=scenario,
        timeline=tuple(timeline),
        backup_duration_h=failure_time_h,
        power_depletion_min=power_depletion_min,
        assumptions=(
            "Coverage is good-grid count within the supplied optimization range.",
            f"Release weak holdings: {scenario.release_weak_holdings}; migration weights: {scenario.migration_weight_basis}; "
            + ("unserved traffic is permanently dropped." if scenario.unserved_traffic_policy == "drop"
               else "suspended traffic is retained."),
            f"Redistribute full affected-grid demand when service cells enter or exit: {scenario.redistribute_on_active_change}.",
            f"Zero-weight fallback: {scenario.migration_zero_weight_rule}; strict RSRP floor: {scenario.migration_zero_weight_min_rsrp}; unserved traffic: {scenario.unserved_traffic_policy}.",
            "PRB may exceed 100%, but power calculation clips PRB at 100%.",
            "Backup ends when coverage drops below 85% or working opt powers drop below 6.",
            "Out cells affect external service until table4 shutdown but never enter opt power decisions.",
        ),
    )
